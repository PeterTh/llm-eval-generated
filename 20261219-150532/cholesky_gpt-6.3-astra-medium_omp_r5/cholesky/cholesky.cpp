#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <omp.h>

#include "../common/results_output.hpp"

namespace {
constexpr size_t panel = 32;
constexpr size_t lanes = 8;
constexpr size_t rows = 4;

int teamSize(size_t n) {
    // Limit barrier overhead when there are few row blocks to distribute.
    const size_t blocks = (n + panel - 1) / panel;
    return std::min<size_t>(omp_get_max_threads(), std::max<size_t>(1, blocks));
}

// Transpose a strip so that SIMD lanes access consecutive columns of L^T.
void pack(const double* matrix, size_t n, size_t col, size_t begin,
          size_t end, double* packed) {
    const size_t width = std::min(lanes, n - col);
    for (size_t j = 0; j < width; ++j)
        for (size_t k = begin; k < end; ++k)
            packed[k * lanes + j] = matrix[(col + j) * n + k];
}

// Vectorize across independent dot products, keeping each sum in k order.
void product(const double* left, size_t stride, const double* packed,
             size_t depth, double* out, size_t pitch) {
    alignas(64) double sums[rows][lanes] = {};
    for (size_t k = 0; k < depth; ++k) {
        for (size_t i = 0; i < rows; ++i) {
            const double a = left[i * stride + k];
            #pragma omp simd
            for (size_t j = 0; j < lanes; ++j)
                sums[i][j] += a * packed[k * lanes + j];
        }
    }
    for (size_t i = 0; i < rows; ++i)
        std::copy_n(sums[i], lanes, out + i * pitch);
}

// Finish a dot product, using fused operations for its scalar remainder.
double finish(double sum, const double* a, const double* b, size_t length) {
    const size_t bulk = length - length % 4;
    for (size_t k = 0; k < bulk; ++k)
        sum += a[k] * b[k];
    for (size_t k = bulk; k < length; ++k)
        sum = std::fma(a[k], b[k], sum);
    return sum;
}

// Solve one row against the already completed part of the diagonal block.
void solveRow(double* matrix, size_t n, size_t start, size_t end,
              double* row, const double* sums) {
    for (size_t j = start; j < end; ++j) {
        const double sum = finish(sums[j - start], row, matrix + j * n + start, j - start);
        row[j - start] = (row[j - start] - sum) / matrix[j * n + j];
    }
}
} // namespace

bool choleskyDecomposition(std::vector<double>& A, const size_t n) {
    std::vector<double> packed(panel * n), sums(panel * n);
    size_t failed = n;
    #pragma omp parallel num_threads(teamSize(n))
    {
        for (size_t start = 0; start < n; start += panel) {
            const size_t end = std::min(n, start + panel);
            // Form the contribution from all previously factored columns.
            #pragma omp for schedule(static)
            for (size_t k = 0; k < start; k += 64)
                for (size_t j = start; j < end; j += lanes)
                    pack(A.data(), n, j, k, std::min(start, k + 64),
                         packed.data() + (j - start) * start);

            #pragma omp for schedule(static)
            for (size_t i = start; i < n; i += rows) {
                if (i + rows <= n) {
                    for (size_t j = start; j < end; j += lanes)
                        product(A.data() + i * n, n, packed.data() + (j - start) * start,
                                start, sums.data() + i * panel + (j - start), panel);
                } else {
                    for (size_t r = i; r < n; ++r)
                        for (size_t j = start; j < end; ++j)
                            sums[r * panel + j - start] =
                                finish(0, &A[r * n], &A[j * n], start);
                }
            }

            // Only the diagonal block has row-to-row dependencies.
            #pragma omp single
            {
                for (size_t i = start; i < end; ++i) {
                    double* row = &A[i * n + start];
                    const double* partial = sums.data() + i * panel;
                    solveRow(A.data(), n, start, i, row, partial);
                    const double val = row[i - start] -
                        finish(partial[i - start], row, row, i - start);
                    if (val <= 0.0) {
                        failed = i;
                        break;
                    }
                    row[i - start] = std::sqrt(val);
                }
            }
            if (failed != n) break;

            #pragma omp for schedule(static)
            for (size_t i = end; i < n; ++i) {
                solveRow(A.data(), n, start, end, &A[i * n + start], sums.data() + i * panel);
            }
        }
        #pragma omp for schedule(static)
        for (size_t i = 0; i < failed; ++i)
            std::fill(A.begin() + i * n + i + 1, A.begin() + (i + 1) * n, 0.0);
    }
    if (failed != n)
        printf("Error: Matrix is not positive definite at diagonal element %zu\n", failed);
    return failed == n;
}

// Compute one triangle of M * M^T. Validation can skip trailing zeros of L.
template<bool triangular, class Store>
void gram(const std::vector<double>& M, size_t n, Store store) {
    std::vector<double> packed(n * lanes);
    #pragma omp for schedule(dynamic, 1)
    for (size_t j = 0; j < n; j += lanes) {
        const size_t end = std::min(n, j + lanes);
        const size_t depth = triangular ? end : n;
        const size_t bulk = depth - depth % 4;
        pack(M.data(), n, j, 0, bulk, packed.data());
        for (size_t i = j; i < n; i += rows) {
            double block[rows * lanes] = {};
            const size_t count = std::min(rows, n - i);
            const size_t done = count == rows ? bulk : 0;
            if (done)
                product(&M[i * n], n, packed.data(), done, block, lanes);
            for (size_t r = 0; r < count; ++r)
                for (size_t c = j; c < end && c <= i + r; ++c) {
                    const double value = finish(block[r * lanes + c - j], M.data() + (i + r) * n + done,
                                                M.data() + c * n + done, depth - done);
                    store(i + r, c, value);
                }
        }
    }
}

void generatePositiveDefiniteMatrix(std::vector<double>& A, const size_t n) {
    std::vector<double> B(n * n);
    unsigned int seed = 42;
    for (double& value : B)
        value = rand_r(&seed) / (double)RAND_MAX - 0.5;

    #pragma omp parallel num_threads(teamSize(n))
    {
        gram<false>(B, n, [&](size_t i, size_t j, double value) {
            if (i == j) value += n;
            A[i * n + j] = A[j * n + i] = value;
        });
    }
}

bool validateCholesky(const std::vector<double>& L, const std::vector<double>& A_orig, const size_t n) {
    double maxError = 0.0, relError = 0.0;
    #pragma omp parallel num_threads(teamSize(n)) reduction(max:maxError,relError)
    {
        gram<true>(L, n, [&](size_t i, size_t j, double value) {
            const double original = A_orig[i * n + j];
            const double error = std::fabs(value - original);
            maxError = std::max(maxError, error);
            relError = std::max(relError, error / (std::fabs(original) + 1e-10));
        });
    }

    printf("Max absolute error: %.10e\n", maxError);
    printf("Max relative error: %.10e\n", relError);
    
    // Check if error is within tolerance
    if (relError > 1e-6) {
        printf("Validation failed: relative error too large\n");
        return false;
    }
    
    return true;
}

void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -n <num>     Matrix size (default: 512)\n");
    printf("  -v           Enable validation\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

int main(int argc, char** argv) {
    size_t n = 512;
    bool validate = false;
    bool printResults = false;
    
    // Parse command line arguments
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            n = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            printResults = true;
        } else if (strcmp(argv[i], "-h") == 0) {
            printUsage(argv[0]);
            return 0;
        } else {
            printf("Unknown option: %s\n", argv[i]);
            printUsage(argv[0]);
            return 1;
        }
    }
    
    printf("Cholesky Decomposition Benchmark\n");
    printf("Matrix size: %zu x %zu\n", n, n);
    printf("Validation: %s\n", validate ? "enabled" : "disabled");
    
    // Allocate matrix
    std::vector<double> A(n * n);
    std::vector<double> A_orig;
    
    // Generate positive definite matrix
    printf("Generating positive definite matrix...\n");
    generatePositiveDefiniteMatrix(A, n);
    
    if (validate) {
        A_orig = A; // Save original for validation
    }
    
    // Perform Cholesky decomposition
    printf("Computing Cholesky decomposition...\n");
    auto start = std::chrono::high_resolution_clock::now();
    
    bool success = choleskyDecomposition(A, n);
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    
    if (!success) {
        printf("Cholesky decomposition failed\n");
        return 1;
    }
    
    printf("Computation time: %ld ms\n", duration.count());
    
    // Calculate GFLOPS (approximately n³/3 operations for Cholesky)
    double ops = (double)n * n * n / 3.0;
    double gflops = ops / std::chrono::duration<double>(end - start).count() / 1e9;
    printf("Performance: %.3f GFLOPS\n", gflops);
    
    // Print results for external validation
    if (printResults) {
        print_results(A, "CholeskyL");
    }
    
    // Validation
    if (validate) {
        printf("Validating result...\n");
        bool valid = validateCholesky(A, A_orig, n);
        
        if (valid) {
            printf("Validation: PASSED\n");
            return 0;
        } else {
            printf("Validation: FAILED\n");
            return 1;
        }
    }
    
    return 0;
}
