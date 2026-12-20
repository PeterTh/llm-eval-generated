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
// Match the original GCC AVX2 dot products: separate multiply and add
// for groups of four doubles, then fused operations for the scalar tail.
constexpr size_t group = 4;
constexpr size_t width = 3 * group;

// Transpose a short group of rows so SIMD lanes calculate independent
// dot products, keeping each dot product in increasing k order.
void packRows(const double* rows, size_t n, size_t count, size_t begin,
              size_t end, double* packed) {
    for (size_t j = 0; j < count; ++j)
        for (size_t k = begin; k < end; ++k)
            packed[k * width + j] = rows[j * n + k];
}

// Reuse each packed vector across three rows and keep the sums in registers.
void products(const double* rows, size_t n, size_t count, const double* packed,
              size_t length, double* out) {
    const double* a = rows;
    const double* b = count > 1 ? a + n : a;
    const double* c = count > 2 ? b + n : b;
    alignas(64) double x[width]{}, y[width]{}, z[width]{};
    const size_t bulk = length - length % group;
    for (size_t k = 0; k < bulk; ++k) {
        #pragma omp simd
        for (size_t j = 0; j < width; ++j) {
            const double v = packed[k * width + j];
            x[j] += a[k] * v;
            y[j] += b[k] * v;
            z[j] += c[k] * v;
        }
    }
    for (size_t k = bulk; k < length; ++k) {
        #pragma omp simd
        for (size_t j = 0; j < width; ++j) {
            const double v = packed[k * width + j];
            x[j] = std::fma(a[k], v, x[j]);
            y[j] = std::fma(b[k], v, y[j]);
            z[j] = std::fma(c[k], v, z[j]);
        }
    }
    std::copy_n(x, width, out);
    if (count > 1) std::copy_n(y, width, out + width);
    if (count > 2) std::copy_n(z, width, out + 2 * width);
}

// Finish a row with contributions from inside the current panel.
bool solveRow(double* A, size_t n, size_t i, size_t first, size_t end,
              const double* sums) {
    double* row = A + i * n;
    for (size_t j = first; j < end; ++j) {
        const double* pivot = A + j * n;
        double sum = sums[j - first];
        size_t k = first;
        for (; k < j - j % group; ++k)
            sum += row[k] * pivot[k];
        for (; k < j; ++k)
            sum = std::fma(row[k], pivot[k], sum);
        const double value = row[j] - sum;
        if (i == j) {
            if (value <= 0.0) return false;
            row[j] = sqrt(value);
        } else {
            row[j] = value / pivot[j];
        }
    }
    return true;
}
} // namespace

bool choleskyDecomposition(std::vector<double>& A, const size_t n) {
    std::vector<double> packed(n * width), sums(n * width);
    bool success = true;
    // Keep enough rows per worker to amortize the panel barriers.
    const int threads = std::min<size_t>(omp_get_max_threads(), 1 + n / (4 * width));
    #pragma omp parallel num_threads(threads)
    {
        #pragma omp for schedule(static) nowait
        for (size_t i = 0; i < n; ++i)
            std::fill(A.data() + i * n + i + 1, A.data() + (i + 1) * n, 0.0);

        for (size_t first = 0; first < n; first += width) {
            const size_t end = std::min(first + width, n);
            #pragma omp for schedule(static)
            for (size_t k = 0; k < first; k += 32)
                packRows(A.data() + first * n, n, end - first, k,
                         std::min(k + 32, first), packed.data());

            #pragma omp for schedule(static)
            for (size_t i = first; i < n; i += 3)
                products(A.data() + i * n, n, std::min<size_t>(3, n - i),
                         packed.data(), first, sums.data() + i * width);

            // The single region publishes the diagonal block and failure
            // status before any thread starts the triangular solve.
            #pragma omp single
            {
                for (size_t i = first; i < end; ++i) {
                    if (!solveRow(A.data(), n, i, first, i + 1, sums.data() + i * width)) {
                        printf("Error: Matrix is not positive definite at diagonal element %zu\n", i);
                        success = false;
                        break;
                    }
                }
            }
            if (!success) break;

            #pragma omp for schedule(static)
            for (size_t i = end; i < n; ++i)
                solveRow(A.data(), n, i, first, end, sums.data() + i * width);
        }
    }
    return success;
}

// Generate a symmetric positive definite matrix
void generatePositiveDefiniteMatrix(std::vector<double>& A, const size_t n) {
    // Form B * B^T + n * I using the original random sequence.
    
    std::vector<double> B(n * n);
    unsigned int seed = 42;
    
    // Generate random matrix B
    for (size_t i = 0; i < n * n; ++i) {
        B[i] = (rand_r(&seed) / (double)RAND_MAX) - 0.5;
    }
    
    // Each panel owns its lower triangle and the corresponding mirror.
    const int threads = std::min<size_t>(omp_get_max_threads(), std::max<size_t>(1, (n + width - 1) / width));
    #pragma omp parallel num_threads(threads)
    {
        std::vector<double> packed(n * width);
        #pragma omp for schedule(dynamic, 1)
        for (size_t first = 0; first < n; first += width) {
            const size_t cols = std::min(width, n - first);
            packRows(B.data() + first * n, n, cols, 0, n, packed.data());
            for (size_t i = first; i < n; i += 3) {
                double sums[3 * width];
                const size_t rows = std::min<size_t>(3, n - i);
                products(B.data() + i * n, n, rows, packed.data(), n, sums);
                for (size_t r = 0; r < rows; ++r) {
                    for (size_t j = 0; j < cols && first + j <= i + r; ++j) {
                        const double value = sums[r * width + j];
                        A[(i + r) * n + first + j] = value;
                        A[(first + j) * n + i + r] = value;
                    }
                }
            }
        }
    }

    // Shift all eigenvalues by n to ensure positive definiteness.
    for (size_t i = 0; i < n; ++i) {
        A[i * n + i] += n;
    }
}

bool validateCholesky(const std::vector<double>& L, const std::vector<double>& A_orig, const size_t n) {
    // Both matrices are symmetric. Only the first j + 1 entries of
    // row j can contribute to the dot product for i >= j.
    
    double maxError = 0.0;
    double relError = 0.0;
    const int threads = std::min<size_t>(omp_get_max_threads(), std::max<size_t>(1, (n + width - 1) / width));
    #pragma omp parallel for num_threads(threads) schedule(dynamic, 4) reduction(max:maxError,relError)
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j <= i; ++j) {
            double sum = 0.0;
            #pragma omp simd reduction(+:sum)
            for (size_t k = 0; k <= j; ++k)
                sum += L[i * n + k] * L[j * n + k];
            const double original = A_orig[i * n + j];
            const double error = fabs(sum - original);
            maxError = std::max(maxError, error);
            relError = std::max(relError, error / (fabs(original) + 1e-10));
        }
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
    const double seconds = std::chrono::duration<double>(end - start).count();
    double gflops = seconds > 0.0 ? ops / seconds / 1e9 : 0.0;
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
