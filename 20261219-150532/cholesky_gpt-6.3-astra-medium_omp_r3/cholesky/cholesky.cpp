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
constexpr size_t width = 8;

// Pack eight rows together so each SIMD lane computes a separate dot product.
void pack(double* dst, const double* a, size_t n, size_t j, size_t length) {
    for (size_t k = 0; k < length; ++k)
        for (size_t c = 0; c < width; ++c)
            dst[k * width + c] = j + c < n ? a[(j + c) * n + k] : 0.0;
}

// Accumulate four rows against a packed group, in increasing k order.
void product(double* out, size_t stride, const double* a, size_t n,
             const double* packed, size_t length) {
    alignas(64) double sum[4][width] = {};
    for (size_t k = 0; k < length; ++k) {
        #pragma omp simd
        for (size_t c = 0; c < width; ++c) {
            const double b = packed[k * width + c];
            sum[0][c] += a[k] * b;
            sum[1][c] += a[n + k] * b;
            sum[2][c] += a[2 * n + k] * b;
            sum[3][c] += a[3 * n + k] * b;
        }
    }
    for (size_t r = 0; r < 4; ++r)
        std::copy_n(sum[r], width, out + r * stride);
}

// Keep the scalar remainder separate from the four-element groups.
double dot(const double* a, const double* b, size_t length, double sum = 0.0) {
    const size_t end = length - length % 4;
    for (size_t k = 0; k < end; ++k)
        sum += a[k] * b[k];
    for (size_t k = end; k < length; ++k)
        sum = std::fma(a[k], b[k], sum);
    return sum;
}

// Compute a strip of the lower triangle of matrix * matrix^T.
template<class Consume>
void symmetricProductGroup(const double* matrix, size_t n, size_t j, size_t length,
                           double* packed, Consume consume) {
    const size_t end = length - length % 4;
    pack(packed, matrix, n, j, end);
    for (size_t i = j; i < n; i += 4) {
        double sums[4 * width] = {};
        const size_t start = i + 4 <= n ? end : 0;
        if (start)
            product(sums, width, matrix + i * n, n, packed, start);
        for (size_t r = i; r < std::min(i + 4, n); ++r) {
            for (size_t c = j; c < std::min(j + width, r + 1); ++c) {
                const double sum = dot(matrix + r * n + start, matrix + c * n + start,
                                 length - start, sums[(r - i) * width + c - j]);
                consume(r, c, sum);
            }
        }
    }
}

int teamSize(size_t n) {
    // Limit barrier overhead on small matrices and large hosts.
    return std::min<size_t>(omp_get_max_threads(), 1 + n / 64);
}
}

// Left-looking Cholesky. Only the current panel's partial sums need storage.
bool choleskyDecomposition(std::vector<double>& A, const size_t n) {
    std::vector<double> packed(n * panel), sums(n * panel);
    size_t failed = n;
    #pragma omp parallel num_threads(teamSize(n))
    {
        for (size_t first = 0; first < n; first += panel) {
            const size_t count = std::min(panel, n - first);
            #pragma omp for collapse(2) schedule(static)
            for (size_t j = 0; j < count; j += width)
                for (size_t k = 0; k < first; k += 64)
                    pack(packed.data() + j * first + k * width, A.data() + k,
                         n, first + j, std::min<size_t>(64, first - k));

            // The barrier after each phase publishes its results to the team.
            #pragma omp for schedule(static)
            for (size_t i = first; i < n; i += 4) {
                if (i + 4 <= n) {
                    for (size_t j = 0; j < count; j += width)
                        product(sums.data() + i * panel + j, panel, A.data() + i * n,
                                n, packed.data() + j * first, first);
                } else {
                    for (size_t r = i; r < n; ++r)
                        for (size_t j = 0; j < count; ++j)
                            sums[r * panel + j] = dot(&A[r * n], &A[(first + j) * n], first);
                }
            }

            #pragma omp single
            {
                for (size_t i = first; i < first + count; ++i) {
                    double* row = &A[i * n + first];
                    for (size_t j = 0; j <= i - first; ++j) {
                        const double* other = &A[(first + j) * n + first];
                        const double val = row[j] - dot(row, other, j, sums[i * panel + j]);
                        if (j == i - first) {
                            if (val <= 0.0) {
                                failed = i;
                                break;
                            }
                            row[j] = std::sqrt(val);
                        } else {
                            row[j] = val / other[j];
                        }
                    }
                    if (failed != n) break;
                    std::fill(row + (i - first + 1), row + (n - first), 0.0);
                }
            }
            if (failed != n) break;

            #pragma omp for schedule(static)
            for (size_t i = first + count; i < n; ++i) {
                double* row = &A[i * n + first];
                for (size_t j = 0; j < count; ++j) {
                    const double* other = &A[(first + j) * n + first];
                    row[j] = (row[j] - dot(row, other, j, sums[i * panel + j])) / other[j];
                }
            }
        }
    }
    if (failed != n)
        printf("Error: Matrix is not positive definite at diagonal element %zu\n", failed);
    return failed == n;
}

// Generate a symmetric positive definite matrix
void generatePositiveDefiniteMatrix(std::vector<double>& A, const size_t n) {
    // Method: Create A = B * B^T where B is random
    // This guarantees A is positive semi-definite
    // Then add n times the identity to make it strictly positive definite
    
    std::vector<double> B(n * n);
    unsigned int seed = 42;
    
    // Generate random matrix B
    for (size_t i = 0; i < n * n; ++i) {
        B[i] = (rand_r(&seed) / (double)RAND_MAX) - 0.5;
    }
    
    // Each group owns its part of the lower triangle and the mirrored entries.
    #pragma omp parallel num_threads(teamSize(n))
    {
        std::vector<double> packed(n * width);
        #pragma omp for schedule(dynamic, 1)
        for (size_t j = 0; j < n; j += width) {
            symmetricProductGroup(B.data(), n, j, n, packed.data(),
                [&](size_t r, size_t c, double sum) {
                    if (r == c) sum += n;
                    A[r * n + c] = A[c * n + r] = sum;
                });
        }
    }
}

bool validateCholesky(const std::vector<double>& L, const std::vector<double>& A_orig, const size_t n) {
    // Validate by computing L * L^T and comparing with original matrix
    
    double maxError = 0.0;
    double relError = 0.0;
    #pragma omp parallel num_threads(teamSize(n)) reduction(max:maxError,relError)
    {
        std::vector<double> packed(n * width);
        #pragma omp for schedule(dynamic, 1)
        for (size_t j = 0; j < n; j += width) {
            // All rows in the packed group are zero beyond column j + width - 1.
            symmetricProductGroup(L.data(), n, j, std::min(n, j + width), packed.data(),
                [&](size_t r, size_t c, double sum) {
                    const double original = A_orig[r * n + c];
                    const double error = fabs(sum - original);
                    maxError = std::max(maxError, error);
                    relError = std::max(relError, error / (fabs(original) + 1e-10));
                });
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
