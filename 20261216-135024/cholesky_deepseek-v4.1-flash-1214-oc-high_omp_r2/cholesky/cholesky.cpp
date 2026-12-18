#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <omp.h>

#include "../common/results_output.hpp"

// Parallel blocked Cholesky decomposition (OpenMP)
// Decomposes positive definite matrix A into L * L^T where L is lower triangular

bool choleskyDecomposition(std::vector<double>& A, const size_t n) {
    // A is stored in row-major order
    const size_t B = std::min<size_t>(64, std::max<size_t>(16, (n / 8) & ~size_t(7)));
    const size_t T = (n >= 512) ? 32 : ((n >= 128) ? 16 : 8);

    bool ok = true;
    double* const a = A.data();
    std::vector<double> packed((n + 8) * B);

    #pragma omp parallel
    {
        for (size_t jb = 0; jb < n; jb += B) {
            const size_t jend = std::min(jb + B, n);

            #pragma omp single
            {
                // Factor the diagonal block
                for (size_t p = jb; p < jend; ++p) {
                    double* rowp = a + p * n;
                    double sum = 0.0;
                    for (size_t q = jb; q < p; ++q) {
                        const double v = rowp[q];
                        sum += v * v;
                    }
                    const double val = rowp[p] - sum;
                    if (val <= 0.0) {
                        printf("Error: Matrix is not positive definite at diagonal element %zu\n", p);
                        ok = false;
                        break;
                    }
                    const double diag = std::sqrt(val);
                    rowp[p] = diag;

                    for (size_t i = p + 1; i < jend; ++i) {
                        double* rowi = a + i * n;
                        double s = 0.0;
                        for (size_t q = jb; q < p; ++q) {
                            s += rowi[q] * rowp[q];
                        }
                        rowi[p] = (rowi[p] - s) / diag;
                    }
                }
            }
            if (!ok) {
                break;
            }

            if (jend < n) {
                const size_t m = n - jend;
                const size_t width = jend - jb;
                double* const pack = packed.data();

                // Solve the panel against the diagonal block (TRSM) and pack it
                #pragma omp for schedule(static)
                for (size_t i = jend; i < n; ++i) {
                    double* rowi = a + i * n;
                    const size_t li = i - jend;
                    for (size_t p = jb; p < jend; ++p) {
                        const double* rowp = a + p * n;
                        double s = 0.0;
                        #pragma omp simd reduction(+:s)
                        for (size_t q = jb; q < p; ++q) {
                            s += rowi[q] * rowp[q];
                        }
                        const double v = (rowi[p] - s) / rowp[p];
                        rowi[p] = v;
                        pack[((li >> 3) * width + (p - jb)) * 8 + (li & 7)] = v;
                    }
                }

                // Rank-B update of the trailing submatrix (SYRK), tiled for locality
                const size_t nb = (m + T - 1) / T;
                const size_t ntiles = nb * (nb + 1) / 2;

                #pragma omp for schedule(static)
                for (size_t t = 0; t < ntiles; ++t) {
                    size_t bi = static_cast<size_t>((std::sqrt(8.0 * static_cast<double>(t) + 1.0) - 1.0) * 0.5);
                    while ((bi + 1) * (bi + 2) / 2 <= t) ++bi;
                    while (bi * (bi + 1) / 2 > t) --bi;
                    const size_t bk = t - bi * (bi + 1) / 2;

                    const size_t i0 = bi * T;
                    const size_t i1 = std::min(i0 + T, m);
                    const size_t k0 = bk * T;
                    const size_t k1 = std::min(k0 + T, m);

                    for (size_t ii = i0; ii < i1; ii += 4) {
                        const size_t iEnd = std::min(ii + 4, i1);
                        for (size_t kk = k0; kk < k1; kk += 8) {
                            const size_t kEnd = std::min(kk + 8, k1);
                            if (iEnd - ii == 4 && kEnd - kk == 8) {
                                double c0[8], c1[8], c2[8], c3[8];
                                const double* r0 = a + (jend + ii + 0) * n + (jend + kk);
                                const double* r1 = a + (jend + ii + 1) * n + (jend + kk);
                                const double* r2 = a + (jend + ii + 2) * n + (jend + kk);
                                const double* r3 = a + (jend + ii + 3) * n + (jend + kk);
                                for (size_t col = 0; col < 8; ++col) {
                                    c0[col] = r0[col];
                                    c1[col] = r1[col];
                                    c2[col] = r2[col];
                                    c3[col] = r3[col];
                                }
                                const double* pa = pack + ((ii >> 3) * width) * 8 + (ii & 7);
                                const double* pb = pack + ((kk >> 3) * width) * 8;
                                for (size_t q = 0; q < width; ++q) {
                                    const double* av = pa + q * 8;
                                    const double* bv = pb + q * 8;
                                    const double a0 = av[0];
                                    const double a1 = av[1];
                                    const double a2 = av[2];
                                    const double a3 = av[3];
                                    #pragma omp simd
                                    for (size_t col = 0; col < 8; ++col) {
                                        const double b = bv[col];
                                        c0[col] -= a0 * b;
                                        c1[col] -= a1 * b;
                                        c2[col] -= a2 * b;
                                        c3[col] -= a3 * b;
                                    }
                                }
                                double* w0 = a + (jend + ii + 0) * n + (jend + kk);
                                double* w1 = a + (jend + ii + 1) * n + (jend + kk);
                                double* w2 = a + (jend + ii + 2) * n + (jend + kk);
                                double* w3 = a + (jend + ii + 3) * n + (jend + kk);
                                for (size_t col = 0; col < 8; ++col) {
                                    w0[col] = c0[col];
                                    w1[col] = c1[col];
                                    w2[col] = c2[col];
                                    w3[col] = c3[col];
                                }
                            } else {
                                for (size_t r = ii; r < iEnd; ++r) {
                                    double* row = a + (jend + r) * n;
                                    for (size_t col = kk; col < kEnd; ++col) {
                                        double s = 0.0;
                                        const double* pr = pack + (r >> 3) * width * 8 + (r & 7);
                                        const double* pc = pack + (col >> 3) * width * 8 + (col & 7);
                                        for (size_t q = 0; q < width; ++q) {
                                            s += pr[q * 8] * pc[q * 8];
                                        }
                                        row[jend + col] -= s;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Zero out the upper triangular part
        #pragma omp for schedule(static)
        for (size_t i = 0; i < n; ++i) {
            double* row = a + i * n;
            for (size_t j = i + 1; j < n; ++j) {
                row[j] = 0.0;
            }
        }
    }

    return ok;
}

// Generate a symmetric positive definite matrix
void generatePositiveDefiniteMatrix(std::vector<double>& A, const size_t n) {
    // Method: Create A = B * B^T where B is random
    // This guarantees A is positive semi-definite
    // Then add identity to make it strictly positive definite

    std::vector<double> B(n * n);
    unsigned int seed = 42;

    // Generate random matrix B
    for (size_t i = 0; i < n * n; ++i) {
        B[i] = (rand_r(&seed) / (double)RAND_MAX) - 0.5;
    }

    // Compute A = B * B^T
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            double sum = 0.0;
            for (size_t k = 0; k < n; ++k) {
                sum += B[i * n + k] * B[j * n + k];
            }
            A[i * n + j] = sum;
        }
    }

    // Add diagonal dominance to ensure positive definiteness
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        A[i * n + i] += n;
    }
}

bool validateCholesky(const std::vector<double>& L, const std::vector<double>& A_orig, const size_t n) {
    // Validate by computing L * L^T and comparing with original matrix

    std::vector<double> reconstructed(n * n);

    // Compute L * L^T
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            double sum = 0.0;
            for (size_t k = 0; k < n; ++k) {
                sum += L[i * n + k] * L[j * n + k];
            }
            reconstructed[i * n + j] = sum;
        }
    }

    // Compare with original
    double maxError = 0.0;
    double relError = 0.0;

    #pragma omp parallel for schedule(static) reduction(max:maxError, relError)
    for (size_t i = 0; i < n * n; ++i) {
        const double error = fabs(reconstructed[i] - A_orig[i]);
        maxError = std::max(maxError, error);

        const double rel = error / (fabs(A_orig[i]) + 1e-10);
        relError = std::max(relError, rel);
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

    int numThreads = omp_get_max_threads();
    if (numThreads > 128) {
        numThreads = 128;
    }
    const int workThreads = static_cast<int>(std::max<size_t>(1, n / 4));
    if (numThreads > workThreads) {
        numThreads = workThreads;
    }
    omp_set_num_threads(numThreads);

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
    double gflops = ops / (duration.count() / 1000.0) / 1e9;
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
