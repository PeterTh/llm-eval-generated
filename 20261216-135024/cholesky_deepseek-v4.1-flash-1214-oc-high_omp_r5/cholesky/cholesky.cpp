#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <omp.h>
#include <utility>
#include <vector>

#include "../common/results_output.hpp"

// Parallel blocked Cholesky decomposition (OpenMP)
// Decomposes positive definite matrix A into L * L^T where L is lower triangular

bool choleskyDecomposition(std::vector<double>& A, const size_t n) {
    if (n == 0) {
        return true;
    }

    // Blocked right-looking Cholesky: A = L * L^T, row-major storage.
    // A panel of columns is factored (diagonal block + TRSM solve), then
    // the trailing lower triangular matrix is updated with a cache-blocked
    // symmetric rank-b update. A single persistent OpenMP team performs all
    // parallel work to minimize synchronization overhead.
    const size_t nb = 64;
    const size_t TB = 32;
    double* __restrict mat = A.data();

    std::unique_ptr<double[]> Tbuf(new double[nb * n]);
    double* __restrict T = Tbuf.get();

    const size_t maxTiles = (n + TB - 1) / TB;
    std::vector<std::pair<size_t, size_t>> tiles;
    tiles.reserve(maxTiles * (maxTiles + 1) / 2);

    bool ok = true;

    #pragma omp parallel shared(ok)
    {
        for (size_t k = 0; k < n; k += nb) {
            const size_t b = std::min(nb, n - k);
            const size_t k_end = k + b;

            #pragma omp single
            {
                // Factor the diagonal block A[k:k+b, k:k+b] (lower triangle).
                for (size_t j = 0; j < b; ++j) {
                    const size_t J = k + j;
                    double* rowJ = mat + J * n + k;

                    double dot = 0.0;
                    #pragma omp simd reduction(+:dot)
                    for (size_t t = 0; t < j; ++t) {
                        dot += rowJ[t] * rowJ[t];
                    }

                    const double val = rowJ[j] - dot;
                    if (val <= 0.0) {
                        printf("Error: Matrix is not positive definite at diagonal element %zu\n", J);
                        ok = false;
                        break;
                    }
                    const double diag = sqrt(val);
                    rowJ[j] = diag;

                    for (size_t i = j + 1; i < b; ++i) {
                        double* rowI = mat + (k + i) * n + k;
                        double sub = 0.0;
                        #pragma omp simd reduction(+:sub)
                        for (size_t t = 0; t < j; ++t) {
                            sub += rowI[t] * rowJ[t];
                        }
                        rowI[j] = (rowI[j] - sub) / diag;
                    }
                }

                if (ok && k_end < n) {
                    const size_t m = n - k_end;
                    tiles.clear();
                    const size_t nt = (m + TB - 1) / TB;
                    for (size_t bi = 0; bi < nt; ++bi) {
                        for (size_t bj = 0; bj <= bi; ++bj) {
                            tiles.emplace_back(bi, bj);
                        }
                    }
                }
            }

            if (!ok) {
                break;
            }

            if (k_end < n) {
                const size_t m = n - k_end;

                // Solve L21 * L11^T = A21 for rows below the panel and
                // transpose the computed panel into T[t*m + i].
                #pragma omp for schedule(static)
                for (size_t i = k_end; i < n; ++i) {
                    double* rowI = mat + i * n + k;
                    for (size_t j = 0; j < b; ++j) {
                        const double* rowJ = mat + (k + j) * n + k;
                        double sub = 0.0;
                        #pragma omp simd reduction(+:sub)
                        for (size_t t = 0; t < j; ++t) {
                            sub += rowI[t] * rowJ[t];
                        }
                        rowI[j] = (rowI[j] - sub) / rowJ[j];
                    }
                    const size_t ii = i - k_end;
                    for (size_t t = 0; t < b; ++t) {
                        T[t * m + ii] = rowI[t];
                    }
                }

                // Update trailing lower triangle: A22 -= L21 * L21^T.
                #pragma omp for schedule(static)
                for (size_t task = 0; task < tiles.size(); ++task) {
                    const size_t i0 = tiles[task].first * TB;
                    const size_t j0 = tiles[task].second * TB;
                    const size_t bmi = std::min(TB, m - i0);
                    const size_t bnj = std::min(TB, m - j0);
                    const size_t rowBase = k_end + i0;
                    const size_t colBase = k_end + j0;

                    for (size_t ii0 = 0; ii0 < bmi; ii0 += 4) {
                        const size_t mr = std::min<size_t>(4, bmi - ii0);
                        for (size_t jj0 = 0; jj0 < bnj; jj0 += 8) {
                            const size_t nr = std::min<size_t>(8, bnj - jj0);
                            if (mr == 4 && nr == 8) {
                                double* p0 = mat + (rowBase + ii0 + 0) * n + colBase + jj0;
                                double* p1 = mat + (rowBase + ii0 + 1) * n + colBase + jj0;
                                double* p2 = mat + (rowBase + ii0 + 2) * n + colBase + jj0;
                                double* p3 = mat + (rowBase + ii0 + 3) * n + colBase + jj0;
                                double c0[8], c1[8], c2[8], c3[8];
                                for (size_t c = 0; c < 8; ++c) {
                                    c0[c] = p0[c]; c1[c] = p1[c];
                                    c2[c] = p2[c]; c3[c] = p3[c];
                                }
                                for (size_t t = 0; t < b; ++t) {
                                    const double* __restrict ta = T + t * m + i0 + ii0;
                                    const double* __restrict tb = T + t * m + j0 + jj0;
                                    const double a0 = ta[0], a1 = ta[1];
                                    const double a2 = ta[2], a3 = ta[3];
                                    #pragma omp simd
                                    for (size_t c = 0; c < 8; ++c) {
                                        const double bv = tb[c];
                                        c0[c] -= a0 * bv;
                                        c1[c] -= a1 * bv;
                                        c2[c] -= a2 * bv;
                                        c3[c] -= a3 * bv;
                                    }
                                }
                                for (size_t c = 0; c < 8; ++c) {
                                    p0[c] = c0[c]; p1[c] = c1[c];
                                    p2[c] = c2[c]; p3[c] = c3[c];
                                }
                            } else {
                                for (size_t r = 0; r < mr; ++r) {
                                    double* p = mat + (rowBase + ii0 + r) * n + colBase + jj0;
                                    for (size_t t = 0; t < b; ++t) {
                                        const double a = T[t * m + i0 + ii0 + r];
                                        const double* __restrict tb = T + t * m + j0 + jj0;
                                        for (size_t c = 0; c < nr; ++c) {
                                            p[c] -= a * tb[c];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if (ok) {
            // Zero out upper triangular part, matching the original layout.
            #pragma omp for schedule(static)
            for (size_t i = 0; i < n; ++i) {
                double* row = mat + i * n;
                for (size_t j = i + 1; j < n; ++j) {
                    row[j] = 0.0;
                }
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
    for (size_t i = 0; i < n; ++i) {
        A[i * n + i] += n;
    }
}

bool validateCholesky(const std::vector<double>& L, const std::vector<double>& A_orig, const size_t n) {
    // Validate by computing L * L^T and comparing with original matrix
    
    std::vector<double> reconstructed(n * n);
    
    // Compute L * L^T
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
    
    // When the user has not requested a team size, avoid oversubscribing
    // tiny workloads with hundreds of threads while still scaling on large
    // matrices. Explicit OMP_NUM_THREADS / OMP_THREAD_LIMIT are respected.
    if (std::getenv("OMP_NUM_THREADS") == nullptr &&
        std::getenv("OMP_THREAD_LIMIT") == nullptr) {
        const size_t wanted = std::max<size_t>(1, (n + 31) / 32);
        const int procs = omp_get_max_threads();
        const int team = static_cast<int>(std::min<size_t>(wanted, static_cast<size_t>(procs)));
        if (team >= 1) {
            omp_set_num_threads(team);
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
