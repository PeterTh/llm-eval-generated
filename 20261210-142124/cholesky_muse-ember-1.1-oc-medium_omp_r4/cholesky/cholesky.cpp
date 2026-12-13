#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <omp.h>

#include "../common/results_output.hpp"

// Number of threads to use for a problem of size n: never more than the
// available OpenMP threads, and capped so that even for the smallest
// trailing updates at least ~32 rows remain per thread. This avoids
// barrier/scheduling overhead dominating on many-core machines when n
// is small, while still scaling to all cores for large n.
static int threadsForSize(const size_t n) {
    const int maxThreads = omp_get_max_threads();
    size_t cap = n / 32;
    if (cap < 1) cap = 1;
    const int t = (int)std::min(cap, (size_t)maxThreads);
    return t < 1 ? 1 : t;
}

// Blocked Cholesky decomposition (OpenMP shared-memory parallel version)
// Decomposes positive definite matrix A into L * L^T where L is lower triangular
// A is stored in row-major order and overwritten with L.
//
// Right-looking blocked algorithm:
//   for each diagonal block:
//     1. factor the diagonal block (sequential, small: O(nb^3) per block)
//     2. triangular-solve the panel below it  (parallel over rows)
//     3. update the trailing submatrix        (parallel over rows, SYRK-like)
// A single OpenMP team is kept for the whole factorisation; the implicit
// barriers of the worksharing constructs order the three phases (and the
// next block), so the team is created only once.

bool choleskyDecomposition(std::vector<double>& A, const size_t n) {
    if (n == 0) return true;
    double* __restrict__ data = A.data();

    // Block width: large enough for efficient trailing updates, small
    // enough that the serial diagonal-block factorisation stays a tiny
    // fraction ((nb/n)^2) of the total work.
    size_t nb = n / 16;
    if (nb < 32) nb = 32;
    if (nb > 64) nb = 64;
    if (nb > n) nb = n;

    bool success = true;
    const int numThreads = threadsForSize(n);

#pragma omp parallel num_threads(numThreads)
    {
        for (size_t p = 0; p < n && success; p += nb) {
            const size_t pEnd = std::min(p + nb, n);
            const size_t b = pEnd - p;

            // ---- 1. Factor diagonal block [p,pEnd) x [p,pEnd) ----
#pragma omp single
            {
                // Row-oriented (left-looking) factorisation of the block,
                // exactly as in the sequential algorithm.
                for (size_t i = p; i < pEnd; ++i) {
                    for (size_t j = p; j <= i; ++j) {
                        const double* __restrict__ Ai = &data[i * n + p];
                        const double* __restrict__ Aj = &data[j * n + p];
                        double sum = 0.0;
#pragma omp simd reduction(+ : sum)
                        for (size_t k = p; k < j; ++k) {
                            sum += Ai[k - p] * Aj[k - p];
                        }
                        if (i == j) {
                            const double val = data[j * n + j] - sum;
                            if (val <= 0.0) {
                                printf("Error: Matrix is not positive definite at diagonal element %zu\n", j);
                                success = false;
                                break;
                            }
                            data[j * n + j] = std::sqrt(val);
                        } else {
                            data[i * n + j] = (data[i * n + j] - sum) / data[j * n + j];
                        }
                    }
                    if (!success) break;
                }
            } // implicit barrier: success and block visible to all threads
            if (!success) break;

            if (pEnd >= n) break;

            // ---- 2. Triangular solve: panel rows [pEnd,n), cols [p,pEnd) ----
            // Each row is independent: A[i][p+j] = (A[i][p+j] -
            //   sum_{k<j} A[i][p+k]*A[p+j][p+k]) / A[p+j][p+j]
#pragma omp for schedule(static)
            for (size_t i = pEnd; i < n; ++i) {
                double* __restrict__ Ai = &data[i * n + p];
                for (size_t j = 0; j < b; ++j) {
                    const double* __restrict__ Aj = &data[(p + j) * n + p];
                    double sum = 0.0;
#pragma omp simd reduction(+ : sum)
                    for (size_t k = 0; k < j; ++k) {
                        sum += Ai[k] * Aj[k];
                    }
                    Ai[j] = (Ai[j] - sum) / Aj[j];
                }
            } // implicit barrier

            // ---- 3. Trailing update (lower triangle), rows [pEnd,n) ----
            // Row i, col k (pEnd <= k <= i):
            //   A[i][k] -= sum_{j<b} A[i][p+j] * A[k][p+j]
            // Both panel segments are contiguous, so the dot product
            // vectorises well. Interleaved static scheduling balances
            // the rows, whose work grows with i, at no dispatch cost.
#pragma omp for schedule(static, 1)
            for (size_t i = pEnd; i < n; ++i) {
                const double* __restrict__ AiP = &data[i * n + p];
                double* __restrict__ Ai = &data[i * n + pEnd];
                for (size_t k = pEnd; k <= i; ++k) {
                    const double* __restrict__ AkP = &data[k * n + p];
                    double sum = 0.0;
#pragma omp simd reduction(+ : sum)
                    for (size_t j = 0; j < b; ++j) {
                        sum += AiP[j] * AkP[j];
                    }
                    Ai[k - pEnd] -= sum;
                }
            } // implicit barrier before next block
        }

        if (success) {
            // Zero out upper triangular part
#pragma omp for schedule(static, 1)
            for (size_t i = 0; i < n; ++i) {
                double* __restrict__ row = &data[i * n + i + 1];
                const size_t cnt = (i + 1 < n) ? (n - i - 1) : 0;
                std::memset(row, 0, cnt * sizeof(double));
            }
        }
    }

    return success;
}

// Generate a symmetric positive definite matrix
void generatePositiveDefiniteMatrix(std::vector<double>& A, const size_t n) {
    // Method: Create A = B * B^T where B is random
    // This guarantees A is positive semi-definite
    // Then add identity to make it strictly positive definite
    //
    // B is generated with the original sequential rand_r sequence so the
    // generated matrix is identical; the O(n^3) product A = B*B^T is then
    // computed in parallel (rows are independent). Only the lower triangle
    // of A is needed by the Cholesky factorisation, but the full symmetric
    // matrix is produced to preserve the original semantics.

    std::vector<double> B(n * n);
    unsigned int seed = 42;

    // Generate random matrix B (sequential: O(n^2), preserves sequence)
    for (size_t i = 0; i < n * n; ++i) {
        B[i] = (rand_r(&seed) / (double)RAND_MAX) - 0.5;
    }

    const double* __restrict__ Bd = B.data();
    double* __restrict__ Ad = A.data();

    // Compute A = B * B^T (full symmetric matrix)
#pragma omp parallel for num_threads(threadsForSize(n)) schedule(static)
    for (size_t i = 0; i < n; ++i) {
        const double* __restrict__ Bi = &Bd[i * n];
        double* __restrict__ Ai = &Ad[i * n];
        for (size_t j = 0; j < n; ++j) {
            const double* __restrict__ Bj = &Bd[j * n];
            double sum = 0.0;
#pragma omp simd reduction(+ : sum)
            for (size_t k = 0; k < n; ++k) {
                sum += Bi[k] * Bj[k];
            }
            Ai[j] = sum;
        }
    }

    // Add diagonal dominance to ensure positive definiteness
#pragma omp parallel for num_threads(threadsForSize(n)) schedule(static)
    for (size_t i = 0; i < n; ++i) {
        Ad[i * n + i] += (double)n;
    }
}

bool validateCholesky(const std::vector<double>& L, const std::vector<double>& A_orig, const size_t n) {
    // Validate by computing L * L^T and comparing with original matrix

    std::vector<double> reconstructed(n * n);
    const double* __restrict__ Ld = L.data();
    double* __restrict__ Rd = reconstructed.data();

    // Compute L * L^T (rows independent)
#pragma omp parallel for num_threads(threadsForSize(n)) schedule(static)
    for (size_t i = 0; i < n; ++i) {
        const double* __restrict__ Li = &Ld[i * n];
        double* __restrict__ Ri = &Rd[i * n];
        for (size_t j = 0; j < n; ++j) {
            const double* __restrict__ Lj = &Ld[j * n];
            double sum = 0.0;
#pragma omp simd reduction(+ : sum)
            for (size_t k = 0; k < n; ++k) {
                sum += Li[k] * Lj[k];
            }
            Ri[j] = sum;
        }
    }

    double maxError = 0.0;
    double relError = 0.0;

#pragma omp parallel for num_threads(threadsForSize(n)) reduction(max : maxError, relError) schedule(static)
    for (size_t i = 0; i < n * n; ++i) {
        const double error = fabs(Rd[i] - A_orig[i]);
        maxError = std::max(maxError, error);
        const double rel = error / (fabs(A_orig[i]) + 1e-10);
        relError = std::max(relError, rel);
    }

    printf("Max absolute error: %.10e\n", maxError);
    printf("Max relative error: %.10e\n", relError);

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

    std::vector<double> A(n * n);
    std::vector<double> A_orig;

    printf("Generating positive definite matrix...\n");
    generatePositiveDefiniteMatrix(A, n);

    if (validate) {
        A_orig = A;
    }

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

    double ops = (double)n * n * n / 3.0;
    double gflops = ops / (duration.count() / 1000.0) / 1e9;
    printf("Performance: %.3f GFLOPS\n", gflops);

    if (printResults) {
        print_results(A, "CholeskyL");
    }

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
