#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <omp.h>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define CHOL_HAS_AVX2_FMA 1
#endif

#include "../common/results_output.hpp"

// Blocked, right-looking Cholesky decomposition with OpenMP.
// Decomposes positive definite matrix A into L * L^T where L is lower triangular.
//
// The matrix is processed in panels of width NB:
//   1. Factor the diagonal block A11 (small, sequential).
//   2. Triangular-solve L21 = A21 * L11^{-T} (parallel over rows of L21).
//   3. Symmetric rank-NB update of the trailing lower triangle,
//      A22 -= L21 * L21^T (parallel over rows of A22; this is ~all the
//      O(n^3/3) work and needs no synchronisation within a panel).
// Only the lower triangle is ever read, exactly as in the original
// row-wise formulation, so the result has the same semantics.

namespace {

constexpr size_t kBlockSize = 128;

// Number of threads to use for a problem of this size: never more than
// the OpenMP runtime allows (OMP_NUM_THREADS / available cores), and
// capped so that tiny problems do not pay for a huge thread team.
int threadsForSize(const size_t n) {
    const int maxThreads = omp_get_max_threads();
    // Roughly one thread per 16 rows, at least 1, at most 128.
    int desired = static_cast<int>(n / 16);
    if (desired < 1) desired = 1;
    if (desired > 128) desired = 128;
    return desired < maxThreads ? desired : maxThreads;
}

}  // namespace

bool choleskyDecomposition(std::vector<double>& A, const size_t n) {
    if (n == 0) return true;
    const int numThreads = threadsForSize(n);
    double* __restrict__ data = A.data();
    const size_t NB = kBlockSize;
    // Scratch buffer for the packed panel, allocated once and reused
    // for every panel (max panel size is NB x n).
    std::vector<double> packedStorage(NB * (n + 8));

    for (size_t k0 = 0; k0 < n; k0 += NB) {
        const size_t k1 = std::min(n, k0 + NB);
        const size_t nb = k1 - k0;

        // 1. Factor diagonal block A[k0:k1][k0:k1] (already updated by
        //    previous panels). Sequential: O(NB^3/3) total O(n*NB^2/3).
        for (size_t i = k0; i < k1; ++i) {
            double* __restrict__ Ai = data + i * n + k0;
            for (size_t j = k0; j < i; ++j) {
                const double* __restrict__ Aj = data + j * n + k0;
                double sum = 0.0;
                for (size_t t = 0; t < j - k0; ++t) {
                    sum += Ai[t] * Aj[t];
                }
                Ai[j - k0] = (Ai[j - k0] - sum) / data[j * n + j];
            }
            double sum = 0.0;
            for (size_t t = 0; t < i - k0; ++t) {
                sum += Ai[t] * Ai[t];
            }
            const double val = Ai[i - k0] - sum;
            if (!(val > 0.0)) {
                // Matrix is not positive definite
                printf("Error: Matrix is not positive definite at diagonal element %zu\n", i);
                return false;
            }
            Ai[i - k0] = sqrt(val);
        }

        if (k1 >= n) break;

        // 2. Triangular solve for the sub-diagonal panel:
        //    for each row, L21[i][j] depends only on earlier columns of
        //    the same row, so rows are independent and parallel.
        #pragma omp parallel for schedule(static) num_threads(numThreads)
        for (size_t i = k1; i < n; ++i) {
            double* __restrict__ Ai = data + i * n + k0;
            for (size_t j = 0; j < nb; ++j) {
                const double* __restrict__ Aj = data + (k0 + j) * n + k0;
                double sum = 0.0;
                #pragma omp simd reduction(+ : sum)
                for (size_t t = 0; t < j; ++t) {
                    sum += Ai[t] * Aj[t];
                }
                Ai[j] = (Ai[j] - sum) / data[(k0 + j) * n + (k0 + j)];
            }
        }

        // 3. Trailing symmetric update A22 -= L21 * L21^T, lower triangle.
        //    L21 is first packed transposed (P[t][i] = L21[i][t]) so the
        //    update can run as a register-blocked rank-1-update loop:
        //    each 4x8 micro-tile accumulates in registers, loading one
        //    vector of P per row of the tile (broadcast) instead of two
        //    streamed vectors per multiply-add (dot-product form).
        //    Micro-tiles are grouped in TB x TB tiles for cache reuse,
        //    flattened into one parallel loop over tile pairs (I >= J);
        //    all tiles cost the same work, so static scheduling balances.
        //    Diagonal tiles are computed as full rectangles: their
        //    above-diagonal entries lie in the (never read) upper
        //    triangle and are zeroed at the end.
        {
            constexpr size_t TB = 32;
            const size_t m = n - k1;
            const size_t pStride = m + 8;  // padded stride avoids cache-set conflicts
            double* __restrict__ P = packedStorage.data();
            #pragma omp parallel for schedule(static) num_threads(numThreads)
            for (size_t t = 0; t < nb; ++t) {
                double* __restrict__ Pt = P + t * pStride;
                for (size_t i = 0; i < m; ++i) {
                    Pt[i] = data[(k1 + i) * n + k0 + t];
                }
            }

            const size_t nTile = (m + TB - 1) / TB;
            const size_t nPairs = nTile * (nTile + 1) / 2;
            #pragma omp parallel for schedule(static) num_threads(numThreads)
            for (size_t p = 0; p < nPairs; ++p) {
                // Decode p -> (I, J) with I >= J from p = I*(I+1)/2 + J.
                const double disc = 1.0 + 8.0 * static_cast<double>(p);
                size_t I = static_cast<size_t>((sqrt(disc) - 1.0) * 0.5);
                while ((I + 1) * (I + 2) / 2 <= p) ++I;
                while (I * (I + 1) / 2 > p) --I;
                const size_t J = p - I * (I + 1) / 2;

                const size_t i0 = k1 + I * TB;
                const size_t i1 = std::min(n, i0 + TB);
                const size_t j0 = k1 + J * TB;
                const size_t j1 = std::min(n, j0 + TB);

                for (size_t mj = j0; mj < j1; mj += 8) {
                    for (size_t mi = i0; mi < i1; mi += 4) {
                        const size_t mr = std::min<size_t>(4, i1 - mi);
                        const size_t mc = std::min<size_t>(8, j1 - mj);
                        if (mr == 4 && mc == 8) {
#if defined(CHOL_HAS_AVX2_FMA)
                            // Explicit AVX2/FMA micro-kernel: two vector
                            // loads + four broadcast loads feed eight
                            // FNMADDs per step, accumulators in registers.
                            __m256d acc[4][2];
                            for (size_t r = 0; r < 4; ++r) {
                                acc[r][0] = _mm256_setzero_pd();
                                acc[r][1] = _mm256_setzero_pd();
                            }
                            for (size_t t = 0; t < nb; ++t) {
                                const double* __restrict__ Pt = P + t * pStride;
                                const double* __restrict__ Pj = Pt + (mj - k1);
                                const __m256d pj0 = _mm256_loadu_pd(Pj);
                                const __m256d pj1 = _mm256_loadu_pd(Pj + 4);
                                #pragma GCC unroll 4
                                for (size_t r = 0; r < 4; ++r) {
                                    const __m256d a = _mm256_broadcast_sd(Pt + (mi - k1) + r);
                                    acc[r][0] = _mm256_fnmadd_pd(a, pj0, acc[r][0]);
                                    acc[r][1] = _mm256_fnmadd_pd(a, pj1, acc[r][1]);
                                }
                            }
                            for (size_t r = 0; r < 4; ++r) {
                                double* __restrict__ Ai = data + (mi + r) * n + mj;
                                _mm256_storeu_pd(Ai, _mm256_add_pd(_mm256_loadu_pd(Ai), acc[r][0]));
                                _mm256_storeu_pd(Ai + 4, _mm256_add_pd(_mm256_loadu_pd(Ai + 4), acc[r][1]));
                            }
#else
                            double acc[4][8] = {};
                            for (size_t t = 0; t < nb; ++t) {
                                const double* __restrict__ Pt = P + t * pStride;
                                const double* __restrict__ Pj = Pt + (mj - k1);
                                #pragma GCC unroll 4
                                for (size_t r = 0; r < 4; ++r) {
                                    const double a = Pt[mi - k1 + r];
                                    #pragma GCC ivdep
                                    for (size_t c = 0; c < 8; ++c) {
                                        acc[r][c] -= a * Pj[c];
                                    }
                                }
                            }
                            for (size_t r = 0; r < 4; ++r) {
                                double* __restrict__ Ai = data + (mi + r) * n + mj;
                                #pragma GCC ivdep
                                for (size_t c = 0; c < 8; ++c) {
                                    Ai[c] += acc[r][c];
                                }
                            }
#endif
                        } else {
                            // Edge micro-tile: plain dot products.
                            for (size_t i = mi; i < mi + mr; ++i) {
                                const double* __restrict__ Li = data + i * n + k0;
                                double* __restrict__ Ai = data + i * n;
                                for (size_t j = mj; j < mj + mc; ++j) {
                                    const double* __restrict__ Lj = data + j * n + k0;
                                    double sum = 0.0;
                                    #pragma omp simd reduction(+ : sum)
                                    for (size_t t = 0; t < nb; ++t) {
                                        sum += Li[t] * Lj[t];
                                    }
                                    Ai[j] -= sum;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Zero out upper triangular part (parallel over rows).
    #pragma omp parallel for schedule(static) num_threads(numThreads)
    for (size_t i = 0; i < n; ++i) {
        if (i + 1 < n) {
            std::memset(data + i * n + i + 1, 0, (n - i - 1) * sizeof(double));
        }
    }

    return true;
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
    
    // Compute A = B * B^T. Only the lower triangle is computed (half the
    // work); the upper triangle is the exact transpose copy, which is
    // bit-identical to computing it directly because a*b == b*a and the
    // summation order over k is unchanged. Rows are independent, hence
    // parallel; cyclic scheduling balances row i's i+1 entries.
    const int numThreads = threadsForSize(n);
    const double* __restrict__ Bdata = B.data();
    double* __restrict__ Adata = A.data();
    #pragma omp parallel for schedule(static, 4) num_threads(numThreads)
    for (size_t i = 0; i < n; ++i) {
        const double* __restrict__ Bi = Bdata + i * n;
        double* __restrict__ Ai = Adata + i * n;
        for (size_t j = 0; j <= i; ++j) {
            const double* __restrict__ Bj = Bdata + j * n;
            double sum = 0.0;
            #pragma omp simd reduction(+ : sum)
            for (size_t k = 0; k < n; ++k) {
                sum += Bi[k] * Bj[k];
            }
            Ai[j] = sum;
        }
        Ai[i] += static_cast<double>(n);  // diagonal dominance
    }

    // Mirror the lower triangle into the upper triangle.
    #pragma omp parallel for schedule(static, 4) num_threads(numThreads)
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = i + 1; j < n; ++j) {
            Adata[i * n + j] = Adata[j * n + i];
        }
    }
}

bool validateCholesky(const std::vector<double>& L, const std::vector<double>& A_orig, const size_t n) {
    // Validate by computing L * L^T and comparing with original matrix
    
    std::vector<double> reconstructed(n * n);
    
    // Compute L * L^T (rows are independent: parallel over rows).
    const int numThreads = threadsForSize(n);
    const double* __restrict__ Ldata = L.data();
    double* __restrict__ Rdata = reconstructed.data();
    #pragma omp parallel for schedule(static) num_threads(numThreads)
    for (size_t i = 0; i < n; ++i) {
        const double* __restrict__ Li = Ldata + i * n;
        double* __restrict__ Ri = Rdata + i * n;
        for (size_t j = 0; j < n; ++j) {
            const double* __restrict__ Lj = Ldata + j * n;
            double sum = 0.0;
            #pragma omp simd reduction(+ : sum)
            for (size_t k = 0; k < n; ++k) {
                sum += Li[k] * Lj[k];
            }
            Ri[j] = sum;
        }
    }

    // Compare with original (max-reduction is order-independent/exact).
    double maxError = 0.0;
    double relError = 0.0;

    #pragma omp parallel for reduction(max : maxError, relError) schedule(static) num_threads(numThreads)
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
