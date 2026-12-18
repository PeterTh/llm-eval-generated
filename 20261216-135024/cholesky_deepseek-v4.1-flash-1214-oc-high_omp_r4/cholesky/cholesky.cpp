#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <omp.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include "../common/results_output.hpp"

// Parallel blocked right-looking Cholesky decomposition using OpenMP.
// Decomposes positive definite matrix A into L * L^T where L is lower triangular.
namespace {

constexpr size_t BS = 64;   // trailing-update panel width
constexpr size_t IB = 12;   // rows per update task
constexpr size_t JB = 32;   // columns per update task

inline void updateRowsScalar(double* __restrict A, const double* __restrict T,
                             const size_t n, const size_t m, const size_t s,
                             const size_t k0, const size_t bs,
                             const size_t r0, const size_t r1,
                             const size_t c0, const size_t c1) {
    for (size_t r = r0; r < r1; ++r) {
        if (r + 1 <= c0) continue;
        const size_t jlim = std::min(c1, r + 1) - c0;
        const size_t row = s + r;
        const double* p = &A[row * n + k0];
        double* c = &A[row * n + s + c0];
        alignas(64) double acc[JB];
        for (size_t j = 0; j < jlim; ++j) acc[j] = c[j];
        for (size_t k = 0; k < bs; ++k) {
            const double a = p[k];
            const double* t = &T[k * m + c0];
            for (size_t j = 0; j < jlim; ++j) acc[j] -= a * t[j];
        }
        for (size_t j = 0; j < jlim; ++j) c[j] = acc[j];
    }
}

#if defined(__AVX2__)
inline void updateRowsAvx2(double* __restrict A, const double* __restrict T,
                           const size_t n, const size_t m, const size_t s,
                           const size_t k0, const size_t bs,
                           const size_t r0, const size_t r1,
                           const size_t c0, const size_t nc) {
    const size_t vecCols = nc & ~size_t(3);
    size_t r = r0;
    for (; r + 6 <= r1; r += 6) {
        const double* p[6];
        double* cp[6];
        for (int x = 0; x < 6; ++x) {
            p[x] = &A[(s + r + x) * n + k0];
            cp[x] = &A[(s + r + x) * n + s + c0];
        }
        size_t jc = 0;
        for (; jc + 8 <= vecCols; jc += 8) {
            __m256d a00 = _mm256_loadu_pd(cp[0] + jc);
            __m256d a01 = _mm256_loadu_pd(cp[0] + jc + 4);
            __m256d a10 = _mm256_loadu_pd(cp[1] + jc);
            __m256d a11 = _mm256_loadu_pd(cp[1] + jc + 4);
            __m256d a20 = _mm256_loadu_pd(cp[2] + jc);
            __m256d a21 = _mm256_loadu_pd(cp[2] + jc + 4);
            __m256d a30 = _mm256_loadu_pd(cp[3] + jc);
            __m256d a31 = _mm256_loadu_pd(cp[3] + jc + 4);
            __m256d a40 = _mm256_loadu_pd(cp[4] + jc);
            __m256d a41 = _mm256_loadu_pd(cp[4] + jc + 4);
            __m256d a50 = _mm256_loadu_pd(cp[5] + jc);
            __m256d a51 = _mm256_loadu_pd(cp[5] + jc + 4);
            const double* tp = &T[c0 + jc];
            for (size_t k = 0; k < bs; ++k) {
                const __m256d tv0 = _mm256_loadu_pd(tp);
                const __m256d tv1 = _mm256_loadu_pd(tp + 4);
                tp += m;
                __m256d av;
                av = _mm256_set1_pd(p[0][k]);
                a00 = _mm256_fnmadd_pd(av, tv0, a00);
                a01 = _mm256_fnmadd_pd(av, tv1, a01);
                av = _mm256_set1_pd(p[1][k]);
                a10 = _mm256_fnmadd_pd(av, tv0, a10);
                a11 = _mm256_fnmadd_pd(av, tv1, a11);
                av = _mm256_set1_pd(p[2][k]);
                a20 = _mm256_fnmadd_pd(av, tv0, a20);
                a21 = _mm256_fnmadd_pd(av, tv1, a21);
                av = _mm256_set1_pd(p[3][k]);
                a30 = _mm256_fnmadd_pd(av, tv0, a30);
                a31 = _mm256_fnmadd_pd(av, tv1, a31);
                av = _mm256_set1_pd(p[4][k]);
                a40 = _mm256_fnmadd_pd(av, tv0, a40);
                a41 = _mm256_fnmadd_pd(av, tv1, a41);
                av = _mm256_set1_pd(p[5][k]);
                a50 = _mm256_fnmadd_pd(av, tv0, a50);
                a51 = _mm256_fnmadd_pd(av, tv1, a51);
            }
            _mm256_storeu_pd(cp[0] + jc, a00);
            _mm256_storeu_pd(cp[0] + jc + 4, a01);
            _mm256_storeu_pd(cp[1] + jc, a10);
            _mm256_storeu_pd(cp[1] + jc + 4, a11);
            _mm256_storeu_pd(cp[2] + jc, a20);
            _mm256_storeu_pd(cp[2] + jc + 4, a21);
            _mm256_storeu_pd(cp[3] + jc, a30);
            _mm256_storeu_pd(cp[3] + jc + 4, a31);
            _mm256_storeu_pd(cp[4] + jc, a40);
            _mm256_storeu_pd(cp[4] + jc + 4, a41);
            _mm256_storeu_pd(cp[5] + jc, a50);
            _mm256_storeu_pd(cp[5] + jc + 4, a51);
        }
        for (; jc < vecCols; jc += 4) {
            __m256d a0 = _mm256_loadu_pd(cp[0] + jc);
            __m256d a1 = _mm256_loadu_pd(cp[1] + jc);
            __m256d a2 = _mm256_loadu_pd(cp[2] + jc);
            __m256d a3 = _mm256_loadu_pd(cp[3] + jc);
            __m256d a4 = _mm256_loadu_pd(cp[4] + jc);
            __m256d a5 = _mm256_loadu_pd(cp[5] + jc);
            const double* tp = &T[c0 + jc];
            for (size_t k = 0; k < bs; ++k) {
                const __m256d tv = _mm256_loadu_pd(tp);
                tp += m;
                a0 = _mm256_fnmadd_pd(_mm256_set1_pd(p[0][k]), tv, a0);
                a1 = _mm256_fnmadd_pd(_mm256_set1_pd(p[1][k]), tv, a1);
                a2 = _mm256_fnmadd_pd(_mm256_set1_pd(p[2][k]), tv, a2);
                a3 = _mm256_fnmadd_pd(_mm256_set1_pd(p[3][k]), tv, a3);
                a4 = _mm256_fnmadd_pd(_mm256_set1_pd(p[4][k]), tv, a4);
                a5 = _mm256_fnmadd_pd(_mm256_set1_pd(p[5][k]), tv, a5);
            }
            _mm256_storeu_pd(cp[0] + jc, a0);
            _mm256_storeu_pd(cp[1] + jc, a1);
            _mm256_storeu_pd(cp[2] + jc, a2);
            _mm256_storeu_pd(cp[3] + jc, a3);
            _mm256_storeu_pd(cp[4] + jc, a4);
            _mm256_storeu_pd(cp[5] + jc, a5);
        }
    }
    for (; r < r1; ++r) {
        const double* p = &A[(s + r) * n + k0];
        double* c = &A[(s + r) * n + s + c0];
        for (size_t jc = 0; jc < vecCols; jc += 4) {
            __m256d acc = _mm256_loadu_pd(c + jc);
            const double* tp = &T[c0 + jc];
            for (size_t k = 0; k < bs; ++k) {
                const __m256d tv = _mm256_loadu_pd(tp);
                tp += m;
                acc = _mm256_fnmadd_pd(_mm256_set1_pd(p[k]), tv, acc);
            }
            _mm256_storeu_pd(c + jc, acc);
        }
    }
    if (vecCols < nc) {
        for (size_t rr = r0; rr < r1; ++rr) {
            const double* p = &A[(s + rr) * n + k0];
            double* c = &A[(s + rr) * n + s + c0];
            for (size_t j = vecCols; j < nc; ++j) {
                double v = c[j];
                for (size_t k = 0; k < bs; ++k) {
                    v -= p[k] * T[k * m + c0 + j];
                }
                c[j] = v;
            }
        }
    }
}

#endif

inline void updateTile(double* A, const double* T,
                       const size_t n, const size_t m, const size_t s,
                       const size_t k0, const size_t bs,
                       const size_t r0, const size_t r1,
                       const size_t c0, const size_t c1) {
    if (c1 <= r0 + 1) {
#if defined(__AVX2__)
        updateRowsAvx2(A, T, n, m, s, k0, bs, r0, r1, c0, c1 - c0);
#else
        updateRowsScalar(A, T, n, m, s, k0, bs, r0, r1, c0, c1);
#endif
        return;
    }
    const size_t fullStart = std::max(r0, c1 - 1);
    if (fullStart < r1) {
        if (fullStart > r0) {
            updateRowsScalar(A, T, n, m, s, k0, bs, r0, fullStart, c0, c1);
        }
#if defined(__AVX2__)
        updateRowsAvx2(A, T, n, m, s, k0, bs, fullStart, r1, c0, c1 - c0);
#else
        updateRowsScalar(A, T, n, m, s, k0, bs, fullStart, r1, c0, c1);
#endif
    } else {
        updateRowsScalar(A, T, n, m, s, k0, bs, r0, r1, c0, c1);
    }
}

} // namespace

bool choleskyDecomposition(std::vector<double>& A, const size_t n) {
    if (n == 0) return true;

    const size_t maxRowTiles = (n + IB - 1) / IB + 1;
    std::vector<size_t> prefix(maxRowTiles + 1);
    std::vector<double> T(BS * n);
    bool failed = false;

    #pragma omp parallel
    {
        for (size_t k0 = 0; k0 < n; k0 += BS) {
            if (failed) break;
            const size_t bs = std::min(BS, n - k0);

            // Factor the diagonal block (small, done serially by one thread).
            #pragma omp single
            {
                for (size_t j = k0; j < k0 + bs; ++j) {
                    const double d = A[j * n + j];
                    if (d <= 0.0) {
                        printf("Error: Matrix is not positive definite at diagonal element %zu\n", j);
                        failed = true;
                        break;
                    }
                    const double ljj = sqrt(d);
                    A[j * n + j] = ljj;
                    for (size_t i = j + 1; i < k0 + bs; ++i) {
                        A[i * n + j] /= ljj;
                    }
                    for (size_t i = j + 1; i < k0 + bs; ++i) {
                        const double aij = A[i * n + j];
                        double* row_i = &A[i * n];
                        for (size_t jj = j + 1; jj <= i; ++jj) {
                            row_i[jj] -= aij * A[jj * n + j];
                        }
                    }
                }
            }
            if (failed) break;

            const size_t s = k0 + bs;
            if (s >= n) continue;
            const size_t m = n - s;

            // Solve the panel below the diagonal block.
            #pragma omp for schedule(static)
            for (size_t i = s; i < n; ++i) {
                double* row_i = &A[i * n];
                for (size_t j = k0; j < k0 + bs; ++j) {
                    double sum = 0.0;
                    for (size_t k = k0; k < j; ++k) {
                        sum += row_i[k] * A[j * n + k];
                    }
                    row_i[j] = (row_i[j] - sum) / A[j * n + j];
                }
            }

            // Transpose the panel into a contiguous bs x m buffer.
            #pragma omp for schedule(static)
            for (size_t kk = 0; kk < bs; ++kk) {
                const double* src = &A[s * n + k0 + kk];
                double* dst = &T[kk * m];
                for (size_t jj = 0; jj < m; ++jj) {
                    dst[jj] = src[jj * n];
                }
            }

            // Build prefix sums of column tiles per row tile.
            #pragma omp single
            {
                const size_t R = (m + IB - 1) / IB;
                prefix[0] = 0;
                for (size_t rt = 0; rt < R; ++rt) {
                    const size_t r1 = std::min((rt + 1) * IB, m);
                    const size_t ctmax = (r1 - 1) / JB + 1;
                    prefix[rt + 1] = prefix[rt] + ctmax;
                }
            }

            const size_t R = (m + IB - 1) / IB;
            const size_t totalTasks = prefix[R];

            // Rank-bs trailing update.
            #pragma omp for schedule(static)
            for (size_t task = 0; task < totalTasks; ++task) {
                // Find row tile via binary search in prefix.
                size_t lo = 0, hi = R;
                while (lo + 1 < hi) {
                    const size_t mid = (lo + hi) >> 1;
                    if (prefix[mid] <= task) lo = mid;
                    else hi = mid;
                }
                const size_t rt = lo;
                const size_t ct = task - prefix[rt];

                const size_t r0 = rt * IB;
                const size_t r1 = std::min(r0 + IB, m);
                const size_t c0 = ct * JB;
                const size_t c1 = std::min(c0 + JB, m);
                updateTile(A.data(), T.data(), n, m, s, k0, bs, r0, r1, c0, c1);
            }
        }
    }

    if (failed) return false;

    // Zero out the upper triangular part in parallel.
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        double* row = &A[i * n];
        for (size_t j = i + 1; j < n; ++j) {
            row[j] = 0.0;
        }
    }

    return true;
}

// Generate a symmetric positive definite matrix
void generatePositiveDefiniteMatrix(std::vector<double>& A, const size_t n) {
    std::vector<double> B(n * n);
    unsigned int seed = 42;

    // Generate random matrix B (sequential to preserve exact input values)
    for (size_t i = 0; i < n * n; ++i) {
        B[i] = (rand_r(&seed) / (double)RAND_MAX) - 0.5;
    }

    // Compute A = B * B^T in parallel, exploiting symmetry while keeping the
    // exact k summation order for every element.
    constexpr size_t TS = 32;
    constexpr size_t BK = 64;
    const size_t nt = (n + TS - 1) / TS;
    std::vector<size_t> prefix(nt + 1);
    prefix[0] = 0;
    for (size_t t = 0; t < nt; ++t) prefix[t + 1] = prefix[t] + (t + 1);
    const size_t totalTiles = prefix[nt];

    #pragma omp parallel for schedule(static)
    for (size_t task = 0; task < totalTiles; ++task) {
        size_t lo = 0, hi = nt;
        while (lo + 1 < hi) {
            const size_t mid = (lo + hi) >> 1;
            if (prefix[mid] <= task) lo = mid;
            else hi = mid;
        }
        const size_t ti = lo;
        const size_t tj = task - prefix[ti];

        const size_t i0 = ti * TS;
        const size_t j0 = tj * TS;
        const size_t bi = std::min(TS, n - i0);
        const size_t bj = std::min(TS, n - j0);

        alignas(64) double acc[TS][TS];
        alignas(64) double BjT[BK][TS];
        for (size_t x = 0; x < bi; ++x) {
            for (size_t y = 0; y < TS; ++y) acc[x][y] = 0.0;
        }

        for (size_t kb = 0; kb < n; kb += BK) {
            const size_t klen = std::min(BK, n - kb);
            for (size_t y = 0; y < bj; ++y) {
                const double* brow = &B[(j0 + y) * n + kb];
                for (size_t kk = 0; kk < klen; ++kk) {
                    BjT[kk][y] = brow[kk];
                }
            }
            for (size_t y = bj; y < TS; ++y) {
                for (size_t kk = 0; kk < klen; ++kk) BjT[kk][y] = 0.0;
            }
            for (size_t x = 0; x < bi; ++x) {
                const double* brow = &B[(i0 + x) * n + kb];
                double* ax = acc[x];
                for (size_t kk = 0; kk < klen; ++kk) {
                    const double a = brow[kk];
                    const double* bt = BjT[kk];
                    for (size_t y = 0; y < TS; ++y) {
                        ax[y] += a * bt[y];
                    }
                }
            }
        }

        for (size_t x = 0; x < bi; ++x) {
            double* ai = &A[(i0 + x) * n + j0];
            for (size_t y = 0; y < bj; ++y) {
                const double val = acc[x][y];
                ai[y] = val;
                if (ti != tj) {
                    A[(j0 + y) * n + i0 + x] = val;
                }
            }
        }
    }

    // Add diagonal dominance to ensure positive definiteness
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        A[i * n + i] += n;
    }
}

bool validateCholesky(const std::vector<double>& L, const std::vector<double>& A_orig, const size_t n) {
    std::vector<double> reconstructed(n * n);

    // Compute L * L^T in parallel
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

    double maxError = 0.0;
    double relError = 0.0;

    #pragma omp parallel for schedule(static) reduction(max:maxError,relError)
    for (size_t i = 0; i < n; ++i) {
        double localMax = 0.0;
        double localRel = 0.0;
        for (size_t j = 0; j < n; ++j) {
            const size_t idx = i * n + j;
            const double error = fabs(reconstructed[idx] - A_orig[idx]);
            localMax = std::max(localMax, error);
            const double rel = error / (fabs(A_orig[idx]) + 1e-10);
            localRel = std::max(localRel, rel);
        }
        maxError = std::max(maxError, localMax);
        relError = std::max(relError, localRel);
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
