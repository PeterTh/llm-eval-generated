#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <omp.h>

#include "../common/results_output.hpp"

// Blocked right-looking Cholesky decomposition (OpenMP shared-memory parallel).
// Decomposes positive definite matrix A into L * L^T where L is lower triangular.
//
// Parallel structure (single persistent OpenMP team for the whole factorisation):
//   for each diagonal block [jb,je):
//     1. factor the small diagonal block            (single thread, O(BS^3))
//     2. triangular-solve the panel below it         (parallel over rows,
//        sequential over the BS columns of the block; each column is an
//        independent set of row dot-products)
//     3. pack the panel transposed                   (parallel, so the
//        trailing update streams contiguous vectors)
//     4. symmetric trailing update A -= P * P^T on the lower triangle only
//        (parallel over 2-D tiles; register-blocked micro-kernel, SIMD FMA
//        over the contiguous inner dimension)
// Only the lower triangle of the trailing matrix is maintained (the upper
// triangle is never read again and is zeroed at the end), which halves the
// dominant trailing-update work.

namespace {

constexpr size_t kBlock = 64;  // panel / diagonal block width
constexpr size_t kTile = 64;   // trailing-update tile edge
constexpr size_t kPackTile = 64;

// Trailing update of one tile: A[i0:i1, k0:k1] -= P * P^T where P is the
// packed (transposed) panel, P[t][i-je], t in [0,bs), i in [je,n).
inline void trailingTile(double* __restrict__ A, const double* __restrict__ packed,
                         size_t n, size_t m, size_t je, size_t bs,
                         size_t i0, size_t i1, size_t k0, size_t k1) {
    auto generic = [&](size_t r0, size_t r1, size_t c0, size_t c1) {
        for (size_t t = 0; t < bs; ++t) {
            const double* __restrict__ prow = packed + t * m;
            for (size_t i = r0; i < r1; ++i) {
                const double av = prow[i - je];
                double* __restrict__ arow = A + i * n;
                const double* __restrict__ brow = prow + (c0 - je);
                for (size_t k = c0; k < c1; ++k) {
                    arow[k] -= av * brow[k - c0];
                }
            }
        }
    };

    if (i1 - i0 < 4 || k1 - k0 < 8) {
        generic(i0, i1, k0, k1);
        return;
    }

    size_t i = i0;
    for (; i + 4 <= i1; i += 4) {
        size_t k = k0;
        for (; k + 8 <= k1; k += 8) {
            double* __restrict__ arow0 = A + i * n + k;
            double* __restrict__ arow1 = A + (i + 1) * n + k;
            double* __restrict__ arow2 = A + (i + 2) * n + k;
            double* __restrict__ arow3 = A + (i + 3) * n + k;

            double acc0[8], acc1[8], acc2[8], acc3[8];
            for (int c = 0; c < 8; ++c) {
                acc0[c] = arow0[c];
                acc1[c] = arow1[c];
                acc2[c] = arow2[c];
                acc3[c] = arow3[c];
            }

            for (size_t t = 0; t < bs; ++t) {
                const double* __restrict__ prow = packed + t * m;
                const double* __restrict__ brow = prow + (k - je);
                double b[8];
                for (int c = 0; c < 8; ++c) b[c] = brow[c];
                const double a0 = prow[i - je];
                const double a1 = prow[i + 1 - je];
                const double a2 = prow[i + 2 - je];
                const double a3 = prow[i + 3 - je];
#pragma GCC unroll 8
                for (int c = 0; c < 8; ++c) {
                    acc0[c] -= a0 * b[c];
                    acc1[c] -= a1 * b[c];
                    acc2[c] -= a2 * b[c];
                    acc3[c] -= a3 * b[c];
                }
            }

            for (int c = 0; c < 8; ++c) {
                arow0[c] = acc0[c];
                arow1[c] = acc1[c];
                arow2[c] = acc2[c];
                arow3[c] = acc3[c];
            }
        }
        if (k < k1) generic(i, i + 4, k, k1);
    }
    if (i < i1) generic(i, i1, k0, k1);
}

// C = B * B^T (full symmetric result), as a blocked GEMM using Bt = B^T:
// lower-triangular 64x64 tiles are computed in parallel with a
// register-blocked micro-kernel (4 rows x 8 columns, SIMD FMA over the
// contiguous Bt row), then mirrored into the upper triangle.
void computeBBt(const std::vector<double>& B, std::vector<double>& C, size_t n) {
    if (n == 0) return;
    const double* __restrict__ bdata = B.data();
    double* __restrict__ cdata = C.data();
    constexpr size_t kGemmTile = 64;
    const int gemmThreads =
        std::max(1, std::min({omp_get_max_threads(), 64, static_cast<int>((n + 15) / 16)}));

    // Blocked transpose Bt = B^T.
    std::vector<double> Bt(n * n);
    {
        double* __restrict__ btdata = Bt.data();
        const size_t tilesDim = (n + kGemmTile - 1) / kGemmTile;
        const int total = static_cast<int>(tilesDim * tilesDim);
#pragma omp parallel for schedule(static) num_threads(gemmThreads)
        for (int t = 0; t < total; ++t) {
            const size_t ti = static_cast<size_t>(t) / tilesDim;
            const size_t tj = static_cast<size_t>(t) % tilesDim;
            const size_t i0 = ti * kGemmTile, i1 = std::min(i0 + kGemmTile, n);
            const size_t j0 = tj * kGemmTile, j1 = std::min(j0 + kGemmTile, n);
            for (size_t i = i0; i < i1; ++i) {
                const double* __restrict__ brow = bdata + i * n;
                for (size_t j = j0; j < j1; ++j) {
                    btdata[j * n + i] = brow[j];
                }
            }
        }
    }
    const double* __restrict__ btdata = Bt.data();

    std::fill(C.begin(), C.end(), 0.0);

    // Lower-triangular tile list.
    const size_t tilesDim = (n + kGemmTile - 1) / kGemmTile;
    std::vector<int> tib;
    std::vector<int> tkb;
    tib.reserve(tilesDim * (tilesDim + 1) / 2);
    tkb.reserve(tilesDim * (tilesDim + 1) / 2);
    for (size_t ti = 0; ti < tilesDim; ++ti) {
        for (size_t tj = 0; tj <= ti; ++tj) {
            tib.push_back(static_cast<int>(ti));
            tkb.push_back(static_cast<int>(tj));
        }
    }
    const int numTiles = static_cast<int>(tib.size());

#pragma omp parallel for schedule(static) num_threads(gemmThreads)
    for (int tile = 0; tile < numTiles; ++tile) {
        const size_t i0 = static_cast<size_t>(tib[tile]) * kGemmTile;
        const size_t j0 = static_cast<size_t>(tkb[tile]) * kGemmTile;
        const size_t i1 = std::min(i0 + kGemmTile, n);
        const size_t j1 = std::min(j0 + kGemmTile, n);

        if (i1 - i0 == kGemmTile && j1 - j0 == kGemmTile) {
            // Register-blocked GEMM tile: C += B[i0:i1,k] * Bt[k,j0:j1].
            for (size_t k0 = 0; k0 < n; k0 += kGemmTile) {
                const size_t k1 = std::min(k0 + kGemmTile, n);
                for (size_t i = i0; i < i1; i += 4) {
                    for (size_t j = j0; j < j1; j += 8) {
                        double* __restrict__ crow0 = cdata + i * n + j;
                        double* __restrict__ crow1 = cdata + (i + 1) * n + j;
                        double* __restrict__ crow2 = cdata + (i + 2) * n + j;
                        double* __restrict__ crow3 = cdata + (i + 3) * n + j;
                        double acc0[8], acc1[8], acc2[8], acc3[8];
                        for (int c = 0; c < 8; ++c) {
                            acc0[c] = crow0[c];
                            acc1[c] = crow1[c];
                            acc2[c] = crow2[c];
                            acc3[c] = crow3[c];
                        }
                        for (size_t kk = k0; kk < k1; ++kk) {
                            const double* __restrict__ btrow = btdata + kk * n + j;
                            double b[8];
                            for (int c = 0; c < 8; ++c) b[c] = btrow[c];
                            const double a0v = bdata[i * n + kk];
                            const double a1v = bdata[(i + 1) * n + kk];
                            const double a2v = bdata[(i + 2) * n + kk];
                            const double a3v = bdata[(i + 3) * n + kk];
#pragma GCC unroll 8
                            for (int c = 0; c < 8; ++c) {
                                acc0[c] += a0v * b[c];
                                acc1[c] += a1v * b[c];
                                acc2[c] += a2v * b[c];
                                acc3[c] += a3v * b[c];
                            }
                        }
                        for (int c = 0; c < 8; ++c) {
                            crow0[c] = acc0[c];
                            crow1[c] = acc1[c];
                            crow2[c] = acc2[c];
                            crow3[c] = acc3[c];
                        }
                    }
                }
            }
        } else {
            // Edge tile: vectorisable rank-1 updates over the contiguous
            // Bt row / C row segment.
            for (size_t kk = 0; kk < n; ++kk) {
                const double* __restrict__ btrow = btdata + kk * n;
                for (size_t i = i0; i < i1; ++i) {
                    const double av = bdata[i * n + kk];
                    double* __restrict__ crow = cdata + i * n;
                    for (size_t j = j0; j < j1; ++j) {
                        crow[j] += av * btrow[j];
                    }
                }
            }
        }
    }

    // Mirror the strict lower triangle into the upper triangle, tile by tile.
#pragma omp parallel for schedule(static) num_threads(gemmThreads)
    for (int tile = 0; tile < numTiles; ++tile) {
        const size_t ti = static_cast<size_t>(tib[tile]);
        const size_t tj = static_cast<size_t>(tkb[tile]);
        if (ti == tj) continue;
        const size_t i0 = ti * kGemmTile, i1 = std::min(i0 + kGemmTile, n);
        const size_t j0 = tj * kGemmTile, j1 = std::min(j0 + kGemmTile, n);
        for (size_t i = i0; i < i1; ++i) {
            const double* __restrict__ crow = cdata + i * n;
            for (size_t j = j0; j < j1; ++j) {
                cdata[j * n + i] = crow[j];
            }
        }
    }
}

}  // namespace

bool choleskyDecomposition(std::vector<double>& A, const size_t n) {
    if (n == 0) return true;
    double* __restrict__ a = A.data();

    const size_t ni = n;
    const size_t bs_max = std::min(kBlock, ni);

    // Packed transposed panel: packed[t * m + (i - je)].
    std::vector<double> packed(bs_max * ni);

    // Trailing-tile index lists (filled per block by the single thread).
    const size_t maxTilesPerDim = (ni + kTile - 1) / kTile;
    std::vector<int> tileIb(maxTilesPerDim * (maxTilesPerDim + 1) / 2);
    std::vector<int> tileKb(maxTilesPerDim * (maxTilesPerDim + 1) / 2);

    bool failed = false;
    int numTiles = 0;  // shared, written under `single`

    // Team size grows with the problem: for small matrices launching and
    // synchronising a huge team would cost more than the work itself.
    // (Still always a parallel OpenMP region; the cap only drops threads
    // that would have no work.)
    int teamSize = omp_get_max_threads();
    {
        const int workThreads = std::min(64, static_cast<int>((n + 15) / 16));
        if (workThreads >= 1 && workThreads < teamSize) teamSize = workThreads;
        if (teamSize < 1) teamSize = 1;
    }

#pragma omp parallel num_threads(teamSize)
    {
        for (size_t jb = 0; jb < ni; jb += kBlock) {
            const size_t je = std::min(jb + kBlock, ni);
            const size_t bs = je - jb;

            // 1. Factor diagonal block [jb,je) in place (unblocked column form).
#pragma omp single
            {
                for (size_t j = jb; j < je; ++j) {
                    double* __restrict__ aj = a + j * ni;
                    double sum = 0.0;
                    for (size_t t = jb; t < j; ++t) sum += aj[t] * aj[t];
                    const double val = aj[j] - sum;
                    if (val <= 0.0) {
                        printf("Error: Matrix is not positive definite at diagonal element %zu\n", j);
                        failed = true;
                        break;
                    }
                    aj[j] = sqrt(val);
                    const double invDiag = 1.0 / aj[j];
                    for (size_t i = j + 1; i < je; ++i) {
                        double* __restrict__ ai = a + i * ni;
                        double s = 0.0;
                        for (size_t t = jb; t < j; ++t) s += ai[t] * aj[t];
                        ai[j] = (ai[j] - s) * invDiag;
                    }
                }
            }  // implicit barrier: diagonal block ready for all threads
            if (failed) break;

            if (je >= ni) break;
            const size_t m = ni - je;

            // 2. Triangular solve for the panel rows [je,ni), columns [jb,je).
            //    Rows are independent given the diagonal block, so each
            //    thread owns a tile of rows and sweeps the block columns
            //    inside the tile: one barrier per block (not per column),
            //    the diagonal-block row segment is reused across the tile's
            //    rows from cache, and the panel tile stays in cache.
            {
                constexpr size_t kPanelTile = 16;
#pragma omp for schedule(static)
                for (size_t ib = je; ib < ni; ib += kPanelTile) {
                    const size_t i1 = std::min(ib + kPanelTile, ni);
                    for (size_t j = jb; j < je; ++j) {
                        const double invDiag = 1.0 / a[j * ni + j];
                        const double* __restrict__ aj = a + j * ni + jb;
                        const size_t len = j - jb;
                        for (size_t i = ib; i < i1; ++i) {
                            double* __restrict__ ai = a + i * ni;
                            double sum = 0.0;
                            for (size_t t = 0; t < len; ++t) sum += ai[jb + t] * aj[t];
                            ai[j] = (ai[j] - sum) * invDiag;
                        }
                    }
                }
            }

            // 3. Pack panel transposed (tile by tile, both sides blocked).
#pragma omp for schedule(static)
            for (size_t ib = 0; ib < m; ib += kPackTile) {
                const size_t i1 = std::min(ib + kPackTile, m);
                for (size_t t = 0; t < bs; ++t) {
                    double* __restrict__ dst = packed.data() + t * m + ib;
                    for (size_t ii = ib; ii < i1; ++ii) {
                        dst[ii - ib] = a[(je + ii) * ni + jb + t];
                    }
                }
            }

            // Enumerate lower-triangular tiles of the trailing matrix.
#pragma omp single
            {
                const size_t tilesPerDim = (m + kTile - 1) / kTile;
                int idx = 0;
                for (size_t ib = 0; ib < tilesPerDim; ++ib) {
                    for (size_t kb = 0; kb <= ib; ++kb) {
                        tileIb[idx] = static_cast<int>(ib);
                        tileKb[idx] = static_cast<int>(kb);
                        ++idx;
                    }
                }
                numTiles = idx;
            }

            // 4. Symmetric trailing update on the lower triangle.
#pragma omp for schedule(static)
            for (int tile = 0; tile < numTiles; ++tile) {
                const size_t i0 = je + static_cast<size_t>(tileIb[tile]) * kTile;
                const size_t k0 = je + static_cast<size_t>(tileKb[tile]) * kTile;
                const size_t i1 = std::min(i0 + kTile, ni);
                const size_t k1 = std::min(k0 + kTile, ni);
                trailingTile(a, packed.data(), ni, m, je, bs, i0, i1, k0, k1);
            }  // implicit barrier before the next block
        }

        if (!failed) {
            // Zero the upper triangular part (never maintained above).
#pragma omp for schedule(static)
            for (size_t i = 0; i < ni; ++i) {
                double* __restrict__ ai = a + i * ni;
                for (size_t j = i + 1; j < ni; ++j) ai[j] = 0.0;
            }
        }
    }

    return !failed;
}

// Generate a symmetric positive definite matrix
void generatePositiveDefiniteMatrix(std::vector<double>& A, const size_t n) {
    // Method: Create A = B * B^T where B is random
    // This guarantees A is positive semi-definite
    // Then add identity to make it strictly positive definite

    std::vector<double> B(n * n);
    unsigned int seed = 42;

    // Generate random matrix B (same sequential stream as the original code)
    for (size_t i = 0; i < n * n; ++i) {
        B[i] = (rand_r(&seed) / (double)RAND_MAX) - 0.5;
    }

    // Compute A = B * B^T (parallel over rows, exploiting symmetry)
    computeBBt(B, A, n);

    // Add diagonal dominance to ensure positive definiteness
    for (size_t i = 0; i < n; ++i) {
        A[i * n + i] += n;
    }
}

bool validateCholesky(const std::vector<double>& L, const std::vector<double>& A_orig, const size_t n) {
    // Validate by computing L * L^T and comparing with original matrix

    std::vector<double> reconstructed(n * n);

    // Compute L * L^T (parallel over rows, exploiting symmetry)
    computeBBt(L, reconstructed, n);

    // Compare with original
    double maxError = 0.0;
    double relError = 0.0;

#pragma omp parallel for reduction(max:maxError, relError) schedule(static)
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
