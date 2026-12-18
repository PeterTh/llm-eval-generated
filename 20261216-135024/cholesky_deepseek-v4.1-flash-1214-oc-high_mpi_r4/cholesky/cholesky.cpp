#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <mpi.h>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

#include "../common/results_output.hpp"

static inline int choosePanelWidth(const size_t n, const int size) {
    int b = (n >= 512) ? 64 : 32;
    while (b > 16 && ((n + static_cast<size_t>(b) - 1) / static_cast<size_t>(b))
                       < static_cast<size_t>(4) * static_cast<size_t>(size)) {
        b >>= 1;
    }
    return b;
}

struct Layout {
    size_t n;
    int rank;
    int size;
    int blockSize;
    size_t numBlocks;
    size_t localRows;
    std::vector<size_t> localToGlobal;
    std::vector<int> blockOwner;
    std::vector<size_t> blockLocalBase;

    Layout(const size_t n_, const int rank_, const int size_)
        : n(n_), rank(rank_), size(size_), blockSize(choosePanelWidth(n_, size_)) {
        numBlocks = (n + blockSize - 1) / blockSize;
        blockOwner.assign(numBlocks, 0);
        blockLocalBase.assign(numBlocks, 0);

        // Assign row blocks greedily to balance the triangular trailing-update
        // work (rows near the bottom of the matrix do more work).
        std::vector<double> weight(numBlocks, 0.0);
        for (size_t b = 0; b < numBlocks; ++b) {
            const size_t start = b * static_cast<size_t>(blockSize);
            const size_t end = std::min(n, start + static_cast<size_t>(blockSize));
            double w = 0.0;
            for (size_t i = start; i < end; ++i) {
                const double x = static_cast<double>(i);
                w += 0.5 * x * x + 0.5 * x * static_cast<double>(blockSize);
            }
            w += static_cast<double>(blockSize) * blockSize * blockSize / 6.0;
            weight[b] = w;
        }

        std::vector<double> load(static_cast<size_t>(size), 0.0);
        for (size_t bb = numBlocks; bb > 0; --bb) {
            const size_t b = bb - 1;
            int best = 0;
            for (int q = 1; q < size; ++q) {
                if (load[static_cast<size_t>(q)] < load[static_cast<size_t>(best)]) {
                    best = q;
                }
            }
            blockOwner[b] = best;
            load[static_cast<size_t>(best)] += weight[b];
        }

        std::vector<size_t> rankRowCount(static_cast<size_t>(size), 0);
        localRows = 0;
        for (size_t b = 0; b < numBlocks; ++b) {
            const int q = blockOwner[b];
            const size_t start = b * static_cast<size_t>(blockSize);
            const size_t cnt = std::min(static_cast<size_t>(blockSize), n - start);
            blockLocalBase[b] = rankRowCount[static_cast<size_t>(q)];
            rankRowCount[static_cast<size_t>(q)] += cnt;
            if (q == rank) {
                localRows += cnt;
                for (size_t r = 0; r < cnt; ++r) {
                    localToGlobal.push_back(start + r);
                }
            }
        }
    }

    inline int ownerOf(const size_t g) const {
        return blockOwner[g / static_cast<size_t>(blockSize)];
    }

    inline size_t localIndex(const size_t g) const {
        return blockLocalBase[g / static_cast<size_t>(blockSize)]
             + (g % static_cast<size_t>(blockSize));
    }

    inline size_t localStartIndex(const size_t g) const {
        return static_cast<size_t>(
            std::lower_bound(localToGlobal.begin(), localToGlobal.end(), g)
            - localToGlobal.begin());
    }
};

static inline double dotProduct(const double* __restrict a, const double* __restrict b, const int len) {
    double s = 0.0;
    for (int c = 0; c < len; ++c) {
        s += a[c] * b[c];
    }
    return s;
}

#if defined(__AVX2__) && defined(__FMA__)
static inline double hsum256(__m256d v) {
    const __m128d lo = _mm256_castpd256_pd128(v);
    const __m128d hi = _mm256_extractf128_pd(v, 1);
    const __m128d s = _mm_add_pd(lo, hi);
    const __m128d sh = _mm_unpackhi_pd(s, s);
    return _mm_cvtsd_f64(_mm_add_sd(s, sh));
}

static inline double dotAvx(const double* __restrict a,
                            const double* __restrict b, const int len) {
    __m256d acc = _mm256_setzero_pd();
    int c = 0;
    for (; c + 3 < len; c += 4) {
        acc = _mm256_fmadd_pd(_mm256_loadu_pd(a + c), _mm256_loadu_pd(b + c), acc);
    }
    double s = hsum256(acc);
    for (; c < len; ++c) s += a[c] * b[c];
    return s;
}

static inline void update4x2(double* __restrict r0, double* __restrict r1,
                             double* __restrict r2, double* __restrict r3,
                             const double* __restrict L0, const double* __restrict L1,
                             const double* __restrict L2, const double* __restrict L3,
                             const double* __restrict Lj0, const double* __restrict Lj1,
                             const int width, const size_t j) {
    __m256d a00 = _mm256_setzero_pd(), a01 = _mm256_setzero_pd();
    __m256d a10 = _mm256_setzero_pd(), a11 = _mm256_setzero_pd();
    __m256d a20 = _mm256_setzero_pd(), a21 = _mm256_setzero_pd();
    __m256d a30 = _mm256_setzero_pd(), a31 = _mm256_setzero_pd();
    for (int c = 0; c + 3 < width; c += 4) {
        const __m256d x0 = _mm256_loadu_pd(L0 + c);
        const __m256d x1 = _mm256_loadu_pd(L1 + c);
        const __m256d x2 = _mm256_loadu_pd(L2 + c);
        const __m256d x3 = _mm256_loadu_pd(L3 + c);
        const __m256d y0 = _mm256_loadu_pd(Lj0 + c);
        const __m256d y1 = _mm256_loadu_pd(Lj1 + c);
        a00 = _mm256_fmadd_pd(x0, y0, a00);
        a01 = _mm256_fmadd_pd(x0, y1, a01);
        a10 = _mm256_fmadd_pd(x1, y0, a10);
        a11 = _mm256_fmadd_pd(x1, y1, a11);
        a20 = _mm256_fmadd_pd(x2, y0, a20);
        a21 = _mm256_fmadd_pd(x2, y1, a21);
        a30 = _mm256_fmadd_pd(x3, y0, a30);
        a31 = _mm256_fmadd_pd(x3, y1, a31);
    }
    r0[j]     -= hsum256(a00);
    r0[j + 1] -= hsum256(a01);
    r1[j]     -= hsum256(a10);
    r1[j + 1] -= hsum256(a11);
    r2[j]     -= hsum256(a20);
    r2[j + 1] -= hsum256(a21);
    r3[j]     -= hsum256(a30);
    r3[j + 1] -= hsum256(a31);
}

static inline void update4x1(double* __restrict r0, double* __restrict r1,
                             double* __restrict r2, double* __restrict r3,
                             const double* __restrict L0, const double* __restrict L1,
                             const double* __restrict L2, const double* __restrict L3,
                             const double* __restrict Lj,
                             const int width, const size_t j) {
    __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
    __m256d a2 = _mm256_setzero_pd(), a3 = _mm256_setzero_pd();
    for (int c = 0; c + 3 < width; c += 4) {
        const __m256d y = _mm256_loadu_pd(Lj + c);
        a0 = _mm256_fmadd_pd(_mm256_loadu_pd(L0 + c), y, a0);
        a1 = _mm256_fmadd_pd(_mm256_loadu_pd(L1 + c), y, a1);
        a2 = _mm256_fmadd_pd(_mm256_loadu_pd(L2 + c), y, a2);
        a3 = _mm256_fmadd_pd(_mm256_loadu_pd(L3 + c), y, a3);
    }
    r0[j] -= hsum256(a0);
    r1[j] -= hsum256(a1);
    r2[j] -= hsum256(a2);
    r3[j] -= hsum256(a3);
}

// Compute four output entries r_i[j] = dot(B_i, B_j) for i=0..3.
static inline void compute4x1(double* __restrict r0, double* __restrict r1,
                              double* __restrict r2, double* __restrict r3,
                              const double* __restrict b0, const double* __restrict b1,
                              const double* __restrict b2, const double* __restrict b3,
                              const double* __restrict bj,
                              const int n, const size_t j) {
    __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
    __m256d a2 = _mm256_setzero_pd(), a3 = _mm256_setzero_pd();
    int k = 0;
    for (; k + 3 < n; k += 4) {
        const __m256d y = _mm256_loadu_pd(bj + k);
        a0 = _mm256_fmadd_pd(_mm256_loadu_pd(b0 + k), y, a0);
        a1 = _mm256_fmadd_pd(_mm256_loadu_pd(b1 + k), y, a1);
        a2 = _mm256_fmadd_pd(_mm256_loadu_pd(b2 + k), y, a2);
        a3 = _mm256_fmadd_pd(_mm256_loadu_pd(b3 + k), y, a3);
    }
    double s0 = hsum256(a0), s1 = hsum256(a1), s2 = hsum256(a2), s3 = hsum256(a3);
    for (; k < n; ++k) {
        const double y = bj[k];
        s0 += b0[k] * y;
        s1 += b1[k] * y;
        s2 += b2[k] * y;
        s3 += b3[k] * y;
    }
    r0[j] = s0;
    r1[j] = s1;
    r2[j] = s2;
    r3[j] = s3;
}

static inline void compute4x2(double* __restrict r0, double* __restrict r1,
                              double* __restrict r2, double* __restrict r3,
                              const double* __restrict b0, const double* __restrict b1,
                              const double* __restrict b2, const double* __restrict b3,
                              const double* __restrict bj0, const double* __restrict bj1,
                              const int n, const size_t j) {
    __m256d a00 = _mm256_setzero_pd(), a01 = _mm256_setzero_pd();
    __m256d a10 = _mm256_setzero_pd(), a11 = _mm256_setzero_pd();
    __m256d a20 = _mm256_setzero_pd(), a21 = _mm256_setzero_pd();
    __m256d a30 = _mm256_setzero_pd(), a31 = _mm256_setzero_pd();
    int k = 0;
    for (; k + 3 < n; k += 4) {
        const __m256d x0 = _mm256_loadu_pd(b0 + k);
        const __m256d x1 = _mm256_loadu_pd(b1 + k);
        const __m256d x2 = _mm256_loadu_pd(b2 + k);
        const __m256d x3 = _mm256_loadu_pd(b3 + k);
        const __m256d y0 = _mm256_loadu_pd(bj0 + k);
        const __m256d y1 = _mm256_loadu_pd(bj1 + k);
        a00 = _mm256_fmadd_pd(x0, y0, a00);
        a01 = _mm256_fmadd_pd(x0, y1, a01);
        a10 = _mm256_fmadd_pd(x1, y0, a10);
        a11 = _mm256_fmadd_pd(x1, y1, a11);
        a20 = _mm256_fmadd_pd(x2, y0, a20);
        a21 = _mm256_fmadd_pd(x2, y1, a21);
        a30 = _mm256_fmadd_pd(x3, y0, a30);
        a31 = _mm256_fmadd_pd(x3, y1, a31);
    }
    double s00 = hsum256(a00), s01 = hsum256(a01);
    double s10 = hsum256(a10), s11 = hsum256(a11);
    double s20 = hsum256(a20), s21 = hsum256(a21);
    double s30 = hsum256(a30), s31 = hsum256(a31);
    for (; k < n; ++k) {
        const double y0 = bj0[k], y1 = bj1[k];
        const double x0 = b0[k], x1 = b1[k], x2 = b2[k], x3 = b3[k];
        s00 += x0 * y0; s01 += x0 * y1;
        s10 += x1 * y0; s11 += x1 * y1;
        s20 += x2 * y0; s21 += x2 * y1;
        s30 += x3 * y0; s31 += x3 * y1;
    }
    r0[j] = s00; r0[j + 1] = s01;
    r1[j] = s10; r1[j + 1] = s11;
    r2[j] = s20; r2[j + 1] = s21;
    r3[j] = s30; r3[j + 1] = s31;
}
#endif

static inline double dotFast(const double* __restrict a,
                             const double* __restrict b, const int len) {
#if defined(__AVX2__) && defined(__FMA__)
    return dotAvx(a, b, len);
#else
    return dotProduct(a, b, len);
#endif
}

// Distributed blocked Cholesky decomposition with a 1D block-cyclic row layout.
// Each task owns complete row blocks; the diagonal block of every panel is
// factored by its owner, broadcast, and the panel is solved locally in parallel.
bool choleskyDecomposition(std::vector<double>& A, const Layout& lay, MPI_Comm comm) {
    const size_t n = lay.n;
    if (n == 0) return true;

    const int rank = lay.rank;
    const int size = lay.size;
    const int B = lay.blockSize;
    const size_t numBlocks = lay.numBlocks;
    const size_t localRows = lay.localRows;

    std::vector<double> diagBlock(static_cast<size_t>(B) * static_cast<size_t>(B));
    std::vector<size_t> panelOffsets;
    std::vector<double> sendBuf;
    std::vector<double> recvBuf;
    std::vector<int> recvCounts(size);
    std::vector<int> displs(size);
    std::vector<int> seen(size);
    std::vector<MPI_Request> reqs;
    reqs.reserve(static_cast<size_t>(2 * std::max(0, size - 1)));

    MPI_Comm panelComm;
    MPI_Comm_dup(comm, &panelComm);

    for (size_t k = 0; k < n; k += static_cast<size_t>(B)) {
        const size_t b0 = k / static_cast<size_t>(B);
        const int width = static_cast<int>(
            std::min(static_cast<size_t>(B), n - k));
        const int diagOwner = lay.blockOwner[b0];

        if (rank == diagOwner) {
            const size_t localStart = lay.blockLocalBase[b0];
            bool ok = true;
            int failCol = 0;
            for (int c = 0; c < width; ++c) {
                const size_t j = k + static_cast<size_t>(c);
                double* rowc = &A[(localStart + static_cast<size_t>(c)) * n];
                const double* pc = rowc + k;
                double sum = rowc[j];
                if (c > 0) sum -= dotFast(pc, pc, c);
                if (sum <= 0.0) {
                    ok = false;
                    failCol = c;
                    break;
                }
                const double diag = std::sqrt(sum);
                rowc[j] = diag;
                const double invDiag = 1.0 / diag;
                for (int r = c + 1; r < width; ++r) {
                    double* rowr = &A[(localStart + static_cast<size_t>(r)) * n];
                    const double* pr = rowr + k;
                    double s = rowr[j];
                    if (c > 0) s -= dotFast(pr, pc, c);
                    rowr[j] = s * invDiag;
                }
            }

            if (!ok) {
                diagBlock[0] = -static_cast<double>(failCol + 1);
            } else {
                // Store the lower-triangular diagonal block by columns (contiguous).
                size_t offset = 0;
                for (int c = 0; c < width; ++c) {
                    double* colOut = &diagBlock[offset];
                    for (int d = c; d < width; ++d) {
                        const double* rowd = &A[(localStart + static_cast<size_t>(d)) * n];
                        colOut[d - c] = rowd[k + static_cast<size_t>(c)];
                    }
                    offset += static_cast<size_t>(width - c);
                }
            }
        }

        const int triSize = width * (width + 1) / 2;
        reqs.clear();
        if (size == 1) {
            // Single rank: diagBlock already local.
        } else if (rank == diagOwner) {
            for (int q = 0; q < size; ++q) {
                if (q == rank) continue;
                MPI_Request rq;
                MPI_Isend(diagBlock.data(), triSize, MPI_DOUBLE, q, 1, panelComm, &rq);
                reqs.push_back(rq);
            }
            if (!reqs.empty()) MPI_Waitall(static_cast<int>(reqs.size()), reqs.data(), MPI_STATUSES_IGNORE);
        } else {
            MPI_Request rq;
            MPI_Irecv(diagBlock.data(), triSize, MPI_DOUBLE, diagOwner, 1, panelComm, &rq);
            MPI_Wait(&rq, MPI_STATUS_IGNORE);
        }
        if (diagBlock[0] <= 0.0) {
            const size_t failCol = static_cast<size_t>(-diagBlock[0] - 1.0);
            if (rank == 0) {
                printf("Error: Matrix is not positive definite at diagonal element %zu\n", k + failCol);
            }
            MPI_Comm_free(&panelComm);
            return false;
        }

        // Solve L21 for all owned rows below the diagonal block.
        const size_t solveStart = lay.localStartIndex(k + static_cast<size_t>(width));
        for (size_t li = solveStart; li < localRows; ++li) {
            double* rowi = &A[li * n];
            double* pr = rowi + k;
            size_t colOffset = 0;
            for (int c = 0; c < width; ++c) {
                const double* col = &diagBlock[colOffset];
                const double y = pr[c] / col[0];
                pr[c] = y;
                for (int d = c + 1; d < width; ++d) {
                    pr[d] -= y * col[d - c];
                }
                colOffset += static_cast<size_t>(width - c);
            }
        }

        const size_t k2 = k + static_cast<size_t>(width);
        if (k2 >= n) break;

        // Gather the completed panel (rows k..n-1, columns k..k+width-1).
        const size_t startLocal = lay.localStartIndex(k);
        const size_t sendRows = localRows - startLocal;
        sendBuf.resize(sendRows * static_cast<size_t>(width));
        for (size_t li = startLocal; li < localRows; ++li) {
            memcpy(&sendBuf[(li - startLocal) * static_cast<size_t>(width)],
                   &A[li * n + k],
                   static_cast<size_t>(width) * sizeof(double));
        }

        std::vector<size_t> rowCounts(static_cast<size_t>(size), 0);
        for (size_t b = b0; b < numBlocks; ++b) {
            const size_t start = b * static_cast<size_t>(B);
            const size_t cnt = std::min(static_cast<size_t>(B), n - start);
            rowCounts[static_cast<size_t>(lay.blockOwner[b])] += cnt;
        }
        int totalCount = 0;
        for (int q = 0; q < size; ++q) {
            recvCounts[q] = static_cast<int>(
                rowCounts[static_cast<size_t>(q)] * static_cast<size_t>(width));
            displs[q] = totalCount;
            totalCount += recvCounts[q];
        }
        recvBuf.resize(static_cast<size_t>(totalCount));

        const int sendCount = static_cast<int>(sendBuf.size());
        reqs.clear();
        if (size == 1) {
            if (sendCount > 0) {
                memcpy(recvBuf.data(), sendBuf.data(),
                       static_cast<size_t>(sendCount) * sizeof(double));
            }
        } else {
            for (int q = 0; q < size; ++q) {
                if (q == rank) {
                    if (sendCount > 0) {
                        memcpy(recvBuf.data() + displs[q], sendBuf.data(),
                               static_cast<size_t>(sendCount) * sizeof(double));
                    }
                    continue;
                }
                if (recvCounts[q] > 0) {
                    MPI_Request rq;
                    MPI_Irecv(recvBuf.data() + displs[q], recvCounts[q], MPI_DOUBLE,
                              q, 0, panelComm, &rq);
                    reqs.push_back(rq);
                }
                if (sendCount > 0) {
                    MPI_Request sq;
                    MPI_Isend(sendBuf.data(), sendCount, MPI_DOUBLE,
                              q, 0, panelComm, &sq);
                    reqs.push_back(sq);
                }
            }
            if (!reqs.empty()) MPI_Waitall(static_cast<int>(reqs.size()), reqs.data(), MPI_STATUSES_IGNORE);
        }

        const size_t totalPanelRows = n - k;
        const size_t pw = static_cast<size_t>(width);
        panelOffsets.resize(totalPanelRows);
        std::fill(seen.begin(), seen.end(), 0);
        for (size_t g = k; g < n; ++g) {
            const int q = lay.ownerOf(g);
            panelOffsets[g - k] = static_cast<size_t>(displs[q])
                + static_cast<size_t>(seen[q]) * pw;
            ++seen[q];
        }

        // Trailing update: A[i,j] -= sum_c L[i,k+c] * L[j,k+c].
        size_t li = lay.localStartIndex(k2);
#if defined(__AVX2__) && defined(__FMA__)
        if ((width & 3) == 0) {
            for (; li + 3 < localRows; li += 4) {
                const size_t i0 = lay.localToGlobal[li];
                const size_t i1 = lay.localToGlobal[li + 1];
                const size_t i2 = lay.localToGlobal[li + 2];
                const size_t i3 = lay.localToGlobal[li + 3];
                double* r0 = &A[li * n];
                double* r1 = &A[(li + 1) * n];
                double* r2 = &A[(li + 2) * n];
                double* r3 = &A[(li + 3) * n];
                const double* L0 = &recvBuf[panelOffsets[i0 - k]];
                const double* L1 = &recvBuf[panelOffsets[i1 - k]];
                const double* L2 = &recvBuf[panelOffsets[i2 - k]];
                const double* L3 = &recvBuf[panelOffsets[i3 - k]];

                size_t j = k2;
                const size_t commonEnd = i0;
                for (; j + 1 <= commonEnd; j += 2) {
                    update4x2(r0, r1, r2, r3, L0, L1, L2, L3,
                              &recvBuf[panelOffsets[j - k]],
                              &recvBuf[panelOffsets[j + 1 - k]], width, j);
                }
                if (j <= commonEnd) {
                    update4x1(r0, r1, r2, r3, L0, L1, L2, L3,
                              &recvBuf[panelOffsets[j - k]], width, j);
                }

                for (size_t jj = commonEnd + 1; jj <= i1; ++jj) {
                    r1[jj] -= dotFast(L1, &recvBuf[panelOffsets[jj - k]], width);
                }
                for (size_t jj = commonEnd + 1; jj <= i2; ++jj) {
                    r2[jj] -= dotFast(L2, &recvBuf[panelOffsets[jj - k]], width);
                }
                for (size_t jj = commonEnd + 1; jj <= i3; ++jj) {
                    r3[jj] -= dotFast(L3, &recvBuf[panelOffsets[jj - k]], width);
                }
            }
        }
#endif
        for (; li < localRows; ++li) {
            const size_t i = lay.localToGlobal[li];
            double* rowi = &A[li * n];
            const double* Li = &recvBuf[panelOffsets[i - k]];
            for (size_t j = k2; j <= i; ++j) {
                const double* Lj = &recvBuf[panelOffsets[j - k]];
                rowi[j] -= dotFast(Li, Lj, width);
            }
        }
    }

    MPI_Comm_free(&panelComm);
    return true;
}

// Generate a symmetric positive definite matrix and distribute its lower rows.
static void generatePositiveDefiniteMatrix(std::vector<double>& A, const Layout& lay) {
    const size_t n = lay.n;
    std::vector<double> B(n * n);
    unsigned int seed = 42;
    for (size_t i = 0; i < n * n; ++i) {
        B[i] = (rand_r(&seed) / static_cast<double>(RAND_MAX)) - 0.5;
    }

    size_t li = 0;
#if defined(__AVX2__) && defined(__FMA__)
    for (; li + 3 < lay.localRows; li += 4) {
        const size_t i0 = lay.localToGlobal[li];
        const size_t i1 = lay.localToGlobal[li + 1];
        const size_t i2 = lay.localToGlobal[li + 2];
        const size_t i3 = lay.localToGlobal[li + 3];
        double* r0 = &A[li * n];
        double* r1 = &A[(li + 1) * n];
        double* r2 = &A[(li + 2) * n];
        double* r3 = &A[(li + 3) * n];
        const double* b0 = &B[i0 * n];
        const double* b1 = &B[i1 * n];
        const double* b2 = &B[i2 * n];
        const double* b3 = &B[i3 * n];

        size_t j = 0;
        for (; j + 1 <= i0; j += 2) {
            compute4x2(r0, r1, r2, r3, b0, b1, b2, b3,
                       &B[j * n], &B[(j + 1) * n], static_cast<int>(n), j);
        }
        if (j <= i0) {
            compute4x1(r0, r1, r2, r3, b0, b1, b2, b3,
                       &B[j * n], static_cast<int>(n), j);
        }
        for (size_t jj = i0 + 1; jj <= i1; ++jj) {
            r1[jj] = dotFast(b1, &B[jj * n], static_cast<int>(n));
        }
        for (size_t jj = i0 + 1; jj <= i2; ++jj) {
            r2[jj] = dotFast(b2, &B[jj * n], static_cast<int>(n));
        }
        for (size_t jj = i0 + 1; jj <= i3; ++jj) {
            r3[jj] = dotFast(b3, &B[jj * n], static_cast<int>(n));
        }
    }
#endif
    for (; li < lay.localRows; ++li) {
        const size_t i = lay.localToGlobal[li];
        double* rowA = &A[li * n];
        const double* Bi = &B[i * n];
        for (size_t j = 0; j <= i; ++j) {
            rowA[j] = dotFast(Bi, &B[j * n], static_cast<int>(n));
        }
    }
    for (size_t lr = 0; lr < lay.localRows; ++lr) {
        const size_t i = lay.localToGlobal[lr];
        A[lr * n + i] += static_cast<double>(n);
    }
}

static void gatherFullMatrix(const std::vector<double>& A_local,
                             const Layout& lay,
                             const bool allRanks, std::vector<double>& full,
                             MPI_Comm comm) {
    const size_t n = lay.n;
    const int rank = lay.rank;
    const int size = lay.size;

    std::vector<int> counts(size);
    std::vector<int> displs(size);
    std::vector<size_t> rowCounts(static_cast<size_t>(size), 0);
    for (size_t b = 0; b < lay.numBlocks; ++b) {
        const size_t start = b * static_cast<size_t>(lay.blockSize);
        rowCounts[static_cast<size_t>(lay.blockOwner[b])] +=
            std::min(static_cast<size_t>(lay.blockSize), n - start);
    }
    int total = 0;
    for (int q = 0; q < size; ++q) {
        counts[q] = static_cast<int>(rowCounts[static_cast<size_t>(q)] * n);
        displs[q] = total;
        total += counts[q];
    }

    std::vector<double> recv;
    const int sendCount = static_cast<int>(lay.localRows * n);

    if (allRanks) {
        recv.resize(static_cast<size_t>(total));
        MPI_Allgatherv(A_local.data(), sendCount, MPI_DOUBLE,
                       recv.data(), counts.data(), displs.data(),
                       MPI_DOUBLE, comm);
        full.assign(n * n, 0.0);
        for (size_t g = 0; g < n; ++g) {
            const int q = lay.ownerOf(g);
            const size_t localIndex = lay.localIndex(g);
            const double* src = &recv[static_cast<size_t>(displs[q]) + localIndex * n];
            memcpy(&full[g * n], src, n * sizeof(double));
        }
    } else {
        if (rank == 0) recv.resize(static_cast<size_t>(total));
        MPI_Gatherv(A_local.data(), sendCount, MPI_DOUBLE,
                    rank == 0 ? recv.data() : nullptr,
                    counts.data(), displs.data(), MPI_DOUBLE, 0, comm);
        if (rank == 0) {
            full.assign(n * n, 0.0);
            for (size_t g = 0; g < n; ++g) {
                const int q = lay.ownerOf(g);
                const size_t localIndex = lay.localIndex(g);
                const double* src = &recv[static_cast<size_t>(displs[q]) + localIndex * n];
                memcpy(&full[g * n], src, n * sizeof(double));
            }
        }
    }
}

static bool validateCholesky(const std::vector<double>& L,
                             const std::vector<double>& A_orig_local,
                             const Layout& lay, MPI_Comm comm) {
    const size_t n = lay.n;
    const int rank = lay.rank;
    double maxError = 0.0;
    double relError = 0.0;

    for (size_t li = 0; li < lay.localRows; ++li) {
        const size_t i = lay.localToGlobal[li];
        const double* Li = &L[i * n];
        const double* AorigRow = &A_orig_local[li * n];

        for (size_t j = 0; j <= i; ++j) {
            const double* Lj = &L[j * n];
            const double sum = dotFast(Li, Lj, static_cast<int>(n));
            const double error = fabs(sum - AorigRow[j]);
            maxError = std::max(maxError, error);
            const double rel = error / (fabs(AorigRow[j]) + 1e-10);
            relError = std::max(relError, rel);
        }
    }

    double localMax[2] = {maxError, relError};
    double globalMax[2] = {0.0, 0.0};
    MPI_Allreduce(localMax, globalMax, 2, MPI_DOUBLE, MPI_MAX, comm);

    if (rank == 0) {
        printf("Max absolute error: %.10e\n", globalMax[0]);
        printf("Max relative error: %.10e\n", globalMax[1]);
        if (globalMax[1] > 1e-6) {
            printf("Validation failed: relative error too large\n");
        }
    }
    return globalMax[1] <= 1e-6;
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
    MPI_Init(&argc, &argv);

    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    size_t n = 512;
    bool validate = false;
    bool printResults = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            n = static_cast<size_t>(atoi(argv[++i]));
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            printResults = true;
        } else if (strcmp(argv[i], "-h") == 0) {
            if (rank == 0) printUsage(argv[0]);
            MPI_Finalize();
            return 0;
        } else {
            if (rank == 0) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 1;
        }
    }

    if (rank == 0) {
        printf("Cholesky Decomposition Benchmark\n");
        printf("Matrix size: %zu x %zu\n", n, n);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Generating positive definite matrix...\n");
    }

    const Layout lay(n, rank, size);
    std::vector<double> A(lay.localRows * n);
    std::vector<double> A_orig;

    generatePositiveDefiniteMatrix(A, lay);

    if (validate) {
        A_orig = A;
    }

    if (rank == 0) printf("Computing Cholesky decomposition...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    bool success = choleskyDecomposition(A, lay, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    long localDurationMs = duration.count();
    long maxDurationMs = 0;
    MPI_Reduce(&localDurationMs, &maxDurationMs, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

    if (!success) {
        if (rank == 0) printf("Cholesky decomposition failed\n");
        MPI_Finalize();
        return 1;
    }

    if (rank == 0) {
        printf("Computation time: %ld ms\n", maxDurationMs);

        double ops = static_cast<double>(n) * static_cast<double>(n)
                   * static_cast<double>(n) / 3.0;
        double gflops = ops / (maxDurationMs / 1000.0) / 1e9;
        printf("Performance: %.3f GFLOPS\n", gflops);
    }

    std::vector<double> fullL;
    if (printResults || validate) {
        gatherFullMatrix(A, lay, validate, fullL, MPI_COMM_WORLD);
    }

    if (printResults && rank == 0) {
        print_results(fullL, "CholeskyL");
    }

    if (validate) {
        if (rank == 0) printf("Validating result...\n");
        bool valid = validateCholesky(fullL, A_orig, lay, MPI_COMM_WORLD);

        if (rank == 0) {
            if (valid) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
            }
        }
        MPI_Finalize();
        return valid ? 0 : 1;
    }

    MPI_Finalize();
    return 0;
}
