#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <mpi.h>

#include "../common/results_output.hpp"

// Blocked right-looking Cholesky A = L*L^T, MPI distributed memory.
// 1-D block-cyclic row distribution (cyclic assignment balances the
// triangular trailing-update work, which a contiguous row block would not).
// Local storage: rows owned by this rank, full row width n, row-major,
// global rows in increasing order.
// Per panel (width NB):
//   1. Factor panel columns sequentially; owner of row j broadcasts the
//      short row segment L[j][panel_start..j] (<= NB doubles).
//   2. Allgather the panel block below the diagonal to every rank.
//   3. Trailing symmetric rank-k update, tiled (64x64) so the updated
//      tile and panel segments stay in cache; inner loop over columns
//      is contiguous and vectorizes (independent elements, FMA).

static const int NB = 64;    // panel width
static const int DB = 32;    // row distribution block size
static const int TILE = 64;  // trailing-update tile
static const int GEN_TILE = 16;

static int g_rank = 0, g_size = 1;

static int rowOwner(size_t r) { return (int)((r / DB) % (size_t)g_size); }

// Generate B identically to the sequential reference (seed 42, rand_r in
// index order) on every rank, transpose it, and compute only this rank's
// rows of A = B*B^T + n*I with a cache-blocked rank-1 formulation.
static void generateLocalRows(std::vector<double>& A, std::vector<int>& myRows,
                              size_t n) {
    const size_t lrows = myRows.size();
    A.assign(lrows * n, 0.0);
    if (n == 0 || lrows == 0) return;

    std::vector<double> B(n * n);
    unsigned int seed = 42;
    for (size_t i = 0; i < n * n; ++i) {
        B[i] = (rand_r(&seed) / (double)RAND_MAX) - 0.5;
    }
    // Bt[k*n+j] = B[j*n+k]
    std::vector<double> Bt(n * n);
    const size_t BT = 32;
    for (size_t k0 = 0; k0 < n; k0 += BT) {
        size_t kend = std::min(n, k0 + BT);
        for (size_t j0 = 0; j0 < n; j0 += BT) {
            size_t jend = std::min(n, j0 + BT);
            for (size_t k = k0; k < kend; ++k)
                for (size_t j = j0; j < jend; ++j) Bt[k * n + j] = B[j * n + k];
        }
    }
    B.clear(); B.shrink_to_fit();

    // A[i,:] = sum_k Bt[k,i] * Bt[k,:], blocked over local rows so a tile
    // of A rows stays in cache while Bt rows are streamed once per tile.
    for (size_t ib = 0; ib < lrows; ib += GEN_TILE) {
        size_t iend = std::min(lrows, ib + (size_t)GEN_TILE);
        for (size_t k = 0; k < n; ++k) {
            const double* __restrict__ brow = &Bt[k * n];
            for (size_t li = ib; li < iend; ++li) {
                const double bik = brow[myRows[li]];
                double* __restrict__ arow = &A[li * n];
                for (size_t j = 0; j < n; ++j) arow[j] += bik * brow[j];
            }
        }
    }
    Bt.clear(); Bt.shrink_to_fit();
    for (size_t li = 0; li < lrows; ++li) A[li * n + myRows[li]] += (double)n;
}

// Returns false if a non-positive pivot is found (detected collectively).
static bool choleskyDistributed(std::vector<double>& A,
                                const std::vector<int>& myRows,
                                const std::vector<int>& localIdxOfRow, size_t n) {
    const size_t lrows = myRows.size();
    std::vector<double> panelRow((size_t)NB);
    std::vector<int> tailCounts((size_t)g_size), tailDispls((size_t)g_size);

    for (size_t kb = 0; kb < n; kb += NB) {
        const size_t w = std::min((size_t)NB, n - kb);
        // ---- 1. factor panel columns kb..kb+w-1 ----
        for (size_t jj = 0; jj < w; ++jj) {
            const size_t j = kb + jj;
            const int owner = rowOwner(j);
            int fail = 0;
            int failJ = INT_MAX;
            if (g_rank == owner) {
                size_t li = (size_t)localIdxOfRow[j];
                double sum = 0.0;
                const double* row = &A[li * n];
                for (size_t t = kb; t < j; ++t) sum += row[t] * row[t];
                double val = row[j] - sum;
                if (val <= 0.0) {
                    fail = 1; failJ = (int)j;
                    A[li * n + j] = 0.0;
                } else {
                    A[li * n + j] = sqrt(val);
                }
                memcpy(panelRow.data(), row + kb, (jj + 1) * sizeof(double));
            }
            MPI_Bcast(panelRow.data(), (int)(jj + 1), MPI_DOUBLE, owner, MPI_COMM_WORLD);
            // Single MIN-reduce: INT_MAX when healthy, else smallest failing j.
            int failCode = fail ? failJ : INT_MAX;
            int failJAny = INT_MAX;
            MPI_Allreduce(&failCode, &failJAny, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
            if (failJAny != INT_MAX) {
                if (g_rank == 0)
                    printf("Error: Matrix is not positive definite at diagonal element %d\n", failJAny);
                return false;
            }
            const double invDiag = 1.0 / panelRow[jj];
            const double* prow = panelRow.data();
            // local rows i > j: L[i][j] = (A[i][j] - sum_{t<jj} L[i][kb+t]*prow[t]) / L[j][j]
            for (size_t li = 0; li < lrows; ++li) {
                size_t i = (size_t)myRows[li];
                if (i <= j) continue;
                double* row = &A[li * n];
                double sum = 0.0;
                for (size_t t = 0; t < jj; ++t) sum += row[kb + t] * prow[t];
                row[j] = (row[j] - sum) * invDiag;
            }
        }

        if (kb + w >= n) break;
        // ---- 2. allgather panel block below diagonal ----
        const size_t tailStart = kb + w;
        const size_t ntail = n - tailStart;
        size_t myCnt = 0;
        for (size_t li = 0; li < lrows; ++li)
            if ((size_t)myRows[li] >= tailStart) ++myCnt;
        std::vector<double> pack(std::max<size_t>(myCnt * w, 1));
        {
            size_t p = 0;
            for (size_t li = 0; li < lrows; ++li) {
                if ((size_t)myRows[li] < tailStart) continue;
                memcpy(&pack[p * w], &A[li * n + kb], w * sizeof(double));
                ++p;
            }
        }
        std::fill(tailCounts.begin(), tailCounts.end(), 0);
        for (size_t r = tailStart; r < n; ++r) tailCounts[(size_t)rowOwner(r)]++;
        size_t disp = 0;
        for (int r = 0; r < g_size; ++r) {
            tailDispls[(size_t)r] = (int)disp;
            disp += tailCounts[(size_t)r] * w;
        }
        std::vector<double> panelRM(ntail * w);
        std::vector<int> tailCountsElem((size_t)g_size);
        for (int r = 0; r < g_size; ++r) tailCountsElem[(size_t)r] = tailCounts[(size_t)r] * (int)w;
        MPI_Allgatherv(pack.data(), (int)(myCnt * w), MPI_DOUBLE,
                       panelRM.data(), tailCountsElem.data(), tailDispls.data(),
                       MPI_DOUBLE, MPI_COMM_WORLD);
        // panelT[t*ntail + (globalRow-tailStart)] for contiguous column access.
        // Allgatherv lays out segments in rank order, while cyclic rows are
        // interleaved globally, so scatter each global row from its owner's
        // segment (tracked by per-owner ordinal) into global order.
        std::vector<double> panelT(w * ntail);
        {
            std::vector<int> ord(ntail);
            std::vector<int> seen((size_t)g_size, 0);
            std::vector<int> own(ntail);
            for (size_t idx = 0; idx < ntail; ++idx) {
                int ow = rowOwner(tailStart + idx);
                own[idx] = ow;
                ord[idx] = seen[(size_t)ow]++;
            }
            for (size_t idx = 0; idx < ntail; ++idx) {
                const double* src = &panelRM[(size_t)tailDispls[(size_t)own[idx]] +
                                             (size_t)ord[idx] * w];
                for (size_t t = 0; t < w; ++t) panelT[t * ntail + idx] = src[t];
            }
        }
        panelRM.clear(); panelRM.shrink_to_fit();

        // ---- 3. trailing update: A[i][j] -= sum_t L[i][kb+t]*panelT[t][j] ----
        // Only lower triangle (j <= i) is meaningful / updated.
        for (size_t ib = 0; ib < lrows; ib += TILE) {
            size_t iend = std::min(lrows, ib + (size_t)TILE);
            for (size_t jb = tailStart; jb < n; jb += TILE) {
                size_t jend = std::min(n, jb + (size_t)TILE);
                for (size_t t = 0; t < w; ++t) {
                    const double* __restrict__ pt = &panelT[t * ntail + (jb - tailStart)];
                    for (size_t li = ib; li < iend; ++li) {
                        size_t i = (size_t)myRows[li];
                        if (i < tailStart) continue;
                        size_t jlim = std::min(jend, i + 1);
                        if (jb >= jlim) continue;
                        const double lit = A[li * n + kb + t];
                        double* __restrict__ arow = &A[li * n + jb];
                        size_t cnt = jlim - jb;
                        for (size_t jj2 = 0; jj2 < cnt; ++jj2) arow[jj2] -= lit * pt[jj2];
                    }
                }
            }
        }
    }
    // Zero upper triangle (as the sequential code does).
    for (size_t li = 0; li < lrows; ++li) {
        size_t i = (size_t)myRows[li];
        double* row = &A[li * n];
        for (size_t j = i + 1; j < n; ++j) row[j] = 0.0;
    }
    return true;
}

// Gather full matrix to rank 0 in original row-major order (for -r output).
static void gatherToRoot(const std::vector<double>& A, const std::vector<int>& myRows,
                         const std::vector<int>& localIdxOfRowSentinel, size_t n,
                         std::vector<double>& full) {
    (void)localIdxOfRowSentinel;
    if (g_rank == 0) full.assign(n * n, 0.0);
    const size_t lrows = myRows.size();
    if (g_rank == 0) {
        for (size_t li = 0; li < lrows; ++li)
            memcpy(&full[(size_t)myRows[li] * n], &A[li * n], n * sizeof(double));
        std::vector<int> rows;
        std::vector<double> buf;
        for (int r = 1; r < g_size; ++r) {
            size_t cnt = 0;
            for (size_t i = 0; i < n; ++i) if (rowOwner(i) == r) ++cnt;
            rows.assign(cnt, 0);
            MPI_Recv(rows.data(), (int)cnt, MPI_INT, r, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            buf.assign(cnt * n, 0.0);
            if (cnt) MPI_Recv(buf.data(), (int)(cnt * n), MPI_DOUBLE, r, 2, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            for (size_t li = 0; li < cnt; ++li)
                memcpy(&full[(size_t)rows[li] * n], &buf[li * n], n * sizeof(double));
        }
    } else {
        MPI_Send(myRows.data(), (int)lrows, MPI_INT, 0, 1, MPI_COMM_WORLD);
        if (lrows) MPI_Send(A.data(), (int)(lrows * n), MPI_DOUBLE, 0, 2, MPI_COMM_WORLD);
    }
}

// Parallel validation: each rank checks its own rows of L*L^T vs A_orig.
// L row-blocks of DB rows (single owner) are broadcast one at a time.
static bool validateDistributed(const std::vector<double>& L,
                                const std::vector<double>& AorigLocal,
                                const std::vector<int>& myRows, size_t n) {
    double localMaxAbs = 0.0, localMaxRel = 0.0;
    const size_t lrows = myRows.size();
    std::vector<double> block;
    for (size_t b0 = 0; b0 < n; b0 += DB) {
        size_t bw = std::min((size_t)DB, n - b0);
        int owner = rowOwner(b0); // DB block lies within one distribution block
        block.assign(bw * n, 0.0);
        if (g_rank == owner) {
            for (size_t li = 0; li < lrows; ++li) {
                size_t i = (size_t)myRows[li];
                if (i >= b0 && i < b0 + bw)
                    memcpy(&block[(i - b0) * n], &L[li * n], n * sizeof(double));
            }
        }
        MPI_Bcast(block.data(), (int)(bw * n), MPI_DOUBLE, owner, MPI_COMM_WORLD);
        for (size_t li = 0; li < lrows; ++li) {
            size_t i = (size_t)myRows[li];
            const double* lrow = &L[li * n];
            const double* arow = &AorigLocal[li * n];
            for (size_t jj = 0; jj < bw; ++jj) {
                size_t j = b0 + jj;
                const double* brow = &block[jj * n];
                size_t klim = std::min(i, j) + 1;
                double sum = 0.0;
                for (size_t k = 0; k < klim; ++k) sum += lrow[k] * brow[k];
                double err = fabs(sum - arow[j]);
                localMaxAbs = std::max(localMaxAbs, err);
                double rel = err / (fabs(arow[j]) + 1e-10);
                localMaxRel = std::max(localMaxRel, rel);
            }
        }
    }
    double maxAbs = 0.0, maxRel = 0.0;
    MPI_Allreduce(&localMaxAbs, &maxAbs, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(&localMaxRel, &maxRel, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    if (g_rank == 0) {
        printf("Max absolute error: %.10e\n", maxAbs);
        printf("Max relative error: %.10e\n", maxRel);
        if (maxRel > 1e-6) printf("Validation failed: relative error too large\n");
    }
    return maxRel <= 1e-6;
}

static void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -n <num>     Matrix size (default: 512)\n");
    printf("  -v           Enable validation\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &g_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &g_size);

    size_t n = 512;
    bool validate = false;
    bool printResults = false;
    int exitCode = 0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            n = (size_t)atoi(argv[++i]);
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            printResults = true;
        } else if (strcmp(argv[i], "-h") == 0) {
            if (g_rank == 0) printUsage(argv[0]);
            MPI_Finalize();
            return 0;
        } else {
            if (g_rank == 0) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 1;
        }
    }

    if (g_rank == 0) {
        printf("Cholesky Decomposition Benchmark\n");
        printf("Matrix size: %zu x %zu\n", n, n);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // Block-cyclic row distribution.
    std::vector<int> myRows;
    std::vector<int> localIdxOfRow(n, -1);
    for (size_t i = 0; i < n; ++i) {
        if (rowOwner(i) == g_rank) {
            localIdxOfRow[i] = (int)myRows.size();
            myRows.push_back((int)i);
        }
    }

    std::vector<double> A;
    if (g_rank == 0) printf("Generating positive definite matrix...\n");
    generateLocalRows(A, myRows, n);
    std::vector<double> A_origLocal;
    if (validate) A_origLocal = A;

    if (g_rank == 0) printf("Computing Cholesky decomposition...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();
    bool success = choleskyDistributed(A, myRows, localIdxOfRow, n);
    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();
    double elapsedSec = std::chrono::duration<double>(end - start).count();
    long ms = (long)std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();

    if (!success) {
        // choleskyDistributed already reported the pivot; all ranks agree.
        MPI_Finalize();
        return 1;
    }

    if (g_rank == 0) {
        printf("Computation time: %ld ms\n", ms);
        double ops = (double)n * n * n / 3.0;
        double gflops = (elapsedSec > 0.0) ? ops / elapsedSec / 1e9 : 0.0;
        printf("Performance: %.3f GFLOPS\n", gflops);
    }

    if (printResults) {
        std::vector<double> full;
        gatherToRoot(A, myRows, localIdxOfRow, n, full);
        if (g_rank == 0) print_results(full, "CholeskyL");
    }

    if (validate) {
        if (g_rank == 0) printf("Validating result...\n");
        bool valid = validateDistributed(A, A_origLocal, myRows, n);
        if (g_rank == 0) printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
        exitCode = valid ? 0 : 1;
    }

    MPI_Finalize();
    return exitCode;
}
