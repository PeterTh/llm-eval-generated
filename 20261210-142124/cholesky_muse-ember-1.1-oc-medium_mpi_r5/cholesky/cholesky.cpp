#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <mpi.h>

#include "../common/results_output.hpp"

// MPI Cholesky decomposition (blocked, right-looking, block-cyclic row distribution)
// Decomposes positive definite matrix A into L * L^T where L is lower triangular.
//
// Distribution: global row i is owned by rank (i % p).  Each rank stores only its
// own rows (full row length n), which balances the trailing-update work because
// owned rows are spread over the whole matrix.  Computation proceeds panel by
// panel (width NB): the diagonal block is gathered to all ranks and factored
// redundantly (tiny), the panel below it is factored by triangular solves on
// each row owner, the factored panel strip is all-gathered (transposed for
// contiguous SAXPY access), and every rank applies the rank-NB update to the
// trailing submatrix rows it owns.

namespace {

constexpr size_t kPanelWidth = 128;   // blocked panel width
constexpr size_t kGenBlockRows = 64;  // row-block height when streaming B

int g_rank = 0;
int g_size = 1;

bool isRank0() { return g_rank == 0; }

// Rows (global indices) owned by a hypothetical rank r.  Row i -> rank i % p.
std::vector<size_t> rowsOfRank(size_t n, int r, int p) {
    std::vector<size_t> rows;
    rows.reserve(n / static_cast<size_t>(p) + 1);
    for (size_t i = static_cast<size_t>(r); i < n; i += static_cast<size_t>(p)) {
        rows.push_back(i);
    }
    return rows;
}

// Cholesky-factor the nb-by-nb diagonal block in place (lower triangular).
bool factorDiagonalBlock(double* __restrict__ L11, size_t nb) {
    for (size_t i = 0; i < nb; ++i) {
        for (size_t j = 0; j <= i; ++j) {
            double* __restrict__ Li = L11 + i * nb;
            const double* __restrict__ Lj = L11 + j * nb;
            double sum = 0.0;
            for (size_t k = 0; k < j; ++k) {
                sum += Li[k] * Lj[k];
            }
            if (i == j) {
                const double val = Li[j] - sum;
                if (val <= 0.0) {
                    if (isRank0()) {
                        printf("Error: Matrix is not positive definite at diagonal element %zu\n", j);
                    }
                    return false;
                }
                Li[j] = std::sqrt(val);
            } else {
                Li[j] = (Li[j] - sum) / Lj[j];
            }
        }
    }
    return true;
}

// Generate the distributed rows of A = B * B^T + n*I, exactly as the sequential
// code (B filled row-major from rand_r with seed 42), but in parallel:
// rank 0 streams B in row blocks twice (MPI_Bcast).  Pass 1 lets every rank
// keep only the B rows it owns; pass 2 broadcasts each B block again while
// ranks compute their A rows with multi-accumulator dot products.  Only the
// lower triangle of A is stored (upper part of the
// local buffer stays zero, as it must in the final L).
void generatePositiveDefiniteMatrixDistributed(std::vector<double>& A,
                                                std::vector<double>& B_local,
                                                const size_t n,
                                                const std::vector<size_t>& localRows) {
    const size_t nlocal = localRows.size();
    B_local.assign(nlocal * n, 0.0);

    std::vector<double> block(kGenBlockRows * n);

    // Pass 1: collect owned B rows.
    {
        unsigned int seed = 42;
        for (size_t base = 0; base < n; base += kGenBlockRows) {
            const size_t rows = std::min(kGenBlockRows, n - base);
            if (isRank0()) {
                for (size_t t = 0; t < rows * n; ++t) {
                    block[t] = (rand_r(&seed) / (double)RAND_MAX) - 0.5;
                }
            }
            MPI_Bcast(block.data(), static_cast<int>(rows * n), MPI_DOUBLE, 0, MPI_COMM_WORLD);
            for (size_t t = 0; t < rows; ++t) {
                const size_t gi = base + t;
                if (gi % static_cast<size_t>(g_size) == static_cast<size_t>(g_rank)) {
                    const size_t li = gi / static_cast<size_t>(g_size);
                    std::memcpy(&B_local[li * n], &block[t * n], n * sizeof(double));
                }
            }
        }
    }

    // Pass 2: A_local[i][j] = sum_k B_local[i][k] * B[j][k] for j <= i
    // (8 partial accumulators break the FMA dependency chain).
    {
        unsigned int seed = 42;
        for (size_t base = 0; base < n; base += kGenBlockRows) {
            const size_t rows = std::min(kGenBlockRows, n - base);
            if (isRank0()) {
                for (size_t t = 0; t < rows * n; ++t) {
                    block[t] = (rand_r(&seed) / (double)RAND_MAX) - 0.5;
                }
            }
            MPI_Bcast(block.data(), static_cast<int>(rows * n), MPI_DOUBLE, 0, MPI_COMM_WORLD);

            for (size_t li = 0; li < nlocal; ++li) {
                const size_t gi = localRows[li];
                double* __restrict__ arow = &A[li * n];
                const double* __restrict__ Bi = &B_local[li * n];
                for (size_t jj = 0; jj < rows; ++jj) {
                    const size_t gj = base + jj;
                    if (gj > gi) continue;
                    const double* __restrict__ Bj = &block[jj * n];
                    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                    double s4 = 0.0, s5 = 0.0, s6 = 0.0, s7 = 0.0;
                    size_t k = 0;
                    for (; k + 8 <= n; k += 8) {
                        s0 += Bi[k] * Bj[k];
                        s1 += Bi[k + 1] * Bj[k + 1];
                        s2 += Bi[k + 2] * Bj[k + 2];
                        s3 += Bi[k + 3] * Bj[k + 3];
                        s4 += Bi[k + 4] * Bj[k + 4];
                        s5 += Bi[k + 5] * Bj[k + 5];
                        s6 += Bi[k + 6] * Bj[k + 6];
                        s7 += Bi[k + 7] * Bj[k + 7];
                    }
                    double sum = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
                    for (; k < n; ++k) sum += Bi[k] * Bj[k];
                    arow[gj] = sum;
                }
            }
        }
    }

    // Diagonal dominance: A[i][i] += n
    for (size_t li = 0; li < nlocal; ++li) {
        const size_t gi = localRows[li];
        A[li * n + gi] += static_cast<double>(n);
    }
}

// Counts (in rows) of rows in [lo,hi) owned by each rank.
void rangeRowCounts(size_t lo, size_t hi, int p, std::vector<int>& counts) {
    counts.assign(static_cast<size_t>(p), 0);
    for (size_t i = lo; i < hi; ++i) {
        counts[i % static_cast<size_t>(p)]++;
    }
}

// Distributed blocked Cholesky.  A holds distributed rows on entry (lower
// triangle meaningful) and the distributed rows of L on exit.
bool choleskyDecompositionDistributed(std::vector<double>& A, const size_t n,
                                      const std::vector<size_t>& localRows) {
    const size_t nlocal = localRows.size();
    const int p = g_size;

    std::vector<double> sendbuf;
    std::vector<double> recvbuf;
    std::vector<int> counts, displs;
    std::vector<double> L11;
    std::vector<double> stripT;

    for (size_t panel0 = 0; panel0 < n; panel0 += kPanelWidth) {
        const size_t nb = std::min(kPanelWidth, n - panel0);
        const size_t panelEnd = panel0 + nb;
        const size_t trailing = (n > panelEnd) ? (n - panelEnd) : 0;

        // ---- Gather diagonal block (nb x nb) to every rank ----
        {
            rangeRowCounts(panel0, panelEnd, p, counts);
            sendbuf.clear();
            for (size_t li = 0; li < nlocal; ++li) {
                const size_t gi = localRows[li];
                if (gi >= panel0 && gi < panelEnd) {
                    const double* row = &A[li * n + panel0];
                    sendbuf.insert(sendbuf.end(), row, row + nb);
                }
            }
            const int sendcount = static_cast<int>(sendbuf.size());
            std::vector<int> rcounts(static_cast<size_t>(p)), rdispls(static_cast<size_t>(p));
            for (int s = 0; s < p; ++s) {
                rcounts[static_cast<size_t>(s)] =
                    static_cast<int>(counts[static_cast<size_t>(s)]) * static_cast<int>(nb);
            }
            displs.assign(static_cast<size_t>(p), 0);
            int off = 0;
            for (int s = 0; s < p; ++s) {
                rdispls[static_cast<size_t>(s)] = off;
                off += rcounts[static_cast<size_t>(s)];
            }
            recvbuf.assign(static_cast<size_t>(off), 0.0);
            MPI_Allgatherv(sendbuf.data(), sendcount, MPI_DOUBLE,
                           recvbuf.data(), rcounts.data(), rdispls.data(),
                           MPI_DOUBLE, MPI_COMM_WORLD);

            L11.assign(nb * nb, 0.0);
            for (int s = 0; s < p; ++s) {
                const double* src = &recvbuf[static_cast<size_t>(rdispls[static_cast<size_t>(s)])];
                size_t chunk = 0;
                for (size_t gr = panel0; gr < panelEnd; ++gr) {
                    if (gr % static_cast<size_t>(p) == static_cast<size_t>(s)) {
                        std::memcpy(&L11[(gr - panel0) * nb], src + chunk * nb,
                                    nb * sizeof(double));
                        ++chunk;
                    }
                }
            }
        }

        if (!factorDiagonalBlock(L11.data(), nb)) {
            return false;  // identical decision on every rank (same gathered block)
        }

        // Write factored diagonal block back to its owning rows
        for (size_t li = 0; li < nlocal; ++li) {
            const size_t gi = localRows[li];
            if (gi >= panel0 && gi < panelEnd) {
                std::memcpy(&A[li * n + panel0], &L11[(gi - panel0) * nb],
                            nb * sizeof(double));
            }
        }

        // ---- Triangular solve: local rows below the panel ----
        for (size_t li = 0; li < nlocal; ++li) {
            const size_t gi = localRows[li];
            if (gi < panelEnd) continue;
            double* __restrict__ arow = &A[li * n + panel0];
            for (size_t c = 0; c < nb; ++c) {
                const double* __restrict__ L11row = &L11[c * nb];
                double sum = 0.0;
                for (size_t t = 0; t < c; ++t) {
                    sum += arow[t] * L11row[t];
                }
                arow[c] = (arow[c] - sum) / L11row[c];
            }
        }

        if (trailing == 0) break;

        // ---- All-gather factored panel strip [trailing rows x nb], transposed ----
        {
            rangeRowCounts(panelEnd, n, p, counts);
            sendbuf.clear();
            for (size_t li = 0; li < nlocal; ++li) {
                const size_t gi = localRows[li];
                if (gi >= panelEnd) {
                    const double* row = &A[li * n + panel0];
                    sendbuf.insert(sendbuf.end(), row, row + nb);
                }
            }
            const int sendcount = static_cast<int>(sendbuf.size());
            std::vector<int> rcounts(static_cast<size_t>(p)), rdispls(static_cast<size_t>(p));
            int off = 0;
            for (int s = 0; s < p; ++s) {
                rcounts[static_cast<size_t>(s)] =
                    static_cast<int>(counts[static_cast<size_t>(s)]) * static_cast<int>(nb);
                rdispls[static_cast<size_t>(s)] = off;
                off += rcounts[static_cast<size_t>(s)];
            }
            recvbuf.assign(static_cast<size_t>(off), 0.0);
            MPI_Allgatherv(sendbuf.data(), sendcount, MPI_DOUBLE,
                           recvbuf.data(), rcounts.data(), rdispls.data(),
                           MPI_DOUBLE, MPI_COMM_WORLD);

            stripT.assign(nb * trailing, 0.0);
            for (int s = 0; s < p; ++s) {
                const double* src = &recvbuf[static_cast<size_t>(rdispls[static_cast<size_t>(s)])];
                size_t chunk = 0;
                for (size_t gr = panelEnd; gr < n; ++gr) {
                    if (gr % static_cast<size_t>(p) == static_cast<size_t>(s)) {
                        const double* srow = src + chunk * nb;
                        const size_t col = gr - panelEnd;
                        for (size_t k = 0; k < nb; ++k) {
                            stripT[k * trailing + col] = srow[k];
                        }
                        ++chunk;
                    }
                }
            }
        }

        // ---- Rank-NB trailing update on local rows (tiled for strip reuse) ----
        // A[i][panelEnd..i] -= sum_k L[i][panel0+k] * stripT[k][panelEnd..i]
        // Per element the k-order is unchanged, so tiling changes no rounding.
        constexpr size_t kTrailTileRows = 32;
        constexpr size_t kTrailTileCols = 256;
        for (size_t li0 = 0; li0 < nlocal; li0 += kTrailTileRows) {
            const size_t liEnd = std::min(nlocal, li0 + kTrailTileRows);
            for (size_t col0 = panelEnd; col0 < n; col0 += kTrailTileCols) {
                const size_t colEnd = std::min(n, col0 + kTrailTileCols);
                for (size_t li = li0; li < liEnd; ++li) {
                    const size_t gi = localRows[li];
                    if (gi < col0) continue;
                    double* __restrict__ arow = &A[li * n];
                    const double* __restrict__ lrow = &A[li * n + panel0];
                    const size_t len = std::min(gi, colEnd - 1) - col0 + 1;
                    for (size_t k = 0; k < nb; ++k) {
                        const double lik = lrow[k];
                        const double* __restrict__ srow =
                            &stripT[k * trailing + (col0 - panelEnd)];
                        double* __restrict__ dst = arow + col0;
                        for (size_t jj = 0; jj < len; ++jj) {
                            dst[jj] -= lik * srow[jj];
                        }
                    }
                }
            }
        }
    }
    return true;
}

// Gather distributed rows into a full n-by-n matrix on rank 0.
// Non-zero ranks send their rows to rank 0 and return immediately.
void gatherFullMatrix(std::vector<double>& full, const std::vector<double>& local,
                      const size_t n, const std::vector<size_t>& localRows, int tag) {
    if (!isRank0()) {
        if (!local.empty()) {
            MPI_Send(local.data(), static_cast<int>(local.size()), MPI_DOUBLE, 0, tag,
                     MPI_COMM_WORLD);
        }
        return;
    }
    full.assign(n * n, 0.0);
    auto placeRows = [&](const std::vector<double>& rows_data,
                         const std::vector<size_t>& rows) {
        for (size_t li = 0; li < rows.size(); ++li) {
            std::memcpy(&full[rows[li] * n], &rows_data[li * n], n * sizeof(double));
        }
    };
    placeRows(local, localRows);
    std::vector<double> buf;
    for (int s = 1; s < g_size; ++s) {
        const std::vector<size_t> srows = rowsOfRank(n, s, g_size);
        buf.assign(srows.size() * n, 0.0);
        if (!buf.empty()) {
            MPI_Recv(buf.data(), static_cast<int>(buf.size()), MPI_DOUBLE, s, tag,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            placeRows(buf, srows);
        }
    }
}

bool validateCholesky(const std::vector<double>& L, const std::vector<double>& A_orig_full, const size_t n) {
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
        const double error = fabs(reconstructed[i] - A_orig_full[i]);
        maxError = std::max(maxError, error);
        const double rel = error / (fabs(A_orig_full[i]) + 1e-10);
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

}  // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &g_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &g_size);

    size_t n = 512;
    bool validate = false;
    bool printResults = false;

    // Parse command line arguments (identical on every rank)
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            n = static_cast<size_t>(atoi(argv[++i]));
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            printResults = true;
        } else if (strcmp(argv[i], "-h") == 0) {
            if (isRank0()) printUsage(argv[0]);
            MPI_Finalize();
            return 0;
        } else {
            if (isRank0()) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 1;
        }
    }

    if (isRank0()) {
        printf("Cholesky Decomposition Benchmark\n");
        printf("Matrix size: %zu x %zu\n", n, n);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("MPI processes: %d\n", g_size);
    }

    const std::vector<size_t> localRows = rowsOfRank(n, g_rank, g_size);
    const size_t nlocal = localRows.size();

    std::vector<double> A(nlocal * n, 0.0);
    std::vector<double> A_orig_local;

    if (isRank0()) printf("Generating positive definite matrix...\n");
    {
        std::vector<double> B_local;
        generatePositiveDefiniteMatrixDistributed(A, B_local, n, localRows);
    }  // B_local freed here

    if (validate) {
        A_orig_local = A;  // distributed lower triangle of the original matrix
    }

    if (isRank0()) printf("Computing Cholesky decomposition...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    const double t0 = MPI_Wtime();

    const bool success = choleskyDecompositionDistributed(A, n, localRows);

    MPI_Barrier(MPI_COMM_WORLD);
    const double t1 = MPI_Wtime();
    const double localElapsed = t1 - t0;
    double elapsed = 0.0;
    MPI_Reduce(&localElapsed, &elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (!success) {
        if (isRank0()) printf("Cholesky decomposition failed\n");
        MPI_Finalize();
        return 1;
    }

    if (isRank0()) {
        const long long ms = static_cast<long long>(elapsed * 1000.0);
        printf("Computation time: %lld ms\n", ms);
        // Calculate GFLOPS (approximately n^3/3 operations for Cholesky)
        const double ops = static_cast<double>(n) * static_cast<double>(n) * static_cast<double>(n) / 3.0;
        const double gflops = (elapsed > 0.0) ? ops / elapsed / 1e9 : 0.0;
        printf("Performance: %.3f GFLOPS\n", gflops);
    }

    // Gather to rank 0 for result printing / validation
    if (printResults || validate) {
        std::vector<double> fullL;
        gatherFullMatrix(fullL, A, n, localRows, 0);

        std::vector<double> fullOrig;
        if (validate) {
            gatherFullMatrix(fullOrig, A_orig_local, n, localRows, 1);
        }

        int valid = 1;
        if (isRank0()) {
            if (printResults) {
                print_results(fullL, "CholeskyL");
            }
            if (validate) {
                // Symmetrize original (only the lower triangle was stored)
                for (size_t i = 0; i < n; ++i) {
                    for (size_t j = 0; j < i; ++j) {
                        fullOrig[j * n + i] = fullOrig[i * n + j];
                    }
                }
                printf("Validating result...\n");
                valid = validateCholesky(fullL, fullOrig, n) ? 1 : 0;
                printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
            }
        }
        MPI_Bcast(&valid, 1, MPI_INT, 0, MPI_COMM_WORLD);
        MPI_Finalize();
        return valid ? 0 : 1;
    }

    MPI_Finalize();
    return 0;
}
