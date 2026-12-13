#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include <mpi.h>

#include "../common/results_output.hpp"

// MPI blocked right-looking Cholesky decomposition.
//   A = L * L^T,  A stored row-major (globally n x n).
//
// Distribution: 1-D block-row distribution.  The matrix is split into
// NB-row blocks; every block row (all n columns) is owned by exactly one
// rank.  Blocks are assigned to ranks greedily (largest estimated work
// first) so that the triangular workload is balanced even though later
// block rows carry more trailing-update work.
//
// Per step k (block column):
//   1. The owner factors the diagonal block A_kk in place and broadcasts it.
//   2. The owner of each block row below solves the triangular system
//      A_ik <- A_ik * L_kk^{-T} (TRSM) and broadcasts that panel block.
//   3. Every rank updates its trailing blocks A_ij -= A_ik * A_jk^T
//      (SYRK/GEMM rank-1 updates over the panel width, vectorised over
//      contiguous columns).
// Panels are stored transposed (panel-major) so the inner update loops
// are contiguous streams suitable for SIMD/FMA.
//
// Matrix generation reproduces the sequential B = rand_r(...) sequence
// exactly: rank 0 generates B one block row at a time (in global order)
// and sends each block to its owner.  A = B*B^T + n*I is then formed in
// parallel by broadcasting transposed B blocks, accumulating in the same
// k-ascending order as the sequential code.

namespace {

struct Layout {
    size_t n = 0;
    size_t nb = 0;              // number of block rows
    size_t NB = 0;              // target block size
    std::vector<size_t> bstart; // first row of each block
    std::vector<size_t> bsize;  // actual rows in each block
    std::vector<int> bowner;    // owning rank per block
    double blockRows(size_t b) const { return static_cast<double>(bsize[b]); }
};

Layout makeLayout(size_t n, int rank, int size) {
    Layout L;
    L.n = n;
    L.NB = (n >= 1024) ? 64 : 32;
    if (L.NB > n) L.NB = n;
    if (L.NB == 0) L.NB = 1;
    L.nb = (n + L.NB - 1) / L.NB;
    L.bstart.resize(L.nb);
    L.bsize.resize(L.nb);
    for (size_t b = 0; b < L.nb; ++b) {
        L.bstart[b] = b * L.NB;
        L.bsize[b] = std::min(L.NB, n - L.bstart[b]);
    }
    L.bowner.assign(L.nb, 0);
    if (L.nb > 0) {
        // Greedy (LPT) assignment: weight of block b ~= trailing work
        // sum_{k<b} (b-k) ~ b^2/2, plus a constant term for TRSM/diagonal
        // work.  Assign heaviest blocks first to the least loaded rank.
        std::vector<double> load(size, 0.0);
        std::vector<size_t> order(L.nb);
        std::iota(order.begin(), order.end(), size_t{0});
        std::sort(order.begin(), order.end(),
                  [](size_t a, size_t b) { return a > b; });
        for (size_t b : order) {
            int best = 0;
            for (int r = 1; r < size; ++r)
                if (load[r] < load[best]) best = r;
            L.bowner[b] = best;
            double bd = static_cast<double>(b);
            load[best] += bd * bd * 0.5 + bd + 1.0;
        }
    }
    (void)rank;
    return L;
}

} // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    size_t n = 512;
    bool validate = false;
    bool printResults = false;
    bool badArg = false;
    const char* badOpt = nullptr;
    bool help = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            n = static_cast<size_t>(atoi(argv[++i]));
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            printResults = true;
        } else if (strcmp(argv[i], "-h") == 0) {
            help = true;
        } else {
            badArg = true;
            badOpt = argv[i];
            break;
        }
    }

    if (help) {
        if (rank == 0) {
            printf("Usage: %s [options]\n", argv[0]);
            printf("Options:\n");
            printf("  -n <num>     Matrix size (default: 512)\n");
            printf("  -v           Enable validation\n");
            printf("  -r           Print results for external validation\n");
            printf("  -h           Show this help message\n");
        }
        MPI_Finalize();
        return 0;
    }
    if (badArg) {
        if (rank == 0) {
            printf("Unknown option: %s\n", badOpt);
            printf("Usage: %s [options]\n", argv[0]);
            printf("Options:\n");
            printf("  -n <num>     Matrix size (default: 512)\n");
            printf("  -v           Enable validation\n");
            printf("  -r           Print results for external validation\n");
            printf("  -h           Show this help message\n");
        }
        MPI_Finalize();
        return 1;
    }

    const Layout lay = makeLayout(n, rank, size);
    const size_t nb = lay.nb;
    const size_t NB = lay.NB;

    // My block rows (ascending) and local row mapping.
    std::vector<size_t> myBlocks;
    for (size_t b = 0; b < nb; ++b)
        if (lay.bowner[b] == rank) myBlocks.push_back(b);
    std::vector<size_t> blockLocalOff(nb, 0); // valid only for my blocks
    size_t localRows = 0;
    for (size_t b : myBlocks) {
        blockLocalOff[b] = localRows;
        localRows += lay.bsize[b];
    }
    std::vector<size_t> rowLocal(n, std::numeric_limits<size_t>::max());
    for (size_t b : myBlocks)
        for (size_t r = 0; r < lay.bsize[b]; ++r)
            rowLocal[lay.bstart[b] + r] = blockLocalOff[b] + r;

    if (rank == 0) {
        printf("Cholesky Decomposition Benchmark\n");
        printf("Matrix size: %zu x %zu\n", n, n);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        fflush(stdout);
    }

    // ---------------- Generate B (exact sequential rand_r sequence) ----
    std::vector<double> localB(localRows * n, 0.0);
    {
        unsigned int seed = 42;
        std::vector<double> chunk;
        if (rank == 0) {
            chunk.resize(NB * n);
            for (size_t b = 0; b < nb; ++b) {
                const size_t rows = lay.bsize[b];
                double* dst = chunk.data();
                for (size_t i = 0; i < rows * n; ++i)
                    dst[i] = (rand_r(&seed) / (double)RAND_MAX) - 0.5;
                int owner = lay.bowner[b];
                if (owner == 0) {
                    memcpy(&localB[blockLocalOff[b] * n], dst,
                           rows * n * sizeof(double));
                } else {
                    MPI_Send(dst, static_cast<int>(rows * n), MPI_DOUBLE,
                             owner, 100 + static_cast<int>(b),
                             MPI_COMM_WORLD);
                }
            }
        } else {
            for (size_t b = 0; b < nb; ++b) {
                if (lay.bowner[b] != rank) continue;
                const size_t rows = lay.bsize[b];
                MPI_Recv(&localB[blockLocalOff[b] * n],
                         static_cast<int>(rows * n), MPI_DOUBLE, 0,
                         100 + static_cast<int>(b), MPI_COMM_WORLD,
                         MPI_STATUS_IGNORE);
            }
        }
    }

    // ---------------- A_local = B_local * B^T (+ n on diagonal) --------
    if (rank == 0) {
        printf("Generating positive definite matrix...\n");
        fflush(stdout);
    }
    std::vector<double> A(localRows * n, 0.0);
    {
        const size_t maxRows = NB;
        std::vector<double> btBuf(maxRows * n);
        std::vector<double> recvBt(maxRows * n);
        std::vector<double> localBt(maxRows * n);
        for (size_t sb = 0; sb < nb; ++sb) {
            const int owner = lay.bowner[sb];
            const size_t rows = lay.bsize[sb];
            const size_t col0 = lay.bstart[sb];
            double* bt = nullptr;
            if (owner == rank) {
                const double* src = &localB[blockLocalOff[sb] * n];
                for (size_t k = 0; k < n; ++k)
                    for (size_t j = 0; j < rows; ++j)
                        localBt[k * rows + j] = src[j * n + k];
                bt = localBt.data();
            } else {
                bt = recvBt.data();
            }
            MPI_Bcast(bt, static_cast<int>(rows * n), MPI_DOUBLE, owner,
                      MPI_COMM_WORLD);
            // A[my rows][sb cols] += B[my rows] * Bt  (k ascending)
            for (size_t b : myBlocks) {
                const size_t rowsB = lay.bsize[b];
                const size_t offB = blockLocalOff[b];
                for (size_t i0 = 0; i0 < rowsB; i0 += 4) {
                    const size_t cnt = std::min<size_t>(4, rowsB - i0);
                    // Gather up to 4 row pointers.
                    double* arows[4];
                    const double* brows[4];
                    for (size_t t = 0; t < cnt; ++t) {
                        const size_t li = offB + i0 + t;
                        arows[t] = &A[li * n + col0];
                        brows[t] = &localB[li * n];
                    }
                    for (size_t k = 0; k < n; ++k) {
                        const double* __restrict__ btRow =
                            bt + k * rows;
                        for (size_t t = 0; t < cnt; ++t) {
                            const double bik = brows[t][k];
                            double* __restrict__ arow = arows[t];
#pragma GCC ivdep
                            for (size_t j = 0; j < rows; ++j)
                                arow[j] += bik * btRow[j];
                        }
                    }
                }
            }
        }
        for (size_t b : myBlocks) {
            for (size_t r = 0; r < lay.bsize[b]; ++r) {
                const size_t gi = lay.bstart[b] + r;
                A[rowLocal[gi] * n + gi] += static_cast<double>(n);
            }
        }
    }
    localB.clear();
    localB.shrink_to_fit();

    std::vector<double> Aorig;
    if (validate) Aorig = A;

    // ---------------- Blocked Cholesky ----------------------------------
    if (rank == 0) {
        printf("Computing Cholesky decomposition...\n");
        fflush(stdout);
    }
    MPI_Barrier(MPI_COMM_WORLD);
    const double t0 = MPI_Wtime();

    bool ok = true;
    {
        std::vector<double> diagPack(NB * NB);
        std::vector<double> panelBlockSend(NB * NB);
        std::vector<double> panelBlockRecv(NB * NB);
        // Packed transposed panels: panelPk[((block*NB)+t)*NB + c]
        std::vector<double> panelPk(nb * NB * NB, 0.0);

        for (size_t kb = 0; kb < nb && ok; ++kb) {
            const size_t k0 = lay.bstart[kb];
            const size_t kc = lay.bsize[kb];
            const int downer = lay.bowner[kb];
            int failFlag = 0;

            if (rank == downer) {
                // Factor diagonal block in place (unblocked, original order).
                const size_t off = blockLocalOff[kb];
                for (size_t ii = 0; ii < kc; ++ii) {
                    const size_t li = off + ii;
                    double* __restrict__ rowI = &A[li * n + k0];
                    if (ii == 0) {
                        const double val = rowI[0];
                        if (val <= 0.0) {
                            printf("Error: Matrix is not positive definite "
                                   "at diagonal element %zu\n", k0 + ii);
                            fflush(stdout);
                            failFlag = 1;
                        } else {
                            rowI[0] = sqrt(val);
                        }
                        continue;
                    }
                    for (size_t jj = 0; jj <= ii; ++jj) {
                        double sum = 0.0;
                        const double* __restrict__ rowJ =
                            jj == ii ? rowI : &A[(off + jj) * n + k0];
                        for (size_t t = 0; t < jj; ++t)
                            sum += rowI[t] * rowJ[t];
                        if (jj == ii) {
                            const double val = rowI[jj] - sum;
                            if (val <= 0.0) {
                                printf("Error: Matrix is not positive "
                                       "definite at diagonal element %zu\n",
                                       k0 + ii);
                                fflush(stdout);
                                failFlag = 1;
                            } else {
                                rowI[jj] = sqrt(val);
                            }
                        } else {
                            rowI[jj] = (rowI[jj] - sum) /
                                       A[(off + jj) * n + k0 + jj];
                        }
                    }
                }
                // Pack factored block (needs diagonal values just computed;
                // read them back from A to pack correctly).
                for (size_t ii = 0; ii < kc; ++ii)
                    memcpy(&diagPack[ii * kc], &A[(off + ii) * n + k0],
                           kc * sizeof(double));
            }
            MPI_Bcast(diagPack.data(), static_cast<int>(kc * kc),
                      MPI_DOUBLE, downer, MPI_COMM_WORLD);
            MPI_Bcast(&failFlag, 1, MPI_INT, downer, MPI_COMM_WORLD);
            if (failFlag) { ok = false; break; }

            // TRSM panels below the diagonal + broadcast (transposed store).
            for (size_t ib = kb + 1; ib < nb; ++ib) {
                const int owner = lay.bowner[ib];
                const size_t ic = lay.bsize[ib];
                double* blk = nullptr;
                if (owner == rank) {
                    const size_t off = blockLocalOff[ib];
                    for (size_t ii = 0; ii < ic; ++ii) {
                        double* __restrict__ rowI =
                            &A[(off + ii) * n + k0];
                        for (size_t jj = 0; jj < kc; ++jj) {
                            double sum = 0.0;
                            const double* __restrict__ drow =
                                &diagPack[jj * kc];
                            for (size_t t = 0; t < jj; ++t)
                                sum += rowI[t] * drow[t];
                            rowI[jj] = (rowI[jj] - sum) / drow[jj];
                        }
                        memcpy(&panelBlockSend[ii * kc], rowI,
                               kc * sizeof(double));
                    }
                    blk = panelBlockSend.data();
                } else {
                    blk = panelBlockRecv.data();
                }
                MPI_Bcast(blk, static_cast<int>(ic * kc), MPI_DOUBLE, owner,
                          MPI_COMM_WORLD);
                // panelPk[((ib*NB)+t)*NB + ii] = blk[ii*kc + t]
                for (size_t t = 0; t < kc; ++t) {
                    double* __restrict__ dst =
                        &panelPk[(ib * NB + t) * NB];
                    for (size_t ii = 0; ii < ic; ++ii)
                        dst[ii] = blk[ii * kc + t];
                }
            }

            // Trailing update for my block rows.
            for (size_t ib : myBlocks) {
                if (ib <= kb) continue;
                const size_t offB = blockLocalOff[ib];
                const size_t rowsB = lay.bsize[ib];
                for (size_t jb = kb + 1; jb <= ib; ++jb) {
                    const size_t j0 = lay.bstart[jb];
                    const size_t jc = lay.bsize[jb];
                    for (size_t i0 = 0; i0 < rowsB; i0 += 4) {
                        const size_t cnt =
                            std::min<size_t>(4, rowsB - i0);
                        double* dsts[4];
                        const double* aiks[4];
                        for (size_t t = 0; t < cnt; ++t) {
                            const size_t li = offB + i0 + t;
                            dsts[t] = &A[li * n + j0];
                            aiks[t] = &A[li * n + k0];
                        }
                        if (jc == NB && cnt == 4) {
                            // Register-blocked interior kernel: 4 rows x
                            // 8 cols held in registers across panel width.
                            for (size_t c0 = 0; c0 < jc; c0 += 8) {
                                double d[4][8];
                                for (size_t u = 0; u < 4; ++u)
                                    for (size_t c = 0; c < 8; ++c)
                                        d[u][c] = dsts[u][c0 + c];
                                for (size_t t = 0; t < kc; ++t) {
                                    const double* __restrict__ prow =
                                        &panelPk[(jb * NB + t) * NB + c0];
                                    const double a0 = aiks[0][t];
                                    const double a1 = aiks[1][t];
                                    const double a2 = aiks[2][t];
                                    const double a3 = aiks[3][t];
#pragma GCC ivdep
                                    for (size_t c = 0; c < 8; ++c) {
                                        const double p = prow[c];
                                        d[0][c] -= a0 * p;
                                        d[1][c] -= a1 * p;
                                        d[2][c] -= a2 * p;
                                        d[3][c] -= a3 * p;
                                    }
                                }
                                for (size_t u = 0; u < 4; ++u)
                                    for (size_t c = 0; c < 8; ++c)
                                        dsts[u][c0 + c] = d[u][c];
                            }
                        } else {
                            for (size_t t = 0; t < kc; ++t) {
                                const double* __restrict__ prow =
                                    &panelPk[(jb * NB + t) * NB];
                                for (size_t u = 0; u < cnt; ++u) {
                                    const double a = aiks[u][t];
                                    double* __restrict__ dst = dsts[u];
#pragma GCC ivdep
                                    for (size_t c = 0; c < jc; ++c)
                                        dst[c] -= a * prow[c];
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);

    if (!ok) {
        if (rank == 0) printf("Cholesky decomposition failed\n");
        MPI_Finalize();
        return 1;
    }

    // Zero upper triangle of my rows (as in the sequential code).
    for (size_t b : myBlocks) {
        for (size_t r = 0; r < lay.bsize[b]; ++r) {
            const size_t gi = lay.bstart[b] + r;
            double* row = &A[rowLocal[gi] * n];
            std::fill(row + gi + 1, row + n, 0.0);
        }
    }

    const double t1 = MPI_Wtime();
    const double localElapsed = t1 - t0;
    double elapsed = 0.0;
    MPI_Reduce(&localElapsed, &elapsed, 1, MPI_DOUBLE, MPI_MAX, 0,
               MPI_COMM_WORLD);

    if (rank == 0) {
        const long ms = static_cast<long>(elapsed * 1000.0);
        printf("Computation time: %ld ms\n", ms);
        double ops = (double)n * n * n / 3.0;
        double secs = elapsed > 0.0 ? elapsed : 1e-9;
        double gflops = ops / secs / 1e9;
        printf("Performance: %.3f GFLOPS\n", gflops);
        fflush(stdout);
    }

    // Gather full matrix on rank 0 for -r output.
    if (printResults) {
        std::vector<double> full;
        if (rank == 0) {
            full.assign(n * n, 0.0);
            // Copy own rows.
            for (size_t b : myBlocks) {
                const size_t off = blockLocalOff[b];
                memcpy(&full[lay.bstart[b] * n], &A[off * n],
                       lay.bsize[b] * n * sizeof(double));
            }
            // Receive other ranks' local buffers in fixed order.
            // Reconstruct each sender's layout (same assignment rule).
            for (int src = 1; src < size; ++src) {
                std::vector<size_t> srcBlocks;
                size_t srcRows = 0;
                for (size_t b = 0; b < nb; ++b)
                    if (lay.bowner[b] == src) {
                        srcBlocks.push_back(b);
                        srcRows += lay.bsize[b];
                    }
                std::vector<double> buf(srcRows * n);
                if (srcRows > 0)
                    MPI_Recv(buf.data(), static_cast<int>(srcRows * n),
                             MPI_DOUBLE, src, 200, MPI_COMM_WORLD,
                             MPI_STATUS_IGNORE);
                size_t off = 0;
                for (size_t b : srcBlocks) {
                    memcpy(&full[lay.bstart[b] * n], &buf[off * n],
                           lay.bsize[b] * n * sizeof(double));
                    off += lay.bsize[b];
                }
            }
            print_results(full, "CholeskyL");
        } else if (localRows > 0) {
            MPI_Send(A.data(), static_cast<int>(localRows * n), MPI_DOUBLE,
                     0, 200, MPI_COMM_WORLD);
        }
        MPI_Barrier(MPI_COMM_WORLD);
    }

    // ---------------- Parallel validation -------------------------------
    if (validate) {
        if (rank == 0) {
            printf("Validating result...\n");
            fflush(stdout);
        }
        double myMaxAbs = 0.0, myMaxRel = 0.0;
        std::vector<double> recvL(NB * n);
        for (size_t sb = 0; sb < nb; ++sb) {
            const int owner = lay.bowner[sb];
            const size_t rows = lay.bsize[sb];
            double* ptr = (owner == rank)
                              ? &A[blockLocalOff[sb] * n]
                              : recvL.data();
            MPI_Bcast(ptr, static_cast<int>(rows * n), MPI_DOUBLE, owner,
                      MPI_COMM_WORLD);
            for (size_t jr = 0; jr < rows; ++jr) {
                const size_t j = lay.bstart[sb] + jr;
                const double* __restrict__ Lj = ptr + jr * n;
                for (size_t b : myBlocks) {
                    const size_t offB = blockLocalOff[b];
                    for (size_t r = 0; r < lay.bsize[b]; ++r) {
                        const size_t li = offB + r;
                        const double* __restrict__ Li = &A[li * n];
                        const double* __restrict__ oi = &Aorig[li * n];
                        {
                        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                        size_t k = 0;
                        for (; k + 3 < n; k += 4) {
                            s0 += Li[k] * Lj[k];
                            s1 += Li[k + 1] * Lj[k + 1];
                            s2 += Li[k + 2] * Lj[k + 2];
                            s3 += Li[k + 3] * Lj[k + 3];
                        }
                        for (; k < n; ++k) s0 += Li[k] * Lj[k];
                        const double rec = (s0 + s1) + (s2 + s3);
                        const double err = fabs(rec - oi[j]);
                        if (err > myMaxAbs) myMaxAbs = err;
                        const double rel = err / (fabs(oi[j]) + 1e-10);
                        if (rel > myMaxRel) myMaxRel = rel;
                        }
                    }
                }
            }
        }
        double maxAbs = 0.0, maxRel = 0.0;
        MPI_Allreduce(&myMaxAbs, &maxAbs, 1, MPI_DOUBLE, MPI_MAX,
                      MPI_COMM_WORLD);
        MPI_Allreduce(&myMaxRel, &maxRel, 1, MPI_DOUBLE, MPI_MAX,
                      MPI_COMM_WORLD);
        const bool valid = !(maxRel > 1e-6);
        if (rank == 0) {
            printf("Max absolute error: %.10e\n", maxAbs);
            printf("Max relative error: %.10e\n", maxRel);
            if (!valid) printf("Validation failed: relative error too large\n");
            printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
            fflush(stdout);
        }
        MPI_Finalize();
        return valid ? 0 : 1;
    }

    MPI_Finalize();
    return 0;
}
