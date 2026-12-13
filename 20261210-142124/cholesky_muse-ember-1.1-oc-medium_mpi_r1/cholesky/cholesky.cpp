#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <mpi.h>

#include "../common/results_output.hpp"

// Blocked right-looking Cholesky, MPI distributed memory.
//
// Distribution: matrix rows are split into small chunks (CH rows) dealt
// block-cyclically over ranks (chunk c -> rank c % P).  The factorization
// proceeds in wide panels (NB rows).  Decoupling CH from NB gives both
// wide, efficient GEMM panels and near-perfect load balance: every rank
// owns row chunks across the whole matrix, smoothing the quadratic
// trailing-update work profile of block-cyclic ownership.
//
// Per panel p (columns [k0, k0+NB)):
//   1. Diagonal block: each rank contributes its row segments of A_kk via
//      MPI_Allgatherv; the panel owner factors the packed block and the
//      result L_kk is broadcast; every rank writes back its own segments.
//   2. Triangular solve: every rank solves L_Ik * L_kk^T = A_Ik for its
//      owned row segments below the panel (no communication).
//   3. Trailing update: the panel column block L_Jk (J > p) is gathered to
//      all ranks with one MPI_Allgatherv of transposed row segments, then
//      each rank applies A_IJ -= L_Ik * L_Jk^T to its owned lower blocks
//      with contiguous AXPY inner loops over J-chunks.
// Communication is O(n^2) words per rank in a handful of large collectives
// per panel; arithmetic is O(n^3 / P).
//
// Generation (A = B*B^T + n*I from the original rand_r stream) and
// validation (||L*L^T - A||) use the same segment Allgatherv pattern, so
// no rank holds the full matrix except rank 0 for "-r" output.

namespace {

struct Seg {           // one owned chunk of rows
    int gstart;        // first global row
    int size;
    int lstart;        // first local row
};

struct Dist {
    int n = 0, P = 1, rank = 0;
    int NB = 128;      // panel width
    int CH = 16;       // distribution chunk
    int num_panels = 0, num_chunks = 0;
    std::vector<Seg> segs;                 // owned chunks, global order
    std::vector<int> local_to_global;
    int num_local = 0;
    int chunk_owner(int c) const { return c % P; }
    int chunk_start(int c) const { return c * CH; }
    int chunk_size(int c) const { return std::min(CH, n - c * CH); }
    int panel_size(int p) const { return std::min(NB, n - p * NB); }
    int panel_owner(int p) const { return (p * NB / CH) % P; } // owner of first chunk
};

Dist make_dist(int n, int P, int rank) {
    Dist d;
    d.n = n; d.P = P; d.rank = rank;
    int nb = 128;
    while (nb > 16 && (n + nb - 1) / nb < 2 * P) nb /= 2;
    if (nb > n) nb = n;
    int ch = 16;
    while (ch > 8 && n / (ch * P) < 8) ch /= 2;
    if (ch > nb) ch = nb;
    d.NB = nb; d.CH = ch;
    d.num_panels = (n + nb - 1) / nb;
    d.num_chunks = (n + ch - 1) / ch;
    int local = 0;
    for (int c = 0; c < d.num_chunks; ++c) {
        if (d.chunk_owner(c) != rank) continue;
        Seg s{c * ch, d.chunk_size(c), local};
        d.segs.push_back(s);
        for (int i = 0; i < s.size; ++i) d.local_to_global.push_back(s.gstart + i);
        local += s.size;
    }
    d.num_local = local;
    return d;
}

// Rows of global range [lo,hi) owned by rank r.
int rows_in_range_for_rank(const Dist& d, int r, int lo, int hi) {
    int rows = 0;
    int c0 = lo / d.CH, c1 = (hi - 1) / d.CH;
    for (int c = c0; c <= c1; ++c) {
        if (d.chunk_owner(c) != r) continue;
        int cs = d.chunk_start(c), ce = cs + d.chunk_size(c);
        rows += std::min(ce, hi) - std::max(cs, lo);
    }
    return rows;
}

// Fill recvcounts/displs (in elements) for an Allgatherv over range [lo,hi)
// where each owned row contributes `width` elements.
void allgather_counts(const Dist& d, int lo, int hi, int width,
                      std::vector<int>& counts, std::vector<int>& displs) {
    counts.resize(d.P); displs.resize(d.P);
    int off = 0;
    for (int r = 0; r < d.P; ++r) {
        counts[r] = width * rows_in_range_for_rank(d, r, lo, hi);
        displs[r] = off;
        off += counts[r];
    }
}

// Factor a packed nbp x nbp diagonal block in place. Returns global row of
// a non-positive pivot, or -1 on success.
int factor_packed(double* __restrict__ M, int nbp) {
    for (int j = 0; j < nbp; ++j) {
        double* __restrict__ rowj = M + (size_t)j * nbp;
        double s = 0.0;
        for (int t = 0; t < j; ++t) s += rowj[t] * rowj[t];
        double val = rowj[j] - s;
        if (!(val > 0.0)) return j;
        double dd = std::sqrt(val);
        rowj[j] = dd;
        for (int i = j + 1; i < nbp; ++i) {
            double* __restrict__ rowi = M + (size_t)i * nbp;
            double acc = 0.0;
            for (int t = 0; t < j; ++t) acc += rowi[t] * rowj[t];
            rowi[j] = (rowi[j] - acc) / dd;
        }
    }
    return -1;
}

bool cholesky_distributed(std::vector<double>& A, const Dist& d, MPI_Comm comm) {
    const int n = d.n;
    double* __restrict__ Ap = A.data();
    std::vector<double> Lkk((size_t)d.NB * d.NB);
    std::vector<double> diag_send, diag_recv;
    std::vector<double> panel_send, panel_recv;
    std::vector<int> counts, displs, run_off;

    for (int p = 0; p < d.num_panels; ++p) {
        const int k0 = p * d.NB;
        const int nbp = d.panel_size(p);
        const int k1 = k0 + nbp;
        const int owner = d.panel_owner(p);

        // ---- 1. Gather diagonal block, owner factors, broadcast L_kk ----
        allgather_counts(d, k0, k1, nbp, counts, displs);
        diag_send.assign(counts[d.rank], 0.0);
        {
            int off = 0;
            for (const Seg& s : d.segs) {
                int lo = std::max(s.gstart, k0), hi = std::min(s.gstart + s.size, k1);
                if (lo >= hi) continue;
                for (int g = lo; g < hi; ++g) {
                    const double* row = Ap + (size_t)(s.lstart + (g - s.gstart)) * n + k0;
                    std::memcpy(&diag_send[(size_t)off + (g - lo) * nbp], row, sizeof(double) * nbp);
                }
                off += (hi - lo) * nbp;
            }
        }
        diag_recv.assign((size_t)nbp * nbp, 0.0);
        MPI_Allgatherv(diag_send.data(), (int)diag_send.size(), MPI_DOUBLE,
                       diag_recv.data(), counts.data(), displs.data(), MPI_DOUBLE, comm);

        int fail_local = -1;
        if (d.rank == owner) {
            // Unpack segments (rank-major) into global row order.
            run_off.assign(d.P, 0);
            int c0 = k0 / d.CH, c1 = (k1 - 1) / d.CH;
            for (int c = c0; c <= c1; ++c) {
                int r = d.chunk_owner(c);
                int cs = std::max(d.chunk_start(c), k0);
                int ce = std::min(d.chunk_start(c) + d.chunk_size(c), k1);
                int sz = ce - cs;
                const double* src = diag_recv.data() + displs[r] + run_off[r];
                std::memcpy(&Lkk[(size_t)(cs - k0) * nbp], src, sizeof(double) * (size_t)sz * nbp);
                run_off[r] += sz * nbp;
            }
            fail_local = factor_packed(Lkk.data(), nbp);
        }
        MPI_Bcast(Lkk.data(), nbp * nbp, MPI_DOUBLE, owner, comm);
        int fail_bcast = fail_local;
        MPI_Bcast(&fail_bcast, 1, MPI_INT, owner, comm);
        if (fail_bcast >= 0) {
            printf("Error: Matrix is not positive definite at diagonal element %d\n", k0 + fail_bcast);
            std::fflush(stdout);
            return false;
        }
        // Write back owned diagonal segments.
        for (const Seg& s : d.segs) {
            int lo = std::max(s.gstart, k0), hi = std::min(s.gstart + s.size, k1);
            if (lo >= hi) continue;
            for (int g = lo; g < hi; ++g) {
                double* row = Ap + (size_t)(s.lstart + (g - s.gstart)) * n + k0;
                std::memcpy(row, &Lkk[(size_t)(g - k0) * nbp], sizeof(double) * nbp);
            }
        }

        if (p == d.num_panels - 1) break;

        // ---- 2. Triangular solves for owned segments below the panel ----
        for (const Seg& s : d.segs) {
            int lo = std::max(s.gstart, k1), hi = s.gstart + s.size;
            if (lo >= hi) continue;
            for (int g = lo; g < hi; ++g) {
                double* __restrict__ row = Ap + (size_t)(s.lstart + (g - s.gstart)) * n + k0;
                for (int t = 0; t < nbp; ++t) {
                    const double* __restrict__ lt = Lkk.data() + (size_t)t * nbp;
                    double acc = row[t];
                    for (int u = 0; u < t; ++u) acc -= row[u] * lt[u];
                    row[t] = acc / lt[t];
                }
            }
        }

        // ---- 3. Trailing update, one panel block at a time ----
        panel_send.reserve((size_t)d.NB * d.NB);
        for (int pj = p + 1; pj < d.num_panels; ++pj) {
            const int j0 = pj * d.NB;
            const int j1 = j0 + d.panel_size(pj);
            allgather_counts(d, j0, j1, nbp, counts, displs);
            panel_send.assign(counts[d.rank], 0.0);
            {
                int off = 0;
                for (const Seg& s : d.segs) {
                    int lo = std::max(s.gstart, j0), hi = std::min(s.gstart + s.size, j1);
                    if (lo >= hi) continue;
                    int sz = hi - lo;
                    for (int kk = 0; kk < nbp; ++kk)
                        for (int g = lo; g < hi; ++g)
                            panel_send[(size_t)off + (size_t)kk * sz + (g - lo)] =
                                Ap[(size_t)(s.lstart + (g - s.gstart)) * n + k0 + kk];
                    off += nbp * sz;
                }
            }
            panel_recv.assign((size_t)nbp * (j1 - j0), 0.0);
            MPI_Allgatherv(panel_send.data(), (int)panel_send.size(), MPI_DOUBLE,
                           panel_recv.data(), counts.data(), displs.data(), MPI_DOUBLE, comm);

            // Repack rank-major segments into global row order, transposed:
            // panelT[kk][jj] for jj in [j0, j1). Wide contiguous AXPY below.
            panel_send.assign((size_t)nbp * (j1 - j0), 0.0); // reuse as panelT buffer
            double* __restrict__ panelT = panel_send.data();
            const int bw = j1 - j0;
            run_off.assign(d.P, 0);
            int c0 = j0 / d.CH, c1 = (j1 - 1) / d.CH;
            for (int c = c0; c <= c1; ++c) {
                int r = d.chunk_owner(c);
                int cs = std::max(d.chunk_start(c), j0);
                int ce = std::min(d.chunk_start(c) + d.chunk_size(c), j1);
                int csz = ce - cs;
                const double* __restrict__ cptr = panel_recv.data() + displs[r] + run_off[r];
                run_off[r] += nbp * csz;
                for (int kk = 0; kk < nbp; ++kk)
                    std::memcpy(panelT + (size_t)kk * bw + (cs - j0), cptr + (size_t)kk * csz,
                                sizeof(double) * csz);
            }
            for (const Seg& s : d.segs) {
                if (s.gstart + s.size <= j0) continue;
                for (int ii = 0; ii < s.size; ++ii) {
                    int g = s.gstart + ii;
                    if (g < j0) continue;
                    double* __restrict__ Crow = Ap + (size_t)(s.lstart + ii) * n + j0;
                    const double* __restrict__ Lrow = Ap + (size_t)(s.lstart + ii) * n + k0;
                    for (int kk = 0; kk < nbp; ++kk) {
                        const double a = Lrow[kk];
                        const double* __restrict__ trow = panelT + (size_t)kk * bw;
                        for (int jj = 0; jj < bw; ++jj) Crow[jj] -= a * trow[jj];
                    }
                }
            }
        }
    }
    return true;
}

// Distributed generation of A = B*B^T + n*I. Each rank reproduces the
// original sequential rand_r stream (seed 42), keeping only its owned
// B rows; transposed B panels are Allgatherv-ed and applied as GEMM.
void generate_distributed(std::vector<double>& A, const Dist& d, MPI_Comm comm) {
    const int n = d.n;
    std::vector<double> Brow((size_t)d.num_local * n);
    if (d.num_local > 0) {
        unsigned int seed = 42;
        for (int g = 0; g < n; ++g) {
            int c = g / d.CH;
            if (d.chunk_owner(c) == d.rank) {
                // locate local row (segments are in global order)
                int li = -1;
                for (const Seg& s : d.segs)
                    if (g >= s.gstart && g < s.gstart + s.size) { li = s.lstart + (g - s.gstart); break; }
                double* row = &Brow[(size_t)li * n];
                for (int k = 0; k < n; ++k) row[k] = (rand_r(&seed) / (double)RAND_MAX) - 0.5;
            } else {
                for (int k = 0; k < n; ++k) (void)rand_r(&seed);
            }
        }
    } else {
        // Still advance nothing: this rank needs no B rows, but must take
        // part in the collectives below.
    }
    std::fill(A.begin(), A.end(), 0.0);
    std::vector<double> send, recv;
    std::vector<int> counts, displs, run_off;
    for (int pj = 0; pj < d.num_panels; ++pj) {
        int j0 = pj * d.NB, j1 = j0 + d.panel_size(pj);
        allgather_counts(d, j0, j1, n, counts, displs);
        send.assign(counts[d.rank], 0.0);
        int off = 0;
        for (const Seg& s : d.segs) {
            int lo = std::max(s.gstart, j0), hi = std::min(s.gstart + s.size, j1);
            if (lo >= hi) continue;
            int sz = hi - lo;
            for (int k = 0; k < n; ++k)
                for (int g = lo; g < hi; ++g)
                    send[(size_t)off + (size_t)k * sz + (g - lo)] =
                        Brow[(size_t)(s.lstart + (g - s.gstart)) * n + k];
            off += n * sz;
        }
        recv.assign((size_t)n * (j1 - j0), 0.0);
        MPI_Allgatherv(send.data(), (int)send.size(), MPI_DOUBLE,
                       recv.data(), counts.data(), displs.data(), MPI_DOUBLE, comm);
        // Repack into global order Bt[k][jj], jj in [j0, j1).
        send.assign((size_t)n * (j1 - j0), 0.0);
        double* __restrict__ Bt = send.data();
        const int bw = j1 - j0;
        run_off.assign(d.P, 0);
        int c0 = j0 / d.CH, c1 = (j1 - 1) / d.CH;
        for (int c = c0; c <= c1; ++c) {
            int r = d.chunk_owner(c);
            int cs = std::max(d.chunk_start(c), j0);
            int ce = std::min(d.chunk_start(c) + d.chunk_size(c), j1);
            int csz = ce - cs;
            const double* __restrict__ cptr = recv.data() + displs[r] + run_off[r];
            run_off[r] += n * csz;
            for (int k = 0; k < n; ++k)
                std::memcpy(Bt + (size_t)k * bw + (cs - j0), cptr + (size_t)k * csz,
                            sizeof(double) * csz);
        }
        for (int li = 0; li < d.num_local; ++li) {
            if (j0 > d.local_to_global[li]) continue; // upper block, unused
            double* __restrict__ Arow = A.data() + (size_t)li * n + j0;
            const double* __restrict__ Brow_i = Brow.data() + (size_t)li * n;
            for (int k = 0; k < n; ++k) {
                const double a = Brow_i[k];
                const double* __restrict__ btrow = Bt + (size_t)k * bw;
                for (int jj = 0; jj < bw; ++jj) Arow[jj] += a * btrow[jj];
            }
        }
    }
    for (int li = 0; li < d.num_local; ++li) {
        int g = d.local_to_global[li];
        A[(size_t)li * n + g] += n;
    }
    // Entries strictly above the diagonal (whole chunks) were skipped and
    // left 0; above-diagonal entries inside a straddling chunk hold partial
    // sums. Both are unused by the factorization / lower-triangle checks.
}

// Distributed check of max |L*L^T - A_orig| over the lower triangle.
bool validate_distributed(const std::vector<double>& L, const std::vector<double>& Aorig,
                          const Dist& d, MPI_Comm comm) {
    const int n = d.n;
    std::vector<double> recon((size_t)d.num_local * n, 0.0);
    std::vector<double> send, recv;
    std::vector<int> counts, displs, run_off;
    for (int pj = 0; pj < d.num_panels; ++pj) {
        int j0 = pj * d.NB, j1 = j0 + d.panel_size(pj);
        allgather_counts(d, j0, j1, n, counts, displs);
        send.assign(counts[d.rank], 0.0);
        int off = 0;
        for (const Seg& s : d.segs) {
            int lo = std::max(s.gstart, j0), hi = std::min(s.gstart + s.size, j1);
            if (lo >= hi) continue;
            int sz = hi - lo;
            for (int k = 0; k < n; ++k)
                for (int g = lo; g < hi; ++g)
                    send[(size_t)off + (size_t)k * sz + (g - lo)] =
                        (k <= g) ? L[(size_t)(s.lstart + (g - s.gstart)) * n + k] : 0.0;
            off += n * sz;
        }
        recv.assign((size_t)n * (j1 - j0), 0.0);
        MPI_Allgatherv(send.data(), (int)send.size(), MPI_DOUBLE,
                       recv.data(), counts.data(), displs.data(), MPI_DOUBLE, comm);
        send.assign((size_t)n * (j1 - j0), 0.0); // repacked Lt[k][jj]
        double* __restrict__ Lt = send.data();
        const int bw = j1 - j0;
        run_off.assign(d.P, 0);
        int c0 = j0 / d.CH, c1 = (j1 - 1) / d.CH;
        for (int c = c0; c <= c1; ++c) {
            int r = d.chunk_owner(c);
            int cs = std::max(d.chunk_start(c), j0);
            int ce = std::min(d.chunk_start(c) + d.chunk_size(c), j1);
            int csz = ce - cs;
            const double* __restrict__ cptr = recv.data() + displs[r] + run_off[r];
            run_off[r] += n * csz;
            for (int k = 0; k < n; ++k)
                std::memcpy(Lt + (size_t)k * bw + (cs - j0), cptr + (size_t)k * csz,
                            sizeof(double) * csz);
        }
        for (int li = 0; li < d.num_local; ++li) {
            int gi = d.local_to_global[li];
            if (j0 > gi) continue;
            double* __restrict__ rrow = recon.data() + (size_t)li * n + j0;
            const double* __restrict__ Lrow = L.data() + (size_t)li * n;
            int klim = std::min(n, gi + 1);
            for (int k = 0; k < klim; ++k) {
                const double a = Lrow[k];
                const double* __restrict__ ltrow = Lt + (size_t)k * bw;
                for (int jj = 0; jj < bw; ++jj) rrow[jj] += a * ltrow[jj];
            }
        }
    }
    double local_err[2] = {0.0, 0.0};
    for (int li = 0; li < d.num_local; ++li) {
        int gi = d.local_to_global[li];
        for (int j = 0; j <= gi; ++j) {
            double orig = Aorig[(size_t)li * n + j];
            double err = std::fabs(recon[(size_t)li * n + j] - orig);
            local_err[0] = std::max(local_err[0], err);
            local_err[1] = std::max(local_err[1], err / (std::fabs(orig) + 1e-10));
        }
    }
    double errs[2] = {0.0, 0.0};
    MPI_Allreduce(local_err, errs, 2, MPI_DOUBLE, MPI_MAX, comm);
    if (d.rank == 0) {
        printf("Max absolute error: %.10e\n", errs[0]);
        printf("Max relative error: %.10e\n", errs[1]);
    }
    if (errs[1] > 1e-6) {
        if (d.rank == 0) printf("Validation failed: relative error too large\n");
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

} // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, P = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    size_t n_sz = 512;
    bool validate = false;
    bool printResults = false;
    int parse_err = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            n_sz = (size_t)atoi(argv[++i]);
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            printResults = true;
        } else if (strcmp(argv[i], "-h") == 0) {
            if (rank == 0) printUsage(argv[0]);
            MPI_Finalize();
            return 0;
        } else {
            if (rank == 0) { printf("Unknown option: %s\n", argv[i]); printUsage(argv[0]); }
            parse_err = 1;
        }
    }
    if (parse_err) { MPI_Finalize(); return 1; }
    if (n_sz == 0) n_sz = 1;
    const int n = (int)n_sz;

    if (rank == 0) {
        printf("Cholesky Decomposition Benchmark\n");
        printf("Matrix size: %d x %d\n", n, n);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        fflush(stdout);
    }

    Dist d = make_dist(n, P, rank);
    std::vector<double> A((size_t)d.num_local * n);
    if (rank == 0) { printf("Generating positive definite matrix...\n"); fflush(stdout); }
    generate_distributed(A, d, MPI_COMM_WORLD);

    std::vector<double> A_orig;
    if (validate) A_orig = A;

    if (rank == 0) { printf("Computing Cholesky decomposition...\n"); fflush(stdout); }
    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    bool success = cholesky_distributed(A, d, MPI_COMM_WORLD);
    double end = MPI_Wtime();
    MPI_Barrier(MPI_COMM_WORLD);
    if (!success) {
        if (rank == 0) printf("Cholesky decomposition failed\n");
        MPI_Finalize();
        return 1;
    }
    double elapsed = end - start;
    MPI_Allreduce(MPI_IN_PLACE, &elapsed, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("Computation time: %ld ms\n", (long)(elapsed * 1000.0));
        double ops = (double)n * n * n / 3.0;
        double gflops = elapsed > 0.0 ? ops / elapsed / 1e9 : 0.0;
        printf("Performance: %.3f GFLOPS\n", gflops);
        fflush(stdout);
    }

    if (printResults) {
        if (rank == 0) {
            std::vector<double> full((size_t)n * n, 0.0);
            for (int r = 0; r < P; ++r) {
                std::vector<int> rows;
                for (int c = 0; c < d.num_chunks; ++c)
                    if (d.chunk_owner(c) == r)
                        for (int i = 0; i < d.chunk_size(c); ++i) rows.push_back(c * d.CH + i);
                std::vector<double> buf((size_t)rows.size() * n);
                if (r == 0) {
                    std::memcpy(buf.data(), A.data(), sizeof(double) * buf.size());
                } else {
                    MPI_Recv(buf.data(), (int)buf.size(), MPI_DOUBLE, r, 77, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                }
                for (size_t ri = 0; ri < rows.size(); ++ri) {
                    double* dst = &full[(size_t)rows[ri] * n];
                    std::memcpy(dst, &buf[ri * n], sizeof(double) * n);
                    for (int j = rows[ri] + 1; j < n; ++j) dst[j] = 0.0;
                }
            }
            print_results(full, "CholeskyL");
        } else {
            MPI_Send(A.data(), (int)A.size(), MPI_DOUBLE, 0, 77, MPI_COMM_WORLD);
        }
        MPI_Barrier(MPI_COMM_WORLD);
    }

    if (validate) {
        if (rank == 0) { printf("Validating result...\n"); fflush(stdout); }
        bool valid = validate_distributed(A, A_orig, d, MPI_COMM_WORLD);
        if (rank == 0) printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
        MPI_Finalize();
        return valid ? 0 : 1;
    }

    MPI_Finalize();
    return 0;
}
