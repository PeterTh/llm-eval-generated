#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <mpi.h>

#include "../common/results_output.hpp"

// MPI-parallel blocked right-looking Cholesky decomposition.
//
// Distribution: 1-D block-cyclic-by-row (row r owned by rank r % P).
// Row-cyclic ownership gives near-perfect load balance for the trailing
// updates at any block size and removes the triangular-work imbalance of
// contiguous row partitions.  Each rank stores its owned rows densely
// (m_local x n, row-major), so panel segments are contiguous.
//
// Algorithm (per panel step kb, width NB):
//   1. Gather the NB x NB diagonal block (MPI_Allgatherv) and factor it
//      redundantly on every rank (NB^3/3 is tiny vs. the trailing work).
//   2. Triangular-solve (TRSM) the owned rows of the panel locally using
//      the factored diagonal block -- no extra communication.
//   3. Allgatherv the solved panel column block to every rank, reorder to
//      global row order, and transpose each panel block (P_j^T contiguous).
//   4. Trailing update of owned rows: A_ij -= P_i * P_j^T, which is a set
//      of rank-NB updates with unit-stride FMA in the innermost loop.
//
// Communication per rank is O(n^2) elements total (one panel per step),
// O(n^3/P) local flops, and O(n/P + panel) memory per rank.  Generation
// (A = B*B^T + nI, identical values to the sequential code) and validation
// are likewise distributed; -r results are streamed to rank 0 in the
// original row-major order so the printed statistics/hash are unchanged
// in form.

namespace {

// Smallest global row >= start owned by rank r (owner = row % P).
inline size_t first_ge(size_t start, int r, int P) {
    const size_t rem = start % static_cast<size_t>(P);
    const size_t delta =
        (static_cast<size_t>(r) + static_cast<size_t>(P) - rem) %
        static_cast<size_t>(P);
    return start + delta;
}

// Number of rows in [lo, hi) owned by rank r.
inline size_t count_rows(size_t lo, size_t hi, int r, int P) {
    const size_t f = first_ge(lo, r, P);
    if (f >= hi) return 0;
    return 1 + (hi - 1 - f) / static_cast<size_t>(P);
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
    int P = 1, rank = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    const bool isRoot = (rank == 0);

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
            if (isRoot) printUsage(argv[0]);
            MPI_Finalize();
            return 0;
        } else {
            if (isRoot) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 1;
        }
    }

    if (isRoot) {
        printf("Cholesky Decomposition Benchmark\n");
        printf("Matrix size: %zu x %zu\n", n, n);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    if (n == 0) {
        if (isRoot) {
            printf("Computation time: 0 ms\n");
            printf("Performance: 0.000 GFLOPS\n");
            if (printResults) {
                print_results(std::vector<double>{}, "CholeskyL");
            }
            if (validate) printf("Validation: PASSED\n");
        }
        MPI_Finalize();
        return 0;
    }

    // Panel width.
    const size_t NB = (n < 128) ? n : (n < 1024 ? 64 : 128);
    const size_t nb = (n + NB - 1) / NB;

    // This rank's rows: rank, rank+P, rank+2P, ...
    const size_t m = count_rows(0, n, rank, P);
    auto global_row = [&](size_t local) -> size_t {
        return local * static_cast<size_t>(P) + static_cast<size_t>(rank);
    };

    std::vector<int> counts(P), displs(P);

    auto fill_counts = [&](size_t lo, size_t hi, size_t width,
                           std::vector<int>& cnts, std::vector<int>& dspls) {
        size_t running = 0;
        for (int r = 0; r < P; ++r) {
            const size_t c = count_rows(lo, hi, r, P) * width;
            cnts[r] = static_cast<int>(c);
            dspls[r] = static_cast<int>(running);
            running += c;
        }
        return running;  // total elements
    };

    // ------------------------------------------------------------------
    // Generate A = B*B^T + nI, rows distributed identically to the
    // sequential code (same rand_r sequence, same summation order per
    // element).
    // ------------------------------------------------------------------
    if (isRoot) printf("Generating positive definite matrix...\n");

    std::vector<double> B(static_cast<size_t>(m) * n);
    {
        unsigned int seed = 42;
        for (size_t i = 0; i < n; ++i) {
            const bool owned = (static_cast<int>(i % static_cast<size_t>(P)) == rank);
            double* brow = owned ? &B[(i / static_cast<size_t>(P)) * n] : nullptr;
            for (size_t k = 0; k < n; ++k) {
                const double v = (rand_r(&seed) / (double)RAND_MAX) - 0.5;
                if (owned) brow[k] = v;
            }
        }
    }

    std::vector<double> A(static_cast<size_t>(m) * n, 0.0);
    {
        std::vector<double> sendbuf(m * n);  // reused below at smaller sizes
        std::vector<double> recvbuf;
        std::vector<size_t> srcOff;
        for (size_t pb = 0; pb < nb; ++pb) {
            const size_t lo = pb * NB;
            const size_t hi = std::min(n, lo + NB);
            const size_t hb = hi - lo;
            recvbuf.assign(hb * n, 0.0);
            const size_t total = fill_counts(lo, hi, n, counts, displs);

            // Pack this rank's B rows in the panel, in global order.
            size_t packed = 0;
            for (size_t gr = first_ge(lo, rank, P); gr < hi;
                 gr += static_cast<size_t>(P)) {
                const size_t l = gr / static_cast<size_t>(P);
                memcpy(&sendbuf[packed * n], &B[l * n], n * sizeof(double));
                ++packed;
            }
            MPI_Allgatherv(sendbuf.data(), static_cast<int>(packed * n),
                           MPI_DOUBLE, recvbuf.data(), counts.data(),
                           displs.data(), MPI_DOUBLE, MPI_COMM_WORLD);
            (void)total;

            // Source row offsets (in elements) for panel rows lo..hi-1.
            srcOff.assign(hb, 0);
            for (size_t gj = lo; gj < hi; ++gj) {
                const int owner = static_cast<int>(gj % static_cast<size_t>(P));
                const size_t f = first_ge(lo, owner, P);
                const size_t pos = (gj - f) / static_cast<size_t>(P);
                srcOff[gj - lo] =
                    (static_cast<size_t>(displs[owner]) / n + pos) * n;
            }

            // Transpose panel (hb x n -> n x hb) and use AXPY form:
            // for each k, a contiguous vector update over panel columns.
            // Per-element accumulation still proceeds in increasing k.
            std::vector<double> panelTbuf(n * hb);
            for (size_t jj = 0; jj < hb; ++jj) {
                const double* __restrict__ src = &recvbuf[srcOff[jj]];
                for (size_t k = 0; k < n; ++k) panelTbuf[k * hb + jj] = src[k];
            }
            for (size_t l = 0; l < m; ++l) {
                const double* __restrict__ brow = &B[l * n];
                double* __restrict__ arow = &A[l * n + lo];
                for (size_t k = 0; k < n; ++k) {
                    const double a = brow[k];
                    const double* __restrict__ bt = &panelTbuf[k * hb];
                    for (size_t jj = 0; jj < hb; ++jj) arow[jj] += a * bt[jj];
                }
            }
        }
        for (size_t l = 0; l < m; ++l) {
            const size_t gr = global_row(l);
            A[l * n + gr] += static_cast<double>(n);
        }
    }
    B.clear();
    B.shrink_to_fit();

    std::vector<double> A_orig;
    if (validate) A_orig = A;

    // ------------------------------------------------------------------
    // Blocked right-looking Cholesky decomposition (timed region).
    // ------------------------------------------------------------------
    if (isRoot) printf("Computing Cholesky decomposition...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    const auto start = std::chrono::high_resolution_clock::now();

    bool failed = false;
    size_t badIndex = 0;

    {
        std::vector<double> panelSend(m * NB);
        std::vector<double> panelRecv(n * NB);
        std::vector<double> panelGlobal(n * NB);
        std::vector<double> panelT(n * NB);
        std::vector<double> diagSend(NB * NB);
        std::vector<double> diagRecv(NB * NB);
        std::vector<double> diagL(NB * NB);
        std::vector<size_t> rowSrc;  // per global row in panel: recv offset (rows)

        for (size_t kb = 0; kb < nb && !failed; ++kb) {
            const size_t k0 = kb * NB;
            const size_t kbw = std::min(NB, n - k0);
            const size_t kend = k0 + kbw;

            // --- Gather diagonal block and factor redundantly. ---
            {
                size_t packed = 0;
                for (size_t gr = first_ge(k0, rank, P); gr < kend;
                     gr += static_cast<size_t>(P)) {
                    const size_t l = gr / static_cast<size_t>(P);
                    memcpy(&diagSend[packed * kbw], &A[l * n + k0],
                           kbw * sizeof(double));
                    ++packed;
                }
                fill_counts(k0, kend, kbw, counts, displs);
                MPI_Allgatherv(diagSend.data(),
                               static_cast<int>(packed * kbw), MPI_DOUBLE,
                               diagRecv.data(), counts.data(), displs.data(),
                               MPI_DOUBLE, MPI_COMM_WORLD);
                // Reorder rank-major -> global row order.
                for (size_t gr = k0; gr < kend; ++gr) {
                    const int owner =
                        static_cast<int>(gr % static_cast<size_t>(P));
                    const size_t f = first_ge(k0, owner, P);
                    const size_t pos = (gr - f) / static_cast<size_t>(P);
                    const size_t srcRow =
                        static_cast<size_t>(displs[owner]) / kbw + pos;
                    memcpy(&diagL[(gr - k0) * kbw], &diagRecv[srcRow * kbw],
                           kbw * sizeof(double));
                }
                // Factor diagL (lower Cholesky, in place).
                for (size_t i = 0; i < kbw && !failed; ++i) {
                    double* __restrict__ rowi = &diagL[i * kbw];
                    for (size_t j = 0; j <= i; ++j) {
                        const double* __restrict__ rowj = &diagL[j * kbw];
                        double sum = 0.0;
                        for (size_t t = 0; t < j; ++t) sum += rowi[t] * rowj[t];
                        if (i == j) {
                            const double val = rowi[j] - sum;
                            if (val <= 0.0) {
                                failed = true;
                                badIndex = k0 + j;
                                break;
                            }
                            rowi[j] = sqrt(val);
                        } else {
                            rowi[j] = (rowi[j] - sum) / rowj[j];
                        }
                    }
                    for (size_t j = i + 1; j < kbw; ++j) rowi[j] = 0.0;
                }
                if (failed) break;
                // Write factored diagonal block back to owned rows.
                for (size_t gr = first_ge(k0, rank, P); gr < kend;
                     gr += static_cast<size_t>(P)) {
                    const size_t l = gr / static_cast<size_t>(P);
                    memcpy(&A[l * n + k0], &diagL[(gr - k0) * kbw],
                           kbw * sizeof(double));
                }
            }

            // --- TRSM: solve owned panel rows below the diagonal block.
            // X * L^T = A  =>  X[r][c] = (A[r][c] - sum_{t<c} X[r][t]L[c][t]) / L[c][c]
            for (size_t l = 0; l < m; ++l) {
                const size_t gr = global_row(l);
                if (gr < kend) continue;
                double* __restrict__ xrow = &A[l * n + k0];
                for (size_t c = 0; c < kbw; ++c) {
                    const double* __restrict__ lrow = &diagL[c * kbw];
                    double sum = 0.0;
                    for (size_t t = 0; t < c; ++t) sum += xrow[t] * lrow[t];
                    xrow[c] = (xrow[c] - sum) / lrow[c];
                }
            }

            // --- Allgatherv the solved panel, reorder to global rows. ---
            const size_t h = n - k0;
            {
                size_t packed = 0;
                for (size_t gr = first_ge(k0, rank, P); gr < n;
                     gr += static_cast<size_t>(P)) {
                    const size_t l = gr / static_cast<size_t>(P);
                    memcpy(&panelSend[packed * kbw], &A[l * n + k0],
                           kbw * sizeof(double));
                    ++packed;
                }
                fill_counts(k0, n, kbw, counts, displs);
                MPI_Allgatherv(panelSend.data(),
                               static_cast<int>(packed * kbw), MPI_DOUBLE,
                               panelRecv.data(), counts.data(), displs.data(),
                               MPI_DOUBLE, MPI_COMM_WORLD);

                rowSrc.assign(h, 0);
                for (size_t gr = k0; gr < n; ++gr) {
                    const int owner =
                        static_cast<int>(gr % static_cast<size_t>(P));
                    const size_t f = first_ge(k0, owner, P);
                    const size_t pos = (gr - f) / static_cast<size_t>(P);
                    rowSrc[gr - k0] =
                        static_cast<size_t>(displs[owner]) / kbw + pos;
                }
                for (size_t r = 0; r < h; ++r) {
                    memcpy(&panelGlobal[r * kbw],
                           &panelRecv[rowSrc[r] * kbw],
                           kbw * sizeof(double));
                }
                // Transpose each trailing panel block into panelT (same
                // offsets), so P_j^T rows are contiguous for the update.
                for (size_t bj = kb + 1; bj < nb; ++bj) {
                    const size_t bj0 = bj * NB;
                    const size_t bjh = std::min(NB, n - bj0);
                    const size_t base = (bj0 - k0) * kbw;
                    for (size_t jj = 0; jj < bjh; ++jj) {
                        const double* __restrict__ src =
                            &panelGlobal[base + jj * kbw];
                        for (size_t kk = 0; kk < kbw; ++kk)
                            panelT[base + kk * bjh + jj] = src[kk];
                    }
                }
            }

            // --- Trailing update of owned rows. ---
            for (size_t l = 0; l < m; ++l) {
                const size_t gr = global_row(l);
                if (gr < kend) continue;
                const size_t bi = gr / NB;
                const double* __restrict__ prow_i =
                    &panelGlobal[(gr - k0) * kbw];
                double* __restrict__ arow = &A[l * n];
                for (size_t bj = kb + 1; bj <= bi; ++bj) {
                    const size_t bj0 = bj * NB;
                    const size_t bjh = std::min(NB, n - bj0);
                    const size_t base = (bj0 - k0) * kbw;
                    const double* __restrict__ pjT = &panelT[base];
                    double* __restrict__ crow = arow + bj0;
                    for (size_t kk = 0; kk < kbw; ++kk) {
                        const double a = prow_i[kk];
                        const double* __restrict__ prow = pjT + kk * bjh;
                        for (size_t jj = 0; jj < bjh; ++jj)
                            crow[jj] -= a * prow[jj];
                    }
                }
            }
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);

    if (failed) {
        if (isRoot) {
            printf("Error: Matrix is not positive definite at diagonal element %zu\n",
                   badIndex);
            printf("Cholesky decomposition failed\n");
        }
        MPI_Finalize();
        return 1;
    }

    // Zero the upper triangle of owned rows.
    for (size_t l = 0; l < m; ++l) {
        const size_t gr = global_row(l);
        double* arow = &A[l * n];
        for (size_t c = gr + 1; c < n; ++c) arow[c] = 0.0;
    }

    const auto end = std::chrono::high_resolution_clock::now();
    const double localSecs =
        std::chrono::duration_cast<std::chrono::duration<double>>(end - start)
            .count();
    double secs = 0.0;
    MPI_Reduce(&localSecs, &secs, 1, MPI_DOUBLE, MPI_MAX, 0,
               MPI_COMM_WORLD);

    if (isRoot) {
        const long long ms = std::llround(secs * 1000.0);
        printf("Computation time: %lld ms\n", ms);
        const double ops = static_cast<double>(n) * n * n / 3.0;
        const double gflops = secs > 0.0 ? ops / secs / 1e9 : 0.0;
        printf("Performance: %.3f GFLOPS\n", gflops);
    }

    // ------------------------------------------------------------------
    // Print results for external validation (streamed in original order).
    // ------------------------------------------------------------------
    if (printResults) {
        const size_t N = n * n;
        const size_t sampleIdx[5] = {0, N / 4, N / 2, 3 * N / 4, N - 1};
        double samples[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
        double sum = 0.0, kahanC = 0.0;
        double minVal = 0.0, maxVal = 0.0;
        bool first = true;
        hash h;

        const size_t CH = 128;
        std::vector<double> sendbuf(CH * n);
        std::vector<double> recvbuf(isRoot ? CH * n : 0);
        std::vector<int> gcounts(P), gdispls(P);
        for (size_t cs = 0; cs < n; cs += CH) {
            const size_t ce = std::min(n, cs + CH);
            size_t packed = 0;
            for (size_t gr = first_ge(cs, rank, P); gr < ce;
                 gr += static_cast<size_t>(P)) {
                const size_t l = gr / static_cast<size_t>(P);
                memcpy(&sendbuf[packed * n], &A[l * n], n * sizeof(double));
                ++packed;
            }
            size_t running = 0;
            for (int r = 0; r < P; ++r) {
                const size_t c = count_rows(cs, ce, r, P) * n;
                gcounts[r] = static_cast<int>(c);
                gdispls[r] = static_cast<int>(running);
                running += c;
            }
            MPI_Gatherv(sendbuf.data(), static_cast<int>(packed * n),
                        MPI_DOUBLE, isRoot ? recvbuf.data() : nullptr,
                        gcounts.data(), gdispls.data(), MPI_DOUBLE, 0,
                        MPI_COMM_WORLD);
            if (isRoot) {
                for (size_t gr = cs; gr < ce; ++gr) {
                    const int owner =
                        static_cast<int>(gr % static_cast<size_t>(P));
                    const size_t f = first_ge(cs, owner, P);
                    const size_t pos = (gr - f) / static_cast<size_t>(P);
                    const size_t srcRow =
                        static_cast<size_t>(gdispls[owner]) / n + pos;
                    const double* row = &recvbuf[srcRow * n];
                    const size_t flatBase = gr * n;
                    for (size_t c = 0; c < n; ++c) {
                        const double v = row[c];
                        const double y = v - kahanC;
                        const double t = sum + y;
                        kahanC = (t - sum) - y;
                        sum = t;
                        if (first) {
                            minVal = maxVal = v;
                            first = false;
                        } else {
                            minVal = std::min(minVal, v);
                            maxVal = std::max(maxVal, v);
                        }
                        h.add(v);
                        const size_t flat = flatBase + c;
                        for (int s = 0; s < 5; ++s)
                            if (flat == sampleIdx[s]) samples[s] = v;
                    }
                }
            }
        }
        if (isRoot) {
            printf("=== RESULTS ===\n");
            printf("Name: %s\n", "CholeskyL");
            printf("Elements: %zu\n", N);
            printf("Sum: %.17e\n", sum);
            printf("Min: %.17e\n", minVal);
            printf("Max: %.17e\n", maxVal);
            for (int s = 0; s < 5; ++s)
                printf("Sample[%zu]: %.17e\n", sampleIdx[s], samples[s]);
            printf("Hash: %016" PRIx64 "\n", h.get());
            printf("=== END RESULTS ===\n");
        }
    }

    // ------------------------------------------------------------------
    // Validation: max error of L*L^T vs. the original matrix.
    // ------------------------------------------------------------------
    if (validate) {
        double localAbs = 0.0, localRel = 0.0;
        std::vector<double> sendbuf(m * n);
        std::vector<double> recvbuf;
        std::vector<size_t> srcOff;
        for (size_t pb = 0; pb < nb; ++pb) {
            const size_t lo = pb * NB;
            const size_t hi = std::min(n, lo + NB);
            const size_t hb = hi - lo;
            recvbuf.assign(hb * n, 0.0);
            fill_counts(lo, hi, n, counts, displs);
            size_t packed = 0;
            for (size_t gr = first_ge(lo, rank, P); gr < hi;
                 gr += static_cast<size_t>(P)) {
                const size_t l = gr / static_cast<size_t>(P);
                memcpy(&sendbuf[packed * n], &A[l * n], n * sizeof(double));
                ++packed;
            }
            MPI_Allgatherv(sendbuf.data(), static_cast<int>(packed * n),
                           MPI_DOUBLE, recvbuf.data(), counts.data(),
                           displs.data(), MPI_DOUBLE, MPI_COMM_WORLD);
            srcOff.assign(hb, 0);
            for (size_t gj = lo; gj < hi; ++gj) {
                const int owner =
                    static_cast<int>(gj % static_cast<size_t>(P));
                const size_t f = first_ge(lo, owner, P);
                const size_t pos = (gj - f) / static_cast<size_t>(P);
                srcOff[gj - lo] =
                    (static_cast<size_t>(displs[owner]) / n + pos) * n;
            }
            // Transpose panel to n x hb; reconstruct via AXPY over k
            // (terms with k > row are zero in L and are skipped).
            std::vector<double> panelTbuf(n * hb);
            for (size_t jj = 0; jj < hb; ++jj) {
                const double* __restrict__ src = &recvbuf[srcOff[jj]];
                for (size_t k = 0; k < n; ++k) panelTbuf[k * hb + jj] = src[k];
            }
            std::vector<double> recon(hb);
            for (size_t l = 0; l < m; ++l) {
                const double* __restrict__ lrow = &A[l * n];
                const double* __restrict__ orow = &A_orig[l * n];
                std::fill(recon.begin(), recon.end(), 0.0);
                const size_t klim = global_row(l) + 1;
                for (size_t k = 0; k < klim; ++k) {
                    const double a = lrow[k];
                    if (a == 0.0) continue;
                    const double* __restrict__ bt = &panelTbuf[k * hb];
                    for (size_t jj = 0; jj < hb; ++jj) recon[jj] += a * bt[jj];
                }
                for (size_t jj = 0; jj < hb; ++jj) {
                    const double orig = orow[lo + jj];
                    const double err = fabs(recon[jj] - orig);
                    localAbs = std::max(localAbs, err);
                    localRel = std::max(localRel, err / (fabs(orig) + 1e-10));
                }
            }
        }
        double maxAbs = 0.0, maxRel = 0.0;
        MPI_Allreduce(&localAbs, &maxAbs, 1, MPI_DOUBLE, MPI_MAX,
                      MPI_COMM_WORLD);
        MPI_Allreduce(&localRel, &maxRel, 1, MPI_DOUBLE, MPI_MAX,
                      MPI_COMM_WORLD);
        if (isRoot) {
            printf("Validating result...\n");
            printf("Max absolute error: %.10e\n", maxAbs);
            printf("Max relative error: %.10e\n", maxRel);
            if (maxRel > 1e-6) {
                printf("Validation failed: relative error too large\n");
                printf("Validation: FAILED\n");
                MPI_Finalize();
                return 1;
            }
            printf("Validation: PASSED\n");
        }
    }

    MPI_Finalize();
    return 0;
}
