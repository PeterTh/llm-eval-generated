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
#define MATMUL_HAVE_AVX2_FMA 1
#endif

#include "../common/results_output.hpp"

// Generate pseudo-random values for matrix initialization
constexpr double getPseudoRndValue(const size_t N, const size_t i, const size_t j) noexcept {
    return (((i + 1) * (i + j + 1) * 1299709) % (N * N)) / static_cast<double>(N * N);
}

// Local kernel: C_local(hi x wj) += A_panel(hi x kw) * B_panel(kw x wj).
// Cache-blocked with a register-blocked micro-kernel: a MR x NR tile of
// C is held in registers while sweeping k, so C is loaded/stored once
// per panel rather than once per k.  Accumulation into each C element
// still proceeds in strictly increasing k order, exactly as in the
// original ijk loop, so results are equivalent to the serial code.
// Leftover rows/columns use a simple ikj loop.
void accumulateRegion(const double* __restrict__ A, const double* __restrict__ B,
                      double* __restrict__ C, const size_t kw, const size_t wj,
                      const size_t iBegin, const size_t iEnd,
                      const size_t jBegin, const size_t jEnd) {
    const size_t jw = jEnd - jBegin;
    for (size_t k = 0; k < kw; ++k) {
        const double* __restrict__ brow = B + k * wj + jBegin;
        for (size_t i = iBegin; i < iEnd; ++i) {
            const double a = A[i * kw + k];
            double* __restrict__ crow = C + i * wj + jBegin;
            for (size_t j = 0; j < jw; ++j) {
                crow[j] += a * brow[j];
            }
        }
    }
}

void localMultiply(const double* __restrict__ A, const double* __restrict__ B,
                   double* __restrict__ C, const size_t hi, const size_t kw,
                   const size_t wj) {
    constexpr size_t MR = 4;   // micro-tile rows
    constexpr size_t NR = 8;  // micro-tile cols (2 AVX2 vectors)
    constexpr size_t IB = 64;  // cache block rows
    constexpr size_t JB = 64;  // cache block cols

    const size_t iMain = hi - (hi % MR);
    const size_t jMain = wj - (wj % NR);

#if defined(MATMUL_HAVE_AVX2_FMA)
    // Register-blocked AVX2/FMA micro-kernel (4x8 tile): 8 accumulator
    // registers hide FMA latency; each accumulator still adds products
    // in increasing k order with a fused multiply-add per element.
    for (size_t i0 = 0; i0 < iMain; i0 += IB) {
        const size_t i1 = std::min(iMain, i0 + IB);
        for (size_t j0 = 0; j0 < jMain; j0 += JB) {
            const size_t j1 = std::min(jMain, j0 + JB);
            for (size_t ii = i0; ii < i1; ii += MR) {
                for (size_t jj = j0; jj < j1; jj += NR) {
                    __m256d acc0[MR], acc1[MR];
                    for (size_t r = 0; r < MR; ++r) {
                        const double* crow = C + (ii + r) * wj + jj;
                        acc0[r] = _mm256_loadu_pd(crow);
                        acc1[r] = _mm256_loadu_pd(crow + 4);
                    }
                    for (size_t k = 0; k < kw; ++k) {
                        const double* brow = B + k * wj + jj;
                        const __m256d b0 = _mm256_loadu_pd(brow);
                        const __m256d b1 = _mm256_loadu_pd(brow + 4);
#pragma GCC unroll 4
                        for (size_t r = 0; r < MR; ++r) {
                            const __m256d a = _mm256_set1_pd(A[(ii + r) * kw + k]);
                            acc0[r] = _mm256_fmadd_pd(a, b0, acc0[r]);
                            acc1[r] = _mm256_fmadd_pd(a, b1, acc1[r]);
                        }
                    }
                    for (size_t r = 0; r < MR; ++r) {
                        double* crow = C + (ii + r) * wj + jj;
                        _mm256_storeu_pd(crow, acc0[r]);
                        _mm256_storeu_pd(crow + 4, acc1[r]);
                    }
                }
            }
        }
    }
#else
    for (size_t i0 = 0; i0 < iMain; i0 += IB) {
        const size_t i1 = std::min(iMain, i0 + IB);
        for (size_t j0 = 0; j0 < jMain; j0 += JB) {
            const size_t j1 = std::min(jMain, j0 + JB);
            for (size_t ii = i0; ii < i1; ii += MR) {
                for (size_t jj = j0; jj < j1; jj += NR) {
                    double acc[MR][NR];
                    for (size_t r = 0; r < MR; ++r) {
                        double* __restrict__ crow = C + (ii + r) * wj + jj;
                        for (size_t c = 0; c < NR; ++c) acc[r][c] = crow[c];
                    }
                    for (size_t k = 0; k < kw; ++k) {
                        const double* __restrict__ brow = B + k * wj + jj;
                        double bvec[NR];
                        for (size_t c = 0; c < NR; ++c) bvec[c] = brow[c];
#pragma GCC unroll 4
                        for (size_t r = 0; r < MR; ++r) {
                            const double a = A[(ii + r) * kw + k];
#pragma GCC unroll 8
                            for (size_t c = 0; c < NR; ++c) {
                                acc[r][c] += a * bvec[c];
                            }
                        }
                    }
                    for (size_t r = 0; r < MR; ++r) {
                        double* __restrict__ crow = C + (ii + r) * wj + jj;
                        for (size_t c = 0; c < NR; ++c) crow[c] = acc[r][c];
                    }
                }
            }
        }
    }

#endif

    // Leftover columns (all rows) and leftover rows (main columns).
    if (jMain < wj) accumulateRegion(A, B, C, kw, wj, 0, hi, jMain, wj);
    if (iMain < hi) accumulateRegion(A, B, C, kw, wj, iMain, hi, 0, jMain);
}

// Validation on rank 0 against the full C, regenerating A/B entries on
// the fly with the same deterministic formula used for initialization.
bool validateResult(const std::vector<double>& C, const size_t N) {
    constexpr size_t checkPoints[] = {0, 1, 2, 3, 4};

    for (size_t pi = 0; pi < 5; ++pi) {
        for (size_t pj = 0; pj < 5; ++pj) {
            const size_t i = checkPoints[pi] % N;
            const size_t j = checkPoints[pj] % N;

            double expected = 0.0;
            for (size_t k = 0; k < N; ++k) {
                expected += getPseudoRndValue(N, i, k) * getPseudoRndValue(N, k, j);
            }

            const double actual = C[i * N + j];
            const double relError = std::abs((actual - expected) / (expected + 1e-10));

            if (relError > 1e-6) {
                printf("Validation failed at (%zu, %zu): expected %.10f, got %.10f (error: %.10e)\n",
                       i, j, expected, actual, relError);
                return false;
            }
        }
    }

    return true;
}

void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -n <num>     Matrix size N (computes NxN * NxN) (default: 512)\n");
    printf("  -v           Enable validation\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0, nprocs = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
    const bool isRoot = (rank == 0);

    size_t N = 512;
    bool validate = false;
    bool printResults = false;

    // Parse command line arguments (identical on every rank)
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            N = atoi(argv[++i]);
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

    if (N == 0) {
        if (isRoot) printf("Matrix size must be positive\n");
        MPI_Finalize();
        return 1;
    }

    // 2-D SUMMA decomposition over a near-square process grid pr x pc.
    // Per-rank communication is O(N^2/sqrt(P)) instead of the O(N^2) of a
    // 1-D strip decomposition, and per-rank memory is O(N^2/P + N^2/P).
    int pr = 1;
    for (int d = static_cast<int>(std::sqrt(static_cast<double>(nprocs))); d >= 1; --d) {
        if (nprocs % d == 0) { pr = d; break; }
    }
    const int pc = nprocs / pr;
    const int dims[2] = {pr, pc};

    MPI_Comm cartComm;
    const int periods[2] = {0, 0};
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &cartComm);
    int coords[2] = {0, 0};
    MPI_Cart_coords(cartComm, rank, 2, coords);
    MPI_Comm rowComm, colComm;
    {
        const int remainRow[2] = {0, 1};
        const int remainCol[2] = {1, 0};
        MPI_Cart_sub(cartComm, remainRow, &rowComm);
        MPI_Cart_sub(cartComm, remainCol, &colComm);
    }
    const int prow = coords[0];
    const int pcol = coords[1];

    // Contiguous, near-equal partition of rows/cols over the grid.
    auto blockRange = [](size_t N_, int parts, int idx, size_t& begin, size_t& end) {
        const size_t base = N_ / static_cast<size_t>(parts);
        const size_t rem = N_ % static_cast<size_t>(parts);
        const size_t extra = (static_cast<size_t>(idx) < rem) ? 1 : 0;
        begin = static_cast<size_t>(idx) * base + std::min<size_t>(static_cast<size_t>(idx), rem);
        end = begin + base + extra;
    };

    size_t i0 = 0, i1 = 0, j0 = 0, j1 = 0;
    blockRange(N, pr, prow, i0, i1);
    blockRange(N, pc, pcol, j0, j1);
    const size_t hi = i1 - i0;  // local C / A-panel height
    const size_t wj = j1 - j0;  // local C / B-panel width

    if (isRoot) {
        printf("Matrix Multiplication Benchmark\n");
        printf("Matrix size: %zu x %zu\n", N, N);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("MPI processes: %d (grid %dx%d)\n", nprocs, pr, pc);
        printf("Initializing matrices...\n");
    }
    fflush(stdout);

    // Panel width along k.  Panels are the per-step broadcast buffers.
    const size_t KB = 128;
    const size_t nSteps = (N + KB - 1) / KB;

    // Panel-major packed strips, doubling as broadcast receive buffers:
    //   A_pack[step][local i][local k]  (hi x N total)
    //   B_pack[step][local k][local j]  (N x wj total)
    // Only the root column of each process row generates its A panels and
    // only the root row of each process column generates its B panels,
    // using the exact initialization formula of the serial code.  Every
    // rank allocates the full strip as its receive buffer; segments are
    // filled in place by MPI_Bcast during the timed computation.
    std::vector<double> Apack(std::max<size_t>(hi * N, 1));
    std::vector<double> Bpack(std::max<size_t>(N * wj, 1));

    if (pcol == 0) {
        for (size_t step = 0; step < nSteps; ++step) {
            const size_t k0 = step * KB;
            const size_t kw = std::min(KB, N - k0);
            double* panel = Apack.data() + step * hi * KB;
            for (size_t ii = 0; ii < hi; ++ii) {
                const size_t gi = i0 + ii;
                double* row = panel + ii * kw;
                for (size_t kk = 0; kk < kw; ++kk) {
                    row[kk] = getPseudoRndValue(N, gi, k0 + kk);
                }
            }
        }
    }
    if (prow == 0) {
        for (size_t step = 0; step < nSteps; ++step) {
            const size_t k0 = step * KB;
            const size_t kw = std::min(KB, N - k0);
            double* panel = Bpack.data() + step * KB * wj;
            for (size_t kk = 0; kk < kw; ++kk) {
                const size_t gk = k0 + kk;
                double* row = panel + kk * wj;
                for (size_t jj = 0; jj < wj; ++jj) {
                    row[jj] = getPseudoRndValue(N, gk, j0 + jj);
                }
            }
        }
    }

    std::vector<double> C_local(std::max<size_t>(hi * wj, 1), 0.0);

    if (isRoot) printf("Computing matrix multiplication...\n");
    fflush(stdout);

    MPI_Barrier(MPI_COMM_WORLD);
    const double tStart = MPI_Wtime();

    // SUMMA: for each k-panel, broadcast the A panel along the process
    // row and the B panel along the process column (rank 0 of each
    // subcommunicator holds the packed panel), then accumulate locally.
    // k-panels are processed in increasing order.
    for (size_t step = 0; step < nSteps; ++step) {
        const size_t k0 = step * KB;
        const size_t kw = std::min(KB, N - k0);

        double* Apanel = Apack.data() + step * hi * KB;
        double* Bpanel = Bpack.data() + step * KB * wj;

        MPI_Bcast(Apanel, static_cast<int>(hi * kw), MPI_DOUBLE, 0, rowComm);
        MPI_Bcast(Bpanel, static_cast<int>(kw * wj), MPI_DOUBLE, 0, colComm);

        if (hi > 0 && wj > 0 && kw > 0) {
            localMultiply(Apanel, Bpanel, C_local.data(), hi, kw, wj);
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    const double tEnd = MPI_Wtime();
    const double elapsed = tEnd - tStart;

    int exitCode = 0;

    if (isRoot) {
        const long ms = static_cast<long>(elapsed * 1000.0);
        printf("Computation time: %ld ms\n", ms);
        double gflops = (elapsed > 0.0)
            ? (2.0 * static_cast<double>(N) * static_cast<double>(N) * static_cast<double>(N)) / elapsed / 1e9
            : 0.0;
        printf("Performance: %.3f GFLOPS\n", gflops);
    }

    // Gather full C on rank 0 only when needed for printing/validation.
    std::vector<double> Cfull;
    if (printResults || validate) {
        // Variable counts per rank, in rank order.
        std::vector<int> counts(nprocs), displs(nprocs);
        std::vector<size_t> begins(nprocs), heights(nprocs), colBegins(nprocs), widths(nprocs);
        for (int r = 0; r < nprocs; ++r) {
            int crd[2] = {0, 0};
            MPI_Cart_coords(cartComm, r, 2, crd);
            size_t bi0, bi1, bj0, bj1;
            blockRange(N, pr, crd[0], bi0, bi1);
            blockRange(N, pc, crd[1], bj0, bj1);
            begins[r] = bi0;
            heights[r] = bi1 - bi0;
            colBegins[r] = bj0;
            widths[r] = bj1 - bj0;
            counts[r] = static_cast<int>(heights[r] * widths[r]);
            displs[r] = (r == 0) ? 0 : displs[r - 1] + counts[r - 1];
        }

        std::vector<double> packed;
        if (isRoot) packed.resize(static_cast<size_t>(N) * N);

        MPI_Gatherv(C_local.data(), static_cast<int>(hi * wj), MPI_DOUBLE,
                    isRoot ? packed.data() : nullptr, counts.data(), displs.data(),
                    MPI_DOUBLE, 0, MPI_COMM_WORLD);

        if (isRoot) {
            Cfull.assign(static_cast<size_t>(N) * N, 0.0);
            for (int r = 0; r < nprocs; ++r) {
                const double* src = packed.data() + displs[r];
                for (size_t ii = 0; ii < heights[r]; ++ii) {
                    std::memcpy(Cfull.data() + (begins[r] + ii) * N + colBegins[r],
                                src + ii * widths[r],
                                widths[r] * sizeof(double));
                }
            }
        }
    }

    if (isRoot && printResults) {
        print_results(Cfull, "MatrixC");
    }

    if (validate) {
        bool valid = false;
        if (isRoot) {
            printf("Validating result...\n");
            valid = validateResult(Cfull, N);
        }
        // All ranks must agree on the exit code; broadcast from rank 0.
        MPI_Bcast(&valid, 1, MPI_C_BOOL, 0, MPI_COMM_WORLD);
        if (isRoot) {
            if (valid) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
                exitCode = 1;
            }
        }
    }

    MPI_Comm_free(&rowComm);
    MPI_Comm_free(&colComm);
    MPI_Comm_free(&cartComm);
    MPI_Finalize();
    return exitCode;
}
