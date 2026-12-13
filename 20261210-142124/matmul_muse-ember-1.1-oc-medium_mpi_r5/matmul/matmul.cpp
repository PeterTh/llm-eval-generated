#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <mpi.h>

#include "../common/results_output.hpp"

// Generate pseudo-random values for matrix initialization
constexpr double getPseudoRndValue(const size_t N, const size_t i, const size_t j) noexcept {
    return (((i + 1) * (i + j + 1) * 1299709) % (N * N)) / static_cast<double>(N * N);
}

// Initialize rows [row_start, row_start+rows) of a matrix into a contiguous strip.
inline void initStrip(double* __restrict__ mat, const size_t N, const size_t row_start,
                      const size_t rows) noexcept {
    for (size_t i = 0; i < rows; ++i) {
        const size_t gi = row_start + i;
        double* __restrict__ row = mat + i * N;
        for (size_t j = 0; j < N; ++j) {
            row[j] = getPseudoRndValue(N, gi, j);
        }
    }
}

// Initialize rows [k_start, k_start+rows) of a B panel (columns [j0, j0+w)).
inline void initBPanelRows(double* __restrict__ B, const size_t N, const size_t k_start,
                           const size_t rows, const size_t j0, const size_t w) noexcept {
    for (size_t kk = 0; kk < rows; ++kk) {
        const size_t k = k_start + kk;
        double* __restrict__ row = B + kk * w;
        for (size_t j = 0; j < w; ++j) {
            row[j] = getPseudoRndValue(N, k, j0 + j);
        }
    }
}

// Generic i-k-j loop for a single row over columns [j, w) of a panel.
// Accumulation over k is in increasing order, as in the sequential code.
inline void computeRowPanel(double* __restrict__ Crow, const double* __restrict__ Arow,
                            const double* __restrict__ B, const size_t N, const size_t w,
                            const size_t j) noexcept {
    for (size_t k = 0; k < N; ++k) {
        const double a = Arow[k];
        const double* __restrict__ Brow = B + k * w;
#pragma GCC ivdep
        for (size_t jj = j; jj < w; ++jj) {
            Crow[jj] += a * Brow[jj];
        }
    }
}

// Local kernel: C_local[0:rows, j0:j0+w) += A_local[0:rows,:] * B_panel[:, 0:w]
// (C_local is zero-initialized.) Loop order i-k-j: each C element still
// accumulates over k in increasing order (same summation order as the
// sequential i-j-k code, bitwise identical with -ffp-contract=off), the
// inner loop over j is contiguous in both the B panel and C for
// vectorization, and two rows are processed together so each loaded B
// element is reused twice. The panel (sized to fit cache) is re-read from
// cache for every row pair.
inline void computePanel(double* __restrict__ C, const double* __restrict__ A,
                         const double* __restrict__ B, const size_t N, const size_t rows,
                         const size_t j0, const size_t w) noexcept {
    size_t i = 0;
    for (; i + 1 < rows; i += 2) {
        double* __restrict__ C0 = C + i * N + j0;
        double* __restrict__ C1 = C + (i + 1) * N + j0;
        const double* __restrict__ A0 = A + i * N;
        const double* __restrict__ A1 = A + (i + 1) * N;
        for (size_t k = 0; k < N; ++k) {
            const double a0 = A0[k];
            const double a1 = A1[k];
            const double* __restrict__ Brow = B + k * w;
#pragma GCC ivdep
            for (size_t j = 0; j < w; ++j) {
                const double b = Brow[j];
                C0[j] += a0 * b;
                C1[j] += a1 * b;
            }
        }
    }
    if (i < rows) {
        computeRowPanel(C + i * N + j0, A + i * N, B, N, w, 0);
    }
}

// Simple validation: recompute a few elements directly from the generation
// formula (equivalent to having full A and B) and compare against full C.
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

// Row count for a given rank in a balanced partition of N rows over p ranks.
inline size_t rowsForRank(const size_t N, const int p, const int rank) noexcept {
    const size_t base = N / static_cast<size_t>(p);
    const size_t rem = N % static_cast<size_t>(p);
    return base + (static_cast<size_t>(rank) < rem ? 1 : 0);
}

inline size_t rowStartForRank(const size_t N, const int p, const int rank) noexcept {
    const size_t base = N / static_cast<size_t>(p);
    const size_t rem = N % static_cast<size_t>(p);
    const size_t r = static_cast<size_t>(rank);
    return r * base + std::min(r, rem);
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0, p = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);
    const bool isRoot = (rank == 0);

    size_t N = 512;
    bool validate = false;
    bool printResults = false;

    // Parse command line arguments (identically on every rank)
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            N = static_cast<size_t>(atoi(argv[++i]));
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
        printf("Matrix Multiplication Benchmark\n");
        printf("Matrix size: %zu x %zu\n", N, N);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    if (N == 0) {
        if (isRoot) {
            printf("Computation time: 0 ms\n");
            printf("Performance: 0.000 GFLOPS\n");
            if (printResults) {
                std::vector<double> empty;
                print_results(empty, "MatrixC");
            }
            if (validate) printf("Validation: PASSED\n");
        }
        MPI_Finalize();
        return 0;
    }

    // ---- Distributed data: each rank owns a balanced strip of rows of A/C.
    // Memory per rank is O(N^2/p) for A and C plus one B panel, instead of
    // O(N^2) per matrix on a single process.
    const size_t myRows = rowsForRank(N, p, rank);
    const size_t myRowStart = rowStartForRank(N, p, rank);

    std::vector<double> A(myRows * N);
    std::vector<double> C(myRows * N, 0.0);

    if (isRoot) printf("Initializing matrices...\n");
    // Each rank generates only the A rows it owns (deterministic formula),
    // so initialization is fully parallel and needs no communication.
    initStrip(A.data(), N, myRowStart, myRows);

    // Column panel width for streaming B: target ~2 MiB per panel so it
    // stays cache-resident while being reused for every local row.
    size_t panelWidth = (N > 0) ? std::max<size_t>(16, (size_t{1} << 18) / N) : N;
    panelWidth = std::min(panelWidth, N);
    if (panelWidth > 8) panelWidth = (panelWidth / 8) * 8;

    std::vector<double> Bpanel(N * panelWidth);

    // Balanced partition of B's rows (the k dimension) over ranks, used to
    // generate each panel in parallel pieces and reassemble it everywhere.
    const size_t myKRows = rowsForRank(N, p, rank);
    const size_t myKStart = rowStartForRank(N, p, rank);
    std::vector<double> Blocal(myKRows * panelWidth);

    if (isRoot) printf("Computing matrix multiplication...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();

    // Stream B across column panels: for each panel every rank generates
    // only its own rows of the panel (deterministic formula, fully
    // parallel -- no serial generation bottleneck on rank 0), then an
    // MPI_Allgatherv reassembles the full panel on every rank. Each rank
    // then multiplies its A strip by the panel into the corresponding
    // columns of its C strip. Total B communication volume received per
    // rank is O(N^2) (independent of paneling), only one panel is held in
    // memory at a time, and generation scales with p.
    std::vector<int> bCounts(static_cast<size_t>(p));
    std::vector<int> bDispls(static_cast<size_t>(p));
    for (size_t j0 = 0; j0 < N; j0 += panelWidth) {
        const size_t w = std::min(panelWidth, N - j0);
        initBPanelRows(Blocal.data(), N, myKStart, myKRows, j0, w);
        size_t offset = 0;
        for (int r = 0; r < p; ++r) {
            const size_t rows_r = rowsForRank(N, p, r);
            bCounts[static_cast<size_t>(r)] = static_cast<int>(rows_r * w);
            bDispls[static_cast<size_t>(r)] = static_cast<int>(offset);
            offset += rows_r * w;
        }
        MPI_Allgatherv(Blocal.data(), static_cast<int>(myKRows * w), MPI_DOUBLE,
                       Bpanel.data(), bCounts.data(), bDispls.data(), MPI_DOUBLE,
                       MPI_COMM_WORLD);
        computePanel(C.data(), A.data(), Bpanel.data(), N, myRows, j0, w);
    }

    // Gather C onto root only when it is actually needed for output or
    // validation; otherwise no N^2 collection bottleneck is incurred.
    const bool needFullC = printResults || validate;
    std::vector<double> Cfull;
    if (needFullC) {
        std::vector<int> counts(static_cast<size_t>(p));
        std::vector<int> displs(static_cast<size_t>(p));
        size_t offset = 0;
        for (int r = 0; r < p; ++r) {
            const size_t rows_r = rowsForRank(N, p, r);
            counts[static_cast<size_t>(r)] = static_cast<int>(rows_r * N);
            displs[static_cast<size_t>(r)] = static_cast<int>(offset);
            offset += rows_r * N;
        }
        if (isRoot) Cfull.assign(N * N, 0.0);
        MPI_Gatherv(C.data(), static_cast<int>(myRows * N), MPI_DOUBLE,
                    isRoot ? Cfull.data() : nullptr, counts.data(), displs.data(),
                    MPI_DOUBLE, 0, MPI_COMM_WORLD);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    const double end = MPI_Wtime();

    int exitCode = 0;
    if (isRoot) {
        const double elapsed = std::max(end - start, 1e-12);
        const long long ms = static_cast<long long>(std::llround(elapsed * 1000.0));
        printf("Computation time: %lld ms\n", ms);

        double gflops = (2.0 * static_cast<double>(N) * static_cast<double>(N) *
                         static_cast<double>(N)) /
                        elapsed / 1e9;
        printf("Performance: %.3f GFLOPS\n", gflops);

        if (printResults) {
            print_results(Cfull, "MatrixC");
        }

        if (validate) {
            printf("Validating result...\n");
            bool valid = validateResult(Cfull, N);

            if (valid) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
                exitCode = 1;
            }
        }
    }

    // Propagate a possible validation failure from root to all ranks.
    MPI_Bcast(&exitCode, 1, MPI_INT, 0, MPI_COMM_WORLD);

    MPI_Finalize();
    return exitCode;
}
