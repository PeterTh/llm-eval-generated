#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <mpi.h>

#include "../common/results_output.hpp"

constexpr unsigned int INF = 1000000000;
constexpr unsigned int MAX_DISTANCE = 200;

// Index calculation for flattened 2D array (row-major: element (i,j) at j + i*n
// in the original code's notation; equivalently dist[i*N+j]).
inline constexpr size_t idx2(const size_t i, const size_t j, const size_t n) noexcept {
    return j * n + i;
}

void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -n <num>     Number of nodes in the graph (default: 512)\n");
    printf("  -v           Enable validation\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

// Validate a fully gathered distance matrix (rank 0 only). Kept identical
// in semantics to the original validation.
bool validateResult(const std::vector<unsigned int>& dist, const size_t numNodes) {
    for (size_t i = 0; i < numNodes; ++i) {
        if (dist[idx2(i, i, numNodes)] != 0) {
            printf("Validation failed: diagonal element [%zu,%zu] is not zero\n", i, i);
            return false;
        }
    }
    for (size_t i = 0; i < std::min(numNodes, static_cast<size_t>(10)); ++i) {
        for (size_t j = 0; j < std::min(numNodes, static_cast<size_t>(10)); ++j) {
            for (size_t k = 0; k < numNodes; ++k) {
                const unsigned int distIJ = dist[idx2(j, i, numNodes)];
                const unsigned int distIK = dist[idx2(k, i, numNodes)];
                const unsigned int distKJ = dist[idx2(j, k, numNodes)];
                if (distIK < INF && distKJ < INF) {
                    if (distIK + distKJ < distIJ) {
                        printf("Validation failed: triangle inequality violated at [%zu,%zu,%zu]\n",
                               i, j, k);
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int commSize = 1, rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &commSize);

    size_t numNodes = 512;
    bool validate = false;
    bool printResults = false;
    bool badOption = false;
    bool help = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            numNodes = static_cast<size_t>(atoi(argv[++i]));
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            printResults = true;
        } else if (strcmp(argv[i], "-h") == 0) {
            help = true;
        } else {
            badOption = true;
        }
    }
    if (help) {
        if (rank == 0) printUsage(argv[0]);
        MPI_Finalize();
        return 0;
    }
    if (badOption) {
        if (rank == 0) {
            // Report the first unknown option, mirroring the original message.
            for (int i = 1; i < argc; ++i) {
                if (strcmp(argv[i], "-n") != 0 && strcmp(argv[i], "-v") != 0 &&
                    strcmp(argv[i], "-r") != 0 && strcmp(argv[i], "-h") != 0) {
                    // "-n"'s argument is consumed by -n handling; a bare
                    // non-option here can only be an unknown option.
                    if (!(i > 1 && strcmp(argv[i - 1], "-n") == 0)) {
                        printf("Unknown option: %s\n", argv[i]);
                        break;
                    }
                }
            }
            printUsage(argv[0]);
        }
        MPI_Finalize();
        return 1;
    }

    const size_t N = numNodes;
    const size_t P = static_cast<size_t>(commSize);

    // Contiguous row-block partition of rows [0,N) over ranks.
    // First (N % P) ranks get one extra row.
    std::vector<size_t> rowStart(P), rowEnd(P);
    {
        const size_t base = (P > 0) ? N / P : 0;
        const size_t rem = (P > 0) ? N % P : 0;
        size_t cur = 0;
        for (size_t r = 0; r < P; ++r) {
            const size_t cnt = base + (r < rem ? 1 : 0);
            rowStart[r] = cur;
            rowEnd[r] = cur + cnt;
            cur += cnt;
        }
    }
    const size_t myRow0 = rowStart[rank];
    const size_t myRows = rowEnd[rank] - myRow0;

    if (rank == 0) {
        printf("Floyd-Warshall All-Pairs Shortest Path Benchmark\n");
        printf("Number of nodes: %zu\n", N);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing graph...\n");
        fflush(stdout);
    }

    // ---- Local initialization, bit-identical to the sequential code ----
    // The sequential code fills dist[t] for t=0..N*N-1 in order with
    // rand_r(seed=42). Each rank must reproduce exactly the values whose
    // global row i satisfies myRow0 <= i < myRow0+myRows, i.e. linear
    // indices t in [myRow0*N, (myRow0+myRows)*N). Earlier values are
    // generated and discarded to advance the rand_r state identically.
    std::vector<unsigned int> dist(myRows * N);
    std::vector<unsigned int> path(myRows * N);
    {
        unsigned int seed = 42;
        const double range = static_cast<double>(MAX_DISTANCE - 1) + 1.0; // rangeMin=1
        const size_t tBegin = myRow0 * N;
        const size_t tEnd = (myRow0 + myRows) * N;
        for (size_t t = 0; t < tEnd; ++t) {
            const unsigned int v =
                1u + static_cast<unsigned int>(range * rand_r(&seed) / (double)RAND_MAX);
            if (t >= tBegin) dist[t - tBegin] = v;
        }
        for (size_t i = myRow0; i < myRow0 + myRows; ++i) {
            dist[(i - myRow0) * N + i] = 0;
        }
        // initializePathMatrix's net effect is path[i][j] = j for all i,j
        // (verified by unrolling its two assignments per (i,j) pair).
        for (size_t li = 0; li < myRows; ++li) {
            unsigned int* __restrict__ prow = &path[li * N];
            for (size_t j = 0; j < N; ++j) prow[j] = static_cast<unsigned int>(j);
        }
    }

    if (rank == 0) {
        printf("Computing shortest paths...\n");
        fflush(stdout);
    }

    // ---- Blocked row-parallel Floyd-Warshall ----
    // For each block of intermediate nodes Kb = [k0, k0+B):
    //   * One MPI_Allgatherv collects the pivot panel rows D[Kb][*] as of
    //     the start of the block (each rank contributes the panel rows it
    //     owns; rank order equals increasing row order, so the gathered
    //     segments land in k order).
    //   * Within the block, k is processed in increasing order exactly as
    //     in the sequential algorithm: every rank updates its local rows
    //     with the *current* panel row k (which it keeps up to date for
    //     future k in the block by redundantly applying the same updates
    //     to its private panel copy). Because the panel copy and the
    //     local column D[i][k] both evolve exactly as in the sequential
    //     code, the result (dist and path) is identical to the serial run,
    //     while synchronization happens only once per block instead of
    //     once per k.
    // Block size balances fewer collectives against the redundant panel
    // work (about B*N^2/2 per rank, vs. main work N^3/P per rank):
    // choose B ~ N/(10P), clamped to [1,32].
    size_t blockSize = 1;
    if (N > 0) {
        blockSize = N / (10 * P);
        if (blockSize < 1) blockSize = 1;
        if (blockSize > 32) blockSize = 32;
    }

    MPI_Barrier(MPI_COMM_WORLD);
    const double tStart = MPI_Wtime();

    if (N > 0) {
        std::vector<unsigned int> panel(blockSize * N);
        std::vector<unsigned int> sendBuf(blockSize * N);
        std::vector<int> recvCounts(P), recvDispls(P);

        for (size_t k0 = 0; k0 < N; k0 += blockSize) {
            const size_t Bc = std::min(blockSize, N - k0);

            // Contributions to the Allgatherv for this block.
            int sendCount = 0;
            {
                const size_t own0 = std::max(k0, myRow0);
                const size_t own1 = std::min(k0 + Bc, myRow0 + myRows);
                if (own1 > own0) {
                    for (size_t r = own0; r < own1; ++r) {
                        std::memcpy(&sendBuf[(r - own0) * N],
                                    &dist[(r - myRow0) * N],
                                    N * sizeof(unsigned int));
                    }
                    sendCount = static_cast<int>((own1 - own0) * N);
                }
            }
            int disp = 0;
            for (size_t r = 0; r < P; ++r) {
                const size_t own0 = std::max(k0, rowStart[r]);
                const size_t own1 = std::min(k0 + Bc, rowEnd[r]);
                const size_t cnt = (own1 > own0) ? (own1 - own0) * N : 0;
                recvCounts[r] = static_cast<int>(cnt);
                recvDispls[r] = disp;
                disp += static_cast<int>(cnt);
            }
            MPI_Allgatherv(sendBuf.data(), sendCount, MPI_UNSIGNED,
                           panel.data(), recvCounts.data(), recvDispls.data(),
                           MPI_UNSIGNED, MPI_COMM_WORLD);

            // Process k = k0 .. k0+Bc-1 in the original sequential order.
            for (size_t kk = 0; kk < Bc; ++kk) {
                const size_t k = k0 + kk;
                const unsigned int* __restrict__ pivot = &panel[kk * N];

                // Update local rows: dist[i][j] = min(dist[i][j],
                //                                        dist[i][k] + pivot[j])
                for (size_t li = 0; li < myRows; ++li) {
                    unsigned int* __restrict__ rowPtr = &dist[li * N];
                    unsigned int* __restrict__ pathPtr = &path[li * N];
                    const unsigned int dik = rowPtr[k];
                    const unsigned int ku = static_cast<unsigned int>(k);
                    for (size_t j = 0; j < N; ++j) {
                        const unsigned int nd = dik + pivot[j];
                        const unsigned int old = rowPtr[j];
                        const bool upd = nd < old;
                        rowPtr[j] = upd ? nd : old;
                        pathPtr[j] = upd ? ku : pathPtr[j];
                    }
                }

                // Bring future pivot rows (kk+1 ..) up to date for their
                // turn as intermediate node, mirroring the updates the
                // sequential code would have applied to those rows.
                for (size_t r = kk + 1; r < Bc; ++r) {
                    unsigned int* __restrict__ prow = &panel[r * N];
                    const unsigned int dik = prow[k];
                    for (size_t j = 0; j < N; ++j) {
                        const unsigned int nd = dik + pivot[j];
                        if (nd < prow[j]) prow[j] = nd;
                    }
                }
            }
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    const double tEnd = MPI_Wtime();
    const double elapsed = tEnd - tStart;

    if (rank == 0) {
        const long long ms = static_cast<long long>(elapsed * 1000.0);
        printf("Computation time: %lld ms\n", ms);
        const double ops = static_cast<double>(N) * static_cast<double>(N) * static_cast<double>(N);
        const double secs = (elapsed > 0.0) ? elapsed : 1e-9;
        printf("Performance: %.3f GOPS\n", ops / secs / 1e9);
        fflush(stdout);
    }

    // ---- Gather full result on rank 0 only when it is needed ----
    int exitCode = 0;
    if (printResults || validate) {
        std::vector<unsigned int> full;
        if (rank == 0) full.assign(N * N, 0);
        std::vector<int> counts(P), displs(P);
        for (size_t r = 0; r < P; ++r) {
            counts[r] = static_cast<int>((rowEnd[r] - rowStart[r]) * N);
            displs[r] = static_cast<int>(rowStart[r] * N);
        }
        MPI_Gatherv(dist.data(), static_cast<int>(myRows * N), MPI_UNSIGNED,
                    rank == 0 ? full.data() : nullptr,
                    counts.data(), displs.data(), MPI_UNSIGNED,
                    0, MPI_COMM_WORLD);

        if (rank == 0) {
            if (printResults) {
                print_results_int(full, "DistanceMatrix");
            }
            if (validate) {
                printf("Validating result...\n");
                const bool valid = validateResult(full, N);
                if (valid) {
                    printf("Validation: PASSED\n");
                } else {
                    printf("Validation: FAILED\n");
                }
                exitCode = valid ? 0 : 1;
            }
        }
        if (validate) {
            MPI_Bcast(&exitCode, 1, MPI_INT, 0, MPI_COMM_WORLD);
        }
    }

    MPI_Finalize();
    return exitCode;
}
