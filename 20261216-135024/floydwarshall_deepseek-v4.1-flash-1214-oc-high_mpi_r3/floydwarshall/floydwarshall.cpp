#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <mpi.h>

#include "../common/results_output.hpp"

constexpr unsigned int INF = 1000000000;
constexpr unsigned int MAX_DISTANCE = 200;

// Index calculation for flattened 2D array
inline constexpr size_t idx2(const size_t i, const size_t j, const size_t n) noexcept {
    return j * n + i;
}

void initializeDistanceMatrix(std::vector<unsigned int>& dist, const size_t numNodes,
                              const unsigned int rangeMin, const unsigned int rangeMax) {
    unsigned int seed = 42;
    const double range = static_cast<double>(rangeMax - rangeMin) + 1.0;

    for (size_t i = 0; i < numNodes * numNodes; ++i) {
        dist[i] = rangeMin + (unsigned int)(range * rand_r(&seed) / (double)RAND_MAX);
    }

    // Set diagonal to zero (distance from node to itself is 0)
    for (size_t i = 0; i < numNodes; ++i) {
        dist[idx2(i, i, numNodes)] = 0;
    }
}

void floydWarshall(std::vector<unsigned int>& localDist,
                   std::vector<unsigned int>& localPath,
                   const size_t numNodes,
                   const int rank,
                   const size_t rowStart,
                   const size_t localRows,
                   const std::vector<int>& rowOwner,
                   std::vector<unsigned int>& rowK,
                   MPI_Comm comm) {
    // Rows of the physical matrix (i * numNodes + j) are distributed across ranks.
    // For each intermediate node k, the column D[*][k] (physically row k) is
    // broadcast from its owner, and every rank updates all of its owned rows.
    for (size_t k = 0; k < numNodes; ++k) {
        const int owner = rowOwner[k];
        if (rank == owner) {
            const size_t ownerLocalRow = k - rowStart;
            const unsigned int* src = localDist.data() + ownerLocalRow * numNodes;
            std::memcpy(rowK.data(), src, numNodes * sizeof(unsigned int));
        }

        MPI_Bcast(rowK.data(), static_cast<int>(numNodes), MPI_UNSIGNED, owner, comm);

        const bool ownsRows = localRows > 0;
        if (ownsRows) {
            const size_t n = numNodes;
            const unsigned int* __restrict__ rowKPtr = rowK.data();
            for (size_t r = 0; r < localRows; ++r) {
                const size_t base = r * n;
                unsigned int* __restrict__ out = localDist.data() + base;
                unsigned int* __restrict__ pout = localPath.data() + base;
                const unsigned int distKI = out[k];

                for (size_t j = 0; j < n; ++j) {
                    const unsigned int newDist = distKI + rowKPtr[j];
                    if (newDist < out[j]) {
                        out[j] = newDist;
                        pout[j] = static_cast<unsigned int>(k);
                    }
                }
            }
        }
    }
}

bool validateResult(const std::vector<unsigned int>& dist, const size_t numNodes) {
    // Basic sanity checks

    // 1. Diagonal should be zero
    for (size_t i = 0; i < numNodes; ++i) {
        if (dist[idx2(i, i, numNodes)] != 0) {
            printf("Validation failed: diagonal element [%zu,%zu] is not zero\n", i, i);
            return false;
        }
    }

    // 2. Triangle inequality: dist[i][k] + dist[k][j] >= dist[i][j]
    // Check a sample of paths to avoid O(n^3) validation time
    for (size_t i = 0; i < std::min(numNodes, static_cast<size_t>(10)); ++i) {
        for (size_t j = 0; j < std::min(numNodes, static_cast<size_t>(10)); ++j) {
            for (size_t k = 0; k < numNodes; ++k) {
                const unsigned int distIJ = dist[idx2(j, i, numNodes)];
                const unsigned int distIK = dist[idx2(k, i, numNodes)];
                const unsigned int distKJ = dist[idx2(j, k, numNodes)];

                // Check for overflow before addition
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

void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -n <num>     Number of nodes in the graph (default: 512)\n");
    printf("  -v           Enable validation\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0;
    int worldSize = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &worldSize);

    size_t numNodes = 512;
    bool validate = false;
    bool printResults = false;
    bool showHelp = false;
    bool badOption = false;

    // Parse command line arguments
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            numNodes = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            printResults = true;
        } else if (strcmp(argv[i], "-h") == 0) {
            showHelp = true;
        } else {
            if (rank == 0) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            badOption = true;
            break;
        }
    }

    if (showHelp) {
        if (rank == 0) {
            printUsage(argv[0]);
        }
        MPI_Finalize();
        return 0;
    }
    if (badOption) {
        MPI_Finalize();
        return 1;
    }

    if (rank == 0) {
        printf("Floyd-Warshall All-Pairs Shortest Path Benchmark\n");
        printf("Number of nodes: %zu\n", numNodes);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing graph...\n");
    }

    // Partition physical matrix rows across ranks
    const int nprocs = worldSize;
    const size_t baseRows = numNodes / static_cast<size_t>(nprocs);
    const size_t extraRows = numNodes % static_cast<size_t>(nprocs);

    std::vector<int> rowCounts(nprocs);
    std::vector<int> elemCounts(nprocs);
    std::vector<int> displs(nprocs);
    std::vector<size_t> rowStarts(nprocs);

    size_t offset = 0;
    for (int r = 0; r < nprocs; ++r) {
        const size_t cnt = baseRows + (static_cast<size_t>(r) < extraRows ? 1 : 0);
        rowStarts[r] = offset;
        rowCounts[r] = static_cast<int>(cnt);
        elemCounts[r] = static_cast<int>(cnt * numNodes);
        displs[r] = static_cast<int>(offset * numNodes);
        offset += cnt;
    }

    const size_t localRows = static_cast<size_t>(rowCounts[rank]);
    const size_t rowStart = rowStarts[rank];
    const int localElemCount = elemCounts[rank];

    std::vector<int> rowOwner(numNodes);
    for (int r = 0; r < nprocs; ++r) {
        const size_t start = rowStarts[r];
        const size_t end = start + static_cast<size_t>(rowCounts[r]);
        for (size_t i = start; i < end; ++i) {
            rowOwner[i] = r;
        }
    }

    // Allocate local portions
    std::vector<unsigned int> localDist(localRows * numNodes);
    std::vector<unsigned int> localPath(localRows * numNodes);

    std::vector<unsigned int> fullDist;
    if (rank == 0) {
        fullDist.resize(numNodes * numNodes);
        initializeDistanceMatrix(fullDist, numNodes, 1, MAX_DISTANCE);
    }

    if (numNodes > 0) {
        MPI_Scatterv(rank == 0 ? fullDist.data() : nullptr,
                     elemCounts.data(), displs.data(), MPI_UNSIGNED,
                     localDist.data(), localElemCount, MPI_UNSIGNED,
                     0, MPI_COMM_WORLD);
    }
    if (rank == 0) {
        std::vector<unsigned int>().swap(fullDist);
    }

    // Initialize local path rows: path[i*n + j] = i for all j
    for (size_t r = 0; r < localRows; ++r) {
        const unsigned int globalRow = static_cast<unsigned int>(rowStart + r);
        unsigned int* p = localPath.data() + r * numNodes;
        std::fill(p, p + numNodes, globalRow);
    }

    if (rank == 0) {
        printf("Computing shortest paths...\n");
    }

    std::vector<unsigned int> rowK(numNodes);

    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();

    floydWarshall(localDist, localPath, numNodes, rank, rowStart, localRows,
                  rowOwner, rowK, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    const double end = MPI_Wtime();
    const long durationMs = static_cast<long>((end - start) * 1000.0);

    if (rank == 0) {
        printf("Computation time: %ld ms\n", durationMs);

        // Calculate operations per second
        // Floyd-Warshall has O(n³) complexity
        double ops = (double)numNodes * numNodes * numNodes;
        double gflops = ops / (durationMs / 1000.0) / 1e9;
        printf("Performance: %.3f GOPS\n", gflops);
    }

    // Gather full distance matrix on rank 0 when needed
    if (printResults || validate) {
        if (rank == 0) {
            fullDist.resize(numNodes * numNodes);
        }
        if (numNodes > 0) {
            MPI_Gatherv(localDist.data(), localElemCount, MPI_UNSIGNED,
                        rank == 0 ? fullDist.data() : nullptr,
                        elemCounts.data(), displs.data(), MPI_UNSIGNED,
                        0, MPI_COMM_WORLD);
        }
    }

    // Print results for external validation (integer hash-based)
    if (printResults && rank == 0) {
        print_results_int(fullDist, "DistanceMatrix");
    }

    int ret = 0;
    // Validation
    if (validate) {
        if (rank == 0) {
            printf("Validating result...\n");
            bool valid = validateResult(fullDist, numNodes);

            if (valid) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
                ret = 1;
            }
        }
        MPI_Bcast(&ret, 1, MPI_INT, 0, MPI_COMM_WORLD);
    }

    MPI_Finalize();
    return ret;
}
