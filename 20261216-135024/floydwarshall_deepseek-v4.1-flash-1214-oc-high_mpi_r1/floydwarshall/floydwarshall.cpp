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
    int numProcs = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &numProcs);

    size_t numNodes = 512;
    bool validate = false;
    bool printResults = false;
    bool usageError = false;
    bool showHelp = false;

    // Parse command line arguments on every rank to keep control flow uniform
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            numNodes = static_cast<size_t>(atoi(argv[++i]));
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            printResults = true;
        } else if (strcmp(argv[i], "-h") == 0) {
            showHelp = true;
        } else {
            usageError = true;
            if (rank == 0) {
                printf("Unknown option: %s\n", argv[i]);
            }
        }
    }

    if (showHelp) {
        if (rank == 0) {
            printUsage(argv[0]);
        }
        MPI_Finalize();
        return 0;
    }
    if (usageError) {
        if (rank == 0) {
            printUsage(argv[0]);
        }
        MPI_Finalize();
        return 1;
    }

    // Balanced contiguous row-block distribution across ranks
    const size_t baseRows = numNodes / static_cast<size_t>(numProcs);
    const size_t remRows = numNodes % static_cast<size_t>(numProcs);
    const size_t localRows = baseRows + (static_cast<size_t>(rank) < remRows ? 1 : 0);
    const size_t rowStart = static_cast<size_t>(rank) * baseRows +
                            std::min(static_cast<size_t>(rank), remRows);

    std::vector<int> rowOwner(numNodes);
    for (int r = 0; r < numProcs; ++r) {
        const size_t start = static_cast<size_t>(r) * baseRows +
                             std::min(static_cast<size_t>(r), remRows);
        const size_t count = baseRows + (static_cast<size_t>(r) < remRows ? 1 : 0);
        for (size_t row = start; row < start + count; ++row) {
            rowOwner[row] = r;
        }
    }

    std::vector<int> counts(numProcs);
    std::vector<int> displacements(numProcs);
    for (int r = 0; r < numProcs; ++r) {
        const size_t start = static_cast<size_t>(r) * baseRows +
                             std::min(static_cast<size_t>(r), remRows);
        const size_t count = baseRows + (static_cast<size_t>(r) < remRows ? 1 : 0);
        counts[r] = static_cast<int>(count * numNodes);
        displacements[r] = static_cast<int>(start * numNodes);
    }

    // Root allocates the full distance matrix for deterministic initialization
    std::vector<unsigned int> fullDist;
    if (rank == 0) {
        fullDist.resize(numNodes * numNodes);

        printf("Floyd-Warshall All-Pairs Shortest Path Benchmark\n");
        printf("Number of nodes: %zu\n", numNodes);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing graph...\n");

        initializeDistanceMatrix(fullDist, numNodes, 1, MAX_DISTANCE);
    }

    // Distribute local row blocks (same deterministic data as the serial version)
    std::vector<unsigned int> dist(localRows * numNodes);
    MPI_Scatterv(rank == 0 ? fullDist.data() : nullptr,
                 counts.data(), displacements.data(), MPI_UNSIGNED,
                 dist.data(), static_cast<int>(localRows * numNodes), MPI_UNSIGNED,
                 0, MPI_COMM_WORLD);

    // Run distributed Floyd-Warshall
    if (rank == 0) {
        printf("Computing shortest paths...\n");
    }

    std::vector<unsigned int> pivotRow(numNodes);
    unsigned int* __restrict localDist = dist.data();

    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    for (size_t k = 0; k < numNodes; ++k) {
        const int owner = rowOwner[k];

        if (rank == owner) {
            const size_t localRow = k - rowStart;
            std::memcpy(pivotRow.data(), localDist + localRow * numNodes,
                        numNodes * sizeof(unsigned int));
        }
        MPI_Bcast(pivotRow.data(), static_cast<int>(numNodes), MPI_UNSIGNED,
                  owner, MPI_COMM_WORLD);

        const unsigned int* __restrict pivot = pivotRow.data();
        for (size_t j = 0; j < localRows; ++j) {
            unsigned int* __restrict rowDist = localDist + j * numNodes;
            const unsigned int distKJ = rowDist[k];

            for (size_t i = 0; i < numNodes; ++i) {
                const unsigned int newDist = pivot[i] + distKJ;
                if (newDist < rowDist[i]) {
                    rowDist[i] = newDist;
                }
            }
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    const bool needFull = printResults || validate;
    if (needFull) {
        MPI_Gatherv(dist.data(), static_cast<int>(localRows * numNodes), MPI_UNSIGNED,
                    rank == 0 ? fullDist.data() : nullptr,
                    counts.data(), displacements.data(), MPI_UNSIGNED,
                    0, MPI_COMM_WORLD);
    }

    if (rank == 0) {
        printf("Computation time: %ld ms\n", duration.count());

        // Calculate operations per second
        // Floyd-Warshall has O(n³) complexity
        double ops = (double)numNodes * numNodes * numNodes;
        double gflops = ops / (duration.count() / 1000.0) / 1e9;
        printf("Performance: %.3f GOPS\n", gflops);

        // Print results for external validation (integer hash-based)
        if (printResults) {
            print_results_int(fullDist, "DistanceMatrix");
        }
    }

    // Validation (performed on the gathered full matrix on rank 0)
    int validFlag = 1;
    if (validate) {
        if (rank == 0) {
            printf("Validating result...\n");
            bool valid = validateResult(fullDist, numNodes);
            validFlag = valid ? 1 : 0;
            if (valid) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
            }
        }
    }

    MPI_Finalize();
    if (validate && rank == 0 && validFlag == 0) {
        return 1;
    }
    return 0;
}
