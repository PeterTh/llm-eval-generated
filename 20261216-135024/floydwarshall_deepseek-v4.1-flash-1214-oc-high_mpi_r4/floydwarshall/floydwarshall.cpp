#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mpi.h>
#include <vector>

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

void initializePathMatrix(std::vector<unsigned int>& path, const size_t numNodes) {
    for (size_t j = 0; j < numNodes; ++j) {
        for (size_t i = 0; i < numNodes; ++i) {
            path[idx2(i, j, numNodes)] = j;
            path[idx2(j, i, numNodes)] = i;
        }
        path[idx2(j, j, numNodes)] = j;
    }
}

void floydWarshall(std::vector<unsigned int>& dist, 
                   std::vector<unsigned int>& path, 
                   const size_t numNodes) {
    // Classic Floyd-Warshall algorithm
    // For each intermediate node k
    for (size_t k = 0; k < numNodes; ++k) {
        // For each source node i
        for (size_t i = 0; i < numNodes; ++i) {
            // For each destination node j
            for (size_t j = 0; j < numNodes; ++j) {
                const unsigned int distIJ = dist[idx2(j, i, numNodes)];
                const unsigned int distIK = dist[idx2(k, i, numNodes)];
                const unsigned int distKJ = dist[idx2(j, k, numNodes)];
                
                const unsigned int newDist = distIK + distKJ;
                
                if (newDist < distIJ) {
                    dist[idx2(j, i, numNodes)] = newDist;
                    path[idx2(j, i, numNodes)] = k;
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
    int numProcs = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &numProcs);

    size_t numNodes = 512;
    bool validate = false;
    bool printResults = false;
    int parseStatus = 0;
    bool showHelp = false;
    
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
            parseStatus = 1;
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
    if (parseStatus != 0) {
        MPI_Finalize();
        return parseStatus;
    }

    if (rank == 0) {
        printf("Floyd-Warshall All-Pairs Shortest Path Benchmark\n");
        printf("Number of nodes: %zu\n", numNodes);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // Partition rows of the distance/path matrices across processes
    const size_t baseRows = numNodes / static_cast<size_t>(numProcs);
    const size_t remainder = numNodes % static_cast<size_t>(numProcs);

    std::vector<int> rowsPerProc(numProcs);
    std::vector<int> rowStart(numProcs);
    size_t offset = 0;
    for (int r = 0; r < numProcs; ++r) {
        size_t rows = baseRows + (static_cast<size_t>(r) < remainder ? 1 : 0);
        rowsPerProc[r] = static_cast<int>(rows);
        rowStart[r] = static_cast<int>(offset);
        offset += rows;
    }

    const size_t localRows = static_cast<size_t>(rowsPerProc[rank]);
    const size_t localStart = static_cast<size_t>(rowStart[rank]);

    std::vector<unsigned int> localDist(localRows * numNodes);
    std::vector<unsigned int> localPath(localRows * numNodes);

    // Initialize the distance matrix on rank 0 with the exact same sequence as
    // the serial code, laying it out in row-major order for scattering.
    if (rank == 0) printf("Initializing graph...\n");
    std::vector<unsigned int> sendBuf;
    std::vector<int> scatterCounts(numProcs);
    std::vector<int> scatterDispls(numProcs);
    for (int r = 0; r < numProcs; ++r) {
        scatterCounts[r] = static_cast<int>(static_cast<size_t>(rowsPerProc[r]) * numNodes);
        scatterDispls[r] = static_cast<int>(static_cast<size_t>(rowStart[r]) * numNodes);
    }

    if (rank == 0) {
        sendBuf.resize(numNodes * numNodes);
        unsigned int seed = 42;
        const unsigned int rangeMin = 1;
        const unsigned int rangeMax = MAX_DISTANCE;
        const double range = static_cast<double>(rangeMax - rangeMin) + 1.0;
        for (size_t j = 0; j < numNodes; ++j) {
            for (size_t i = 0; i < numNodes; ++i) {
                const unsigned int value =
                    rangeMin + (unsigned int)(range * rand_r(&seed) / (double)RAND_MAX);
                sendBuf[i * numNodes + j] = value;
            }
        }
        for (size_t i = 0; i < numNodes; ++i) {
            sendBuf[i * numNodes + i] = 0;
        }
    }

    MPI_Scatterv(rank == 0 ? sendBuf.data() : nullptr,
                 scatterCounts.data(), scatterDispls.data(), MPI_UNSIGNED,
                 localDist.data(), static_cast<int>(localRows * numNodes), MPI_UNSIGNED,
                 0, MPI_COMM_WORLD);
    if (rank == 0) {
        std::vector<unsigned int>().swap(sendBuf);
    }

    // Path matrix has path[idx2(i,j)] == j initially, so each owned row can be
    // initialized locally and independently.
    for (size_t lr = 0; lr < localRows; ++lr) {
        for (size_t j = 0; j < numNodes; ++j) {
            localPath[lr * numNodes + j] = static_cast<unsigned int>(j);
        }
    }

    // Owner rank for each global row (used to broadcast the pivot row).
    std::vector<int> rowOwner(numNodes);
    for (int r = 0; r < numProcs; ++r) {
        for (int rr = rowStart[r]; rr < rowStart[r] + rowsPerProc[r]; ++rr) {
            rowOwner[static_cast<size_t>(rr)] = r;
        }
    }

    // Run Floyd-Warshall
    if (rank == 0) printf("Computing shortest paths...\n");
    std::vector<unsigned int> pivotRow(numNodes);

    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    for (size_t k = 0; k < numNodes; ++k) {
        const int owner = rowOwner[k];

        // Rank owning row k broadcasts it to all other ranks.
        unsigned int* bcastBuf;
        if (rank == owner) {
            bcastBuf = localDist.data() + (k - localStart) * numNodes;
        } else {
            bcastBuf = pivotRow.data();
        }
        MPI_Bcast(bcastBuf, static_cast<int>(numNodes), MPI_UNSIGNED,
                  owner, MPI_COMM_WORLD);

        const unsigned int* __restrict__ rowK = bcastBuf;
        const unsigned int kVal = static_cast<unsigned int>(k);
        for (size_t lr = 0; lr < localRows; ++lr) {
            unsigned int* __restrict__ distRow = localDist.data() + lr * numNodes;
            unsigned int* __restrict__ pathRow = localPath.data() + lr * numNodes;
            const unsigned int distIK = distRow[k];
            for (size_t j = 0; j < numNodes; ++j) {
                const unsigned int newDist = distIK + rowK[j];
                if (newDist < distRow[j]) {
                    distRow[j] = newDist;
                    pathRow[j] = kVal;
                }
            }
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    if (rank == 0) {
        printf("Computation time: %ld ms\n", duration.count());

        // Calculate operations per second
        // Floyd-Warshall has O(n³) complexity
        double ops = (double)numNodes * numNodes * numNodes;
        double gflops = ops / (duration.count() / 1000.0) / 1e9;
        printf("Performance: %.3f GOPS\n", gflops);
    }

    // Gather the distance matrix back to rank 0 when needed for output/validation.
    if (printResults || validate) {
        std::vector<unsigned int> gatherBuf;
        std::vector<int> gatherCounts = scatterCounts;
        std::vector<int> gatherDispls = scatterDispls;
        if (rank == 0) {
            gatherBuf.resize(numNodes * numNodes);
        }
        MPI_Gatherv(localDist.data(), static_cast<int>(localRows * numNodes), MPI_UNSIGNED,
                    rank == 0 ? gatherBuf.data() : nullptr,
                    gatherCounts.data(), gatherDispls.data(), MPI_UNSIGNED,
                    0, MPI_COMM_WORLD);

        if (rank == 0) {
            // Repack to the original column-major linear layout:
            // linear[idx2(i,j)] == element at row i, column j.
            std::vector<unsigned int> dist(numNodes * numNodes);
            for (size_t i = 0; i < numNodes; ++i) {
                for (size_t j = 0; j < numNodes; ++j) {
                    dist[idx2(i, j, numNodes)] = gatherBuf[i * numNodes + j];
                }
            }

            // Print results for external validation (integer hash-based)
            if (printResults) {
                print_results_int(dist, "DistanceMatrix");
            }

            // Validation
            if (validate) {
                printf("Validating result...\n");
                bool valid = validateResult(dist, numNodes);

                if (valid) {
                    printf("Validation: PASSED\n");
                } else {
                    printf("Validation: FAILED\n");
                    MPI_Finalize();
                    return 1;
                }
            }
        }
    }

    MPI_Finalize();
    return 0;
}
