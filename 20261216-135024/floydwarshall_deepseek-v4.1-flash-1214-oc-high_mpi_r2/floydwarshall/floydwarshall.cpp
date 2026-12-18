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
                   const size_t numNodes,
                   const size_t localRows,
                   const int rank,
                   const int numRanks,
                   const std::vector<int>& counts,
                   const std::vector<int>& displs,
                   const std::vector<int>& offsets,
                   const std::vector<int>& rowOwners,
                   MPI_Comm comm) {
    if (numNodes == 0) {
        return;
    }

    const int n = static_cast<int>(numNodes);
    std::vector<unsigned int> col(numNodes);
    std::vector<unsigned int> sendCol(localRows > 0 ? localRows : 1);
    std::vector<unsigned int> rowK(numNodes);

    // Row-block distributed Floyd-Warshall.
    // Each rank owns a contiguous block of rows and all columns.
    for (size_t k = 0; k < numNodes; ++k) {
        // Gather column k from all row blocks into col[0..n-1].
        if (numRanks == 1) {
            const size_t base = static_cast<size_t>(offsets[0]);
            for (size_t r = 0; r < localRows; ++r) {
                col[base + r] = dist[r * numNodes + k];
            }
        } else {
            for (size_t r = 0; r < localRows; ++r) {
                sendCol[r] = dist[r * numNodes + k];
            }
            MPI_Allgatherv(sendCol.data(), static_cast<int>(localRows), MPI_UNSIGNED,
                           col.data(), counts.data(), displs.data(), MPI_UNSIGNED, comm);
        }

        // Owner of row k copies it to a broadcast buffer.
        const int owner = rowOwners[k];
        if (rank == owner) {
            const size_t localRow = static_cast<size_t>(k - offsets[owner]);
            std::memcpy(rowK.data(), dist.data() + localRow * numNodes,
                        numNodes * sizeof(unsigned int));
        }
        if (numRanks > 1) {
            MPI_Bcast(rowK.data(), n, MPI_UNSIGNED, owner, comm);
        }

        // Update this rank's rows:
        // D[row][j] = min(D[row][j], D[row][k] + D[k][j]).
        const int rowOffset = offsets[rank];
        for (size_t r = 0; r < localRows; ++r) {
            const unsigned int distIK = col[static_cast<size_t>(rowOffset) + r];
            unsigned int* __restrict drow = dist.data() + r * numNodes;
            unsigned int* __restrict prow = path.data() + r * numNodes;
            const unsigned int* __restrict rk = rowK.data();
            for (size_t j = 0; j < numNodes; ++j) {
                const unsigned int newDist = distIK + rk[j];
                if (newDist < drow[j]) {
                    drow[j] = newDist;
                    prow[j] = static_cast<unsigned int>(k);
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
    int numRanks = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &numRanks);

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
            badOption = true;
            if (rank == 0) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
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
    if (badOption) {
        MPI_Finalize();
        return 1;
    }

    if (rank == 0) {
        printf("Floyd-Warshall All-Pairs Shortest Path Benchmark\n");
        printf("Number of nodes: %zu\n", numNodes);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // Row-block decomposition of the distance/path matrices.
    const size_t baseRows = numNodes / static_cast<size_t>(numRanks);
    const size_t extraRows = numNodes % static_cast<size_t>(numRanks);
    std::vector<int> counts(static_cast<size_t>(numRanks));
    std::vector<int> displs(static_cast<size_t>(numRanks));
    std::vector<int> offsets(static_cast<size_t>(numRanks));
    for (int r = 0; r < numRanks; ++r) {
        const size_t rowOffset =
            static_cast<size_t>(r) * baseRows +
            std::min(static_cast<size_t>(r), extraRows);
        const size_t rows = baseRows + (static_cast<size_t>(r) < extraRows ? 1 : 0);
        offsets[r] = static_cast<int>(rowOffset);
        counts[r] = static_cast<int>(rows);
        displs[r] = static_cast<int>(rowOffset);
    }
    const size_t localRows = static_cast<size_t>(counts[rank]);
    const size_t localRowOffset = static_cast<size_t>(offsets[rank]);

    std::vector<int> rowOwners(numNodes);
    for (int r = 0; r < numRanks; ++r) {
        const size_t start = static_cast<size_t>(offsets[r]);
        const size_t end = start + static_cast<size_t>(counts[r]);
        for (size_t row = start; row < end; ++row) {
            rowOwners[row] = r;
        }
    }

    // Allocate local row blocks of the logical distance and path matrices.
    // Element (row, col) is stored at row * numNodes + col.
    std::vector<unsigned int> dist(localRows * numNodes);
    std::vector<unsigned int> path(localRows * numNodes);

    if (rank == 0) {
        printf("Initializing graph...\n");
    }

    // Initialize the distance block. The original program filled the
    // flattened column-major array sequentially, so logical element
    // (row, col) gets the value generated at sequence index col*n + row.
    {
        unsigned int seed = 42;
        const unsigned int rangeMin = 1;
        const unsigned int rangeMax = MAX_DISTANCE;
        const double range = static_cast<double>(rangeMax - rangeMin) + 1.0;
        const size_t total = numNodes * numNodes;
        const size_t localEnd = localRowOffset + localRows;

        for (size_t t = 0; t < total; ++t) {
            const unsigned int value =
                rangeMin + (unsigned int)(range * rand_r(&seed) / (double)RAND_MAX);
            const size_t row = t % numNodes;
            const size_t col = t / numNodes;
            if (row >= localRowOffset && row < localEnd) {
                dist[(row - localRowOffset) * numNodes + col] = value;
            }
        }

        // Set diagonal to zero (distance from node to itself is 0)
        for (size_t r = 0; r < localRows; ++r) {
            const size_t row = localRowOffset + r;
            dist[r * numNodes + row] = 0;
        }
    }

    // Initialize path block: logical path(row, col) = col.
    for (size_t r = 0; r < localRows; ++r) {
        for (size_t col = 0; col < numNodes; ++col) {
            path[r * numNodes + col] = static_cast<unsigned int>(col);
        }
    }

    // Run Floyd-Warshall
    if (rank == 0) {
        printf("Computing shortest paths...\n");
    }
    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    floydWarshall(dist, path, numNodes, localRows, rank, numRanks,
                   counts, displs, offsets, rowOwners, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    long localTimeMs = duration.count();
    long maxTimeMs = 0;
    MPI_Reduce(&localTimeMs, &maxTimeMs, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

    // Gather the completed distance rows onto rank 0 in the original
    // flattened (column-major) layout.
    std::vector<unsigned int> distFlat;
    if (numNodes > 0) {
        std::vector<int> elemCounts(static_cast<size_t>(numRanks));
        std::vector<int> elemDispls(static_cast<size_t>(numRanks));
        for (int r = 0; r < numRanks; ++r) {
            elemCounts[r] = static_cast<int>(static_cast<size_t>(counts[r]) * numNodes);
            elemDispls[r] = static_cast<int>(static_cast<size_t>(displs[r]) * numNodes);
        }
        std::vector<unsigned int> gatheredRows(
            rank == 0 ? numNodes * numNodes : 1);

        unsigned int dummy = 0;
        const unsigned int* sendPtr = dist.empty() ? &dummy : dist.data();
        unsigned int* recvPtr = rank == 0 ? gatheredRows.data() : nullptr;
        MPI_Gatherv(sendPtr, elemCounts[rank], MPI_UNSIGNED,
                    recvPtr, elemCounts.data(), elemDispls.data(), MPI_UNSIGNED,
                    0, MPI_COMM_WORLD);

        if (rank == 0) {
            distFlat.resize(numNodes * numNodes);
            for (size_t row = 0; row < numNodes; ++row) {
                for (size_t col = 0; col < numNodes; ++col) {
                    distFlat[col * numNodes + row] =
                        gatheredRows[row * numNodes + col];
                }
            }
        }
    }

    int exitCode = 0;
    if (rank == 0) {
        printf("Computation time: %ld ms\n", maxTimeMs);

        // Calculate operations per second
        // Floyd-Warshall has O(n³) complexity
        double ops = (double)numNodes * numNodes * numNodes;
        double gflops = ops / (maxTimeMs / 1000.0) / 1e9;
        printf("Performance: %.3f GOPS\n", gflops);

        // Print results for external validation (integer hash-based)
        if (printResults) {
            print_results_int(distFlat, "DistanceMatrix");
        }

        // Validation
        if (validate) {
            printf("Validating result...\n");
            bool valid = validateResult(distFlat, numNodes);

            if (valid) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
                exitCode = 1;
            }
        }
    }

    MPI_Finalize();
    return exitCode;
}
