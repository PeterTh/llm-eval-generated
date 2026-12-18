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

void initializePathMatrixLocal(std::vector<unsigned int>& path, const size_t rowStart,
                               const size_t localRows, const size_t numNodes) {
    for (size_t li = 0; li < localRows; ++li) {
        const unsigned int value = static_cast<unsigned int>(rowStart + li);
        unsigned int* row = path.data() + li * numNodes;
        std::fill(row, row + numNodes, value);
    }
}

void floydWarshallDistributed(std::vector<unsigned int>& dist,
                              std::vector<unsigned int>& path,
                              const size_t numNodes,
                              const size_t rowStart,
                              const size_t localRows,
                              const int rank,
                              const std::vector<int>& rowOwner) {
    std::vector<unsigned int> rowBuffer(numNodes);

    for (size_t k = 0; k < numNodes; ++k) {
        const int owner = rowOwner[k];
        unsigned int* bcastBuf;
        if (owner == rank) {
            bcastBuf = dist.data() + (k - rowStart) * numNodes;
        } else {
            bcastBuf = rowBuffer.data();
        }

        MPI_Bcast(bcastBuf, static_cast<int>(numNodes), MPI_UNSIGNED, owner, MPI_COMM_WORLD);
        const unsigned int* distK = bcastBuf;
        const unsigned int pathK = static_cast<unsigned int>(k);

        for (size_t li = 0; li < localRows; ++li) {
            unsigned int* distRow = dist.data() + li * numNodes;
            unsigned int* pathRow = path.data() + li * numNodes;
            const unsigned int distIK = distRow[k];

            for (size_t j = 0; j < numNodes; ++j) {
                const unsigned int newDist = distIK + distK[j];
                const bool better = newDist < distRow[j];
                distRow[j] = better ? newDist : distRow[j];
                pathRow[j] = better ? pathK : pathRow[j];
            }
        }
    }
}

bool validateResultDistributed(const std::vector<unsigned int>& dist,
                               const size_t numNodes,
                               const size_t rowStart,
                               const size_t localRows,
                               const int rank,
                               const int numProcs) {
    // 1. Diagonal should be zero
    unsigned long long localDiagFail = static_cast<unsigned long long>(numNodes);
    for (size_t li = 0; li < localRows; ++li) {
        const size_t i = rowStart + li;
        if (dist[li * numNodes + i] != 0) {
            localDiagFail = static_cast<unsigned long long>(i);
            break;
        }
    }

    unsigned long long globalDiagFail = 0;
    MPI_Allreduce(&localDiagFail, &globalDiagFail, 1, MPI_UNSIGNED_LONG_LONG,
                  MPI_MIN, MPI_COMM_WORLD);
    if (globalDiagFail < static_cast<unsigned long long>(numNodes)) {
        if (rank == 0) {
            printf("Validation failed: diagonal element [%llu,%llu] is not zero\n",
                   globalDiagFail, globalDiagFail);
        }
        return false;
    }

    // 2. Triangle inequality on a sample of paths
    const size_t sampleI = std::min(numNodes, static_cast<size_t>(10));
    const size_t sampleJ = std::min(numNodes, static_cast<size_t>(10));
    if (sampleI == 0 || sampleJ == 0) {
        return true;
    }

    // Gather the first sampleI complete rows.
    std::vector<int> sampleCounts(numProcs, 0);
    std::vector<int> sampleDispls(numProcs, 0);
    size_t localSampleRowStart = 0;
    size_t localSampleRows = 0;
    if (rowStart < sampleI) {
        localSampleRowStart = rowStart;
        const size_t rowEnd = rowStart + localRows;
        const size_t sampleEnd = rowEnd < sampleI ? rowEnd : sampleI;
        localSampleRows = sampleEnd > localSampleRowStart ? sampleEnd - localSampleRowStart : 0;
    }
    {
        const size_t base = numNodes / static_cast<size_t>(numProcs);
        const size_t rem = numNodes % static_cast<size_t>(numProcs);
        for (int r = 0; r < numProcs; ++r) {
            const size_t st = static_cast<size_t>(r) * base +
                              std::min<size_t>(static_cast<size_t>(r), rem);
            const size_t cnt = base + (static_cast<size_t>(r) < rem ? 1u : 0u);
            if (st < sampleI) {
                const size_t end = (st + cnt) < sampleI ? (st + cnt) : sampleI;
                sampleCounts[r] = static_cast<int>((end - st) * numNodes);
                sampleDispls[r] = static_cast<int>(st * numNodes);
            }
        }
    }

    std::vector<unsigned int> localSampleData;
    if (localSampleRows > 0) {
        localSampleData.resize(localSampleRows * numNodes);
        const size_t srcStart = localSampleRowStart - rowStart;
        std::copy(dist.begin() + static_cast<long long>(srcStart * numNodes),
                  dist.begin() + static_cast<long long>((srcStart + localSampleRows) * numNodes),
                  localSampleData.begin());
    }

    std::vector<unsigned int> gatheredRows;
    unsigned int dummy = 0;
    if (rank == 0) {
        gatheredRows.resize(sampleI * numNodes);
    }
    MPI_Gatherv(localSampleRows > 0 ? localSampleData.data() : &dummy,
                static_cast<int>(localSampleRows * numNodes),
                MPI_UNSIGNED,
                rank == 0 ? gatheredRows.data() : &dummy,
                sampleCounts.data(), sampleDispls.data(), MPI_UNSIGNED,
                0, MPI_COMM_WORLD);

    // Gather the first sampleJ columns of every row.
    std::vector<int> prefixCounts(numProcs, 0);
    std::vector<int> prefixDispls(numProcs, 0);
    {
        const size_t base = numNodes / static_cast<size_t>(numProcs);
        const size_t rem = numNodes % static_cast<size_t>(numProcs);
        for (int r = 0; r < numProcs; ++r) {
            const size_t st = static_cast<size_t>(r) * base +
                              std::min<size_t>(static_cast<size_t>(r), rem);
            const size_t cnt = base + (static_cast<size_t>(r) < rem ? 1u : 0u);
            prefixCounts[r] = static_cast<int>(cnt * sampleJ);
            prefixDispls[r] = static_cast<int>(st * sampleJ);
        }
    }

    std::vector<unsigned int> localPrefix(localRows * sampleJ);
    for (size_t li = 0; li < localRows; ++li) {
        const unsigned int* row = dist.data() + li * numNodes;
        std::copy(row, row + sampleJ, localPrefix.begin() + static_cast<long long>(li * sampleJ));
    }

    std::vector<unsigned int> gatheredPrefix;
    if (rank == 0) {
        gatheredPrefix.resize(numNodes * sampleJ);
    }
    MPI_Gatherv(localRows > 0 ? localPrefix.data() : &dummy,
                static_cast<int>(localRows * sampleJ),
                MPI_UNSIGNED,
                rank == 0 ? gatheredPrefix.data() : &dummy,
                prefixCounts.data(), prefixDispls.data(), MPI_UNSIGNED,
                0, MPI_COMM_WORLD);

    int localValid = 1;
    if (rank == 0) {
        for (size_t i = 0; i < sampleI && localValid; ++i) {
            for (size_t j = 0; j < sampleJ && localValid; ++j) {
                for (size_t k = 0; k < numNodes; ++k) {
                    const unsigned int distIJ = gatheredRows[i * numNodes + j];
                    const unsigned int distIK = gatheredRows[i * numNodes + k];
                    const unsigned int distKJ = gatheredPrefix[k * sampleJ + j];
                    if (distIK < INF && distKJ < INF) {
                        if (distIK + distKJ < distIJ) {
                            printf("Validation failed: triangle inequality violated at [%zu,%zu,%zu]\n",
                                   i, j, k);
                            localValid = 0;
                            break;
                        }
                    }
                }
            }
        }
    }

    MPI_Bcast(&localValid, 1, MPI_INT, 0, MPI_COMM_WORLD);
    return localValid != 0;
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

    // Parse command line arguments
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            numNodes = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            printResults = true;
        } else if (strcmp(argv[i], "-h") == 0) {
            if (rank == 0) {
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 0;
        } else {
            if (rank == 0) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            usageError = true;
            break;
        }
    }
    if (usageError) {
        MPI_Finalize();
        return 1;
    }

    if (rank == 0) {
        printf("Floyd-Warshall All-Pairs Shortest Path Benchmark\n");
        printf("Number of nodes: %zu\n", numNodes);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // Block row distribution
    const size_t base = numNodes / static_cast<size_t>(numProcs);
    const size_t rem = numNodes % static_cast<size_t>(numProcs);
    const size_t rowStart = static_cast<size_t>(rank) * base +
                            std::min<size_t>(static_cast<size_t>(rank), rem);
    const size_t localRows = base + (static_cast<size_t>(rank) < rem ? 1u : 0u);
    const size_t localSize = localRows * numNodes;

    std::vector<int> rowCounts(numProcs);
    std::vector<int> rowDispls(numProcs);
    for (int r = 0; r < numProcs; ++r) {
        const size_t st = static_cast<size_t>(r) * base +
                          std::min<size_t>(static_cast<size_t>(r), rem);
        const size_t cnt = base + (static_cast<size_t>(r) < rem ? 1u : 0u);
        rowCounts[r] = static_cast<int>(cnt * numNodes);
        rowDispls[r] = static_cast<int>(st * numNodes);
    }

    std::vector<int> rowOwner(numNodes);
    for (size_t k = 0; k < numNodes; ++k) {
        if (base == 0) {
            rowOwner[k] = static_cast<int>(k);
        } else if (k < rem * (base + 1)) {
            rowOwner[k] = static_cast<int>(k / (base + 1));
        } else {
            rowOwner[k] = static_cast<int>(rem + (k - rem * (base + 1)) / base);
        }
    }

    std::vector<unsigned int> dist(localSize > 0 ? localSize : 1);
    std::vector<unsigned int> path(localSize > 0 ? localSize : 1);

    // Initialize distance matrix on rank 0 and distribute row blocks
    if (rank == 0) {
        printf("Initializing graph...\n");
    }
    std::vector<unsigned int> fullDist;
    if (rank == 0) {
        fullDist.resize(numNodes * numNodes > 0 ? numNodes * numNodes : 1);
        initializeDistanceMatrix(fullDist, numNodes, 1, MAX_DISTANCE);
    }
    unsigned int dummy = 0;
    MPI_Scatterv(rank == 0 ? fullDist.data() : &dummy,
                 rowCounts.data(), rowDispls.data(), MPI_UNSIGNED,
                 dist.data(), static_cast<int>(localSize), MPI_UNSIGNED,
                 0, MPI_COMM_WORLD);
    if (rank == 0) {
        std::vector<unsigned int>().swap(fullDist);
    }
    initializePathMatrixLocal(path, rowStart, localRows, numNodes);

    if (rank == 0) {
        printf("Computing shortest paths...\n");
    }
    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    floydWarshallDistributed(dist, path, numNodes, rowStart, localRows, rank,
                             rowOwner);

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

    // Print results for external validation (integer hash-based)
    if (printResults) {
        std::vector<unsigned int> full;
        if (rank == 0) {
            full.resize(numNodes * numNodes);
        }
        MPI_Gatherv(localSize > 0 ? dist.data() : &dummy,
                    static_cast<int>(localSize), MPI_UNSIGNED,
                    rank == 0 ? (full.empty() ? &dummy : full.data()) : &dummy,
                    rowCounts.data(), rowDispls.data(), MPI_UNSIGNED,
                    0, MPI_COMM_WORLD);
        if (rank == 0) {
            print_results_int(full, "DistanceMatrix");
        }
    }

    // Validation
    bool valid = true;
    if (validate) {
        if (rank == 0) {
            printf("Validating result...\n");
        }
        valid = validateResultDistributed(dist, numNodes, rowStart, localRows,
                                          rank, numProcs);
        if (rank == 0) {
            if (valid) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
            }
        }
    }

    MPI_Finalize();
    return valid ? 0 : 1;
}
