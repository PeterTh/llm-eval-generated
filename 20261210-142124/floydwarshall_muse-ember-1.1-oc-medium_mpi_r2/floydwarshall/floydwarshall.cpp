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

// ---------------------------------------------------------------------------
// MPI parallelization strategy (row-block decomposition)
//
// Memory layout: element (first, second) is stored at second*n + first, so
// for a fixed "second" index the n elements over "first" form one contiguous
// row.  In the k/i/j loops of Floyd-Warshall, i is exactly that fixed second
// index and j varies over the contiguous first index.  We therefore give each
// rank a contiguous block of rows (fixed i) of both dist and path:
//
//   * distIK = dist[k][i] is local to the owner of row i (no communication).
//   * distKJ = dist[j][k] is row k, identical for every rank.  Row k is
//     invariant during iteration k (its own update uses dist[k][k] == 0, so
//     newDist == distKJ, never strictly smaller), hence it can be broadcast
//     once per k before the local update and every rank then works purely on
//     its local rows -- no other communication is needed inside an iteration.
//   * Updates for different i are independent within iteration k, so this
//     decomposition is exact and preserves the original semantics (including
//     the path matrix updates).
//
// Communication per iteration is a single broadcast of one row (n integers);
// total received volume per rank is O(n^2) against O(n^3/p) local work.
// ---------------------------------------------------------------------------

void initializeDistanceLocal(unsigned int* __restrict__ distLocal,
                             const size_t localRows, const size_t numNodes,
                             const size_t rowStart,
                             const unsigned int rangeMin,
                             const unsigned int rangeMax) {
    // Reproduce the serial generator sequence exactly: the serial code fills
    // the whole matrix in flat order from seed 42.  This rank owns the flat
    // range [rowStart*n, (rowStart+localRows)*n), so advance the generator
    // past the preceding elements, then generate its own block.
    unsigned int seed = 42;
    const size_t skip = rowStart * numNodes;
    for (size_t s = 0; s < skip; ++s) {
        (void)rand_r(&seed);
    }
    const double range = static_cast<double>(rangeMax - rangeMin) + 1.0;
    const size_t total = localRows * numNodes;
    for (size_t idx = 0; idx < total; ++idx) {
        distLocal[idx] = rangeMin + (unsigned int)(range * rand_r(&seed) / (double)RAND_MAX);
    }
    // Set diagonal to zero (distance from node to itself is 0)
    for (size_t ii = 0; ii < localRows; ++ii) {
        const size_t i = rowStart + ii;
        distLocal[ii * numNodes + i] = 0;
    }
}

void initializePathLocal(unsigned int* __restrict__ pathLocal,
                         const size_t localRows, const size_t numNodes,
                         const size_t rowStart) {
    // Final state of the serial initializer is path[first][second] == second
    // for every element (both of its assignments produce that value).
    for (size_t ii = 0; ii < localRows; ++ii) {
        const unsigned int second = static_cast<unsigned int>(rowStart + ii);
        std::fill(pathLocal + ii * numNodes, pathLocal + (ii + 1) * numNodes, second);
    }
}

void floydWarshallLocal(unsigned int* __restrict__ distLocal,
                        unsigned int* __restrict__ pathLocal,
                        const size_t localRows, const size_t numNodes,
                        const size_t rowStart, const size_t rowsPerRank,
                        const int rank, MPI_Comm comm,
                        unsigned int* __restrict__ rowK) {
    for (size_t k = 0; k < numNodes; ++k) {
        const int owner = static_cast<int>(k / rowsPerRank);

        if (rank == owner) {
            // Row k lives in the owner's local block (second index == k).
            std::memcpy(rowK, distLocal + (k - rowStart) * numNodes,
                        numNodes * sizeof(unsigned int));
        }
        MPI_Bcast(rowK, static_cast<int>(numNodes), MPI_UNSIGNED, owner, comm);

        for (size_t ii = 0; ii < localRows; ++ii) {
            const size_t i = rowStart + ii;
            if (i == k) {
                // dist[k][k] == 0, so newDist == rowK[j] == dist[j][k]:
                // row k cannot improve during iteration k (see header note).
                continue;
            }
            unsigned int* __restrict__ rowI = distLocal + ii * numNodes;
            unsigned int* __restrict__ pathI = pathLocal + ii * numNodes;
            const unsigned int distIK = rowI[k];
            const unsigned int pathVal = static_cast<unsigned int>(k);

            // Inner loop over j: rowI, pathI and rowK are all contiguous in
            // j, and distIK is loop-invariant, so this vectorizes well.
#pragma GCC ivdep
            for (size_t j = 0; j < numNodes; ++j) {
                const unsigned int newDist = distIK + rowK[j];
                if (newDist < rowI[j]) {
                    rowI[j] = newDist;
                    pathI[j] = pathVal;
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
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    const bool isRoot = (rank == 0);

    size_t numNodes = 512;
    bool validate = false;
    bool printResults = false;

    // Parse command line arguments (identical on every rank)
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            numNodes = static_cast<size_t>(atoi(argv[++i]));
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
        printf("Floyd-Warshall All-Pairs Shortest Path Benchmark\n");
        printf("Number of nodes: %zu\n", numNodes);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // Block decomposition of the "second index" rows over the ranks.
    const size_t rowsPerRank =
        (numNodes + static_cast<size_t>(size) - 1) / static_cast<size_t>(size);
    const size_t rowsPerRankSafe = rowsPerRank == 0 ? 1 : rowsPerRank;
    size_t rowStart = 0, localRows = 0;
    if (numNodes > 0) {
        rowStart = std::min(numNodes,
                            static_cast<size_t>(rank) * rowsPerRankSafe);
        localRows = (rowStart < numNodes)
                        ? std::min(rowsPerRankSafe, numNodes - rowStart)
                        : 0;
    }

    std::vector<unsigned int> distLocal(localRows * numNodes);
    std::vector<unsigned int> pathLocal(localRows * numNodes);
    std::vector<unsigned int> rowK(numNodes);

    if (isRoot) printf("Initializing graph...\n");
    initializeDistanceLocal(distLocal.data(), localRows, numNodes, rowStart,
                            1, MAX_DISTANCE);
    initializePathLocal(pathLocal.data(), localRows, numNodes, rowStart);

    if (isRoot) printf("Computing shortest paths...\n");

    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();

    floydWarshallLocal(distLocal.data(), pathLocal.data(), localRows, numNodes,
                       rowStart, rowsPerRankSafe, rank, MPI_COMM_WORLD,
                       rowK.data());

    MPI_Barrier(MPI_COMM_WORLD);
    const double end = MPI_Wtime();
    const double elapsed = end - start;

    double durationMs = elapsed * 1000.0;
    if (isRoot) {
        printf("Computation time: %lld ms\n", static_cast<long long>(durationMs));
        // Floyd-Warshall has O(n^3) complexity
        double ops = static_cast<double>(numNodes) * numNodes * numNodes;
        double gflops = (elapsed > 0.0) ? ops / elapsed / 1e9 : 0.0;
        printf("Performance: %.3f GOPS\n", gflops);
    }

    // Gather the full matrix to rank 0 only when its contents are needed
    // (external results and/or validation); the timed computation above
    // needs no gather, and no other rank keeps a full copy at any time.
    std::vector<unsigned int> distFull;
    if (printResults || validate) {
        const int localCount = static_cast<int>(localRows * numNodes);
        std::vector<int> recvCounts(size), recvDispls(size);
        for (int r = 0; r < size; ++r) {
            size_t rStart = 0, rRows = 0;
            if (numNodes > 0) {
                rStart = std::min(numNodes,
                                  static_cast<size_t>(r) * rowsPerRankSafe);
                rRows = (rStart < numNodes)
                            ? std::min(rowsPerRankSafe, numNodes - rStart)
                            : 0;
            }
            recvCounts[r] = static_cast<int>(rRows * numNodes);
            recvDispls[r] = static_cast<int>(rStart * numNodes);
        }
        if (isRoot) distFull.assign(numNodes * numNodes, 0u);
        MPI_Gatherv(distLocal.data(), localCount, MPI_UNSIGNED,
                    isRoot ? distFull.data() : nullptr,
                    recvCounts.data(), recvDispls.data(), MPI_UNSIGNED,
                    0, MPI_COMM_WORLD);
    }

    int exitCode = 0;
    if (isRoot) {
        // Print results for external validation (integer hash-based)
        if (printResults) {
            print_results_int(distFull, "DistanceMatrix");
        }

        // Validation
        if (validate) {
            printf("Validating result...\n");
            bool valid = validateResult(distFull, numNodes);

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
