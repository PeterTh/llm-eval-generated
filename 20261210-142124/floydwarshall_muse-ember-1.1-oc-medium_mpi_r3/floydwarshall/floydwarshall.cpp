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

static_assert(sizeof(unsigned int) == 4, "this benchmark assumes 32-bit unsigned int");

// Index calculation for flattened 2D array (column-major: idx2(i,j) = j*n + i)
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

// MPI-uniform block row distribution: row j lives on exactly one rank.
struct RowDistribution {
    std::vector<int> counts;      // rows per rank
    std::vector<int> starts;      // first row per rank
    std::vector<int> rowOwner;    // owner rank per row
    size_t localStart = 0;
    size_t localCount = 0;
};

RowDistribution makeRowDistribution(size_t n, int rank, int size) {
    RowDistribution d;
    d.counts.assign(size, 0);
    d.starts.assign(size, 0);
    d.rowOwner.assign(n, 0);
    const size_t base = (size > 0) ? n / static_cast<size_t>(size) : 0;
    const size_t rem = (size > 0) ? n % static_cast<size_t>(size) : 0;
    size_t cur = 0;
    for (int r = 0; r < size; ++r) {
        const size_t cnt = base + (static_cast<size_t>(r) < rem ? 1 : 0);
        d.counts[r] = static_cast<int>(cnt);
        d.starts[r] = static_cast<int>(cur);
        for (size_t j = 0; j < cnt; ++j) d.rowOwner[cur + j] = r;
        if (r == rank) {
            d.localStart = cur;
            d.localCount = cnt;
        }
        cur += cnt;
    }
    return d;
}

// Distributed Floyd-Warshall.
//
// Each rank owns a contiguous band of rows j of dist/path.  For intermediate
// node k the whole row k (dist[k*n + i], i.e. distIK for every i) is needed
// by every rank, while distKJ = dist[j*n + k] is local to the owner of row j.
// Hence each iteration is: owner broadcasts row k (n words), then every rank
// relaxes its own rows with no further communication:
//     dist[j][i] = min(dist[j][i], dist[k][i] + dist[j][k])
// Communication is O(n^2) words total vs O(n^3/p) local work.
// Storage remains column-major (idx2), identical to the sequential code, so a
// gathered matrix is bit-identical to the sequential result.
void floydWarshallMPI(std::vector<unsigned int>& dist,
                      std::vector<unsigned int>& path,
                      const size_t numNodes,
                      const RowDistribution& distb,
                      MPI_Comm comm) {
    int mpiRank = 0;
    MPI_Comm_rank(comm, &mpiRank);

    const size_t n = numNodes;
    const size_t localStart = distb.localStart;
    const size_t localCount = distb.localCount;
    const size_t localEnd = localStart + localCount;

    unsigned int* __restrict__ distData = dist.data();
    unsigned int* __restrict__ pathData = path.data();
    std::vector<unsigned int> rowK(n);

    if (n == 0 || localCount == 0) {
        // Still participate in every broadcast so all ranks stay in sync.
        if (n != 0) {
            for (size_t k = 0; k < n; ++k) {
                const int owner = distb.rowOwner[k];
                if (owner == mpiRank) {
                    // localCount==0 => this rank owns no row, cannot be owner.
                }
                MPI_Bcast(rowK.data(), static_cast<int>(n), MPI_UNSIGNED, owner, comm);
            }
        }
        return;
    }

    for (size_t k = 0; k < n; ++k) {
        const int owner = distb.rowOwner[k];
        if (k >= localStart && k < localEnd) {
            std::memcpy(rowK.data(), distData + (k - localStart) * n,
                        n * sizeof(unsigned int));
        }
        MPI_Bcast(rowK.data(), static_cast<int>(n), MPI_UNSIGNED, owner, comm);

        const unsigned int* __restrict__ kRow = rowK.data();

        for (size_t jj = 0; jj < localCount; ++jj) {
            unsigned int* __restrict__ distRow = distData + jj * n;
            unsigned int* __restrict__ pathRow = pathData + jj * n;
            const unsigned int distKJ = distRow[k];  // dist[j][k], local

            // Contiguous relaxation over i: distRow[i] = min(distRow[i], kRow[i]+distKJ).
            // Both rows are contiguous unit-stride streams, which auto-vectorizes
            // (masked compare/blend) at -O3 -march=native.  kRow is a private
            // copy, so __restrict__ is exact in every case.
#pragma GCC ivdep
            for (size_t i = 0; i < n; ++i) {
                const unsigned int newDist = kRow[i] + distKJ;
                if (newDist < distRow[i]) {
                    distRow[i] = newDist;
                    pathRow[i] = static_cast<unsigned int>(k);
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

    // Parse command line arguments (identically on every rank)
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            numNodes = atoi(argv[++i]);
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

    const size_t n = numNodes;
    RowDistribution distb = makeRowDistribution(n, rank, size);
    const size_t localCount = distb.localCount;

    // Root generates the initial matrix with exactly the sequential
    // rand_r stream, then scatters contiguous row bands.  This keeps the
    // initial matrix bit-identical to the sequential program.
    std::vector<unsigned int> fullDist;
    if (isRoot) {
        fullDist.assign(n * n, 0u);
        if (n != 0) initializeDistanceMatrix(fullDist, n, 1, MAX_DISTANCE);
    }

    std::vector<unsigned int> dist(localCount * n);
    std::vector<unsigned int> path(localCount * n);

    {
        std::vector<int> sendCounts(size), sendOffsets(size);
        for (int r = 0; r < size; ++r) {
            sendCounts[r] = static_cast<int>(static_cast<size_t>(distb.counts[r]) * n);
            sendOffsets[r] = static_cast<int>(static_cast<size_t>(distb.starts[r]) * n);
        }
        MPI_Scatterv(isRoot ? fullDist.data() : nullptr, sendCounts.data(), sendOffsets.data(),
                     MPI_UNSIGNED, dist.data(), static_cast<int>(localCount * n),
                     MPI_UNSIGNED, 0, MPI_COMM_WORLD);
    }
    if (isRoot) {
        std::vector<unsigned int>().swap(fullDist);  // free root's spare copy
    }

    // Path initialization, sequential semantics for owned rows:
    // path[row][col] = row for every column (see analysis of the original
    // double assignment; both writes yield the row index at each element).
    for (size_t jj = 0; jj < localCount; ++jj) {
        const unsigned int row = static_cast<unsigned int>(distb.localStart + jj);
        std::fill(path.begin() + jj * n, path.begin() + (jj + 1) * n, row);
    }

    if (isRoot) printf("Initializing graph...\n");
    if (isRoot) printf("Computing shortest paths...\n");

    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();

    floydWarshallMPI(dist, path, n, distb, MPI_COMM_WORLD);

    const double end = MPI_Wtime();
    MPI_Barrier(MPI_COMM_WORLD);
    const double elapsed = (rank == 0) ? (MPI_Wtime() - start) : 0.0;
    (void)end;

    const long long durationMs = static_cast<long long>(elapsed * 1000.0);

    if (isRoot) {
        printf("Computation time: %lld ms\n", durationMs);
        double ops = (double)n * (double)n * (double)n;
        double secs = elapsed > 0.0 ? elapsed : 1e-9;
        double gflops = ops / secs / 1e9;
        printf("Performance: %.3f GOPS\n", gflops);
    }

    // Gather the full matrix on the root only when it is needed for output
    // or validation, preserving the sequential flat ordering for the hash.
    std::vector<unsigned int> gathered;
    if (printResults || validate) {
        if (isRoot) gathered.assign(n * n, 0u);
        std::vector<int> recvCounts(size), recvOffsets(size);
        for (int r = 0; r < size; ++r) {
            recvCounts[r] = static_cast<int>(static_cast<size_t>(distb.counts[r]) * n);
            recvOffsets[r] = static_cast<int>(static_cast<size_t>(distb.starts[r]) * n);
        }
        MPI_Gatherv(dist.data(), static_cast<int>(localCount * n), MPI_UNSIGNED,
                    isRoot ? gathered.data() : nullptr, recvCounts.data(), recvOffsets.data(),
                    MPI_UNSIGNED, 0, MPI_COMM_WORLD);
    }

    if (printResults && isRoot) {
        print_results_int(gathered, "DistanceMatrix");
    }

    int exitCode = 0;
    if (validate) {
        if (isRoot) {
            printf("Validating result...\n");
            bool valid = validateResult(gathered, n);
            if (valid) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
                exitCode = 1;
            }
        }
        // Propagate a validation failure from the root to all ranks.
        MPI_Bcast(&exitCode, 1, MPI_INT, 0, MPI_COMM_WORLD);
    }

    MPI_Finalize();
    return exitCode;
}
