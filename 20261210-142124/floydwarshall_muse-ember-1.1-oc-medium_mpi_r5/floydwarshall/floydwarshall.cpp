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

// Index calculation for flattened 2D array (full matrix, used on rank 0
// after gathering, and by the validator; mirrors the original layout:
// element (i,j) -- row i, column j -- lives at j_ptr offset i*n+j).
inline constexpr size_t idx2(const size_t i, const size_t j, const size_t n) noexcept {
    return j * n + i;
}

// ---------------------------------------------------------------------------
// MPI row-block distribution
//
// Logical matrix D[i][j] (i = source row, j = destination column) is stored
// row-major.  Rows are split into p contiguous, near-equal blocks; rank r
// owns rows [row_start(r), row_start(r)+rows(r)) and stores only those rows
// in a contiguous local buffer (row r_local, column j at r_local*n + j).
//
// Floyd-Warshall iteration k needs, for every owned row i:
//     dik = D[i][k]    (a single local scalar per row)
//     row k: D[k][j]   for all j (the only off-process data needed)
// Row k itself is invariant during iteration k and is owned by exactly one
// rank, so one MPI_Bcast of n words per iteration supplies all ranks.
// Total per-rank communication is O(n^2) received / O(n^2/p) sent words and
// O(n) collective calls, against O(n^3/p) local work -- the standard,
// scalable 1-D distribution for this O(n^3) kernel.  The inner j-loop walks
// two contiguous rows, which is prefetch- and SIMD-friendly.
// ---------------------------------------------------------------------------

struct RowBlock {
    size_t start; // first owned row
    size_t count; // number of owned rows (may be 0 when p > n)
};

inline RowBlock rowBlockForRank(const size_t rank, const size_t n, const size_t p) noexcept {
    const size_t base = (p > 0) ? n / p : 0;
    const size_t rem  = (p > 0) ? n % p : 0;
    RowBlock b;
    b.count = base + (rank < rem ? 1 : 0);
    b.start = rank * base + std::min(rank, rem);
    return b;
}

inline size_t ownerOfRow(const size_t k, const size_t n, const size_t p) noexcept {
    const size_t base = n / p;
    const size_t rem  = n % p;
    const size_t wide = rem * (base + 1); // rows owned by the first rem ranks
    if (k < wide) {
        return k / (base + 1);
    }
    // Here base >= 1 (p > n implies wide == n > k, handled above).
    return rem + (k - wide) / base;
}

// Generate exactly the rows owned by this rank, bit-identical to the
// original sequential initialization: the original filled the flat array
// in order with rand_r(&seed) (seed starting at 42) and then zeroed the
// diagonal.  Replaying/discarding the same number of rand_r calls that
// precede this rank's first element reproduces its rows with no
// communication and only O(n^2/p) memory.  Path rows follow the original
// initialization, which sets path[i][j] = j for every (i,j).
void initializeLocalRows(std::vector<unsigned int>& dist,
                         std::vector<unsigned int>& path,
                         const size_t n, const size_t rowStart,
                         const unsigned int rangeMin,
                         const unsigned int rangeMax) {
    const size_t rows = dist.size() / n; // n > 0 whenever this is called with rows
    const double range = static_cast<double>(rangeMax - rangeMin) + 1.0;

    unsigned int seed = 42;
    const size_t skip = rowStart * n;
    for (size_t t = 0; t < skip; ++t) {
        (void)rand_r(&seed);
    }
    for (size_t t = 0; t < rows * n; ++t) {
        dist[t] = rangeMin + (unsigned int)(range * rand_r(&seed) / (double)RAND_MAX);
    }
    for (size_t r = 0; r < rows; ++r) {
        const size_t i = rowStart + r;
        dist[r * n + i] = 0; // diagonal
        unsigned int* __restrict__ prow = &path[r * n];
        for (size_t j = 0; j < n; ++j) {
            prow[j] = static_cast<unsigned int>(j);
        }
    }
}

// MPI Floyd-Warshall over the local row block.  rowk is a scratch buffer
// holding the broadcast of row k.
void floydWarshallMPI(std::vector<unsigned int>& dist,
                      std::vector<unsigned int>& path,
                      const size_t n, const size_t rank, const size_t p,
                      const RowBlock block) {
    std::vector<unsigned int> rowk(n);
    const size_t rows = block.count;

    for (size_t k = 0; k < n; ++k) {
        const size_t owner = ownerOfRow(k, n, p);
        if (rank == owner) {
            const size_t r = k - block.start;
            std::memcpy(rowk.data(), &dist[r * n], n * sizeof(unsigned int));
        }
        MPI_Bcast(rowk.data(), static_cast<int>(n), MPI_UNSIGNED,
                  static_cast<int>(owner), MPI_COMM_WORLD);

        const unsigned int* __restrict__ krow = rowk.data();
        const unsigned int kk = static_cast<unsigned int>(k);
        for (size_t r = 0; r < rows; ++r) {
            unsigned int* __restrict__ drow = &dist[r * n];
            const unsigned int dik = drow[k];
            if (dik >= INF) {
                continue; // cannot improve any entry in this row
            }
            unsigned int* __restrict__ prow = &path[r * n];
            for (size_t j = 0; j < n; ++j) {
                const unsigned int nd = dik + krow[j];
                if (nd < drow[j]) {
                    drow[j] = nd;
                    prow[j] = kk;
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
    int rankInt = 0, sizeInt = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rankInt);
    MPI_Comm_size(MPI_COMM_WORLD, &sizeInt);
    const size_t rank = static_cast<size_t>(rankInt);
    const size_t p = static_cast<size_t>(sizeInt);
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

    const RowBlock block = rowBlockForRank(rank, numNodes, p);

    // Allocate only this rank's rows of both matrices.
    std::vector<unsigned int> dist(block.count * numNodes);
    std::vector<unsigned int> path(block.count * numNodes);

    if (isRoot) printf("Initializing graph...\n");
    if (numNodes > 0 && block.count > 0) {
        initializeLocalRows(dist, path, numNodes, block.start, 1, MAX_DISTANCE);
    }

    if (isRoot) printf("Computing shortest paths...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();

    if (numNodes > 0) {
        floydWarshallMPI(dist, path, numNodes, rank, p, block);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    const double elapsed = MPI_Wtime() - start;
    const long durationMs = static_cast<long>(elapsed * 1000.0);

    if (isRoot) {
        printf("Computation time: %ld ms\n", durationMs);
        double ops = (double)numNodes * numNodes * numNodes;
        double gflops = (elapsed > 0.0) ? ops / elapsed / 1e9 : 0.0;
        printf("Performance: %.3f GOPS\n", gflops);
    }

    // Gather the full matrix on rank 0 only when it will be consumed
    // (result printing / validation); the gather itself is O(n^2).
    int exitCode = 0;
    if (printResults || validate) {
        std::vector<unsigned int> full;
        unsigned int* fullPtr = nullptr;
        if (isRoot) {
            full.assign(numNodes * numNodes, 0);
            fullPtr = full.data();
        }
        std::vector<int> counts(p), displs(p);
        for (size_t r = 0; r < p; ++r) {
            const RowBlock b = rowBlockForRank(r, numNodes, p);
            counts[r] = static_cast<int>(b.count * numNodes);
            displs[r] = static_cast<int>(b.start * numNodes);
        }
        MPI_Gatherv(dist.data(), static_cast<int>(block.count * numNodes),
                    MPI_UNSIGNED, fullPtr, counts.data(), displs.data(),
                    MPI_UNSIGNED, 0, MPI_COMM_WORLD);

        if (isRoot) {
            if (printResults) {
                print_results_int(full, "DistanceMatrix");
            }
            if (validate) {
                printf("Validating result...\n");
                const bool valid = validateResult(full, numNodes);
                if (valid) {
                    printf("Validation: PASSED\n");
                } else {
                    printf("Validation: FAILED\n");
                    exitCode = 1;
                }
            }
        }
    }

    MPI_Finalize();
    return exitCode;
}
