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

static_assert(sizeof(unsigned int) == 4, "MPI_UNSIGNED / hash semantics assume 32-bit unsigned int");

// Index calculation for flattened (column-major) 2D array:
// element (i,j) [source i, destination j] lives at j*n + i.
// A contiguous block of columns j is therefore a contiguous chunk of the
// original flat array, which is exactly what this MPI decomposition owns.
inline constexpr size_t idx2(const size_t i, const size_t j, const size_t n) noexcept {
    return j * n + i;
}

// ---------------------------------------------------------------------------
// Distributed layout
// ---------------------------------------------------------------------------
// 1-D block decomposition over destination columns j.  Rank r owns a
// contiguous range of columns [jStart(r), jStart(r)+cols(r)); its local
// dist/path buffers are the corresponding contiguous slices of the original
// flat arrays (column-major within the slice: index jc*n + i).
//
// For intermediate node k every rank needs column k, D[i][k] for all i
// (one vector of length n).  The owner of column k supplies it with a
// (non-blocking) broadcast; no other data movement is needed inside the
// iteration because D[k][j] for owned j is held locally by the rank owning j.
//
// Loop order is reordered to k, j(local), i.  Within a fixed k the updates
// for distinct (i,j) are independent, and column k / row k elements used as
// inputs are invariant during iteration k (their candidate value equals
// themselves because D[k][k]==0), so the reordering -- and updating column
// k+1 before broadcasting it for iteration k+1 -- preserves the exact
// in-place Floyd-Warshall semantics of the serial code.
//
// The i-loop is contiguous for dist, path and the pivot column, enabling
// auto-vectorisation, unlike the serial j-strided inner loop.
// ---------------------------------------------------------------------------

struct Partition {
    std::vector<size_t> colStart; // size P
    std::vector<size_t> colCount; // size P
    std::vector<int> owner;       // size n: rank owning column k
};

static Partition makePartition(size_t n, int rank, int size) {
    Partition p;
    p.colStart.assign(size, 0);
    p.colCount.assign(size, 0);
    const size_t base = (size > 0) ? n / static_cast<size_t>(size) : n;
    const size_t rem = (size > 0) ? n % static_cast<size_t>(size) : 0;
    size_t start = 0;
    for (int r = 0; r < size; ++r) {
        const size_t cnt = base + (static_cast<size_t>(r) < rem ? 1 : 0);
        p.colStart[r] = start;
        p.colCount[r] = cnt;
        start += cnt;
    }
    p.owner.assign(n, 0);
    for (int r = 0; r < size; ++r) {
        for (size_t c = 0; c < p.colCount[r]; ++c) {
            p.owner[p.colStart[r] + c] = r;
        }
    }
    (void)rank;
    return p;
}

// Generate exactly the values the serial code would place in this rank's
// flat slice [flatBegin, flatBegin+localElems) of the distance matrix.
// rand_r is a sequential generator, so the state is advanced past the
// preceding elements (O(n^2) total work, negligible against O(n^3) compute),
// then the owned elements are produced with the identical expression.
static void initializeDistanceSlice(std::vector<unsigned int>& distLocal,
                                    const size_t numNodes,
                                    const size_t jStart, const size_t cols,
                                    const unsigned int rangeMin,
                                    const unsigned int rangeMax) {
    unsigned int seed = 42;
    const double range = static_cast<double>(rangeMax - rangeMin) + 1.0;
    const size_t flatBegin = jStart * numNodes;
    const size_t localElems = cols * numNodes;
    for (size_t s = 0; s < flatBegin; ++s) {
        (void)rand_r(&seed);
    }
    for (size_t e = 0; e < localElems; ++e) {
        distLocal[e] = rangeMin + (unsigned int)(range * rand_r(&seed) / (double)RAND_MAX);
    }
    // Diagonal to zero: element (j,j) for every owned column j.
    for (size_t jc = 0; jc < cols; ++jc) {
        const size_t j = jStart + jc;
        distLocal[idx2(j, jc, numNodes)] = 0;
    }
}

// Serial initialisation sets path[(i,j)] = j for every (i,j) (both
// assignments in initializePathMatrix store the column index j there).
static void initializePathSlice(std::vector<unsigned int>& pathLocal,
                                const size_t numNodes,
                                const size_t jStart, const size_t cols) {
    (void)numNodes;
    for (size_t jc = 0; jc < cols; ++jc) {
        const unsigned int j = static_cast<unsigned int>(jStart + jc);
        unsigned int* __restrict__ col = pathLocal.data() + jc * numNodes;
        for (size_t i = 0; i < numNodes; ++i) {
            col[i] = j;
        }
    }
}

// Relax one owned destination column j using pivot column k (piv[i]=D[i][k])
// and the locally held D[k][j].
static inline void relaxColumn(unsigned int* __restrict__ colDist,
                               unsigned int* __restrict__ colPath,
                               const unsigned int* __restrict__ piv,
                               const size_t numNodes, const size_t k,
                               const unsigned int distKJ) {
    const unsigned int kk = static_cast<unsigned int>(k);
    for (size_t i = 0; i < numNodes; ++i) {
        const unsigned int newDist = piv[i] + distKJ;
        if (newDist < colDist[i]) {
            colDist[i] = newDist;
            colPath[i] = kk;
        }
    }
}

static void floydWarshallDistributed(std::vector<unsigned int>& distLocal,
                                     std::vector<unsigned int>& pathLocal,
                                     const size_t numNodes,
                                     const size_t jStart, const size_t cols,
                                     const int rank, const Partition& part) {
    if (numNodes == 0) return;
    const int nInt = static_cast<int>(numNodes);

    // Double-buffered pivot columns so the broadcast for iteration k+1 can
    // overlap the remaining column updates of iteration k.
    std::vector<unsigned int> pivot[2];
    pivot[0].assign(numNodes, 0);
    pivot[1].assign(numNodes, 0);
    int cur = 0;

    MPI_Request request;
    bool requestActive = false;

    auto localColPtr = [&](std::vector<unsigned int>& mat, size_t j) -> unsigned int* {
        return mat.data() + (j - jStart) * numNodes;
    };

    // Blocking broadcast of pivot column 0.
    {
        const int root = part.owner[0];
        if (rank == root) {
            std::memcpy(pivot[0].data(), localColPtr(distLocal, 0), numNodes * sizeof(unsigned int));
        }
        MPI_Bcast(pivot[0].data(), nInt, MPI_UNSIGNED, root, MPI_COMM_WORLD);
    }

    for (size_t k = 0; k < numNodes; ++k) {
        const unsigned int* __restrict__ piv = pivot[cur].data();
        const bool hasNext = (k + 1 < numNodes);
        const int nxt = 1 - cur;

        // Phase A: relax column k+1 first (if owned) so that its owner can
        // broadcast the up-to-date column k+1 for the next iteration.
        if (hasNext && k + 1 >= jStart && k + 1 < jStart + cols) {
            unsigned int* __restrict__ colD = localColPtr(distLocal, k + 1);
            relaxColumn(colD, localColPtr(pathLocal, k + 1), piv, numNodes, k, colD[k]);
        }

        // Phase B: start broadcasting pivot column k+1 into the spare buffer.
        if (hasNext) {
            const int rootNext = part.owner[k + 1];
            if (rank == rootNext) {
                std::memcpy(pivot[nxt].data(), localColPtr(distLocal, k + 1),
                            numNodes * sizeof(unsigned int));
            }
            MPI_Ibcast(pivot[nxt].data(), nInt, MPI_UNSIGNED, rootNext, MPI_COMM_WORLD, &request);
            requestActive = true;
        }

        // Phase C: relax all remaining owned columns; this overlaps the
        // in-flight broadcast of column k+1.
        for (size_t jc = 0; jc < cols; ++jc) {
            const size_t j = jStart + jc;
            if (hasNext && j == k + 1) continue; // already done in Phase A
            unsigned int* __restrict__ colD = distLocal.data() + jc * numNodes;
            relaxColumn(colD, pathLocal.data() + jc * numNodes, piv, numNodes, k, colD[k]);
        }

        if (requestActive) {
            MPI_Wait(&request, MPI_STATUS_IGNORE);
            requestActive = false;
            cur = nxt;
        }
    }
}

bool validateResult(const std::vector<unsigned int>& dist, const size_t numNodes) {
    // Basic sanity checks (identical to the serial code; runs on the
    // reassembled full matrix on rank 0).

    // 1. Diagonal should be zero
    for (size_t i = 0; i < numNodes; ++i) {
        if (dist[idx2(i, i, numNodes)] != 0) {
            printf("Validation failed: diagonal element [%zu,%zu] is not zero\n", i, i);
            return false;
        }
    }

    // 2. Triangle inequality: dist[i][k] + dist[k][j] >= dist[i][j]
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

    // Parse command line arguments (identical on all ranks).
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            numNodes = static_cast<size_t>(std::atoi(argv[++i]));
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
        fflush(stdout);
    }

    const Partition part = makePartition(numNodes, rank, size);
    const size_t jStart = part.colStart[rank];
    const size_t cols = part.colCount[rank];
    const size_t localElems = cols * numNodes;

    // Allocate local slices.
    std::vector<unsigned int> dist(localElems);
    std::vector<unsigned int> path(localElems);

    // Initialize (exactly the serial values for the owned slice).
    if (isRoot) { printf("Initializing graph...\n"); fflush(stdout); }
    initializeDistanceSlice(dist, numNodes, jStart, cols, 1, MAX_DISTANCE);
    initializePathSlice(path, numNodes, jStart, cols);

    // Run Floyd-Warshall (distributed).
    if (isRoot) { printf("Computing shortest paths...\n"); fflush(stdout); }
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();

    floydWarshallDistributed(dist, path, numNodes, jStart, cols, rank, part);

    MPI_Barrier(MPI_COMM_WORLD);
    const double elapsed = MPI_Wtime() - start;
    double maxElapsed = elapsed;
    MPI_Reduce(&elapsed, &maxElapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (isRoot) {
        const long ms = static_cast<long>(maxElapsed * 1000.0);
        printf("Computation time: %ld ms\n", ms);
        double ops = (double)numNodes * numNodes * numNodes;
        double gflops = (maxElapsed > 0.0) ? ops / maxElapsed / 1e9 : 0.0;
        printf("Performance: %.3f GOPS\n", gflops);
        fflush(stdout);
    }

    // Reassemble the full distance matrix on rank 0 when its hash / contents
    // are requested (-r) or validated (-v).  Column blocks are contiguous
    // flat slices, so MPI_Gatherv with per-rank counts/displacements
    // reconstructs the original flat ordering exactly.
    int exitCode = 0;
    if ((printResults || validate) && numNodes > 0) {
        std::vector<unsigned int> full;
        if (isRoot) full.assign(numNodes * numNodes, 0);

        std::vector<int> counts(size), displs(size);
        for (int r = 0; r < size; ++r) {
            counts[r] = static_cast<int>(part.colCount[r] * numNodes);
            displs[r] = static_cast<int>(part.colStart[r] * numNodes);
        }
        MPI_Gatherv(dist.data(), static_cast<int>(localElems), MPI_UNSIGNED,
                    isRoot ? full.data() : nullptr, counts.data(), displs.data(),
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
                    exitCode = 0;
                } else {
                    printf("Validation: FAILED\n");
                    exitCode = 1;
                }
            }
            fflush(stdout);
        }
    } else if (printResults || validate) { // numNodes == 0
        if (isRoot) {
            if (printResults) {
                const std::vector<unsigned int> empty;
                print_results_int(empty, "DistanceMatrix");
            }
            if (validate) printf("Validation: PASSED\n");
        }
    }

    MPI_Finalize();
    return exitCode;
}
