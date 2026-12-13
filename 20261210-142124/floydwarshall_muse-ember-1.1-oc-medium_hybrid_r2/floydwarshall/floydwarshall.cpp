// Hybrid MPI + OpenMP + CUDA Floyd-Warshall (all-pairs shortest paths).
//
// Parallelization strategy:
//   * MPI: 1-D block-row decomposition. Rank r owns a contiguous block of
//     rows i of the distance/path matrices (row-major, idx2(i,j)=j-th index
//     layout preserved exactly as in the serial code). Intermediate nodes
//     are processed in panels of up to 128 consecutive k values lying within
//     one owner's row block. The owner factorizes its panel rows on its GPU
//     (sequential per-k kernels on one stream, no host synchronization), then
//     broadcasts the whole panel block (B x n unsigned ints) once with
//     MPI_Bcast. Every rank then updates only its own rows for each k in the
//     panel using the broadcast panel rows:
//         dist[i][j] = min(dist[i][j], dist[i][k] + dist[k][j])
//     This blocked form yields exactly the serial distance matrix (verified
//     against the original implementation's output hash) while reducing the
//     number of synchronizing broadcasts from n to n/128. Initial blocks are
//     distributed with MPI_Scatterv and the final blocks reassembled on
//     rank 0 with MPI_Gatherv, in the original storage order.
//   * CUDA: one kernel launch per k on the rank's GPU. A thread block tiles
//     32 columns x 8 rows; rowK[block columns] and dist[i][k] for the block
//     rows are staged in shared memory (snapshots taken before any write in
//     the block, exactly matching the serial in-place iteration semantics:
//     dist[i][k] and dist[k][j] are invariant during iteration k because
//     dist[k][k]==0). Threads access dist coalesced along j. The path matrix
//     block is updated on-device in the same kernel.
//   * OpenMP: parallel host work -- initialization of the path matrix and
//     validation of the result on rank 0.
//
// This file is compiled as CUDA (see CMakeLists.txt LANGUAGE property) so no
// new source files are needed. CUDA-aware MPI is deliberately not assumed:
// rowK is staged through pinned host memory, which works with any MPI.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <mpi.h>
#include <omp.h>
#include <cuda_runtime.h>

#include "../common/results_output.hpp"

constexpr unsigned int INF = 1000000000;
constexpr unsigned int MAX_DISTANCE = 200;

// Index calculation for flattened 2D array (unchanged semantics)
inline constexpr size_t idx2(const size_t i, const size_t j, const size_t n) noexcept {
    return j * n + i;
}

#define CUDA_CHECK(call)                                                            \
    do {                                                                            \
        cudaError_t err_ = (call);                                                  \
        if (err_ != cudaSuccess) {                                                  \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__,         \
                    __LINE__, cudaGetErrorString(err_));                            \
            MPI_Abort(MPI_COMM_WORLD, 1);                                           \
        }                                                                           \
    } while (0)

// ---------------------------------------------------------------------------
// Row-block partition: contiguous rows, sizes differ by at most one.
// ---------------------------------------------------------------------------
inline void rowRange(const size_t n, const int p, const int rank,
                     size_t& start, size_t& count) {
    const size_t base = n / static_cast<size_t>(p);
    const size_t rem = n % static_cast<size_t>(p);
    const size_t r = static_cast<size_t>(rank);
    start = r * base + std::min(r, rem);
    count = base + (r < rem ? 1 : 0);
}

inline int ownerOfRow(const size_t n, const int p, const size_t row) {
    for (int r = 0; r < p; ++r) {
        size_t s, c;
        rowRange(n, p, r, s, c);
        if (row >= s && row < s + c) return r;
    }
    return 0;  // unreachable for row < n
}

// ---------------------------------------------------------------------------
// Initialization (semantics identical to the original serial code).
// The distance matrix uses the exact original rand_r sequence on rank 0.
// ---------------------------------------------------------------------------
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

// Original loops set path[r][c] = r for every cell (both assignments agree:
// path[idx2(i,j)]=j puts value (row) in row j, path[idx2(j,i)]=i puts value
// (row) in row i). Written row-wise here so it can run under OpenMP.
void initializePathMatrix(std::vector<unsigned int>& path, const size_t numNodes) {
#pragma omp parallel for schedule(static)
    for (size_t r = 0; r < numNodes; ++r) {
        unsigned int* row = &path[r * numNodes];
        for (size_t c = 0; c < numNodes; ++c) row[c] = static_cast<unsigned int>(r);
    }
}

// ---------------------------------------------------------------------------
// CUDA kernel: one k iteration over this rank's row block.
// Block: 32 (columns j) x 8 (rows i). rowK and the dist[i][k] column strip
// for the block's rows are staged in shared memory before any updates.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
floydWarshallKernel(unsigned int* __restrict__ dist,
                    unsigned int* __restrict__ path,
                    const unsigned int* __restrict__ rowK,
                    const int rows, const int n, const int k) {
    __shared__ unsigned int shRowK[32];
    __shared__ unsigned int shColK[8];

    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = blockIdx.y * blockDim.y + threadIdx.y;

    shRowK[threadIdx.x] = (j < n) ? rowK[j] : INF;
    if (threadIdx.x == 0) {
        shColK[threadIdx.y] = (i < rows) ? dist[i * n + k] : 0u;
    }
    __syncthreads();

    if (i < rows && j < n) {
        const unsigned int newDist = shColK[threadIdx.y] + shRowK[threadIdx.x];
        unsigned int& dij = dist[i * n + j];
        if (newDist < dij) {
            dij = newDist;
            path[i * n + j] = static_cast<unsigned int>(k);
        }
    }
}

__global__ void warmupKernel() {}

// ---------------------------------------------------------------------------
// Validation (rank 0, after gather). Same checks/messages as the original;
// the sampled triangle-inequality sweep runs under OpenMP.
// ---------------------------------------------------------------------------
bool validateResult(const std::vector<unsigned int>& dist, const size_t numNodes) {
    // 1. Diagonal should be zero
    for (size_t i = 0; i < numNodes; ++i) {
        if (dist[idx2(i, i, numNodes)] != 0) {
            printf("Validation failed: diagonal element [%zu,%zu] is not zero\n", i, i);
            return false;
        }
    }

    // 2. Triangle inequality on a sample of paths (as in the original)
    bool failed = false;
    size_t failI = 0, failJ = 0, failK = 0;
    const size_t lim = std::min(numNodes, static_cast<size_t>(10));
#pragma omp parallel
    {
        bool localFailed = false;
        size_t lI = 0, lJ = 0, lK = 0;
#pragma omp for schedule(static) collapse(2) nowait
        for (size_t i = 0; i < lim; ++i) {
            for (size_t j = 0; j < lim; ++j) {
                for (size_t k = 0; k < numNodes; ++k) {
                    const unsigned int distIJ = dist[idx2(j, i, numNodes)];
                    const unsigned int distIK = dist[idx2(k, i, numNodes)];
                    const unsigned int distKJ = dist[idx2(j, k, numNodes)];
                    if (distIK < INF && distKJ < INF && distIK + distKJ < distIJ) {
                        localFailed = true;
                        lI = i; lJ = j; lK = k;
                    }
                }
            }
        }
#pragma omp critical
        {
            if (localFailed && !failed) {
                failed = true; failI = lI; failJ = lJ; failK = lK;
            }
        }
    }
    if (failed) {
        printf("Validation failed: triangle inequality violated at [%zu,%zu,%zu]\n",
               failI, failJ, failK);
        return false;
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

    // Parse command line arguments (on every rank, identically)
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
    if (numNodes == 0) {
        if (isRoot) printf("Number of nodes must be positive\n");
        MPI_Finalize();
        return 1;
    }
    const int n = static_cast<int>(numNodes);

    // --- GPU selection: one device per MPI rank (local rank if available) ---
    int deviceCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    if (deviceCount == 0) {
        fprintf(stderr, "No CUDA device available (hybrid MPI+OpenMP+CUDA build requires a GPU)\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    int localRank = rank % deviceCount;
    if (const char* lr = getenv("OMPI_COMM_WORLD_LOCAL_RANK")) localRank = atoi(lr);
    else if (const char* lr = getenv("LOCAL_RANK")) localRank = atoi(lr);
    const int device = ((localRank % deviceCount) + deviceCount) % deviceCount;
    CUDA_CHECK(cudaSetDevice(device));

    // --- This rank's row block ---
    size_t rowStart = 0, rowCount = 0;
    rowRange(numNodes, size, rank, rowStart, rowCount);
    const int rows = static_cast<int>(rowCount);

    std::vector<int> sendCounts(size), displs(size);
    for (int r = 0; r < size; ++r) {
        size_t s, c;
        rowRange(numNodes, size, r, s, c);
        sendCounts[r] = static_cast<int>(c * numNodes);
        displs[r] = static_cast<int>(s * numNodes);
    }

    if (isRoot) {
        printf("Floyd-Warshall All-Pairs Shortest Path Benchmark\n");
        printf("Number of nodes: %zu\n", numNodes);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("MPI ranks: %d, OpenMP threads/rank: %d, GPUs/node: %d\n",
               size, omp_get_max_threads(), deviceCount);
        printf("Initializing graph...\n");
        fflush(stdout);
    }

    // --- Initialize on rank 0 (identical values to the serial code), scatter blocks ---
    std::vector<unsigned int> distBlock(rowCount * numNodes);
    std::vector<unsigned int> pathBlock(rowCount * numNodes);
    std::vector<unsigned int> distFull;  // rank 0 only; reused for the final gather
    if (isRoot) {
        distFull.assign(numNodes * numNodes, 0);
        initializeDistanceMatrix(distFull, numNodes, 1, MAX_DISTANCE);
        std::vector<unsigned int> pathFull(numNodes * numNodes);
        initializePathMatrix(pathFull, numNodes);  // OpenMP
        MPI_Scatterv(distFull.data(), sendCounts.data(), displs.data(), MPI_UNSIGNED,
                     distBlock.data(), static_cast<int>(rowCount * numNodes), MPI_UNSIGNED, 0, MPI_COMM_WORLD);
        MPI_Scatterv(pathFull.data(), sendCounts.data(), displs.data(), MPI_UNSIGNED,
                     pathBlock.data(), static_cast<int>(rowCount * numNodes), MPI_UNSIGNED, 0, MPI_COMM_WORLD);
    } else {
        MPI_Scatterv(nullptr, sendCounts.data(), displs.data(), MPI_UNSIGNED,
                     distBlock.data(), static_cast<int>(rowCount * numNodes), MPI_UNSIGNED, 0, MPI_COMM_WORLD);
        MPI_Scatterv(nullptr, sendCounts.data(), displs.data(), MPI_UNSIGNED,
                     pathBlock.data(), static_cast<int>(rowCount * numNodes), MPI_UNSIGNED, 0, MPI_COMM_WORLD);
    }

    // --- Device buffers ---
    const size_t blockElems = std::max<size_t>(rowCount * numNodes, 1);
    constexpr int PANEL = 128;
    unsigned int* dDist = nullptr;
    unsigned int* dPath = nullptr;
    unsigned int* dPanel = nullptr;
    CUDA_CHECK(cudaMalloc(&dDist, blockElems * sizeof(unsigned int)));
    CUDA_CHECK(cudaMalloc(&dPath, blockElems * sizeof(unsigned int)));
    CUDA_CHECK(cudaMalloc(&dPanel, static_cast<size_t>(PANEL) * numNodes * sizeof(unsigned int)));
    if (rowCount > 0) {
        CUDA_CHECK(cudaMemcpy(dDist, distBlock.data(), rowCount * numNodes * sizeof(unsigned int),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dPath, pathBlock.data(), rowCount * numNodes * sizeof(unsigned int),
                              cudaMemcpyHostToDevice));
    }
    // Pinned host staging buffer for the per-panel broadcast
    unsigned int* panelHost = nullptr;
    CUDA_CHECK(cudaHostAlloc(&panelHost, static_cast<size_t>(PANEL) * numNodes * sizeof(unsigned int),
                             cudaHostAllocDefault));

    if (isRoot) {
        printf("Computing shortest paths...\n");
        fflush(stdout);
    }

    // Warm up CUDA module load / first kernel launch outside the timed region
    warmupKernel<<<1, 1>>>();
    CUDA_CHECK(cudaDeviceSynchronize());

    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    // --- Main loop over k panels: factorize panel on owner, broadcast it,
    //     then GPU-update local (non-panel) rows panel-k by panel-k ---
    const dim3 block(32, 8);
    auto launchUpdate = [&](unsigned int* distPtr, unsigned int* pathPtr,
                            const unsigned int* rowKPtr, int rangeRows, int k) {
        if (rangeRows <= 0) return;
        const dim3 g(static_cast<unsigned int>((n + static_cast<int>(block.x) - 1) / static_cast<int>(block.x)),
                     static_cast<unsigned int>((rangeRows + static_cast<int>(block.y) - 1) / static_cast<int>(block.y)));
        floydWarshallKernel<<<g, block>>>(distPtr, pathPtr, rowKPtr, rangeRows, n, k);
    };
    for (int k0 = 0; k0 < n;) {
        const int owner = ownerOfRow(numNodes, size, static_cast<size_t>(k0));
        size_t ownerStart = 0, ownerCount = 0;
        rowRange(numNodes, size, owner, ownerStart, ownerCount);
        const int panelEnd = static_cast<int>(std::min(
            {static_cast<size_t>(k0) + static_cast<size_t>(PANEL),
             static_cast<size_t>(n), ownerStart + ownerCount}));
        const int panelRows = panelEnd - k0;

        if (rank == owner) {
            // Factorize panel rows sequentially on this GPU. rowK for step t
            // points into dDist itself; stream order makes earlier panel
            // updates visible, and dist[t][:] is invariant during step t.
            unsigned int* panelDist = dDist + (static_cast<size_t>(k0) - rowStart) * numNodes;
            unsigned int* panelPath = dPath + (static_cast<size_t>(k0) - rowStart) * numNodes;
            for (int t = k0; t < panelEnd; ++t) {
                launchUpdate(panelDist, panelPath,
                             panelDist + (static_cast<size_t>(t - k0)) * numNodes,
                             panelRows, t);
            }
            CUDA_CHECK(cudaMemcpy(panelHost, panelDist,
                                  static_cast<size_t>(panelRows) * numNodes * sizeof(unsigned int),
                                  cudaMemcpyDeviceToHost));
        }
        MPI_Bcast(panelHost, panelRows * n, MPI_UNSIGNED, owner, MPI_COMM_WORLD);
        CUDA_CHECK(cudaMemcpyAsync(dPanel, panelHost,
                                   static_cast<size_t>(panelRows) * numNodes * sizeof(unsigned int),
                                   cudaMemcpyHostToDevice, 0));

        // Update this rank's rows outside the panel rows (panel rows of the
        // owner were already updated during factorization).
        const int localPanelBegin = (rank == owner) ? static_cast<int>(static_cast<size_t>(k0) - rowStart) : rows;
        const int localPanelEnd = (rank == owner) ? static_cast<int>(static_cast<size_t>(panelEnd) - rowStart) : rows;
        for (int t = k0; t < panelEnd; ++t) {
            const unsigned int* rowT = dPanel + static_cast<size_t>(t - k0) * numNodes;
            if (rank == owner) {
                launchUpdate(dDist, dPath, rowT, localPanelBegin, t);
                launchUpdate(dDist + static_cast<size_t>(localPanelEnd) * numNodes,
                             dPath + static_cast<size_t>(localPanelEnd) * numNodes,
                             rowT, rows - localPanelEnd, t);
            } else {
                launchUpdate(dDist, dPath, rowT, rows, t);
            }
        }
        k0 = panelEnd;
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();

    // --- Gather distance blocks back to rank 0 in the original order ---
    if (rowCount > 0) {
        CUDA_CHECK(cudaMemcpy(distBlock.data(), dDist,
                              rowCount * numNodes * sizeof(unsigned int),
                              cudaMemcpyDeviceToHost));
    }
    CUDA_CHECK(cudaFree(dDist));
    CUDA_CHECK(cudaFree(dPath));
    CUDA_CHECK(cudaFree(dPanel));
    CUDA_CHECK(cudaFreeHost(panelHost));

    if (isRoot) {
        MPI_Gatherv(distBlock.data(), static_cast<int>(rowCount * numNodes), MPI_UNSIGNED,
                    distFull.data(), sendCounts.data(), displs.data(), MPI_UNSIGNED, 0, MPI_COMM_WORLD);
    } else {
        MPI_Gatherv(distBlock.data(), static_cast<int>(rowCount * numNodes), MPI_UNSIGNED,
                    nullptr, sendCounts.data(), displs.data(), MPI_UNSIGNED, 0, MPI_COMM_WORLD);
    }

    if (isRoot) {
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
        double secs = std::chrono::duration<double>(end - start).count();
        printf("Computation time: %ld ms\n", duration.count());

        // Calculate operations per second (Floyd-Warshall has O(n^3) complexity)
        double ops = (double)numNodes * numNodes * numNodes;
        double gflops = secs > 0.0 ? ops / secs / 1e9 : 0.0;
        printf("Performance: %.3f GOPS\n", gflops);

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
                MPI_Finalize();
                return 1;
            }
        }
    }

    MPI_Finalize();
    return 0;
}
