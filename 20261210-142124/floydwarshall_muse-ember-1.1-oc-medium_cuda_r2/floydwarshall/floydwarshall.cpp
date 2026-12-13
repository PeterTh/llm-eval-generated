#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "../common/results_output.hpp"

constexpr unsigned int INF = 1000000000;
constexpr unsigned int MAX_DISTANCE = 200;

// CUDA tile size: one 32x32 thread block per matrix tile. Threads map
// threadIdx.x -> column (contiguous/coalesced), threadIdx.y -> row.
constexpr int TILE = 32;

#define CUDA_CHECK(call)                                                            \
    do {                                                                            \
        cudaError_t err = (call);                                                   \
        if (err != cudaSuccess) {                                                   \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,       \
                    cudaGetErrorString(err));                                       \
            exit(1);                                                                \
        }                                                                           \
    } while (0)

// Index calculation for flattened 2D array (kept identical to the original:
// dist[idx2(j, i, n)] is element (row=i, col=j) in row-major(n) storage).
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

// ---------------------------------------------------------------------------
// Blocked Floyd-Warshall on the GPU.
//
// The k-loop is split into blocks of TILE intermediate vertices.  For each
// diagonal block, in order:
//   1. Factor the diagonal tile: run the k steps of this block on the tile
//      itself (sequentially over k, in shared memory).
//   2. Update the row-panel and column-panel tiles aligned with it: run the
//      same k steps on those tiles, reading the (now factored) diagonal tile.
//      These tilings are held in shared memory across all k steps of the
//      block, so global traffic for a panel is one read + one write per
//      diagonal block instead of one per k.
//   3. Update every off-diagonal tile: dist[i][j] for all remaining blocks.
//      For a fixed k-block the row/column panel entries are final, so every
//      (i,j) element can minimise over the whole k-block locally:
//          cand_k = colPanel[i][k] + rowPanel[k][j]
//      The panels are staged once in shared memory, each thread keeps its own
//      dist/path values in registers across the k-block loop, and the tile is
//      read/written from global memory only once per diagonal block.  This
//      reduces DRAM traffic by a factor of TILE versus the naive per-k
//      kernel, while the integer min-plus arithmetic (and hence every
//      distance value) is exactly that of the sequential algorithm: for the
//      off-diagonal tiles this is the standard decomposition at the last
//      vertex of the current k-block on the shortest path.
// Phases 1-2 run their k steps in increasing order with the same strict "<"
// update rule as the original code, so panel/diagonal path entries evolve
// exactly as in the sequential loop.  All kernels in a phase run on the
// default stream, which serialises the phases correctly (the k-block barrier).
// ---------------------------------------------------------------------------

__global__ void warmupKernel() {}

__global__ void diagTileKernel(unsigned int* __restrict__ dist,
                               unsigned int* __restrict__ path, const int n,
                               const int k0, const int bk) {
    __shared__ unsigned int sDist[TILE][TILE];
    __shared__ unsigned int sPath[TILE][TILE];
    const int r = threadIdx.y;
    const int c = threadIdx.x;
    const int gi = k0 + r;
    const int gj = k0 + c;
    const bool valid = (gi < n) && (gj < n);
    const size_t off = valid ? (size_t)gi * n + gj : 0;
    sDist[r][c] = valid ? dist[off] : INF;
    sPath[r][c] = valid ? path[off] : 0u;
    __syncthreads();

    for (int kk = 0; kk < bk; ++kk) {
        const unsigned int dik = sDist[r][kk];
        const unsigned int dkj = sDist[kk][c];
        const unsigned int cand = dik + dkj;
        if (cand < sDist[r][c]) {
            sDist[r][c] = cand;
            sPath[r][c] = (unsigned int)(k0 + kk);
        }
        __syncthreads();
    }

    if (valid) {
        dist[off] = sDist[r][c];
        path[off] = sPath[r][c];
    }
}

// Row panel tiles (block row = kb) and column panel tiles (block col = kb)
// for one diagonal block.  gridDim.x = 2*(nb-1): first half row panels,
// second half column panels; the diagonal tile itself is skipped by remapping.
__global__ void panelTileKernel(unsigned int* __restrict__ dist,
                                unsigned int* __restrict__ path, const int n,
                                const int k0, const int bk, const int kb) {
    __shared__ unsigned int sDiag[TILE][TILE];
    __shared__ unsigned int sDist[TILE][TILE];
    __shared__ unsigned int sPath[TILE][TILE];

    const int panels = gridDim.x / 2;
    const bool isRow = blockIdx.x < (unsigned int)panels;
    int p = isRow ? (int)blockIdx.x : (int)blockIdx.x - panels;
    const int other = (p < kb) ? p : p + 1;

    const int r = threadIdx.y;
    const int c = threadIdx.x;

    const int gi = isRow ? (k0 + r) : (other * TILE + r);
    const int gj = isRow ? (other * TILE + c) : (k0 + c);
    const bool valid = (gi < n) && (gj < n);
    const size_t off = valid ? (size_t)gi * n + gj : 0;
    sDist[r][c] = valid ? dist[off] : INF;
    sPath[r][c] = valid ? path[off] : 0u;

    const int di = k0 + r;
    const int dj = k0 + c;
    sDiag[r][c] = (di < n && dj < n) ? dist[(size_t)di * n + dj] : INF;
    __syncthreads();

    // Same k steps, in the same order and with the same strict "<" rule, as
    // the sequential algorithm.  At step kk the reads sDist[kk][c] (row panel)
    // resp. sDist[r][kk] (column panel) are invariant under that very step
    // (the diagonal entry is 0), so no intra-step hazard changes any value;
    // __syncthreads() separates successive k steps.
    for (int kk = 0; kk < bk; ++kk) {
        unsigned int cand;
        if (isRow) {
            cand = sDiag[r][kk] + sDist[kk][c];
        } else {
            cand = sDist[r][kk] + sDiag[kk][c];
        }
        if (cand < sDist[r][c]) {
            sDist[r][c] = cand;
            sPath[r][c] = (unsigned int)(k0 + kk);
        }
        __syncthreads();
    }

    if (valid) {
        dist[off] = sDist[r][c];
        path[off] = sPath[r][c];
    }
}

// All off-diagonal tiles for one diagonal block.  Each thread owns one
// element, kept in registers across the local k loop; the two panel tiles are
// staged once in shared memory.
__global__ void offDiagTileKernel(const unsigned int* __restrict__ dist,
                                  unsigned int* __restrict__ distOut,
                                  unsigned int* __restrict__ pathOut, const int n,
                                  const int k0, const int bk, const int kb) {
    const int bi = (int)blockIdx.y;
    const int bj = (int)blockIdx.x;
    if (bi == kb || bj == kb) return;  // handled by diag/panel phases

    __shared__ unsigned int sRow[TILE][TILE];  // dist[kBlock][bjBlock]
    __shared__ unsigned int sCol[TILE][TILE];  // dist[biBlock][kBlock]

    const int r = threadIdx.y;
    const int c = threadIdx.x;

    const int ri = k0 + r;
    const int rj = bj * TILE + c;
    sRow[r][c] = (ri < n && rj < n) ? dist[(size_t)ri * n + rj] : INF;

    const int ci = bi * TILE + r;
    const int cj = k0 + c;
    sCol[r][c] = (ci < n && cj < n) ? dist[(size_t)ci * n + cj] : INF;
    __syncthreads();

    const int gi = bi * TILE + r;
    const int gj = bj * TILE + c;
    const bool valid = (gi < n) && (gj < n);
    const size_t off = valid ? (size_t)gi * n + gj : 0;
    unsigned int best = valid ? dist[off] : INF;
    unsigned int bestPath = valid ? pathOut[off] : 0u;

    for (int kk = 0; kk < bk; ++kk) {
        const unsigned int cand = sCol[r][kk] + sRow[kk][c];
        if (cand < best) {
            best = cand;
            bestPath = (unsigned int)(k0 + kk);
        }
    }

    if (valid) {
        distOut[off] = best;
        pathOut[off] = bestPath;
    }
}

void initCuda() {
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaFree(nullptr));
    warmupKernel<<<1, 1>>>();
    CUDA_CHECK(cudaDeviceSynchronize());
}

void floydWarshall(std::vector<unsigned int>& dist,
                   std::vector<unsigned int>& path,
                   const size_t numNodes) {
    if (numNodes == 0) return;

    const int n = (int)numNodes;
    const size_t elems = (size_t)n * (size_t)n;
    const size_t bytes = elems * sizeof(unsigned int);

    unsigned int* dDist = nullptr;
    unsigned int* dPath = nullptr;
    CUDA_CHECK(cudaMalloc(&dDist, bytes));
    CUDA_CHECK(cudaMalloc(&dPath, bytes));
    CUDA_CHECK(cudaMemcpy(dDist, dist.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dPath, path.data(), bytes, cudaMemcpyHostToDevice));

    const int nb = (n + TILE - 1) / TILE;
    const dim3 block(TILE, TILE);

    for (int kb = 0; kb < nb; ++kb) {
        const int k0 = kb * TILE;
        const int bk = std::min(TILE, n - k0);

        diagTileKernel<<<1, block>>>(dDist, dPath, n, k0, bk);

        if (nb > 1) {
            panelTileKernel<<<2 * (nb - 1), block>>>(dDist, dPath, n, k0, bk, kb);
            const dim3 grid(nb, nb);
            offDiagTileKernel<<<grid, block>>>(dDist, dDist, dPath, n, k0, bk, kb);
        }
    }

    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(dist.data(), dDist, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(path.data(), dPath, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(dDist));
    CUDA_CHECK(cudaFree(dPath));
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
    size_t numNodes = 512;
    bool validate = false;
    bool printResults = false;

    // Parse command line arguments
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            numNodes = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            printResults = true;
        } else if (strcmp(argv[i], "-h") == 0) {
            printUsage(argv[0]);
            return 0;
        } else {
            printf("Unknown option: %s\n", argv[i]);
            printUsage(argv[0]);
            return 1;
        }
    }

    printf("Floyd-Warshall All-Pairs Shortest Path Benchmark\n");
    printf("Number of nodes: %zu\n", numNodes);
    printf("Validation: %s\n", validate ? "enabled" : "disabled");

    // Allocate matrices
    std::vector<unsigned int> dist(numNodes * numNodes);
    std::vector<unsigned int> path(numNodes * numNodes);

    // Initialize
    printf("Initializing graph...\n");
    initializeDistanceMatrix(dist, numNodes, 1, MAX_DISTANCE);
    initializePathMatrix(path, numNodes);

    // Create the CUDA context and load the module before the timed region.
    initCuda();

    // Run Floyd-Warshall
    printf("Computing shortest paths...\n");
    auto start = std::chrono::high_resolution_clock::now();

    floydWarshall(dist, path, numNodes);

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    printf("Computation time: %ld ms\n", duration.count());

    // Calculate operations per second
    // Floyd-Warshall has O(n³) complexity
    double ops = (double)numNodes * numNodes * numNodes;
    double gflops = ops / (duration.count() / 1000.0) / 1e9;
    printf("Performance: %.3f GOPS\n", gflops);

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
            return 0;
        } else {
            printf("Validation: FAILED\n");
            return 1;
        }
    }

    return 0;
}
