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

// Index calculation for flattened 2D array.
// idx2(i, j, n) addresses row j, column i (i.e. element [j][i] in row-major
// layout with row stride n: j*n + i).  The host code below uses the same
// convention as the original sequential implementation.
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
// The matrix is divided into TILE x TILE tiles and processed one pivot tile
// (diagonal block) at a time.  For pivot block b (intermediate nodes
// k in [b*TILE, (b+1)*TILE)):
//
//   Phase A: relax the diagonal tile (b,b) using only k in the block.
//            One thread block; the tile lives in shared memory and the
//            TILE intermediate nodes are applied sequentially with a
//            __syncthreads() between successive k values (the k-th row and
//            column are invariant during step k because dist[k][k] == 0,
//            so reads within a step are race-free).
//   Phase B: relax the pivot row tiles (b, bj) and pivot column tiles
//            (bi, b) using the updated diagonal tile.  One thread block per
//            tile; diagonal tile + own tile in shared memory, TILE steps.
//   Phase C: relax every other tile (bi, bj) using the updated pivot row
//            and column tiles.  One thread block per tile; the two pivot
//            tiles are staged in shared memory (read-only during this
//            phase) and each thread owns one output cell in a register, so
//            all TILE steps are applied by that thread with no further
//            synchronisation.  The output tile is therefore read and written
//            to global memory only once per pivot block instead of once per
//            intermediate node, and the number of kernel launches is
//            O(n / TILE) rather than O(n).
//
// Distances are stored row-major: element (row i, column j) is at i*n + j,
// which matches the host idx2(j, i, n) addressing above.
// ---------------------------------------------------------------------------

namespace {

constexpr int TILE = 32;  // tile edge; also the pivot-block width (KB)

__device__ __forceinline__ unsigned int fw_load(const unsigned int* __restrict__ m,
                                                int i, int j, int n) {
    return (i < n && j < n) ? m[i * n + j] : INF;
}

__device__ __forceinline__ void fw_store(unsigned int* __restrict__ m, int i, int j,
                                         int n, unsigned int v) {
    if (i < n && j < n) m[i * n + j] = v;
}

// Phase A: diagonal tile of pivot block `b`.
__global__ void fwDiagKernel(unsigned int* __restrict__ dist,
                             unsigned int* __restrict__ path,
                             const int n, const int b) {
    __shared__ unsigned int tileD[TILE][TILE];
    __shared__ unsigned int tileP[TILE][TILE];

    const int li = (int)threadIdx.y;
    const int lj = (int)threadIdx.x;
    const int i = b * TILE + li;
    const int j = b * TILE + lj;
    const bool inRange = (i < n && j < n);

    tileD[li][lj] = fw_load(dist, i, j, n);
    tileP[li][lj] = fw_load(path, i, j, n);
    __syncthreads();

    const int kbLen = min(TILE, n - b * TILE);
    for (int kk = 0; kk < kbLen; ++kk) {
        const unsigned int cand = tileD[li][kk] + tileD[kk][lj];
        if (inRange && cand < tileD[li][lj]) {
            tileD[li][lj] = cand;
            tileP[li][lj] = (unsigned int)(b * TILE + kk);
        }
        __syncthreads();
    }

    fw_store(dist, i, j, n, tileD[li][lj]);
    fw_store(path, i, j, n, tileP[li][lj]);
}

// Phase B: pivot row tiles (isRowTile) and pivot column tiles of block `b`.
// blockIdx.x enumerates the non-pivot tiles on the selected arm.
__global__ void fwPivotKernel(unsigned int* __restrict__ dist,
                              unsigned int* __restrict__ path,
                              const int n, const int b, const int nb,
                              const int isRowTile) {
    __shared__ unsigned int diagD[TILE][TILE];
    __shared__ unsigned int ownD[TILE][TILE];
    __shared__ unsigned int ownP[TILE][TILE];

    const int li = (int)threadIdx.y;
    const int lj = (int)threadIdx.x;

    const int other = (blockIdx.x < (unsigned)b) ? (int)blockIdx.x
                                                 : (int)blockIdx.x + 1;

    const int diagI = b * TILE + li;
    const int diagJ = b * TILE + lj;

    int i, j;
    if (isRowTile) {  // tile (b, other): rows from pivot block, cols from `other`
        i = diagI;
        j = other * TILE + lj;
    } else {          // tile (other, b): rows from `other`, cols from pivot block
        i = other * TILE + li;
        j = diagJ;
    }
    const bool inRange = (i < n && j < n);
    (void)nb;

    diagD[li][lj] = fw_load(dist, diagI, diagJ, n);
    ownD[li][lj] = fw_load(dist, i, j, n);
    ownP[li][lj] = fw_load(path, i, j, n);
    __syncthreads();

    const int kbLen = min(TILE, n - b * TILE);
    for (int kk = 0; kk < kbLen; ++kk) {
        unsigned int cand;
        if (isRowTile) {
            cand = diagD[li][kk] + ownD[kk][lj];   // dist[i][k] + dist[k][j]
        } else {
            cand = ownD[li][kk] + diagD[kk][lj];   // dist[i][k] + dist[k][j]
        }
        if (inRange && cand < ownD[li][lj]) {
            ownD[li][lj] = cand;
            ownP[li][lj] = (unsigned int)(b * TILE + kk);
        }
        __syncthreads();
    }

    fw_store(dist, i, j, n, ownD[li][lj]);
    fw_store(path, i, j, n, ownP[li][lj]);
}

// Phase C: all tiles (bi, bj) with bi != b and bj != b.
__global__ void fwRestKernel(unsigned int* __restrict__ dist,
                             unsigned int* __restrict__ path,
                             const int n, const int b) {
    __shared__ unsigned int pivRow[TILE][TILE];  // tile (b, bj): dist[k][j]
    __shared__ unsigned int pivCol[TILE][TILE];  // tile (bi, b): dist[i][k]

    const int li = (int)threadIdx.y;
    const int lj = (int)threadIdx.x;

    const int bi = ((int)blockIdx.y < b) ? (int)blockIdx.y : (int)blockIdx.y + 1;
    const int bj = ((int)blockIdx.x < b) ? (int)blockIdx.x : (int)blockIdx.x + 1;

    const int i = bi * TILE + li;
    const int j = bj * TILE + lj;

    pivRow[li][lj] = fw_load(dist, b * TILE + li, bj * TILE + lj, n);
    pivCol[li][lj] = fw_load(dist, bi * TILE + li, b * TILE + lj, n);

    unsigned int myDist = fw_load(dist, i, j, n);
    unsigned int myPath = fw_load(path, i, j, n);
    __syncthreads();

    const int kBase = b * TILE;
    const int kbLen = min(TILE, n - kBase);
#pragma unroll
    for (int kk = 0; kk < TILE; ++kk) {
        if (kk >= kbLen) break;
        const unsigned int cand = pivCol[li][kk] + pivRow[kk][lj];
        if (cand < myDist) {
            myDist = cand;
            myPath = (unsigned int)(kBase + kk);
        }
    }

    fw_store(dist, i, j, n, myDist);
    fw_store(path, i, j, n, myPath);
}

void cudaCheck(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(err));
        exit(1);
    }
}

}  // namespace

void floydWarshall(std::vector<unsigned int>& dist,
                   std::vector<unsigned int>& path,
                   const size_t numNodes) {
    if (numNodes == 0) return;

    const size_t count = numNodes * numNodes;
    const size_t bytes = count * sizeof(unsigned int);
    const int n = (int)numNodes;
    const int nb = (n + TILE - 1) / TILE;

    unsigned int* dDist = nullptr;
    unsigned int* dPath = nullptr;
    cudaCheck(cudaMalloc(&dDist, bytes), "cudaMalloc dist");
    cudaCheck(cudaMalloc(&dPath, bytes), "cudaMalloc path");
    cudaCheck(cudaMemcpy(dDist, dist.data(), bytes, cudaMemcpyHostToDevice), "H2D dist");
    cudaCheck(cudaMemcpy(dPath, path.data(), bytes, cudaMemcpyHostToDevice), "H2D path");

    const dim3 block(TILE, TILE);  // 1024 threads: one per tile cell
    for (int b = 0; b < nb; ++b) {
        // Phase A: diagonal (pivot) tile.
        fwDiagKernel<<<1, block>>>(dDist, dPath, n, b);
        if (nb > 1) {
            // Phase B: pivot row tiles, then pivot column tiles.
            fwPivotKernel<<<nb - 1, block>>>(dDist, dPath, n, b, nb, 1);
            fwPivotKernel<<<nb - 1, block>>>(dDist, dPath, n, b, nb, 0);
            // Phase C: remaining tiles.
            const dim3 grid(nb - 1, nb - 1);
            fwRestKernel<<<grid, block>>>(dDist, dPath, n, b);
        }
    }

    cudaCheck(cudaGetLastError(), "kernel launch");
    cudaCheck(cudaMemcpy(dist.data(), dDist, bytes, cudaMemcpyDeviceToHost), "D2H dist");
    cudaCheck(cudaMemcpy(path.data(), dPath, bytes, cudaMemcpyDeviceToHost), "D2H path");

    cudaFree(dDist);
    cudaFree(dPath);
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

    // Run Floyd-Warshall
    printf("Computing shortest paths...\n");
    // Initialise the CUDA runtime/context now so that one-time driver and
    // module-load costs are not attributed to the computation itself
    // (they are process-startup costs, like the host initialisation above).
    cudaCheck(cudaSetDevice(0), "cudaSetDevice");
    cudaCheck(cudaFree(nullptr), "CUDA warm-up");
    cudaCheck(cudaDeviceSynchronize(), "CUDA warm-up sync");
    auto start = std::chrono::high_resolution_clock::now();

    floydWarshall(dist, path, numNodes);

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    printf("Computation time: %ld ms\n", duration.count());

    // Calculate operations per second
    // Floyd-Warshall has O(n³) complexity
    double ops = (double)numNodes * numNodes * numNodes;
    double secs = duration.count() / 1000.0;
    double gflops = (secs > 0.0) ? ops / secs / 1e9 : 0.0;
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
