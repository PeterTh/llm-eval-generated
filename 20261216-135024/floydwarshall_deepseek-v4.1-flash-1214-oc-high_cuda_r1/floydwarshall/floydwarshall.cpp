#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>
#include <cooperative_groups.h>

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


namespace cg = cooperative_groups;

constexpr int FW_TILE = 32;
constexpr int FW_BLOCK = 256;

__device__ __forceinline__ void load_tile_to_shared(
        const unsigned int* __restrict__ matrix,
        unsigned int (&smem)[FW_TILE][FW_TILE + 1],
        const size_t n, const size_t baseRow, const size_t baseCol,
        const int tid) {
    const int validRows = (int)((baseRow + FW_TILE <= n) ? FW_TILE : (n - baseRow));
    const int validCols = (int)((baseCol + FW_TILE <= n) ? FW_TILE : (n - baseCol));
#pragma unroll
    for (int step = 0; step < (FW_TILE * FW_TILE) / FW_BLOCK; ++step) {
        const int idx = tid + step * FW_BLOCK;
        const int r = idx >> 5;
        const int c = idx & (FW_TILE - 1);
        unsigned int val = INF;
        if (r < validRows && c < validCols) {
            val = matrix[(baseRow + r) * n + (baseCol + c)];
        }
        smem[r][c] = val;
    }
}



__global__ void __launch_bounds__(FW_BLOCK)
floydWarshallKernel(unsigned int* __restrict__ dist,
                    unsigned int* __restrict__ path,
                    const size_t n, const int numTiles) {
    cg::grid_group grid = cg::this_grid();
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int nblocks = gridDim.x;
    const int B = FW_TILE;

    __shared__ unsigned int s0[B][B + 1];
    __shared__ unsigned int s1[B][B + 1];

    for (int kt = 0; kt < numTiles; ++kt) {
        const size_t baseK = (size_t)kt * B;
        const int validK = (int)((baseK + B <= n) ? B : (n - baseK));

        // Phase 1: update the pivot tile (K, K) sequentially over k in K.
        if (bid == 0) {
            load_tile_to_shared(dist, s0, n, baseK, baseK, tid);
            __syncthreads();

            for (int kl = 0; kl < validK; ++kl) {
#pragma unroll
                for (int step = 0; step < (B * B) / FW_BLOCK; ++step) {
                    const int idx = tid + step * FW_BLOCK;
                    const int j = idx >> 5;
                    const int i = idx & (B - 1);
                    if (j < validK && i < validK) {
                        const unsigned int newDist = s0[kl][i] + s0[j][kl];
                        if (newDist < s0[j][i]) {
                            s0[j][i] = newDist;
                            path[(baseK + (size_t)j) * n + (baseK + (size_t)i)] =
                                (unsigned int)(baseK + (size_t)kl);
                        }
                    }
                }
                __syncthreads();
            }

#pragma unroll
            for (int step = 0; step < (B * B) / FW_BLOCK; ++step) {
                const int idx = tid + step * FW_BLOCK;
                const int r = idx >> 5;
                const int c = idx & (B - 1);
                if (r < validK && c < validK) {
                    dist[(baseK + (size_t)r) * n + (baseK + (size_t)c)] = s0[r][c];
                }
            }
        }
        grid.sync();

        // Phase 2: update tiles in pivot row K and pivot column K.
        load_tile_to_shared(dist, s1, n, baseK, baseK, tid);
        __syncthreads();

        const int rowTasks = numTiles - 1;
        const int totalPhase2 = rowTasks * 2;
        // 256 threads cover a 32x32 tile as 16x16 threads, 2x2 outputs each.
        const int baseJ = (tid >> 4) << 1;
        const int baseI = (tid & 15) << 1;
        for (int task = bid; task < totalPhase2; task += nblocks) {
            const bool isRow = task < rowTasks;
            const int other = isRow
                ? (task < kt ? task : task + 1)
                : ((task - rowTasks) < kt ? (task - rowTasks) : (task - rowTasks) + 1);
            const size_t tileRow = isRow ? (size_t)kt : (size_t)other;
            const size_t tileCol = isRow ? (size_t)other : (size_t)kt;
            const size_t baseRow = tileRow * B;
            const size_t baseCol = tileCol * B;
            const int validRows = (int)((baseRow + B <= n) ? B : (n - baseRow));
            const int validCols = (int)((baseCol + B <= n) ? B : (n - baseCol));

            load_tile_to_shared(dist, s0, n, baseRow, baseCol, tid);
            __syncthreads();

            unsigned int best[2][2];
            int bestK[2][2];
            bool improved[2][2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int j = baseJ + r;
                    const int i = baseI + c;
                    if (j < validRows && i < validCols) {
                        best[r][c] = s0[j][i];
                    } else {
                        best[r][c] = INF;
                    }
                    bestK[r][c] = 0;
                    improved[r][c] = false;
                }
            }

            if (isRow) {
#pragma unroll 4
                for (int k = 0; k < B; ++k) {
                    const unsigned int p0 = s1[baseJ][k];
                    const unsigned int p1 = s1[baseJ + 1][k];
                    const unsigned int t0 = s0[k][baseI];
                    const unsigned int t1 = s0[k][baseI + 1];
                    unsigned int cand;
                    cand = p0 + t0;
                    if (cand < best[0][0]) { best[0][0] = cand; bestK[0][0] = k; improved[0][0] = true; }
                    cand = p0 + t1;
                    if (cand < best[0][1]) { best[0][1] = cand; bestK[0][1] = k; improved[0][1] = true; }
                    cand = p1 + t0;
                    if (cand < best[1][0]) { best[1][0] = cand; bestK[1][0] = k; improved[1][0] = true; }
                    cand = p1 + t1;
                    if (cand < best[1][1]) { best[1][1] = cand; bestK[1][1] = k; improved[1][1] = true; }
                }
            } else {
#pragma unroll 4
                for (int k = 0; k < B; ++k) {
                    const unsigned int t0 = s0[baseJ][k];
                    const unsigned int t1 = s0[baseJ + 1][k];
                    const unsigned int p0 = s1[k][baseI];
                    const unsigned int p1 = s1[k][baseI + 1];
                    unsigned int cand;
                    cand = t0 + p0;
                    if (cand < best[0][0]) { best[0][0] = cand; bestK[0][0] = k; improved[0][0] = true; }
                    cand = t0 + p1;
                    if (cand < best[0][1]) { best[0][1] = cand; bestK[0][1] = k; improved[0][1] = true; }
                    cand = t1 + p0;
                    if (cand < best[1][0]) { best[1][0] = cand; bestK[1][0] = k; improved[1][0] = true; }
                    cand = t1 + p1;
                    if (cand < best[1][1]) { best[1][1] = cand; bestK[1][1] = k; improved[1][1] = true; }
                }
            }

#pragma unroll
            for (int r = 0; r < 2; ++r) {
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int j = baseJ + r;
                    const int i = baseI + c;
                    if (j < validRows && i < validCols) {
                        const size_t off = (baseRow + (size_t)j) * n + (baseCol + (size_t)i);
                        dist[off] = best[r][c];
                        if (improved[r][c]) {
                            path[off] = (unsigned int)(baseK + (size_t)bestK[r][c]);
                        }
                    }
                }
            }
            __syncthreads();
        }
        grid.sync();

        // Phase 3: update all remaining off-pivot tiles.
        const int m = numTiles - 1;
        const int totalPhase3 = m * m;
        for (int task = bid; task < totalPhase3; task += nblocks) {
            int tj = task / m;
            int ti = task % m;
            if (tj >= kt) ++tj;
            if (ti >= kt) ++ti;
            const size_t baseRow = (size_t)tj * B;
            const size_t baseCol = (size_t)ti * B;
            const int validRows = (int)((baseRow + B <= n) ? B : (n - baseRow));
            const int validCols = (int)((baseCol + B <= n) ? B : (n - baseCol));

            load_tile_to_shared(dist, s0, n, baseRow, baseK, tid);
            load_tile_to_shared(dist, s1, n, baseK, baseCol, tid);
            __syncthreads();

            unsigned int best[2][2];
            int bestK[2][2];
            bool improved[2][2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int j = baseJ + r;
                    const int i = baseI + c;
                    if (j < validRows && i < validCols) {
                        best[r][c] = dist[(baseRow + (size_t)j) * n + (baseCol + (size_t)i)];
                    } else {
                        best[r][c] = INF;
                    }
                    bestK[r][c] = 0;
                    improved[r][c] = false;
                }
            }

#pragma unroll 4
            for (int k = 0; k < B; ++k) {
                const unsigned int c0 = s0[baseJ][k];
                const unsigned int c1 = s0[baseJ + 1][k];
                const unsigned int r0 = s1[k][baseI];
                const unsigned int r1 = s1[k][baseI + 1];
                unsigned int cand;
                cand = c0 + r0;
                if (cand < best[0][0]) { best[0][0] = cand; bestK[0][0] = k; improved[0][0] = true; }
                cand = c0 + r1;
                if (cand < best[0][1]) { best[0][1] = cand; bestK[0][1] = k; improved[0][1] = true; }
                cand = c1 + r0;
                if (cand < best[1][0]) { best[1][0] = cand; bestK[1][0] = k; improved[1][0] = true; }
                cand = c1 + r1;
                if (cand < best[1][1]) { best[1][1] = cand; bestK[1][1] = k; improved[1][1] = true; }
            }

#pragma unroll
            for (int r = 0; r < 2; ++r) {
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int j = baseJ + r;
                    const int i = baseI + c;
                    if (j < validRows && i < validCols) {
                        const size_t off = (baseRow + (size_t)j) * n + (baseCol + (size_t)i);
                        dist[off] = best[r][c];
                        if (improved[r][c]) {
                            path[off] = (unsigned int)(baseK + (size_t)bestK[r][c]);
                        }
                    }
                }
            }
            __syncthreads();
        }
        if (kt + 1 < numTiles) {
            grid.sync();
        }
    }
}

__global__ void cudaWarmupKernel() {}

int g_blocksPerSm = 1;
int g_smCount = 1;

void initCudaRuntime() {
    cudaFree(0);
    cudaWarmupKernel<<<1, 1>>>();
    cudaDeviceSynchronize();
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&g_blocksPerSm, floydWarshallKernel, FW_BLOCK, 0);
    int device = 0;
    cudaGetDevice(&device);
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, device);
    g_smCount = prop.multiProcessorCount;
}

void floydWarshall(std::vector<unsigned int>& dist,
                   std::vector<unsigned int>& path,
                   const size_t numNodes) {
    const size_t numElements = numNodes * numNodes;
    const size_t bytes = numElements * sizeof(unsigned int);
    if (numElements == 0) return;

    unsigned int* d_dist = nullptr;
    unsigned int* d_path = nullptr;
    cudaError_t err = cudaMalloc(&d_dist, bytes);
    if (err == cudaSuccess) err = cudaMalloc(&d_path, bytes);
    if (err == cudaSuccess) err = cudaMemcpy(d_dist, dist.data(), bytes, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = cudaMemcpy(d_path, path.data(), bytes, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
        if (d_dist) cudaFree(d_dist);
        if (d_path) cudaFree(d_path);
        std::exit(1);
    }

    const int numTiles = (int)((numNodes + FW_TILE - 1) / FW_TILE);
    int blocksPerSm = g_blocksPerSm;
    if (blocksPerSm < 1) {
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSm, floydWarshallKernel, FW_BLOCK, 0);
    }
    long long maxBlocks = (long long)blocksPerSm * g_smCount;
    const long long totalTiles = (long long)numTiles * numTiles;
    if (maxBlocks > totalTiles) maxBlocks = totalTiles;
    if (maxBlocks < 1) maxBlocks = 1;
    const int gridBlocks = (int)maxBlocks;

    void* args[] = {
        (void*)&d_dist,
        (void*)&d_path,
        (void*)&numNodes,
        (void*)&numTiles
    };
    err = cudaLaunchCooperativeKernel((void*)floydWarshallKernel, dim3(gridBlocks), dim3(FW_BLOCK), args, 0, 0);
    if (err == cudaSuccess) {
        err = cudaMemcpy(dist.data(), d_dist, bytes, cudaMemcpyDeviceToHost);
    }
    if (err == cudaSuccess) {
        err = cudaMemcpy(path.data(), d_path, bytes, cudaMemcpyDeviceToHost);
    }
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
        cudaFree(d_dist);
        cudaFree(d_path);
        std::exit(1);
    }
    cudaFree(d_dist);
    cudaFree(d_path);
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
    initCudaRuntime();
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
