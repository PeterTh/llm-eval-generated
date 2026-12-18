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

constexpr int TILE = 32;
constexpr int THREADS_Y = 8;

__global__ void floydWarshallKernel(unsigned int* __restrict__ dist,
                                    unsigned int* __restrict__ path,
                                    const size_t n,
                                    const unsigned int gridTiles) {
    __shared__ unsigned int sRow[TILE];
    __shared__ unsigned int sCol[TILE];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int flat = ty * TILE + tx;

    const unsigned int totalTiles = gridTiles * gridTiles;
    auto grid = cooperative_groups::this_grid();

    for (size_t k = 0; k < n; ++k) {
        for (unsigned int tile = blockIdx.x; tile < totalTiles; tile += gridDim.x) {
            const unsigned int iTile = tile / gridTiles;
            const unsigned int jTile = tile % gridTiles;
            const size_t i0 = static_cast<size_t>(iTile) * TILE;
            const size_t j0 = static_cast<size_t>(jTile) * TILE;

            if (ty == 0) {
                const size_t j = j0 + tx;
                if (j < n) {
                    sRow[tx] = dist[k * n + j];
                }
            }
            if (flat < TILE) {
                const size_t i = i0 + flat;
                if (i < n) {
                    sCol[flat] = dist[i * n + k];
                }
            }
            __syncthreads();

            const size_t j = j0 + tx;
            if (j < n) {
                #pragma unroll
                for (int r = ty; r < TILE; r += THREADS_Y) {
                    const size_t i = i0 + r;
                    if (i < n) {
                        const size_t pos = i * n + j;
                        const unsigned int d = dist[pos];
                        const unsigned int nd = sCol[r] + sRow[tx];
                        if (nd < d) {
                            dist[pos] = nd;
                            path[pos] = static_cast<unsigned int>(k);
                        }
                    }
                }
            }
            __syncthreads();
        }
        grid.sync();
    }
}

void floydWarshall(std::vector<unsigned int>& dist, 
                   std::vector<unsigned int>& path, 
                   const size_t numNodes) {
    if (numNodes == 0) {
        return;
    }

    const size_t bytes = numNodes * numNodes * sizeof(unsigned int);
    unsigned int* dDist = nullptr;
    unsigned int* dPath = nullptr;

    cudaMalloc(&dDist, bytes);
    cudaMalloc(&dPath, bytes);

    cudaMemcpy(dDist, dist.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dPath, path.data(), bytes, cudaMemcpyHostToDevice);

    const dim3 block(TILE, THREADS_Y);
    const unsigned int gridTiles =
        static_cast<unsigned int>((numNodes + TILE - 1) / TILE);
    const unsigned long long totalTiles =
        static_cast<unsigned long long>(gridTiles) * gridTiles;

    int device = 0;
    cudaGetDevice(&device);
    int numSms = 0;
    cudaDeviceGetAttribute(&numSms, cudaDevAttrMultiProcessorCount, device);
    int maxBlocksPerSm = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &maxBlocksPerSm, floydWarshallKernel, TILE * THREADS_Y, 0);
    unsigned int maxGrid = static_cast<unsigned int>(maxBlocksPerSm * numSms);
    if (maxGrid == 0) {
        maxGrid = 1;
    }
    const unsigned int blocks =
        static_cast<unsigned int>(totalTiles < maxGrid ? totalTiles : maxGrid);

    size_t nArg = numNodes;
    unsigned int tilesArg = gridTiles;
    void* args[] = {&dDist, &dPath, &nArg, &tilesArg};
    cudaLaunchCooperativeKernel(reinterpret_cast<void*>(floydWarshallKernel),
                                dim3(blocks), block, args, 0, nullptr);

    cudaDeviceSynchronize();

    cudaMemcpy(dist.data(), dDist, bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(path.data(), dPath, bytes, cudaMemcpyDeviceToHost);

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
    cudaFree(nullptr);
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
