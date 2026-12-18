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

__global__ void floydWarshallKernel(unsigned int* __restrict__ dist,
                                    unsigned int* __restrict__ path,
                                    const size_t n) {
    cooperative_groups::grid_group grid = cooperative_groups::this_grid();

    for (size_t k = 0; k < n; ++k) {
        const unsigned int* rowK = dist + k * n;

        for (size_t i = blockIdx.x; i < n; i += gridDim.x) {
            const size_t rowBase = i * n;
            const unsigned int distIK = dist[rowBase + k];

            for (size_t j = threadIdx.x; j < n; j += blockDim.x) {
                const unsigned int newDist = distIK + rowK[j];
                const size_t pos = rowBase + j;

                if (newDist < dist[pos]) {
                    dist[pos] = newDist;
                    path[pos] = k;
                }
            }
        }

        grid.sync();
    }
}

__global__ void floydWarshallStepKernel(unsigned int* __restrict__ dist,
                                        unsigned int* __restrict__ path,
                                        const size_t n,
                                        const size_t k) {
    const unsigned int* rowK = dist + k * n;

    for (size_t i = blockIdx.x; i < n; i += gridDim.x) {
        const size_t rowBase = i * n;
        const unsigned int distIK = dist[rowBase + k];

        for (size_t j = threadIdx.x; j < n; j += blockDim.x) {
            const unsigned int newDist = distIK + rowK[j];
            const size_t pos = rowBase + j;

            if (newDist < dist[pos]) {
                dist[pos] = newDist;
                path[pos] = k;
            }
        }
    }
}

void floydWarshall(std::vector<unsigned int>& dist,
                   std::vector<unsigned int>& path,
                   const size_t numNodes) {
    if (numNodes == 0) {
        return;
    }

    const size_t totalBytes = numNodes * numNodes * sizeof(unsigned int);
    unsigned int* d_dist = nullptr;
    unsigned int* d_path = nullptr;

    cudaError_t err = cudaMalloc(&d_dist, totalBytes);
    if (err == cudaSuccess) {
        err = cudaMalloc(&d_path, totalBytes);
    }
    if (err != cudaSuccess) {
        printf("CUDA allocation failed: %s\n", cudaGetErrorString(err));
        if (d_dist) cudaFree(d_dist);
        if (d_path) cudaFree(d_path);
        exit(1);
    }

    err = cudaMemcpy(d_dist, dist.data(), totalBytes, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) {
        err = cudaMemcpy(d_path, path.data(), totalBytes, cudaMemcpyHostToDevice);
    }
    if (err != cudaSuccess) {
        printf("CUDA host-to-device copy failed: %s\n", cudaGetErrorString(err));
        cudaFree(d_dist);
        cudaFree(d_path);
        exit(1);
    }

    constexpr unsigned int blockSize = 256;

    int device = 0;
    cudaDeviceProp prop{};
    cudaGetDevice(&device);
    cudaGetDeviceProperties(&prop, device);

    bool cooperativeLaunched = false;
    if (prop.cooperativeLaunch) {
        int blocksPerSM = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocksPerSM, floydWarshallKernel, blockSize, 0);

        int maxBlocks = blocksPerSM * prop.multiProcessorCount;
        if (maxBlocks > 0) {
            size_t gridSize = std::min(numNodes, static_cast<size_t>(maxBlocks));
            void* args[] = {&d_dist, &d_path, const_cast<size_t*>(&numNodes)};
            err = cudaLaunchCooperativeKernel(
                reinterpret_cast<void*>(floydWarshallKernel),
                dim3(static_cast<unsigned int>(gridSize)), dim3(blockSize),
                args, 0, 0);
            cooperativeLaunched = (err == cudaSuccess);
        }
    }

    if (!cooperativeLaunched) {
        const size_t gridSize = numNodes;
        for (size_t k = 0; k < numNodes; ++k) {
            floydWarshallStepKernel<<<static_cast<unsigned int>(gridSize), blockSize>>>(
                d_dist, d_path, numNodes, k);
        }
    }

    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        printf("CUDA kernel execution failed: %s\n", cudaGetErrorString(err));
        cudaFree(d_dist);
        cudaFree(d_path);
        exit(1);
    }

    err = cudaMemcpy(dist.data(), d_dist, totalBytes, cudaMemcpyDeviceToHost);
    if (err == cudaSuccess) {
        err = cudaMemcpy(path.data(), d_path, totalBytes, cudaMemcpyDeviceToHost);
    }
    if (err != cudaSuccess) {
        printf("CUDA device-to-host copy failed: %s\n", cudaGetErrorString(err));
        cudaFree(d_dist);
        cudaFree(d_path);
        exit(1);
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
    
    // Initialize CUDA context before timing
    cudaFree(0);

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
