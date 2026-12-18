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

#define FW_CUDA_CHECK(call)                                                     \
    do {                                                                        \
        cudaError_t err__ = (call);                                             \
        if (err__ != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,    \
                    cudaGetErrorString(err__));                                 \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)

constexpr int FW_TILE = 32;

// Tiled Floyd-Warshall update for one intermediate node k.
// dist is indexed as dist[j * n + i] (j = row / destination, i = column / source)
// matching the reference indexing.
template <int TILE>
__global__ __launch_bounds__(256)
void floydWarshallKernel(unsigned int* __restrict__ dist,
                         unsigned int* __restrict__ path,
                         const size_t n, const size_t k) {
    __shared__ unsigned int sRow[TILE]; // dist[k * n + i]
    __shared__ unsigned int sCol[TILE]; // dist[j * n + k]

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const size_t iBase = static_cast<size_t>(blockIdx.x) * TILE;
    const size_t jBase = static_cast<size_t>(blockIdx.y) * TILE;

    const unsigned int* kRow = dist + k * n;

    for (int t = ty; t < TILE; t += blockDim.y) {
        const size_t i = iBase + static_cast<size_t>(t);
        const size_t j = jBase + static_cast<size_t>(t);
        sRow[t] = (i < n) ? kRow[i] : INF;
        sCol[t] = (j < n) ? dist[j * n + k] : INF;
    }
    __syncthreads();

    const size_t i = iBase + static_cast<size_t>(tx);
    if (i >= n) return;

    for (int t = ty; t < TILE; t += blockDim.y) {
        const size_t j = jBase + static_cast<size_t>(t);
        if (j >= n) continue;

        const unsigned int distIK = sRow[tx];
        const unsigned int distKJ = sCol[t];
        const size_t index = j * n + i;
        const unsigned int distIJ = dist[index];
        const unsigned int newDist = distIK + distKJ;

        if (newDist < distIJ) {
            dist[index] = newDist;
            path[index] = static_cast<unsigned int>(k);
        }
    }
}

// Small-graph path: keep the whole matrix in shared memory and loop over k in a
// single kernel launch (avoids n kernel launches for tiny n).
template <int TILE>
__global__ void floydWarshallSmallKernel(unsigned int* __restrict__ gDist,
                                         unsigned int* __restrict__ gPath,
                                         const size_t n) {
    __shared__ unsigned int sDist[TILE * TILE];
    __shared__ unsigned int sPath[TILE * TILE];

    const int tid = threadIdx.x;
    const int total = TILE * TILE;
    for (int idx = tid; idx < total; idx += blockDim.x) {
        sDist[idx] = gDist[idx];
        sPath[idx] = gPath[idx];
    }
    __syncthreads();

    for (size_t k = 0; k < n; ++k) {
        for (int idx = tid; idx < total; idx += blockDim.x) {
            const size_t j = static_cast<size_t>(idx) / n;
            const size_t i = static_cast<size_t>(idx) % n;
            const unsigned int distIK = sDist[k * n + i];
            const unsigned int distKJ = sDist[j * n + k];
            const unsigned int distIJ = sDist[idx];
            const unsigned int newDist = distIK + distKJ;
            if (newDist < distIJ) {
                sDist[idx] = newDist;
                sPath[idx] = static_cast<unsigned int>(k);
            }
        }
        __syncthreads();
    }

    for (int idx = tid; idx < total; idx += blockDim.x) {
        gDist[idx] = sDist[idx];
        gPath[idx] = sPath[idx];
    }
}

void floydWarshall(std::vector<unsigned int>& dist, 
                   std::vector<unsigned int>& path, 
                   const size_t numNodes) {
    if (numNodes == 0) return;

    const size_t numElements = numNodes * numNodes;
    const size_t bytes = numElements * sizeof(unsigned int);

    unsigned int* dDist = nullptr;
    unsigned int* dPath = nullptr;
    FW_CUDA_CHECK(cudaMalloc(&dDist, bytes));
    FW_CUDA_CHECK(cudaMalloc(&dPath, bytes));

    FW_CUDA_CHECK(cudaMemcpy(dDist, dist.data(), bytes, cudaMemcpyHostToDevice));
    FW_CUDA_CHECK(cudaMemcpy(dPath, path.data(), bytes, cudaMemcpyHostToDevice));

    if (numNodes <= FW_TILE) {
        floydWarshallSmallKernel<FW_TILE><<<1, 256>>>(dDist, dPath, numNodes);
    } else {
        const dim3 block(FW_TILE, 8);
        const dim3 grid(static_cast<unsigned int>((numNodes + FW_TILE - 1) / FW_TILE),
                        static_cast<unsigned int>((numNodes + FW_TILE - 1) / FW_TILE));
        for (size_t k = 0; k < numNodes; ++k) {
            floydWarshallKernel<FW_TILE><<<grid, block>>>(dDist, dPath, numNodes, k);
        }
    }
    FW_CUDA_CHECK(cudaGetLastError());

    FW_CUDA_CHECK(cudaMemcpy(dist.data(), dDist, bytes, cudaMemcpyDeviceToHost));
    FW_CUDA_CHECK(cudaMemcpy(path.data(), dPath, bytes, cudaMemcpyDeviceToHost));

    FW_CUDA_CHECK(cudaFree(dDist));
    FW_CUDA_CHECK(cudaFree(dPath));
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
    
    // Initialize CUDA context before timing so device setup is not charged to the kernel
    FW_CUDA_CHECK(cudaFree(0));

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
