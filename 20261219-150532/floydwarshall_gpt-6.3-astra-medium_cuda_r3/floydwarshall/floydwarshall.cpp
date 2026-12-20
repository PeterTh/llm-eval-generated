#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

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

namespace {
constexpr int Tile = 32;

void checkCuda(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

__global__ void initializePaths(unsigned *path, int stride) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    path[size_t(row) * stride + col] = row;
}

// Save each pivot row and column as they were at step k. Using the final
// closed tile here would allow later intermediates to win equal-distance ties.
__global__ void closePivot(unsigned *dist, unsigned *path, unsigned *pivot,
                           int stride, int base) {
    __shared__ unsigned tile[Tile][Tile];
    const int x = threadIdx.x, y = threadIdx.y;
    const size_t index = size_t(base + y) * stride + base + x;
    unsigned d = dist[index];
    int via = -1;
    unsigned rowSnapshot = 0, colSnapshot = 0;
    tile[y][x] = d;
    #pragma unroll
    for (int k = 0; k < Tile; ++k) {
        __syncthreads();
        // The zero diagonal guarantees that the row and column being
        // read are never written during this iteration.
        const unsigned candidate = tile[y][k] + tile[k][x];
        if (candidate < d) {
            d = candidate;
            via = base + k;
            tile[y][x] = d;
        }
        if (y == k) rowSnapshot = d;
        if (x == k) colSnapshot = d;
    }
    pivot[y * Tile + x] = rowSnapshot;
    pivot[Tile * Tile + x * Tile + y] = colSnapshot;
    dist[index] = d;
    if (via >= 0) path[index] = via;
}

// Each warp handles one independent row or column of the two pivot
// panels. Lane k broadcasts the distance needed by all lanes at step k.
__global__ void updatePanels(unsigned *dist, unsigned *path, const unsigned *pivot,
                             unsigned *left, unsigned *right, int stride, int base) {
    const int lane = threadIdx.x;
    int line = blockIdx.x * blockDim.y + threadIdx.y;
    if (line >= base) line += Tile;
    const bool column = blockIdx.y != 0;
    const size_t index = column ? size_t(base + lane) * stride + line
                                : size_t(line) * stride + base + lane;
    pivot += column ? Tile * Tile : 0;
    unsigned d = dist[index];
    int via = -1;
    unsigned snapshot = 0;
    #pragma unroll
    for (int k = 0; k < Tile; ++k) {
        const unsigned edge = __shfl_sync(0xffffffff, d, k);
        if (lane == k) snapshot = d;
        const unsigned candidate = edge + pivot[k * Tile + lane];
        if (candidate < d) {
            d = candidate;
            via = base + k;
        }
    }
    dist[index] = d;
    if (via >= 0) path[index] = via;

    // Pack the local pivot in the low five bits so an unsigned minimum
    // selects the earliest k on ties. Even two padding values fit.
    if (column) right[size_t(lane) * stride + line] = snapshot << 5;
    else left[size_t(line) * Tile + lane] = (snapshot << 5) | lane;
}

constexpr int Warps = 4;

__global__ void updateTiles(unsigned *dist, unsigned *path, const unsigned *left,
                            const unsigned *right, int stride, int base) {
    __shared__ unsigned a[Tile][Tile], b[Tile][Tile];
    const int x = threadIdx.x, y = threadIdx.y;
    int row = blockIdx.y * Tile;
    int col = blockIdx.x * Tile;
    if (row >= base) row += Tile;
    if (col >= base) col += Tile;
    unsigned best[Tile / Warps], original[Tile / Warps];
    #pragma unroll
    for (int i = 0; i < Tile / Warps; ++i) {
        const int r = y + i * Warps;
        a[r][x] = left[size_t(row + r) * Tile + x];
        b[r][x] = right[size_t(r) * stride + col + x];
        original[i] = dist[size_t(row + r) * stride + col + x];
        best[i] = original[i] << 5;
    }
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < Tile; ++k) {
        const unsigned rhs = b[k][x];
        #pragma unroll
        for (int i = 0; i < Tile / Warps; ++i)
            best[i] = min(best[i], a[y + i * Warps][k] + rhs);
    }
    #pragma unroll
    for (int i = 0; i < Tile / Warps; ++i) {
        const size_t index = size_t(row + y + i * Warps) * stride + col + x;
        if ((best[i] >> 5) < original[i]) {
            dist[index] = best[i] >> 5;
            path[index] = base + (best[i] & (Tile - 1));
        }
    }
}
} // namespace

void floydWarshall(std::vector<unsigned>& dist, std::vector<unsigned>& path, size_t numNodes) {
    if (!numNodes) return;
    const int tiles = (numNodes + Tile - 1) / Tile;
    const int stride = tiles * Tile;
    const size_t count = size_t(stride) * stride;
    const size_t pitch = stride * sizeof(unsigned);
    const size_t width = numNodes * sizeof(unsigned);
    unsigned *deviceDist;
    checkCuda(cudaMalloc(&deviceDist, (2 * count + 2 * Tile * stride + 2 * Tile * Tile)
                                       * sizeof(unsigned)));
    unsigned *devicePath = deviceDist + count;
    unsigned *pivot = devicePath + count;
    unsigned *left = pivot + 2 * Tile * Tile;
    unsigned *right = left + Tile * stride;

    // 0x01010101 exceeds all generated edge weights and isolates padded nodes.
    if (width != pitch) checkCuda(cudaMemset(deviceDist, 1, count * sizeof(unsigned)));
    checkCuda(cudaMemcpy2D(deviceDist, pitch, dist.data(), width, width, numNodes,
                           cudaMemcpyHostToDevice));
    initializePaths<<<dim3(tiles, stride / 8), dim3(Tile, 8)>>>(devicePath, stride);
    checkCuda(cudaGetLastError());

    // Launch order in the default stream provides the global phase barriers.
    for (int base = 0; base < stride; base += Tile) {
        closePivot<<<1, dim3(Tile, Tile)>>>(deviceDist, devicePath, pivot, stride, base);
        checkCuda(cudaGetLastError());
        if (tiles == 1) break;
        updatePanels<<<dim3((stride - Tile) / 8, 2), dim3(Tile, 8)>>>(
            deviceDist, devicePath, pivot, left, right, stride, base);
        checkCuda(cudaGetLastError());
        updateTiles<<<dim3(tiles - 1, tiles - 1), dim3(Tile, Warps)>>>(
            deviceDist, devicePath, left, right, stride, base);
        checkCuda(cudaGetLastError());
    }
    checkCuda(cudaMemcpy2D(dist.data(), width, deviceDist, pitch, width, numNodes,
                           cudaMemcpyDeviceToHost));
    checkCuda(cudaMemcpy2D(path.data(), width, devicePath, pitch, width, numNodes,
                           cudaMemcpyDeviceToHost));
    checkCuda(cudaFree(deviceDist));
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
    checkCuda(cudaFree(nullptr)); // Initialize the CUDA context before timing.
    
    // Run Floyd-Warshall
    printf("Computing shortest paths...\n");
    auto start = std::chrono::high_resolution_clock::now();
    
    floydWarshall(dist, path, numNodes);
    
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> duration = end - start;
    
    printf("Computation time: %.3f ms\n", duration.count());
    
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
