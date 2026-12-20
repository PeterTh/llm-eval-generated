#include <algorithm>
#include <chrono>
#include <cuda_runtime.h>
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

void initializePathMatrix(std::vector<unsigned int>& path, const size_t numNodes) {
    for (size_t row = 0; row < numNodes; ++row) {
        std::fill_n(path.data() + row * numNodes, numNodes, row);
    }
}

namespace {
constexpr int Tile = 32;
constexpr int Warps = 4;
constexpr int Rows = Tile / Warps;

void checkCuda(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

// Save each pivot row and column as they were at its iteration. Using the
// fully relaxed tile instead would change which k first achieved a distance.
__global__ void diagonal(unsigned* dist, unsigned* path, unsigned* pivots,
                         int n, int base) {
    __shared__ unsigned tile[Tile][Tile];
    const int x = threadIdx.x, y = threadIdx.y;
    const int i = base + y, j = base + x;
    const size_t pos = size_t(i) * n + j;
    unsigned d = i < n && j < n ? dist[pos] : INF;
    unsigned via = INF;
    tile[y][x] = d;
    #pragma unroll
    for (int k = 0; k < Tile; ++k) {
        __syncthreads();
        if (y == k) pivots[k * Tile + x] = d;
        if (x == k) pivots[Tile * Tile + k * Tile + y] = d;
        const unsigned candidate = tile[y][k] + tile[k][x];
        // The zero diagonal keeps both input lines read-only in this step.
        if (candidate < d) {
            d = candidate;
            via = base + k;
            tile[y][x] = d;
        }
    }
    if (via != INF) {
        dist[pos] = d;
        path[pos] = via;
    }
}

// Each warp advances one outside row or column through all 32 pivots.
// The lane holding the current pivot broadcasts its pre-update distance.
__global__ void panels(unsigned* dist, unsigned* path, const unsigned* pivots,
                       unsigned* left, unsigned* right, int n, int base) {
    const int lane = threadIdx.x;
    int line = blockIdx.x * Warps + threadIdx.y;
    if (line >= base) line += Tile;
    if (line >= n) return;
    const bool column = blockIdx.y != 0;
    const int node = base + lane;
    const size_t pos = column ? size_t(node) * n + line : size_t(line) * n + node;
    unsigned d = node < n ? dist[pos] : INF;
    unsigned via = INF;
    const unsigned* pivot = pivots + (column ? Tile * Tile : 0);
    unsigned snapshot = d;
    #pragma unroll
    for (int k = 0; k < Tile; ++k) {
        const unsigned value = __shfl_sync(0xffffffff, d, k);
        if (lane == k) snapshot = value;
        const unsigned candidate = value + pivot[k * Tile + lane];
        if (candidate < d) {
            via = base + k;
            d = candidate;
        }
    }
    if (via != INF) {
        dist[pos] = d;
        path[pos] = via;
    }
    // Reserve five low bits for the local pivot. All finite distances are
    // bounded by the initial edge weights. Saturate padding before scaling.
    const unsigned scaled = min(snapshot, INF / Tile) * Tile;
    if (column) right[size_t(lane) * n + line] = scaled;
    else left[size_t(line) * Tile + lane] = scaled + lane;
}

__global__ void remaining(unsigned* dist, unsigned* path, const unsigned* left,
                          const unsigned* right, int n, int base) {
    __shared__ unsigned a[Tile][Tile + 1], b[Tile][Tile];
    const int x = threadIdx.x, y = threadIdx.y;
    int row = blockIdx.y * Tile;
    int col = blockIdx.x * Tile;
    if (row >= base) row += Tile;
    if (col >= base) col += Tile;
    const int j = col + x;
    unsigned best[Rows], original[Rows];
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        const int t = y + r * Warps;
        const int i = row + t;
        a[t][x] = i < n ? left[size_t(i) * Tile + x] : INF;
        b[t][x] = j < n ? right[size_t(t) * n + j] : INF;
        // Zero prevents out-of-range lanes from ever satisfying the store condition.
        original[r] = i < n && j < n ? dist[size_t(i) * n + j] : 0;
        best[r] = original[r] * Tile;
    }
    __syncthreads();
    // Unsigned minimum breaks equal-distance ties in favor of the earliest k.
    #pragma unroll
    for (int k = 0; k < Tile; ++k) {
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            best[r] = min(best[r], a[y + r * Warps][k] + b[k][x]);
        }
    }
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        if (best[r] / Tile < original[r]) {
            const size_t pos = size_t(row + y + r * Warps) * n + j;
            dist[pos] = best[r] / Tile;
            path[pos] = base + best[r] % Tile;
        }
    }
}
} // namespace

void floydWarshall(std::vector<unsigned>& dist, std::vector<unsigned>& path, int n) {
    if (n == 0) return;
    const size_t bytes = dist.size() * sizeof(unsigned);
    unsigned *deviceDist, *devicePath, *scratch;
    checkCuda(cudaMalloc(&deviceDist, bytes));
    checkCuda(cudaMalloc(&devicePath, bytes));
    checkCuda(cudaMalloc(&scratch, 2 * Tile * (size_t(n) + Tile) * sizeof(unsigned)));
    unsigned* left = scratch + 2 * Tile * Tile;
    unsigned* right = left + size_t(n) * Tile;
    checkCuda(cudaMemcpy(deviceDist, dist.data(), bytes, cudaMemcpyHostToDevice));
    checkCuda(cudaMemcpy(devicePath, path.data(), bytes, cudaMemcpyHostToDevice));

    const int tiles = (n + Tile - 1) / Tile;
    // Stream ordering supplies the global barrier between dependent phases.
    for (int base = 0; base < n; base += Tile) {
        diagonal<<<1, dim3(Tile, Tile)>>>(deviceDist, devicePath, scratch, n, base);
        if (tiles > 1) {
            panels<<<dim3((tiles - 1) * Rows, 2), dim3(Tile, Warps)>>>(
                deviceDist, devicePath, scratch, left, right, n, base);
            remaining<<<dim3(tiles - 1, tiles - 1), dim3(Tile, Warps)>>>(
                deviceDist, devicePath, left, right, n, base);
        }
        checkCuda(cudaGetLastError());
    }
    checkCuda(cudaMemcpy(dist.data(), deviceDist, bytes, cudaMemcpyDeviceToHost));
    checkCuda(cudaMemcpy(path.data(), devicePath, bytes, cudaMemcpyDeviceToHost));
    checkCuda(cudaFree(scratch));
    checkCuda(cudaFree(devicePath));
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
    initializePathMatrix(path, numNodes);
    
    // Run Floyd-Warshall
    printf("Computing shortest paths...\n");
    checkCuda(cudaSetDevice(0));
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
