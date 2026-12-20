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

void initializePathMatrix(std::vector<unsigned int>& path, const size_t numNodes) {
    for (size_t row = 0; row < numNodes; ++row) {
        std::fill_n(path.data() + row * numNodes, numNodes, row);
    }
}

namespace {
constexpr int Tile = 32;
constexpr int BlockRows = 4;
constexpr int RowsPerThread = Tile / BlockRows;

void checkCuda(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

// Each thread owns one entry. Save the pivot operands as they were at
// step k, since using the fully relaxed tile could change path tie breaks.
template<bool Diagonal>
__global__ void relaxPivot(unsigned *dist, unsigned *path, unsigned *columns,
                           unsigned *rows, int stride, int pivot) {
    __shared__ unsigned tile[Tile][Tile];
    __shared__ unsigned diagonal[Tile][Tile];
    const int x = threadIdx.x, y = threadIdx.y;
    const int other = (blockIdx.x + (blockIdx.x >= pivot / Tile)) * Tile;
    const bool horizontal = blockIdx.y == 0;
    const int i = (Diagonal || horizontal ? pivot : other) + y;
    const int j = (Diagonal || !horizontal ? pivot : other) + x;
    const size_t index = size_t(i) * stride + j;
    unsigned d = dist[index];
    unsigned via = path[index];
    tile[y][x] = d;
    if (!Diagonal) {
        diagonal[y][x] = horizontal ? columns[(pivot + y) * Tile + x]
                                    : rows[size_t(y) * stride + pivot + x];
    }

    unsigned colValue = 0, rowValue = 0;
    #pragma unroll 4
    for (int k = 0; k < Tile; ++k) {
        __syncthreads();
        if (x == k) colValue = d;
        if (y == k) rowValue = d;
        const unsigned a = !Diagonal && horizontal ? diagonal[y][k] : tile[y][k];
        const unsigned b = !Diagonal && !horizontal ? diagonal[k][x] : tile[k][x];
        // The active pivot row/column cannot improve (zero diagonal).
        // Only write changed entries so concurrent readers are safe.
        if (a + b < d) {
            d = a + b;
            via = pivot + k;
            tile[y][x] = d;
        }
    }
    if (Diagonal || !horizontal) columns[i * Tile + x] = colValue;
    if (Diagonal || horizontal) rows[size_t(y) * stride + j] = rowValue;
    dist[index] = d;
    path[index] = via;
}

// Low bits encode the earliest improving pivot. All finite distances are
// bounded by the initial direct edge weights. Padding uses a larger sentinel.
constexpr unsigned char PaddingByte = 1;
constexpr unsigned Padding = PaddingByte * 0x01010101u;
static_assert(Padding <= ~0u / (2 * Tile));
static_assert(MAX_DISTANCE + 1 < Padding);

__global__ void relaxRemaining(unsigned *dist, unsigned *path, const unsigned *columns,
                               const unsigned *rows, int stride, int pivot) {
    __shared__ unsigned left[Tile][Tile];
    __shared__ unsigned top[Tile][Tile];
    const int x = threadIdx.x, y = threadIdx.y;
    const int i = (blockIdx.y + (blockIdx.y >= pivot / Tile)) * Tile + y;
    const int j = (blockIdx.x + (blockIdx.x >= pivot / Tile)) * Tile + x;
    unsigned best[RowsPerThread];
    #pragma unroll
    for (int r = 0; r < RowsPerThread; ++r) {
        const int offset = r * BlockRows;
        left[y + offset][x] = columns[(i + offset) * Tile + x] * Tile + x;
        top[y + offset][x] = rows[size_t(y + offset) * stride + j] * Tile;
        best[r] = dist[size_t(i + offset) * stride + j] * Tile;
    }
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < Tile; ++k) {
        const unsigned b = top[k][x];
        #pragma unroll
        for (int r = 0; r < RowsPerThread; ++r) {
            best[r] = min(best[r], left[y + r * BlockRows][k] + b);
        }
    }
    #pragma unroll
    for (int r = 0; r < RowsPerThread; ++r) {
        const size_t index = size_t(i + r * BlockRows) * stride + j;
        const unsigned d = best[r] / Tile;
        if (d < dist[index]) {
            dist[index] = d;
            path[index] = pivot + best[r] % Tile;
        }
    }
}
} // namespace

void floydWarshall(std::vector<unsigned int>& dist,
                   std::vector<unsigned int>& path, const size_t numNodes) {
    if (numNodes == 0) return;
    const int tiles = (numNodes + Tile - 1) / Tile;
    const int stride = tiles * Tile;
    const size_t cells = size_t(stride) * stride;
    const size_t pitch = stride * sizeof(unsigned);
    const size_t width = numNodes * sizeof(unsigned);
    unsigned *device;
    checkCuda(cudaMalloc(&device, 2 * (cells + Tile * stride) * sizeof(unsigned)));
    unsigned *devicePath = device + cells;
    unsigned *columns = devicePath + cells;
    unsigned *rows = columns + Tile * stride;
    if (stride != int(numNodes)) {
        checkCuda(cudaMemset(device, PaddingByte, cells * sizeof(unsigned)));
        checkCuda(cudaMemset(devicePath, 0, cells * sizeof(unsigned)));
    }
    checkCuda(cudaMemcpy2D(device, pitch, dist.data(), width, width, numNodes, cudaMemcpyHostToDevice));
    checkCuda(cudaMemcpy2D(devicePath, pitch, path.data(), width, width, numNodes, cudaMemcpyHostToDevice));

    // Stream ordering supplies the global barriers between the three phases.
    for (int pivot = 0; pivot < stride; pivot += Tile) {
        relaxPivot<true><<<1, dim3(Tile, Tile)>>>(device, devicePath, columns, rows, stride, pivot);
        if (tiles > 1) {
            relaxPivot<false><<<dim3(tiles - 1, 2), dim3(Tile, Tile)>>>(
                device, devicePath, columns, rows, stride, pivot);
            relaxRemaining<<<dim3(tiles - 1, tiles - 1), dim3(Tile, BlockRows)>>>(
                device, devicePath, columns, rows, stride, pivot);
        }
    }
    checkCuda(cudaGetLastError());
    checkCuda(cudaMemcpy2D(dist.data(), width, device, pitch, width, numNodes, cudaMemcpyDeviceToHost));
    checkCuda(cudaMemcpy2D(path.data(), width, devicePath, pitch, width, numNodes, cudaMemcpyDeviceToHost));
    checkCuda(cudaFree(device));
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
    
    // Initialize the CUDA context before timing the algorithm and transfers.
    checkCuda(cudaFree(nullptr));

    // Allocate matrices
    std::vector<unsigned int> dist(numNodes * numNodes);
    std::vector<unsigned int> path(numNodes * numNodes);
    
    // Initialize
    printf("Initializing graph...\n");
    initializeDistanceMatrix(dist, numNodes, 1, MAX_DISTANCE);
    initializePathMatrix(path, numNodes);
    
    // Run Floyd-Warshall
    printf("Computing shortest paths...\n");
    auto start = std::chrono::high_resolution_clock::now();
    
    floydWarshall(dist, path, numNodes);
    
    auto end = std::chrono::high_resolution_clock::now();
    const double seconds = std::chrono::duration<double>(end - start).count();
    
    printf("Computation time: %.3f ms\n", seconds * 1000.0);
    
    // Calculate operations per second
    // Floyd-Warshall has O(n³) complexity
    double ops = (double)numNodes * numNodes * numNodes;
    double gflops = ops / seconds / 1e9;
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
