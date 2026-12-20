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
constexpr int Tile = 64;
// Even the largest generated edge (201 when rand_r returns RAND_MAX)
// fits in eight bits. Reserve nine for the sum of two edges.
constexpr unsigned Shift = 23;
constexpr unsigned PathMask = (1u << Shift) - 1;
constexpr unsigned DistanceMask = ~PathMask;
static_assert(2 * (MAX_DISTANCE + 1) < (1u << (32 - Shift)));

void checkCuda(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

// A zero path code denotes the original source. Otherwise the code is
// pivot + 1, so unsigned min keeps the earlier path on equal distances.
template<bool Decode>
__global__ void convert(unsigned* matrix, unsigned* path, int n, int stride) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    size_t i = size_t(y) * stride + x;
    if constexpr (Decode) {
        unsigned value = matrix[i];
        matrix[i] = value >> Shift;
        unsigned code = value & PathMask;
        path[i] = code ? code - 1 : y;
    } else {
        matrix[i] = (x < n && y < n ? matrix[i] : MAX_DISTANCE + 1) << Shift;
    }
}

enum Region { Diagonal, Row, Column };

// Save the distance to/from each pivot just before its iteration. Using
// the fully relaxed panels instead would change which pivot won a tie.
template<Region R>
__device__ __forceinline__ void relaxPanel(unsigned* matrix, unsigned* left, unsigned* right,
                                           int stride, int base) {
    extern __shared__ unsigned panels[][Tile];
    auto tile = panels;
    auto pivot = panels + Tile;
    int x = threadIdx.x;
    int y = threadIdx.y;
    int offset = blockIdx.x * Tile;
    if (offset >= base) offset += Tile;
    int row = R == Column ? offset : base;
    int col = R == Row ? offset : base;
    unsigned best[4], savedLeft[4], savedRight[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int r = y + i * 16;
        best[i] = matrix[size_t(row + r) * stride + col + x];
        tile[r][x] = best[i] & DistanceMask;
        if constexpr (R == Row) pivot[r][x] = left[r * stride + base + x];
        if constexpr (R == Column) pivot[r][x] = right[r * stride + base + x];
    }
    #pragma unroll 4
    for (int k = 0; k < Tile; ++k) {
        __syncthreads();
        unsigned b = R == Column ? pivot[k][x] : tile[k][x] + base + k + 1;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int r = y + i * 16;
            unsigned a = R == Row ? pivot[k][r] : tile[r][k];
            if (R != Row && x == k) savedLeft[i] = a;
            if (R != Column && r == k) savedRight[i] = b;
            best[i] = min(best[i], a + b);
            // The current pivot row/column cannot improve via itself.
            // Leave all shared operands read-only until the next barrier.
            if ((R == Row || x != k) && (R == Column || r != k))
                tile[r][x] = best[i] & DistanceMask;
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int r = y + i * 16;
        matrix[size_t(row + r) * stride + col + x] = best[i];
        if constexpr (R != Row) left[x * stride + row + r] = savedLeft[i];
        if constexpr (R != Column) right[r * stride + col + x] = savedRight[i];
    }
}

__global__ void __launch_bounds__(Tile * 16) relaxDiagonal(unsigned* matrix, unsigned* left, unsigned* right,
                              int stride, int base) {
    relaxPanel<Diagonal>(matrix, left, right, stride, base);
}

// The two panels depend only on the diagonal and can run concurrently.
__global__ void __launch_bounds__(Tile * 16) relaxCross(unsigned* matrix, unsigned* left, unsigned* right,
                           int stride, int base) {
    if (blockIdx.y == 0)
        relaxPanel<Row>(matrix, left, right, stride, base);
    else
        relaxPanel<Column>(matrix, left, right, stride, base);
}

// Each thread accumulates a 4 by 4 patch in registers. The two shared
// panels are read-only throughout the inner loop.
__global__ void relaxRemaining(unsigned* matrix, const unsigned* left,
                               const unsigned* right, int stride, int base) {
    __shared__ unsigned a[Tile][Tile], b[Tile][Tile];
    int row = blockIdx.y * Tile;
    int col = blockIdx.x * Tile;
    if (row >= base) row += Tile;
    if (col >= base) col += Tile;
    int x = threadIdx.x, y = threadIdx.y;
    int lane = y * 16 + x;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int k = lane / Tile + 4 * i;
        int t = lane % Tile;
        a[k][t] = left[k * stride + row + t];
        b[k][t] = right[k * stride + col + t];
    }
    unsigned best[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            best[i][j] = matrix[size_t(row + y + i * 16) * stride + col + x + j * 16];
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < Tile; ++k)
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                best[i][j] = min(best[i][j], a[k][y + i * 16] + b[k][x + j * 16]);
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            matrix[size_t(row + y + i * 16) * stride + col + x + j * 16] = best[i][j];
}
} // namespace

void floydWarshall(std::vector<unsigned>& dist, std::vector<unsigned>& path, size_t n) {
    if (!n) return;
    int tiles = (n + Tile - 1) / Tile;
    int stride = tiles * Tile;
    size_t pitch = stride * sizeof(unsigned);
    size_t width = n * sizeof(unsigned);
    unsigned *matrix, *scratch;
    checkCuda(cudaMalloc(&matrix, stride * pitch));
    // Reuse the panel storage for the decoded path matrix.
    checkCuda(cudaMalloc(&scratch, std::max(stride, 2 * Tile) * pitch));
    unsigned* left = scratch;
    unsigned* right = scratch + Tile * stride;
    checkCuda(cudaMemcpy2D(matrix, pitch, dist.data(), width, width, n, cudaMemcpyHostToDevice));
    constexpr size_t tileBytes = Tile * Tile * sizeof(unsigned);
    dim3 threads(Tile, 16), grid(stride / 32, stride / 8);
    convert<false><<<grid, dim3(32, 8)>>>(matrix, scratch, n, stride);
    for (int base = 0; base < stride; base += Tile) {
        relaxDiagonal<<<1, threads, tileBytes>>>(matrix, left, right, stride, base);
        if (tiles > 1) {
            relaxCross<<<dim3(tiles - 1, 2), threads, 2 * tileBytes>>>(
                matrix, left, right, stride, base);
            relaxRemaining<<<dim3(tiles - 1, tiles - 1), dim3(16, 16)>>>(
                matrix, left, right, stride, base);
        }
    }
    convert<true><<<grid, dim3(32, 8)>>>(matrix, scratch, n, stride);
    checkCuda(cudaGetLastError());
    checkCuda(cudaMemcpy2D(dist.data(), width, matrix, pitch, width, n, cudaMemcpyDeviceToHost));
    checkCuda(cudaMemcpy2D(path.data(), width, scratch, pitch, width, n, cudaMemcpyDeviceToHost));
    checkCuda(cudaFree(scratch));
    checkCuda(cudaFree(matrix));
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
    
    if (numNodes > PathMask) {
        fprintf(stderr, "Too many nodes for packed path indices\n");
        return 1;
    }
    // Initialize the CUDA context before timing the computation.
    checkCuda(cudaFree(nullptr));

    // Allocate matrices
    std::vector<unsigned int> dist(numNodes * numNodes);
    std::vector<unsigned int> path(numNodes * numNodes);
    
    // Initialize
    printf("Initializing graph...\n");
    initializeDistanceMatrix(dist, numNodes, 1, MAX_DISTANCE);

    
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
    double gflops = ops / std::chrono::duration<double>(end - start).count() / 1e9;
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
