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

namespace {
constexpr int T = 32;
constexpr int Warps = 8;

void checkCuda(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA failure: %s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

// First close the diagonal tile, then its row and column. Save each pivot
// vector before later pivots can change it, preserving strict path updates.
template<bool Diagonal>
__global__ void updatePanels(unsigned* dist, unsigned* path, unsigned* rows,
                             unsigned* cols, size_t n, unsigned base) {
    __shared__ unsigned tile[T][T];
    __shared__ unsigned pivot[T][T];
    const int x = threadIdx.x;
    const int y = threadIdx.y;
    const bool horizontal = blockIdx.y == 0;
    const unsigned other = (blockIdx.x + (blockIdx.x >= base / T)) * T;
    const unsigned i = Diagonal || horizontal ? base : other;
    const unsigned j = Diagonal || !horizontal ? base : other;
    unsigned best[T / Warps], via[T / Warps];
    unsigned savedRow[T / Warps], savedCol[T / Warps];

    #pragma unroll
    for (int r = 0; r < T / Warps; ++r) {
        const int a = y + r * Warps;
        const size_t pos = (i + a) * n + j + x;
        best[r] = i + a < n && j + x < n ? dist[pos] : INF;
        via[r] = i + a;
        tile[a][x] = best[r];
        if (!Diagonal)
            pivot[a][x] = (horizontal ? cols : rows)[base * T + a * T + x];
    }
    __syncthreads();

    for (int k = 0; k < T; ++k) {
        const unsigned right = Diagonal || horizontal ? tile[k][x] : pivot[k][x];
        #pragma unroll
        for (int r = 0; r < T / Warps; ++r) {
            const int a = y + r * Warps;
            const unsigned left = Diagonal || !horizontal ? tile[a][k] : pivot[a][k];
            if (a == k) savedRow[r] = best[r];
            if (x == k) savedCol[r] = best[r];
            // The zero diagonal guarantees that the shared pivot vectors
            // are read-only during this step, so one barrier suffices.
            const unsigned candidate = left + right;
            if (candidate < best[r]) {
                best[r] = candidate;
                via[r] = base + k;
                tile[a][x] = candidate;
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < T / Warps; ++r) {
        const int a = y + r * Warps;
        if (Diagonal || horizontal) rows[j * T + a * T + x] = savedRow[r];
        if (Diagonal || !horizontal) cols[i * T + a * T + x] = savedCol[r];
        const unsigned row = i + a;
        if (row < n && j + x < n) {
            const size_t pos = row * n + j + x;
            dist[pos] = best[r];
            // The first round initializes every path to its source unless improved.
            if (!base || via[r] != row) path[pos] = via[r];
        }
    }
}

// A warp loads contiguous columns. Each lane accumulates several independent
// minima in registers, reusing the same right operand across rows.
__global__ void updateRemaining(unsigned* dist, unsigned* path, const unsigned* rows,
                                const unsigned* cols, size_t n, unsigned base) {
    __shared__ unsigned left[T][T], right[T][T];
    const unsigned i = (blockIdx.y + (blockIdx.y >= base / T)) * T;
    const unsigned j = (blockIdx.x + (blockIdx.x >= base / T)) * T;
    const int x = threadIdx.x;
    const int y = threadIdx.y;
    unsigned best[T / Warps];
    #pragma unroll
    for (int r = 0; r < T / Warps; ++r) {
        const int a = y + r * Warps;
        const unsigned l = cols[i * T + a * T + x];
        const unsigned h = rows[j * T + a * T + x];
        // Real distances never exceed the initial edge bound. Encode the
        // local pivot in the low bits so equal distances favor the first k.
        left[a][x] = min(l, MAX_DISTANCE + 1) * T + x;
        right[a][x] = min(h, MAX_DISTANCE + 1) * T;
        best[r] = ~0u;
    }
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < T; ++k) {
        #pragma unroll
        for (int r = 0; r < T / Warps; ++r)
            best[r] = min(best[r], left[y + r * Warps][k] + right[k][x]);
    }
    #pragma unroll
    for (int r = 0; r < T / Warps; ++r) {
        const unsigned row = i + y + r * Warps;
        if (row < n && j + x < n) {
            const size_t pos = row * n + j + x;
            if (best[r] / T < dist[pos]) {
                dist[pos] = best[r] / T;
                path[pos] = base + best[r] % T;
            } else if (!base) {
                path[pos] = row;
            }
        }
    }
}
} // namespace

void floydWarshall(std::vector<unsigned>& dist, std::vector<unsigned>& path, size_t n) {
    if (!n) return;
    const unsigned tiles = (n + T - 1) / T;
    const size_t panel = size_t(tiles) * T * T;
    const size_t bytes = dist.size() * sizeof(unsigned);
    unsigned* d;
    checkCuda(cudaMalloc(&d, 2 * bytes + 2 * panel * sizeof(unsigned)));
    unsigned* p = d + dist.size();
    unsigned* rows = p + dist.size();
    unsigned* cols = rows + panel;
    checkCuda(cudaMemcpy(d, dist.data(), bytes, cudaMemcpyHostToDevice));

    const dim3 threads(T, Warps);
    for (unsigned base = 0; base < n; base += T) {
        updatePanels<true><<<1, threads>>>(d, p, rows, cols, n, base);
        if (tiles > 1) {
            updatePanels<false><<<dim3(tiles - 1, 2), threads>>>(d, p, rows, cols, n, base);
            updateRemaining<<<dim3(tiles - 1, tiles - 1), threads>>>(d, p, rows, cols, n, base);
        }
    }
    checkCuda(cudaGetLastError());
    checkCuda(cudaMemcpy(dist.data(), d, bytes, cudaMemcpyDeviceToHost));
    checkCuda(cudaMemcpy(path.data(), p, bytes, cudaMemcpyDeviceToHost));
    checkCuda(cudaFree(d));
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
    checkCuda(cudaSetDevice(0));
    
    // Run Floyd-Warshall
    printf("Computing shortest paths...\n");
    auto start = std::chrono::high_resolution_clock::now();
    
    floydWarshall(dist, path, numNodes);
    
    auto end = std::chrono::high_resolution_clock::now();
    const std::chrono::duration<double, std::milli> duration = end - start;
    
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
