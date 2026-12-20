#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <omp.h>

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
    for (size_t i = 0; i < numNodes; ++i) {
        std::fill_n(path.data() + i * numNodes, numNodes, i);
    }
}

template<unsigned int shift>
inline void relaxRow(unsigned int* row, unsigned int* via, const unsigned int* pivot,
                     size_t k, size_t n) {
    const unsigned int toPivot = row[k];
    #pragma omp simd
    for (size_t j = 0; j < n; ++j) {
        const unsigned int candidate = toPivot + (pivot[j] >> shift);
        if (candidate < row[j]) {
            row[j] = candidate;
            via[j] = k;
        }
    }
}

void floydWarshall(std::vector<unsigned int>& dist,
                   std::vector<unsigned int>& path,
                   const size_t numNodes) {
    // The low bits hold the pivot offset, so a minimum breaks ties in
    // favor of the earliest pivot. Even a two-edge sum fits after shifting
    // since all distances are bounded by the initial direct edge weights.
    constexpr unsigned int bits = 4;
    constexpr size_t batch = 1u << bits;
    static_assert(2 * (MAX_DISTANCE + 1) <= (~0u >> bits));
    std::vector<unsigned int> pivots(batch * numNodes);
    // Avoid large teams when each batch has little work per thread.
    const int threads = std::min<size_t>(omp_get_max_threads(), 1 + numNodes / 64);

    #pragma omp parallel num_threads(threads)
    {
        for (size_t first = 0; first < numNodes; first += batch) {
            const size_t end = std::min(first + batch, numNodes);

            // Save each pivot as it would appear at step k. A zero diagonal
            // means the pivot cannot improve itself at its own step.
            #pragma omp single
            {
                for (size_t i = first; i < end; ++i) {
                    auto* row = dist.data() + i * numNodes;
                    auto* via = path.data() + i * numNodes;
                    for (size_t k = first; k < i; ++k) {
                        relaxRow<0>(row, via, dist.data() + k * numNodes, k, numNodes);
                    }
                    auto* snapshot = pivots.data() + (i - first) * numNodes;
                    #pragma omp simd
                    for (size_t j = 0; j < numNodes; ++j) {
                        snapshot[j] = (row[j] << bits) | (i - first);
                    }
                }
            }

            // The snapshots allow each thread to finish a row independently.
            // The implicit barrier at the end protects the next batch.
            #pragma omp for schedule(static)
            for (size_t i = 0; i < numNodes; ++i) {
                auto* row = dist.data() + i * numNodes;
                auto* via = path.data() + i * numNodes;
                size_t k = (i >= first && i < end) ? i + 1 : first;
                for (; k + 4 <= end; k += 4) {
                    const auto* a = pivots.data() + (k - first) * numNodes;
                    const auto* b = a + numNodes;
                    const auto* c = b + numNodes;
                    const auto* d = c + numNodes;

                    // Resolve dependencies between four successive pivots
                    // before applying all four in one pass over the row.
                    const unsigned int x = row[k];
                    const unsigned int y = std::min(row[k + 1], x + (a[k + 1] >> bits));
                    const unsigned int z = std::min({row[k + 2], x + (a[k + 2] >> bits),
                                                     y + (b[k + 2] >> bits)});
                    const unsigned int w = std::min({row[k + 3], x + (a[k + 3] >> bits),
                                                     y + (b[k + 3] >> bits), z + (c[k + 3] >> bits)});
                    #pragma omp simd
                    for (size_t j = 0; j < numNodes; ++j) {
                        const auto ab = std::min((x << bits) + a[j], (y << bits) + b[j]);
                        const auto cd = std::min((z << bits) + c[j], (w << bits) + d[j]);
                        const auto best = std::min(ab, cd);
                        if ((best >> bits) < row[j]) {
                            row[j] = best >> bits;
                            via[j] = first + (best & (batch - 1));
                        }
                    }
                }
                for (; k < end; ++k) {
                    relaxRow<bits>(row, via, pivots.data() + (k - first) * numNodes, k, numNodes);
                }
            }
        }
    }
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
