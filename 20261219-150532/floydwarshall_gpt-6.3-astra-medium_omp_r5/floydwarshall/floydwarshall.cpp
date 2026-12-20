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

// Keep enough rows per worker to amortize synchronization on small graphs.
static int workerCount(size_t numNodes) {
    return std::min<size_t>(omp_get_max_threads(), std::max<size_t>(1, numNodes / 32));
}

void initializePathMatrix(std::vector<unsigned int>& path, const size_t numNodes) {
    #pragma omp parallel for schedule(static) num_threads(workerCount(numNodes))
    for (size_t i = 0; i < numNodes; ++i) {
        std::fill_n(path.data() + i * numNodes, numNodes, static_cast<unsigned int>(i));
    }
}

void floydWarshall(std::vector<unsigned int>& dist,
                   std::vector<unsigned int>& path,
                   const size_t numNodes) {
    constexpr size_t batchSize = 16;
    std::vector<unsigned int> pivots(batchSize * numNodes);

    #pragma omp parallel num_threads(workerCount(numNodes))
    {
        for (size_t first = 0; first < numNodes; first += batchSize) {
            const size_t end = std::min(first + batchSize, numNodes);

            // Snapshot each pivot as it would appear at the start of step k.
            // Only earlier pivots in this batch still need to be applied.
            #pragma omp single
            {
                for (size_t k = first; k < end; ++k) {
                    auto* row = pivots.data() + (k - first) * numNodes;
                    std::copy_n(dist.data() + k * numNodes, numNodes, row);
                    for (size_t p = first; p < k; ++p) {
                        const auto* pivot = pivots.data() + (p - first) * numNodes;
                        const unsigned int via = row[p];
                        #pragma omp simd
                        for (size_t j = 0; j < numNodes; ++j) {
                            const unsigned int candidate = via + pivot[j];
                            row[j] = candidate < row[j] ? candidate : row[j];
                        }
                    }
                }
            }

            // The snapshots stay read-only until all rows finish the batch.
            // Apply pivots in order so ties retain the original path entries.
            #pragma omp for schedule(static)
            for (size_t i = 0; i < numNodes; ++i) {
                auto* row = dist.data() + i * numNodes;
                auto* route = path.data() + i * numNodes;

                // Fuse pairs of pivots to reuse distance and path values in registers.
                size_t k = first;
                for (; k + 1 < end; k += 2) {
                    const auto* a = pivots.data() + (k - first) * numNodes;
                    const auto* b = a + numNodes;
                    const unsigned int viaA = row[k];
                    // The first step can shorten the route to the second pivot.
                    const unsigned int viaB = std::min(row[k + 1], viaA + a[k + 1]);
                    #pragma omp simd
                    for (size_t j = 0; j < numNodes; ++j) {
                        const unsigned int da = viaA + a[j];
                        const unsigned int db = viaB + b[j];
                        const unsigned int best = da < db ? da : db;
                        // A tie goes to the earlier pivot.
                        const unsigned int step = da <= db ? k : k + 1;
                        route[j] = best < row[j] ? step : route[j];
                        row[j] = best < row[j] ? best : row[j];
                    }
                }
                if (k < end) {
                    const auto* pivot = pivots.data() + (k - first) * numNodes;
                    const unsigned int via = row[k];
                    #pragma omp simd
                    for (size_t j = 0; j < numNodes; ++j) {
                        const unsigned int candidate = via + pivot[j];
                        route[j] = candidate < row[j] ? static_cast<unsigned int>(k) : route[j];
                        row[j] = candidate < row[j] ? candidate : row[j];
                    }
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
