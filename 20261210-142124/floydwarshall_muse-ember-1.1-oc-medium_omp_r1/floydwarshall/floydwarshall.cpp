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

// Number of threads to use for a problem of size n: never more than the
// OpenMP runtime allows (respecting OMP_NUM_THREADS), and at least ~16
// rows per thread. The compute kernel has a barrier per k iteration, so
// using hundreds of threads on a small matrix (only a couple of rows per
// thread between barriers, plus SMT siblings contending) is dramatically
// slower than using fewer threads. The same count is used for first-touch
// initialization and compute so their static partitions align.
inline int desiredThreads(const size_t n) {
    const size_t cap = std::max<size_t>(1, n / 16);
    const int maxThreads = omp_get_max_threads();
    return static_cast<int>(
        std::min(cap, static_cast<size_t>(std::max(1, maxThreads))));
}

void initializeDistanceMatrix(std::vector<unsigned int>& dist, const size_t numNodes,
                              const unsigned int rangeMin, const unsigned int rangeMax) {
    // Parallel first-touch: fault each page in on the NUMA node of the thread
    // that will later own the corresponding rows, so the O(n^3) compute phase
    // accesses mostly local memory. The values are filled in serially below,
    // preserving the exact original rand_r() sequence.
    const size_t total = numNodes * numNodes;
    const size_t elemsPerPage = 4096 / sizeof(unsigned int);
    const size_t numPages = (total + elemsPerPage - 1) / elemsPerPage;
#pragma omp parallel for num_threads(desiredThreads(numNodes)) schedule(static)
    for (size_t p = 0; p < numPages; ++p) {
        dist[p * elemsPerPage] = 0;
    }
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
    // Equivalent to the original double loop: afterwards every element in
    // row r holds r. Parallelized over rows (also first-touches pages on the
    // owning NUMA node, matching the compute phase's static row partition).
#pragma omp parallel for num_threads(desiredThreads(numNodes)) schedule(static)
    for (size_t r = 0; r < numNodes; ++r) {
        unsigned int* __restrict__ row = path.data() + r * numNodes;
        const unsigned int val = static_cast<unsigned int>(r);
        for (size_t c = 0; c < numNodes; ++c) {
            row[c] = val;
        }
    }
}

// Inner kernel: for one intermediate node k, relax row segment
// rowI[0..len) using rowK[0..len) with distIK = dist[i][k] (invariant here).
// Contiguous and vectorizable; restrict() pointers let the compiler use
// wide SIMD with predicated stores for the conditional dist/path update.
inline void updateRowForK(unsigned int* __restrict__ rowI,
                          unsigned int* __restrict__ pathI,
                          const unsigned int* __restrict__ rowK,
                          const unsigned int distIK,
                          const size_t len,
                          const unsigned int k) {
    for (size_t j = 0; j < len; ++j) {
        const unsigned int newDist = distIK + rowK[j];
        if (newDist < rowI[j]) {
            rowI[j] = newDist;
            pathI[j] = k;
        }
    }
}

// dist[i*n+j] is the distance i -> j (row-major, matching idx2(j,i,n) in
// the original code).
//
// Parallelization: the k iteration is sequential (iteration k+1 reads the
// matrix updated by k), but within one k every row i is independent: row i
// only reads row k (read-only during this k, since dist[k][k]==0 makes the
// i==k row a no-op) and writes only its own row. Rows are distributed over
// threads with a static schedule inside a single persistent parallel
// region; the implicit barrier at the end of each "omp for" guarantees the
// updates of iteration k are visible to all threads before iteration k+1.
// Static scheduling keeps a contiguous block of rows per thread (matching
// the parallel first-touch placement; no false sharing except at chunk
// boundaries).
void floydWarshallKernel(unsigned int* __restrict__ distPtr,
                            unsigned int* __restrict__ pathPtr,
                            const size_t n) {
#pragma omp parallel num_threads(desiredThreads(n))
    {
        for (size_t k = 0; k < n; ++k) {
            const unsigned int* __restrict__ rowK = distPtr + k * n;
#pragma omp for schedule(static)
            for (size_t i = 0; i < n; ++i) {
                if (i == k) {
                    continue;  // dist[k][k]==0: row k cannot improve itself
                }
                unsigned int* __restrict__ rowI = distPtr + i * n;
                const unsigned int distIK = rowI[k];
                if (distIK == INF) {
                    continue;
                }
                updateRowForK(rowI, pathPtr + i * n, rowK, distIK, n,
                              static_cast<unsigned int>(k));
            }
        }
    }
}

void floydWarshall(std::vector<unsigned int>& dist,
                   std::vector<unsigned int>& path,
                   const size_t numNodes) {
    floydWarshallKernel(dist.data(), path.data(), numNodes);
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
