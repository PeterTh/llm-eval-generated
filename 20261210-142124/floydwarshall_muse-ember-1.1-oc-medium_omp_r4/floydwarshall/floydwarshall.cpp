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
    for (size_t j = 0; j < numNodes; ++j) {
        for (size_t i = 0; i < numNodes; ++i) {
            path[idx2(i, j, numNodes)] = j;
            path[idx2(j, i, numNodes)] = i;
        }
        path[idx2(j, j, numNodes)] = j;
    }
}

// Number of threads for a problem of size n: never more than the
// processors available to this process (affinity / OMP_NUM_THREADS), and
// never so many that a thread would own only a couple of rows per k step
// (at least ~16 rows per thread).  This keeps the per-step work per
// thread large compared with the barrier cost and avoids the severe
// slowdown that oversubscribing hundreds of threads on a small matrix
// would otherwise cause.
int selectThreadCount(const size_t numNodes) {
    long long threads = omp_get_max_threads();
    const long long procs = omp_get_num_procs();
    if (procs > 0) threads = std::min(threads, procs);
    const long long byRows = std::max<long long>(1, static_cast<long long>(numNodes / 16));
    threads = std::min(threads, byRows);
    return threads < 1 ? 1 : static_cast<int>(threads);
}

// Touch one element in every page of both matrices in parallel (static,
// contiguous chunks matching the row partitioning used below) so that the
// OS places pages on the NUMA node of the thread that will later own them
// (first-touch policy) instead of placing everything on the master thread.
void firstTouch(std::vector<unsigned int>& dist, std::vector<unsigned int>& path,
                const size_t numNodes) {
    const size_t total = numNodes * numNodes;
    if (total == 0) return;
    unsigned int* __restrict__ d = dist.data();
    unsigned int* __restrict__ p = path.data();
    // One chunk per 4 KiB page (1024 unsigned ints).
    const size_t chunks = (total + 1023) / 1024;
    const int threads = selectThreadCount(numNodes);
#pragma omp parallel for schedule(static) proc_bind(close) num_threads(threads)
    for (size_t c = 0; c < chunks; ++c) {
        const size_t idx = c * 1024;
        d[idx] = d[idx];
        p[idx] = p[idx];
    }
}

void floydWarshall(std::vector<unsigned int>& dist,
                   std::vector<unsigned int>& path,
                   const size_t numNodes) {
    // Classic Floyd-Warshall algorithm:
    //   dist[i][j] = min(dist[i][j], dist[i][k] + dist[k][j])  for k = 0..n-1
    // with the row-major layout dist[j*n + i] used by idx2 (i is the fast
    // index), i.e. row i occupies dist[i*n .. i*n+n) contiguously.
    //
    // Parallelisation: the k iteration is inherently sequential, but for a
    // fixed k every row i is updated independently:
    //  * row k itself is unchanged during iteration k (its diagonal entry
    //    is 0, so the candidate dist[k][k] + dist[k][j] equals dist[k][j]),
    //    hence all threads may read row k concurrently while writing their
    //    own rows;
    //  * dist[i][k] is unchanged during iteration k (candidate uses
    //    dist[k][k] == 0), so it can be hoisted out of the j loop exactly
    //    as in the sequential code.
    // A single persistent parallel region is used for all k iterations
    // (implicit barrier at the end of each omp-for enforces the k order),
    // avoiding repeated fork/join overhead. schedule(static) gives each
    // thread a contiguous block of rows of equal work: no synchronisation
    // beyond the k barrier, good cache/NUMA locality, no false sharing
    // beyond row boundaries.
    if (numNodes == 0) return;
    unsigned int* __restrict__ distData = dist.data();
    unsigned int* __restrict__ pathData = path.data();
    const size_t n = numNodes;
    const int threads = selectThreadCount(n);

#pragma omp parallel proc_bind(close) num_threads(threads)
    {
        for (size_t k = 0; k < n; ++k) {
            const unsigned int* __restrict__ rowK = distData + k * n;
#pragma omp for schedule(static)
            for (size_t i = 0; i < n; ++i) {
                if (i == k) continue;  // row k is unchanged, see above
                unsigned int* __restrict__ rowI = distData + i * n;
                unsigned int* __restrict__ pathI = pathData + i * n;
                const unsigned int distIK = rowI[k];
                const unsigned int kk = static_cast<unsigned int>(k);
#pragma omp simd
                for (size_t j = 0; j < n; ++j) {
                    const unsigned int newDist = distIK + rowK[j];
                    if (newDist < rowI[j]) {
                        rowI[j] = newDist;
                        pathI[j] = kk;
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
    
    firstTouch(dist, path, numNodes);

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
