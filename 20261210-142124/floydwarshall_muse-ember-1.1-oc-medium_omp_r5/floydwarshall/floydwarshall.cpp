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

// Update one tile: for k in [k0,k1), i in [i0,i1), j in [j0,j1),
//   dist[i][j] = min(dist[i][j], dist[i][k] + dist[k][j])
// Row segments are contiguous in the flattened layout (index i*n+j).
// The i == k row is skipped: dist[k][k] is always 0, so that row can
// never improve (candidate == current value) and path[k][k] stays k.
inline void fwUpdateTile(unsigned int* __restrict__ dist,
                         unsigned int* __restrict__ path,
                         const size_t n,
                         const size_t k0, const size_t k1,
                         const size_t i0, const size_t i1,
                         const size_t j0, const size_t j1) {
    const size_t lenJ = j1 - j0;
    for (size_t k = k0; k < k1; ++k) {
        const unsigned int* __restrict__ rowK = dist + k * n + j0;
        for (size_t i = i0; i < i1; ++i) {
            if (i == k) continue;
            unsigned int* __restrict__ rowI = dist + i * n + j0;
            unsigned int* __restrict__ rowP = path + i * n + j0;
            const unsigned int distIK = dist[i * n + k];
            #pragma omp simd
            for (size_t j = 0; j < lenJ; ++j) {
                const unsigned int newDist = distIK + rowK[j];
                if (newDist < rowI[j]) {
                    rowI[j] = newDist;
                    rowP[j] = static_cast<unsigned int>(k);
                }
            }
        }
    }
}

void floydWarshall(std::vector<unsigned int>& dist,
                   std::vector<unsigned int>& path,
                   const size_t numNodes) {
    const size_t n = numNodes;
    if (n == 0) return;

    unsigned int* __restrict__ distData = dist.data();
    unsigned int* __restrict__ pathData = path.data();

    // Cache-blocked Floyd-Warshall. Processing intermediates one block
    // at a time keeps each tile hot in cache while all k in a block are
    // applied, and allows the dominant off-diagonal tile updates to run
    // with no synchronization between successive k values (a tile only
    // reads the already-finalized block row/column for this block).
    // Larger tiles reuse cache better on large matrices; smaller tiles
    // keep enough independent tiles to saturate the team on small ones.
    const size_t blockSize = std::min(n >= 2048 ? size_t{128} : size_t{64}, n);
    const size_t numBlocks = (n + blockSize - 1) / blockSize;
    const auto blockLo = [blockSize](size_t b) { return b * blockSize; };
    const auto blockHi = [blockSize, n](size_t b) {
        return std::min(n, (b + 1) * blockSize);
    };

    // One persistent team for the whole computation: forked once, then
    // synchronized only at phase boundaries (the implicit barriers at
    // the end of each worksharing construct), not once per k.
    #pragma omp parallel
    {
        for (size_t kb = 0; kb < numBlocks; ++kb) {
            const size_t k0 = blockLo(kb);
            const size_t k1 = blockHi(kb);

            // Phase 1: close the diagonal block (small, B^3 work total
            // is negligible; run serially on one thread).
            #pragma omp single
            {
                fwUpdateTile(distData, pathData, n, k0, k1, k0, k1, k0, k1);
            }
            // Barrier at end of 'single' publishes the closed block.

            // Phase 2: block row kb using the closed diagonal block.
            // Parallel over destination blocks: a task owns every
            // column of its block, so source row dist[k][j] (k in block)
            // is only touched by that task while k advances locally.
            #pragma omp for schedule(static)
            for (size_t bj = 0; bj < numBlocks; ++bj) {
                if (bj == kb) continue;
                fwUpdateTile(distData, pathData, n,
                             k0, k1, k0, k1, blockLo(bj), blockHi(bj));
            }

            // Phase 3: block column kb. Parallel over source blocks;
            // each task owns its rows and reads dist[i][k] (own row)
            // and dist[k][j] (closed diagonal block, read-only here).
            #pragma omp for schedule(static)
            for (size_t bi = 0; bi < numBlocks; ++bi) {
                if (bi == kb) continue;
                fwUpdateTile(distData, pathData, n,
                             k0, k1, blockLo(bi), blockHi(bi), k0, k1);
            }

            // Phase 4: all remaining tiles. Parallel over tiles; each
            // tile loops over k in the block locally with no barrier,
            // reading only the finalized block row/column.
            #pragma omp for collapse(2) schedule(static)
            for (size_t bi = 0; bi < numBlocks; ++bi) {
                for (size_t bj = 0; bj < numBlocks; ++bj) {
                    if (bi == kb || bj == kb) continue;
                    fwUpdateTile(distData, pathData, n,
                                 k0, k1, blockLo(bi), blockHi(bi),
                                 blockLo(bj), blockHi(bj));
                }
            }
            // Implicit barrier: next block's diagonal must see all updates.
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
