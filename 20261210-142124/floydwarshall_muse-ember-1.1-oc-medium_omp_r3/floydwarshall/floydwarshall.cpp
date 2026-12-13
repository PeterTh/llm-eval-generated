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

// Relax one contiguous row segment through intermediate node kval:
// dist[i][j] = min(dist[i][j], via + cand[j]), recording kval only on a
// strict improvement (exactly the original tie-breaking).  Branchless so
// the loop auto-vectorizes.  __restrict__ lets the compiler do so without
// runtime alias checks between the distinct dist/path/candidate arrays.
static inline void updateRange(unsigned int* __restrict__ rowDist,
                               unsigned int* __restrict__ rowPath,
                               const unsigned int* __restrict__ cand,
                               const unsigned int via,
                               const unsigned int kval,
                               const size_t len) {
    for (size_t j = 0; j < len; ++j) {
        const unsigned int nd = via + cand[j];
        const unsigned int old = rowDist[j];
        rowDist[j] = nd < old ? nd : old;
        rowPath[j] = nd < old ? kval : rowPath[j];
    }
}

void floydWarshall(std::vector<unsigned int>& dist,
                   std::vector<unsigned int>& path,
                   const size_t numNodes) {
    // Blocked Floyd-Warshall, exact w.r.t. the sequential algorithm (same
    // distances, same path matrix, same first-improvement tie-breaking).
    //
    // Rows/columns are partitioned by the intermediate block
    // [k0,k1) into a row panel (i in block), a column panel (j in block)
    // and the main panel (both outside).  To let a whole block of
    // intermediates be applied to the main panel without a barrier per k,
    // the values the sequential algorithm would read at step k are
    // snapshotted first:
    //   histRow[kk][j] = dist[k0+kk][j] before intermediate k0+kk is used
    //   histCol[i][kk] = dist[i][k0+kk] before intermediate k0+kk is used
    // Every entry is then updated by the intermediates in increasing k
    // order with exactly the candidate values of sequential step k, so
    // results (including path[]) are identical.  The main panel -- almost
    // all O(n^3) work -- needs only one barrier per block instead of one
    // per k, and its tiles are re-read from cache for every k in the block.
    if (numNodes == 0) {
        return;
    }
    unsigned int* __restrict__ D = dist.data();
    unsigned int* __restrict__ P = path.data();
    const size_t n = numNodes;
    const size_t B = 32;    // intermediates per panel
    const size_t TI = 16;   // main-panel tile rows
    const size_t TJ = 128;  // main-panel tile cols (amortizes loop overhead)
    // Padded snapshot stride: with stride n a power of two, every snapshot
    // row maps to the same cache sets and thrashes L1 against the row being
    // updated; +64 ints (one cache line) decorrelates the sets.
    const size_t histStride = n + 64;
    std::vector<unsigned int> histRow(B * histStride);
    std::vector<unsigned int> histCol(n * B);

    // Respect OMP_NUM_THREADS, but do not oversubscribe relative to the
    // problem size: for small n the panels have too little work to feed
    // (say) 256 default threads, and barrier/wake-up latency dominates.
    int numThreads = omp_get_max_threads();
    const int desired = static_cast<int>(std::max<size_t>(1, n / 16));
    if (desired < numThreads) numThreads = desired;

#pragma omp parallel num_threads(numThreads)
    for (size_t k0 = 0; k0 < n; k0 += B) {
        const size_t k1 = std::min(n, k0 + B);
        const size_t Bc = k1 - k0;

        // Snapshot histRow and, in the same triangular pass, apply each
        // intermediate kk to the later rows of the block (those updates are
        // part of the row panel, in increasing-k order per entry).
        // Sequential over kk by construction; total work is B*n^2/2, a
        // small fraction of the O(n^3) main panel.
#pragma omp single
        {
            for (size_t kk = 0; kk < Bc; ++kk) {
                const size_t k = k0 + kk;
                unsigned int* __restrict__ hr = &histRow[kk * histStride];
                std::memcpy(hr, D + k * n, n * sizeof(unsigned int));
                for (size_t i = k + 1; i < k1; ++i) {
                    unsigned int* __restrict__ rowI = D + i * n;
                    updateRange(rowI, P + i * n, hr, rowI[k],
                                static_cast<unsigned int>(k), n);
                }
            }
        }

        // Row panel (i in block): intermediates after the triangular pass.
        // Skipping kk == i-k0 is a no-op (via = dist[i][i] = 0 and the
        // candidate row is >= the current row).
#pragma omp for schedule(static)
        for (size_t i = k0; i < k1; ++i) {
            unsigned int* __restrict__ rowI = D + i * n;
            unsigned int* __restrict__ rowP = P + i * n;
            for (size_t kk = (i - k0) + 1; kk < Bc; ++kk) {
                const size_t k = k0 + kk;
                updateRange(rowI, rowP, &histRow[kk * histStride], rowI[k],
                            static_cast<unsigned int>(k), n);
            }
        }

        // Column panel (j in block, i outside): snapshot histCol[i][kk]
        // before kk is applied to row i, using histRow for dist[k][j] as
        // of before kk (exactly sequential step kk's value).
#pragma omp for schedule(static)
        for (size_t i = 0; i < k0; ++i) {
            unsigned int* __restrict__ rowI = D + i * n;
            unsigned int* __restrict__ hc = &histCol[i * B];
            for (size_t kk = 0; kk < Bc; ++kk) {
                const size_t k = k0 + kk;
                const unsigned int via = rowI[k];
                hc[kk] = via;
                updateRange(rowI + k0, P + i * n + k0,
                            &histRow[kk * histStride + k0], via,
                            static_cast<unsigned int>(k), Bc);
            }
        }
#pragma omp for schedule(static)
        for (size_t i = k1; i < n; ++i) {
            unsigned int* __restrict__ rowI = D + i * n;
            unsigned int* __restrict__ hc = &histCol[i * B];
            for (size_t kk = 0; kk < Bc; ++kk) {
                const size_t k = k0 + kk;
                const unsigned int via = rowI[k];
                hc[kk] = via;
                updateRange(rowI + k0, P + i * n + k0,
                            &histRow[kk * histStride + k0], via,
                            static_cast<unsigned int>(k), Bc);
            }
        }

        // Main panel (i, j both outside the block) in four rectangular
        // combos.  Each tile applies all intermediates of the block from
        // cache-resident snapshots with no synchronization in between.
        const size_t rowBeg[2] = {0, k1};
        const size_t rowEnd[2] = {k0, n};
        const size_t colBeg[2] = {0, k1};
        const size_t colEnd[2] = {k0, n};
        for (int rc = 0; rc < 2; ++rc) {
            if (rowBeg[rc] >= rowEnd[rc]) continue;
            for (int cc = 0; cc < 2; ++cc) {
                if (colBeg[cc] >= colEnd[cc]) continue;
                const size_t iB = rowBeg[rc], iE = rowEnd[rc];
                const size_t jB = colBeg[cc], jE = colEnd[cc];
                const size_t nti = (iE - iB + TI - 1) / TI;
                const size_t ntj = (jE - jB + TJ - 1) / TJ;
#pragma omp for schedule(static) collapse(2)
                for (size_t ti = 0; ti < nti; ++ti) {
                    for (size_t tj = 0; tj < ntj; ++tj) {
                        const size_t i0 = iB + ti * TI;
                        const size_t i1 = std::min(iE, i0 + TI);
                        const size_t j0 = jB + tj * TJ;
                        const size_t tileW = std::min(jE, j0 + TJ) - j0;
                        for (size_t i = i0; i < i1; ++i) {
                            unsigned int* __restrict__ rowI = D + i * n + j0;
                            unsigned int* __restrict__ rowP = P + i * n + j0;
                            const unsigned int* __restrict__ hc = &histCol[i * B];
                            for (size_t kk = 0; kk < Bc; ++kk) {
                                const size_t k = k0 + kk;
                                updateRange(rowI, rowP,
                                            &histRow[kk * histStride + j0],
                                            hc[kk],
                                            static_cast<unsigned int>(k),
                                            tileW);
                            }
                        }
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
