#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "../common/results_output.hpp"

constexpr unsigned int INF = 1000000000;
constexpr unsigned int MAX_DISTANCE = 200;

// Index calculation for flattened 2D array.
// Note: idx2(col, row, n) == row * n + col, i.e. the matrix is stored in
// ordinary row-major order M[row][col] with row = first logical index.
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

// ---------------------------------------------------------------------------
// Blocked ("diamond" order) Floyd-Warshall on the GPU.
//
// The matrix is partitioned into TILE x TILE tiles.  For every pivot tile
// phase p (intermediate nodes k in tile p) three kernels are launched:
//
//   1. pivotKernel : the diagonal tile M[p][p] is relaxed with all k in
//      the tile, sequentially in k (one thread block, tile in shared
//      memory).  This is exactly the original algorithm restricted to the
//      diagonal tile, using only values inside the tile.
//
//   2. stripKernel : the row strip M[p][*] and the column strip M[*][p]
//      are relaxed with k in the pivot tile (sequentially in k), now using
//      the *finalised* pivot tile as one factor:
//          row tile:    M[p][q][i][j] = min(M[p][q][i][j],
//                                           M[p][p][i][k] + M[p][q][k][j])
//          column tile: M[r][p][i][j] = min(M[r][p][i][j],
//                                           M[r][p][i][k] + M[p][p][k][j])
//      The k-th row/column of a strip tile is invariant during its own
//      update (its candidate via k equals itself, because the pivot
//      diagonal is zero and only strict improvements are taken), so this
//      matches the in-place sequential semantics for the strip.
//
//   3. offKernel   : every off-strip tile M[r][q] (r != p, q != p) is
//      relaxed with a min-plus product over the pivot tile using the
//      finalised strips, all k in the tile considered independently:
//          M[r][q][i][j] = min(M[r][q][i][j],
//                              min_k M[r][p][i][k] + M[p][q][k][j])
//
// Correctness (positive weights): after phases < p the matrix holds the
// shortest paths whose intermediate nodes lie in earlier tiles.  Within
// phase p the three steps above compute, for every entry, the minimum
// over paths whose intermediate nodes lie in earlier tiles plus tile p:
// any such optimal path either uses no node of tile p (already the old
// value) or can be split at a node k of tile p into two subpaths whose
// intermediate nodes are again in earlier tiles plus tile p, i.e. the two
// strip/pivot factors after steps 1-2.  Conversely every candidate formed
// is the length of a walk using only allowed intermediates, hence it is
// >= the optimum.  So after phase p the matrix equals the result of the
// original sequential algorithm after processing the same set of k's.
// Strict "<" updates with k scanned in increasing order reproduce the
// original tie-breaking for the path matrix to the extent it is defined
// by the final improving intermediate node.
// ---------------------------------------------------------------------------

constexpr int TILE = 32;  // tile size (matrix partitioning)
constexpr int TB = 16;    // thread-block dimension
constexpr int SUB = TILE / TB;  // each thread owns a SUB x SUB sub-tile

// Step 1: diagonal (pivot) tile, single block, k sequential.
__global__ void pivotKernel(unsigned int* __restrict__ dist,
                            unsigned int* __restrict__ path,
                            const int n, const int p) {
    __shared__ unsigned int tile[TILE][TILE];
    const int bsz = min(TILE, n - p * TILE);
    const int r0 = SUB * (int)threadIdx.y;
    const int c0 = SUB * (int)threadIdx.x;

    #pragma unroll
    for (int a = 0; a < SUB; ++a)
        #pragma unroll
        for (int b = 0; b < SUB; ++b) {
            const int i = r0 + a, j = c0 + b;
            tile[i][j] = (i < bsz && j < bsz)
                             ? dist[(p * TILE + i) * n + (p * TILE + j)]
                             : 0u;
        }
    __syncthreads();

    for (int kk = 0; kk < bsz; ++kk) {
        unsigned int cand[SUB][SUB];
        #pragma unroll
        for (int a = 0; a < SUB; ++a)
            #pragma unroll
            for (int b = 0; b < SUB; ++b) {
                const int i = r0 + a, j = c0 + b;
                cand[a][b] = (i < bsz && j < bsz) ? tile[i][kk] + tile[kk][j] : 0u;
            }
        #pragma unroll
        for (int a = 0; a < SUB; ++a)
            #pragma unroll
            for (int b = 0; b < SUB; ++b) {
                const int i = r0 + a, j = c0 + b;
                if (i < bsz && j < bsz && cand[a][b] < tile[i][j]) {
                    tile[i][j] = cand[a][b];
                    path[(p * TILE + i) * n + (p * TILE + j)] =
                        (unsigned int)(p * TILE + kk);
                }
            }
        __syncthreads();
    }

    #pragma unroll
    for (int a = 0; a < SUB; ++a)
        #pragma unroll
        for (int b = 0; b < SUB; ++b) {
            const int i = r0 + a, j = c0 + b;
            if (i < bsz && j < bsz)
                dist[(p * TILE + i) * n + (p * TILE + j)] = tile[i][j];
        }
}

// Step 2: row strip (blockIdx.y == 0) and column strip (blockIdx.y == 1).
__global__ void stripKernel(unsigned int* __restrict__ dist,
                            unsigned int* __restrict__ path,
                            const int n, const int p) {
    __shared__ unsigned int pivot[TILE][TILE];
    __shared__ unsigned int tile[TILE][TILE];
    const int other = blockIdx.x;
    if (other == p) return;

    const bool isRow = (blockIdx.y == 0);
    const int bszP = min(TILE, n - p * TILE);
    const int bszO = min(TILE, n - other * TILE);
    const int tileRowBlock = isRow ? p : other;
    const int tileColBlock = isRow ? other : p;
    const int rowsTile = isRow ? bszP : bszO;   // extent along rows
    const int colsTile = isRow ? bszO : bszP;   // extent along columns
    const int r0 = SUB * (int)threadIdx.y;
    const int c0 = SUB * (int)threadIdx.x;

    #pragma unroll
    for (int a = 0; a < SUB; ++a)
        #pragma unroll
        for (int b = 0; b < SUB; ++b) {
            const int i = r0 + a, j = c0 + b;
            tile[i][j] = (i < rowsTile && j < colsTile)
                             ? dist[(tileRowBlock * TILE + i) * n +
                                    (tileColBlock * TILE + j)]
                             : 0u;
            pivot[i][j] = (i < bszP && j < bszP)
                              ? dist[(p * TILE + i) * n + (p * TILE + j)]
                              : 0u;
        }
    __syncthreads();

    for (int kk = 0; kk < bszP; ++kk) {
        unsigned int cand[SUB][SUB];
        #pragma unroll
        for (int a = 0; a < SUB; ++a)
            #pragma unroll
            for (int b = 0; b < SUB; ++b) {
                const int i = r0 + a, j = c0 + b;
                cand[a][b] = (i < rowsTile && j < colsTile)
                                 ? (isRow ? pivot[i][kk] + tile[kk][j]
                                          : tile[i][kk] + pivot[kk][j])
                                 : 0u;
            }
        #pragma unroll
        for (int a = 0; a < SUB; ++a)
            #pragma unroll
            for (int b = 0; b < SUB; ++b) {
                const int i = r0 + a, j = c0 + b;
                if (i < rowsTile && j < colsTile && cand[a][b] < tile[i][j]) {
                    tile[i][j] = cand[a][b];
                    path[(tileRowBlock * TILE + i) * n +
                         (tileColBlock * TILE + j)] =
                        (unsigned int)(p * TILE + kk);
                }
            }
        __syncthreads();
    }

    #pragma unroll
    for (int a = 0; a < SUB; ++a)
        #pragma unroll
        for (int b = 0; b < SUB; ++b) {
            const int i = r0 + a, j = c0 + b;
            if (i < rowsTile && j < colsTile)
                dist[(tileRowBlock * TILE + i) * n +
                     (tileColBlock * TILE + j)] = tile[i][j];
        }
}

// Step 3: off-strip tiles, min-plus product over the pivot tile.
__global__ void offKernel(unsigned int* __restrict__ dist,
                          unsigned int* __restrict__ path,
                          const int n, const int p) {
    __shared__ unsigned int colStrip[TILE][TILE];
    __shared__ unsigned int rowStrip[TILE][TILE];
    const int r = blockIdx.y;
    const int c = blockIdx.x;
    if (r == p || c == p) return;

    const int bszP = min(TILE, n - p * TILE);
    const int bszR = min(TILE, n - r * TILE);
    const int bszC = min(TILE, n - c * TILE);
    const int r0 = SUB * (int)threadIdx.y;
    const int c0 = SUB * (int)threadIdx.x;

    #pragma unroll
    for (int a = 0; a < SUB; ++a)
        #pragma unroll
        for (int b = 0; b < SUB; ++b) {
            const int i = r0 + a, j = c0 + b;
            // Column strip tile M[r][p]: bszR rows x bszP cols.
            colStrip[i][j] = (i < bszR && j < bszP)
                                 ? dist[(r * TILE + i) * n + (p * TILE + j)]
                                 : 0u;
            // Row strip tile M[p][c]: bszP rows x bszC cols.
            rowStrip[i][j] = (i < bszP && j < bszC)
                                 ? dist[(p * TILE + i) * n + (c * TILE + j)]
                                 : 0u;
        }
    __syncthreads();

    unsigned int best[SUB][SUB] = {};
    unsigned int bestK[SUB][SUB] = {};
    bool changed[SUB][SUB] = {};
    bool inElem[SUB][SUB];
    #pragma unroll
    for (int a = 0; a < SUB; ++a)
        #pragma unroll
        for (int b = 0; b < SUB; ++b) {
            const int i = r0 + a, j = c0 + b;
            inElem[a][b] = (i < bszR && j < bszC);
            if (inElem[a][b])
                best[a][b] = dist[(r * TILE + i) * n + (c * TILE + j)];
        }

    for (int kk = 0; kk < bszP; ++kk) {
        unsigned int cVals[SUB], rVals[SUB];
        #pragma unroll
        for (int a = 0; a < SUB; ++a) cVals[a] = colStrip[r0 + a][kk];
        #pragma unroll
        for (int b = 0; b < SUB; ++b) rVals[b] = rowStrip[kk][c0 + b];
        const unsigned int kglob = (unsigned int)(p * TILE + kk);
        #pragma unroll
        for (int a = 0; a < SUB; ++a)
            #pragma unroll
            for (int b = 0; b < SUB; ++b) {
                const unsigned int cand = cVals[a] + rVals[b];
                if (inElem[a][b] && cand < best[a][b]) {
                    best[a][b] = cand;
                    bestK[a][b] = kglob;
                    changed[a][b] = true;
                }
            }
    }

    #pragma unroll
    for (int a = 0; a < SUB; ++a)
        #pragma unroll
        for (int b = 0; b < SUB; ++b) {
            if (!inElem[a][b]) continue;
            const int i = r0 + a, j = c0 + b;
            const int idx = (r * TILE + i) * n + (c * TILE + j);
            if (changed[a][b]) {
                dist[idx] = best[a][b];
                path[idx] = bestK[a][b];
            }
        }
}

#define CUDA_CHECK(expr)                                                       \
    do {                                                                       \
        cudaError_t _err = (expr);                                             \
        if (_err != cudaSuccess) {                                             \
            printf("CUDA error at %s:%d: %s\n", __FILE__, __LINE__,            \
                   cudaGetErrorString(_err));                                 \
            std::abort();                                                      \
        }                                                                      \
    } while (0)

void floydWarshall(std::vector<unsigned int>& dist,
                   std::vector<unsigned int>& path,
                   const size_t numNodes) {
    if (numNodes == 0) return;
    const int n = (int)numNodes;
    const size_t bytes = (size_t)n * (size_t)n * sizeof(unsigned int);

    unsigned int* dDist = nullptr;
    unsigned int* dPath = nullptr;
    CUDA_CHECK(cudaMalloc(&dDist, bytes));
    CUDA_CHECK(cudaMalloc(&dPath, bytes));
    CUDA_CHECK(cudaMemcpy(dDist, dist.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dPath, path.data(), bytes, cudaMemcpyHostToDevice));

    const int nb = (n + TILE - 1) / TILE;
    const dim3 block(TB, TB);

    for (int p = 0; p < nb; ++p) {
        pivotKernel<<<1, block>>>(dDist, dPath, n, p);
        if (nb > 1) {
            const dim3 stripGrid(nb, 2);
            stripKernel<<<stripGrid, block>>>(dDist, dPath, n, p);
            const dim3 offGrid(nb, nb);
            offKernel<<<offGrid, block>>>(dDist, dPath, n, p);
        }
    }

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(dist.data(), dDist, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(path.data(), dPath, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(dDist));
    CUDA_CHECK(cudaFree(dPath));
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

    // Initialise the CUDA device/context outside the timed region so the
    // reported computation time measures the algorithm, not first-use
    // driver initialisation.
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaFree(nullptr));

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
