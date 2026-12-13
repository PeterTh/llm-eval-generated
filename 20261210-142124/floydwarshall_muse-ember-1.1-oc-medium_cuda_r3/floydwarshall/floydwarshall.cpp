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
// Element E(i,j) (row i, column j) lives at offset i * n + j, i.e.
// idx2(j, i, n) in the original notation; j is the contiguous index.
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
// Blocked (tiled) Floyd-Warshall on the GPU.
//
// For each tile of intermediate nodes k in [kb*TILE, kb*TILE+TILE):
//   1. Diagonal tile (kb,kb):          serial-in-k Floyd-Warshall, 1 block.
//   2. Strip tiles (i,kb) and (kb,j):  updated using the diagonal tile.
//   3. Remaining tiles    (i,j):       updated using E(i,k) from the column
//                                      strip tile (i,kb) and E(k,j) from the
//                                      row strip tile (kb,j).
// Phases 2 and 3 run one block per tile; every block works in shared memory
// and loops over the TILE intermediate nodes, so each global element is read
// O(N/TILE) times instead of O(N) times in the naive formulation.  Within a
// phase each (i,j) element is owned by exactly one thread, and k is still
// processed strictly in increasing order with a strict "<" update rule, so
// distances and path choices are identical to the sequential algorithm.
// ---------------------------------------------------------------------------

constexpr int TILE = 64;
// Phases 1-2 use 32x32 threads, each owning a SUB x SUB sub-tile.
constexpr int SUB = TILE / 32;

#define CUDA_CHECK(expr)                                                          \
    do {                                                                          \
        cudaError_t err_ = (expr);                                                \
        if (err_ != cudaSuccess) {                                                \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #expr, __FILE__, \
                         __LINE__, cudaGetErrorString(err_));                    \
            std::exit(1);                                                         \
        }                                                                         \
    } while (0)

// Phase 1: diagonal tile.
__global__ void fw_diag_kernel(unsigned int* __restrict__ dist,
                               unsigned int* __restrict__ path,
                               const int n, const int kb) {
    __shared__ unsigned int sDist[TILE][TILE];

    const int lx = threadIdx.x;  // column (contiguous)
    const int ly = threadIdx.y;  // row
    const int i0 = kb * TILE;
    const int j0 = kb * TILE;

    int rowLocal[SUB], colLocal[SUB];
    unsigned int pathReg[SUB][SUB];
    bool active[SUB][SUB];
    #pragma unroll
    for (int rr = 0; rr < SUB; ++rr) rowLocal[rr] = ly + rr * 32;
    #pragma unroll
    for (int cc = 0; cc < SUB; ++cc) colLocal[cc] = lx + cc * 32;

    #pragma unroll
    for (int rr = 0; rr < SUB; ++rr) {
        #pragma unroll
        for (int cc = 0; cc < SUB; ++cc) {
            const int i = i0 + rowLocal[rr];
            const int j = j0 + colLocal[cc];
            active[rr][cc] = (i < n) && (j < n);
            sDist[rowLocal[rr]][colLocal[cc]] = active[rr][cc] ? dist[i * n + j] : 0u;
            pathReg[rr][cc] = active[rr][cc] ? path[i * n + j] : 0u;
        }
    }
    __syncthreads();

    for (int kk = 0; kk < TILE; ++kk) {
        if (kb * TILE + kk >= n) break;
        #pragma unroll
        for (int rr = 0; rr < SUB; ++rr) {
            #pragma unroll
            for (int cc = 0; cc < SUB; ++cc) {
                if (active[rr][cc]) {
                    const int rl = rowLocal[rr];
                    const int cl = colLocal[cc];
                    const unsigned int newDist = sDist[rl][kk] + sDist[kk][cl];
                    if (newDist < sDist[rl][cl]) {
                        sDist[rl][cl] = newDist;
                        pathReg[rr][cc] = (unsigned int)(kb * TILE + kk);
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int rr = 0; rr < SUB; ++rr) {
        #pragma unroll
        for (int cc = 0; cc < SUB; ++cc) {
            if (active[rr][cc]) {
                const int i = i0 + rowLocal[rr];
                const int j = j0 + colLocal[cc];
                dist[i * n + j] = sDist[rowLocal[rr]][colLocal[cc]];
                path[i * n + j] = pathReg[rr][cc];
            }
        }
    }
}

// Phase 2: one strip.  IS_COL=true  -> tile (i_tile, kb)  (column strip)
//                     IS_COL=false -> tile (kb, j_tile)  (row strip)
template <bool IS_COL>
__global__ void fw_strip_kernel(unsigned int* __restrict__ dist,
                                unsigned int* __restrict__ path,
                                const int n, const int kb) {
    __shared__ unsigned int sOwn[TILE][TILE];
    __shared__ unsigned int sDiag[TILE][TILE];

    const int lx = threadIdx.x;
    const int ly = threadIdx.y;
    const int tileIdx = (blockIdx.x < kb) ? (int)blockIdx.x : (int)blockIdx.x + 1;

    int ownI, ownJ;
    if constexpr (IS_COL) {
        ownI = tileIdx * TILE;
        ownJ = kb * TILE;
    } else {
        ownI = kb * TILE;
        ownJ = tileIdx * TILE;
    }

    int rowLocal[SUB], colLocal[SUB];
    unsigned int pathReg[SUB][SUB];
    bool active[SUB][SUB];
    #pragma unroll
    for (int rr = 0; rr < SUB; ++rr) rowLocal[rr] = ly + rr * 32;
    #pragma unroll
    for (int cc = 0; cc < SUB; ++cc) colLocal[cc] = lx + cc * 32;

    #pragma unroll
    for (int rr = 0; rr < SUB; ++rr) {
        #pragma unroll
        for (int cc = 0; cc < SUB; ++cc) {
            const int rl = rowLocal[rr];
            const int cl = colLocal[cc];
            const int i = ownI + rl;
            const int j = ownJ + cl;
            active[rr][cc] = (i < n) && (j < n);
            sOwn[rl][cl] = active[rr][cc] ? dist[i * n + j] : 0u;
            pathReg[rr][cc] = active[rr][cc] ? path[i * n + j] : 0u;
            const int di = kb * TILE + rl;
            const int dj = kb * TILE + cl;
            sDiag[rl][cl] = (di < n && dj < n) ? dist[di * n + dj] : 0u;
        }
    }
    __syncthreads();

    for (int kk = 0; kk < TILE; ++kk) {
        if (kb * TILE + kk >= n) break;
        #pragma unroll
        for (int rr = 0; rr < SUB; ++rr) {
            #pragma unroll
            for (int cc = 0; cc < SUB; ++cc) {
                if (active[rr][cc]) {
                    const int rl = rowLocal[rr];
                    const int cl = colLocal[cc];
                    unsigned int dik, dkj;
                    if constexpr (IS_COL) {
                        dik = sOwn[rl][kk];   // E(i, k)
                        dkj = sDiag[kk][cl];  // E(k, j)
                    } else {
                        dik = sDiag[rl][kk];  // E(i, k)
                        dkj = sOwn[kk][cl];   // E(k, j)
                    }
                    const unsigned int newDist = dik + dkj;
                    if (newDist < sOwn[rl][cl]) {
                        sOwn[rl][cl] = newDist;
                        pathReg[rr][cc] = (unsigned int)(kb * TILE + kk);
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int rr = 0; rr < SUB; ++rr) {
        #pragma unroll
        for (int cc = 0; cc < SUB; ++cc) {
            if (active[rr][cc]) {
                const int i = ownI + rowLocal[rr];
                const int j = ownJ + colLocal[cc];
                dist[i * n + j] = sOwn[rowLocal[rr]][colLocal[cc]];
                path[i * n + j] = pathReg[rr][cc];
            }
        }
    }
}

// Phase 3: tile (i_tile, j_tile), both != kb, using the updated strips.
// Register-blocked: each thread owns an RB x RB sub-tile of the output tile
// (kept in registers), so per intermediate node it loads RB strip-A values
// and RB strip-B values from shared memory for RB*RB updates instead of
// 2*RB*RB shared loads.
template <int RB>
__global__ void fw_tile_kernel(const unsigned int* dist,
                               unsigned int* distOut,
                               unsigned int* __restrict__ path,
                               const int n, const int kb) {
    __shared__ unsigned int sA[TILE][TILE];  // E(i, k): column strip tile (i,kb)
    __shared__ unsigned int sB[TILE][TILE];  // E(k, j): row strip tile (kb,j)

    constexpr int TD = TILE / RB;  // threads per block dimension
    const int lx = threadIdx.x;
    const int ly = threadIdx.y;
    const int iTile = (blockIdx.x < kb) ? (int)blockIdx.x : (int)blockIdx.x + 1;
    const int jTile = (blockIdx.y < kb) ? (int)blockIdx.y : (int)blockIdx.y + 1;

    const int i0 = iTile * TILE;
    const int j0 = jTile * TILE;
    const int k0 = kb * TILE;

    int rowLocal[RB], colLocal[RB];
    int rows[RB], cols[RB];
    bool active[RB][RB];
    unsigned int cur[RB][RB];
    unsigned int curPath[RB][RB];

    #pragma unroll
    for (int rr = 0; rr < RB; ++rr) {
        rowLocal[rr] = ly + rr * TD;
        rows[rr] = i0 + rowLocal[rr];
    }
    #pragma unroll
    for (int cc = 0; cc < RB; ++cc) {
        colLocal[cc] = lx + cc * TD;
        cols[cc] = j0 + colLocal[cc];
    }

    // Own sub-tile directly into registers, and load the two strip tiles.
    #pragma unroll
    for (int rr = 0; rr < RB; ++rr) {
        #pragma unroll
        for (int cc = 0; cc < RB; ++cc) {
            const int i = rows[rr];
            const int j = cols[cc];
            active[rr][cc] = (i < n) && (j < n);
            cur[rr][cc] = active[rr][cc] ? dist[i * n + j] : 0u;
            curPath[rr][cc] = active[rr][cc] ? path[i * n + j] : 0u;
            const int jj = k0 + colLocal[cc];
            sA[rowLocal[rr]][colLocal[cc]] =
                (i < n && jj < n) ? dist[i * n + jj] : 0u;
            const int ii = k0 + rowLocal[rr];
            sB[rowLocal[rr]][colLocal[cc]] =
                (ii < n && j < n) ? dist[ii * n + j] : 0u;
        }
    }
    __syncthreads();

    // No syncthreads needed in this loop: sA/sB are read-only here and each
    // thread owns its sub-tile elements, updated only by itself.
    const int kLimit = min(TILE, n - k0);
    for (int kk = 0; kk < kLimit; ++kk) {
        unsigned int a[RB], b[RB];
        #pragma unroll
        for (int rr = 0; rr < RB; ++rr) a[rr] = sA[rowLocal[rr]][kk];
        #pragma unroll
        for (int cc = 0; cc < RB; ++cc) b[cc] = sB[kk][colLocal[cc]];
        #pragma unroll
        for (int rr = 0; rr < RB; ++rr) {
            #pragma unroll
            for (int cc = 0; cc < RB; ++cc) {
                const unsigned int newDist = a[rr] + b[cc];
                if (active[rr][cc] && newDist < cur[rr][cc]) {
                    cur[rr][cc] = newDist;
                    curPath[rr][cc] = (unsigned int)(k0 + kk);
                }
            }
        }
    }

    #pragma unroll
    for (int rr = 0; rr < RB; ++rr) {
        #pragma unroll
        for (int cc = 0; cc < RB; ++cc) {
            if (active[rr][cc]) {
                distOut[rows[rr] * n + cols[cc]] = cur[rr][cc];
                path[rows[rr] * n + cols[cc]] = curPath[rr][cc];
            }
        }
    }
}

__global__ void fw_warmup_kernel() {}

void warmupCuda() {
    CUDA_CHECK(cudaSetDevice(0));
    fw_warmup_kernel<<<1, 1>>>();
    CUDA_CHECK(cudaDeviceSynchronize());
}

void floydWarshall(std::vector<unsigned int>& dist,
                   std::vector<unsigned int>& path,
                   const size_t numNodes) {
    if (numNodes <= 1) return;

    const int n = (int)numNodes;
    const size_t bytes = numNodes * numNodes * sizeof(unsigned int);

    unsigned int* dDist = nullptr;
    unsigned int* dPath = nullptr;
    CUDA_CHECK(cudaMalloc(&dDist, bytes));
    CUDA_CHECK(cudaMalloc(&dPath, bytes));
    CUDA_CHECK(cudaMemcpy(dDist, dist.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dPath, path.data(), bytes, cudaMemcpyHostToDevice));

    const int nb = (n + TILE - 1) / TILE;
    const dim3 block(32, 32);  // phases 1-2; phase 3 uses TILE/RB threads

    for (int kb = 0; kb < nb; ++kb) {
        // Phase 1: diagonal tile.
        fw_diag_kernel<<<1, block>>>(dDist, dPath, n, kb);
        // Phase 2: column and row strips (independent tiles).
        if (nb > 1) {
            fw_strip_kernel<true><<<nb - 1, block>>>(dDist, dPath, n, kb);
            fw_strip_kernel<false><<<nb - 1, block>>>(dDist, dPath, n, kb);
            // Phase 3: all remaining tiles, reading the updated strips.
            const dim3 grid(nb - 1, nb - 1);
            constexpr int RB = 2;
            const dim3 tileBlock(TILE / RB, TILE / RB);
            fw_tile_kernel<RB><<<grid, tileBlock>>>(dDist, dDist, dPath, n, kb);
        }
    }

    CUDA_CHECK(cudaDeviceSynchronize());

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

    // Initialize CUDA outside the timed region.
    warmupCuda();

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
