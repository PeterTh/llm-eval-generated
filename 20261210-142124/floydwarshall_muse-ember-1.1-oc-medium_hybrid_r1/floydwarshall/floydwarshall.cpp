// Floyd-Warshall all-pairs shortest paths: hybrid MPI + OpenMP + CUDA.
//
// Parallelisation (unconditional), blocked formulation with block size B=32:
//   * MPI: 1-D j-slab decomposition at tile granularity.  Tiles (blocks of
//     B destination columns) are assigned whole to ranks; rank r owns
//     columns j in [j0,j1), one contiguous segment of the flattened
//     column-major matrix (element (i,j) at j*n+i, as in the serial code).
//     Per block step the only coupling is through the diagonal tile and
//     the column strip D(:,K) (K = current block of intermediate nodes):
//     the owner stages both via pinned-size host buffers and MPI_Bcast
//     (B*B and B*n integers per step, O(n^2) total).  The row strip
//     D(K,:) segment needed by a rank is already in that rank's slab.
//   * CUDA: one rank per GPU (local rank -> device via
//     MPI_COMM_TYPE_SHARED).  Per block step, three shared-memory tile
//     kernels / one elementwise kernel run on the rank's stream(s):
//       1. diagonal tile D(K,K): kk-loop in shared memory, syncthreads per kk
//       2. row/col strips D(K,:) and D(:,K): same, using the broadcast
//          diagonal tile and in-place tile updates
//       3. all remaining elements: one thread per element loops over kk in
//          K reading the frozen packed column/row strips (no sync needed)
//     This replaces one kernel launch + host sync + broadcast per k with
//     one per B k's.  Applying a block step twice is idempotent (min over
//     walks whose intermediate vertices lie in the block), so phase 3 may
//     harmlessly include strip tiles.
//   * OpenMP: each rank's tile slab is split among up to
//     min(OMP_NUM_THREADS,2) tile-aligned sub-slabs, one OpenMP thread +
//     CUDA stream per sub-slab on that rank's GPU (more streams only add
//     barrier/sync latency: a single phase-3 kernel already fills the GPU),
//     ordered by OpenMP barriers around the per-block staging/broadcast.
//     OpenMP also parallelises host validation with all threads.
//     (For world==1 the packed column strip is staged through host memory
//     by the owning thread instead of MPI.)
//
// Semantics/results are identical to the serial code: same column-major
// layout, same initialisation (rank 0 reproduces the exact rand_r stream
// and path initialisation, then Scatterv), same update rule
// dist(i,j)=min(dist(i,j),dist(i,k)+dist(k,j)) applied for k=0..n-1 in
// order (blocked form is the standard exact reordering: within a block
// the kk steps are sequentialised by syncthreads / per-thread loop), with
// path(i,j)=k on improvement, same CLI, output format and validation.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

#include <cuda_runtime.h>
#include <mpi.h>
#include <omp.h>

#include "../common/results_output.hpp"

constexpr unsigned int INF = 1000000000;
constexpr unsigned int MAX_DISTANCE = 200;
constexpr int BTILE = 32;  // block size B

// Index calculation for flattened 2D array (unchanged from serial code)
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
    for (size_t i = 0; i < numNodes; ++i) dist[idx2(i, i, numNodes)] = 0;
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

// Contiguous [begin,end) slice of `parts` balanced parts over n items.
inline std::pair<size_t, size_t> sliceRange(const size_t part, const size_t parts,
                                            const size_t n) {
    const size_t base = parts ? n / parts : 0;
    const size_t rem = parts ? n % parts : 0;
    const size_t begin = part * base + std::min(part, rem);
    return {begin, begin + base + (part < rem ? 1 : 0)};
}

// ---------------------------------------------------------------- kernels --
// One BxB tile update with sequential kk loop in shared memory (block =
// 32x32 threads, one tile).  Layout in shared/global tile: S[j][i] =
// dist(iTile+i, jTileLocal+j), stored at dist[(jTileLocal+j)*n + iTile+i].
// mode 0 (diagonal): dik = S[kk][i], dkj = S[j][kk]         (diag==S)
// mode 1 (col strip D(:,K)): dik = S[kk][i], dkj = diag[j*Bp+kk]
// mode 2 (row strip D(K,:)): dik = diag[kk*Bp+i], dkj = S[j][kk]
// diag is the packed (column-major within tile) diagonal tile.
// All threads must reach every __syncthreads: no early return.
__global__ void tileUpdate(unsigned int* __restrict__ dist,
                           unsigned int* __restrict__ path,
                           const unsigned int* __restrict__ diag,
                           const int n, const int subCols, const int kbLocalCol,
                           const int Bp, const int kbGlobal, const int mode) {
    __shared__ unsigned int S[BTILE][BTILE + 1];
    __shared__ unsigned int P[BTILE][BTILE + 1];
    const int i = threadIdx.x;  // row within tile
    const int j = threadIdx.y;  // col within tile
    int iTile, jTileLocal, tileRows, tileCols;
    if (mode == 0) {
        iTile = kbGlobal; jTileLocal = kbLocalCol; tileRows = Bp; tileCols = Bp;
    } else if (mode == 1) {
        iTile = (int)blockIdx.x * BTILE; jTileLocal = kbLocalCol;
        tileRows = min(BTILE, n - iTile); tileCols = Bp;
    } else {
        iTile = kbGlobal; jTileLocal = (int)blockIdx.y * BTILE;
        tileRows = Bp; tileCols = min(BTILE, subCols - jTileLocal);
    }
    const bool valid = (i < tileRows && j < tileCols);
    if (valid) {
        const size_t off = (size_t)(jTileLocal + j) * (size_t)n + (size_t)(iTile + i);
        S[j][i] = dist[off];
        P[j][i] = path[off];
    }
    __syncthreads();  // tile fully loaded before first kk reads neighbours
    for (int kk = 0; kk < Bp; ++kk) {
        unsigned int dik, dkj;
        if (mode == 0) {
            dik = S[kk][i];
            dkj = S[j][kk];
        } else if (mode == 1) {
            dik = S[kk][i];
            dkj = diag[j * Bp + kk];
        } else {
            dik = diag[kk * Bp + i];
            dkj = S[j][kk];
        }
        if (valid) {
            const unsigned int cand = dik + dkj;
            if (cand < S[j][i]) {
                S[j][i] = cand;
                P[j][i] = (unsigned int)(kbGlobal + kk);
            }
        }
        __syncthreads();
    }
    if (valid) {
        const size_t off = (size_t)(jTileLocal + j) * (size_t)n + (size_t)(iTile + i);
        dist[off] = S[j][i];
        path[off] = P[j][i];
    }
}

// Phase 3: one thread per element, loops over kk in the current block
// reading frozen packed strips: colStrip[kk*n+i] = dist(i,kb+kk) for all i,
// rowSeg[jj*Bp+kk] = dist(kb+kk, subJ0g+jj) for jj in this sub-slab.
__global__ void phase3Update(unsigned int* __restrict__ dist,
                             unsigned int* __restrict__ path,
                             const unsigned int* __restrict__ colStrip,
                             const unsigned int* __restrict__ rowSeg,
                             const int subCols, const int n, const int Bp,
                             const int kbGlobal) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int jj = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= n || jj >= subCols) return;
    const size_t off = (size_t)jj * (size_t)n + (size_t)i;
    unsigned int best = dist[off];
    unsigned int bestPath = path[off];
    const unsigned int* rowPtr = rowSeg + (size_t)jj * (size_t)Bp;
    for (int kk = 0; kk < Bp; ++kk) {
        const unsigned int cand = colStrip[(size_t)kk * (size_t)n + (size_t)i] + rowPtr[kk];
        if (cand < best) {
            best = cand;
            bestPath = (unsigned int)(kbGlobal + kk);
        }
    }
    if (best != dist[off]) {
        dist[off] = best;
        path[off] = bestPath;
    }
}

// Pack diagonal tile (rows/cols kbGlobal..+Bp) column-major: out[jB*Bp+iB].
__global__ void packDiag(const unsigned int* __restrict__ dist, unsigned int* __restrict__ out,
                         const int n, const int kbLocalCol, const int kbGlobal, const int Bp) {
    const int iB = threadIdx.x, jB = threadIdx.y;
    if (iB >= Bp || jB >= Bp) return;
    out[jB * Bp + iB] = dist[(size_t)(kbLocalCol + jB) * (size_t)n + (size_t)(kbGlobal + iB)];
}

// Pack column strip: out[kk*n+i] = dist(i, kbGlobal+kk), all i.
__global__ void packColStrip(const unsigned int* __restrict__ dist, unsigned int* __restrict__ out,
                             const int n, const int kbLocalCol, const int Bp) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int kk = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= n || kk >= Bp) return;
    out[(size_t)kk * (size_t)n + (size_t)i] =
        dist[(size_t)(kbLocalCol + kk) * (size_t)n + (size_t)i];
}

// Pack row-strip segment: out[jj*Bp+kk] = dist(kbGlobal+kk, subJ0g+jj).
__global__ void packRowSeg(const unsigned int* __restrict__ dist, unsigned int* __restrict__ out,
                           const int subCols, const int n, const int kbGlobal, const int Bp) {
    const int kk = blockIdx.x * blockDim.x + threadIdx.x;
    const int jj = blockIdx.y * blockDim.y + threadIdx.y;
    if (kk >= Bp || jj >= subCols) return;
    out[(size_t)jj * (size_t)Bp + (size_t)kk] =
        dist[(size_t)jj * (size_t)n + (size_t)(kbGlobal + kk)];
}

// No-op kernel used once per stream before timing starts so that module
// loading / first-launch costs are setup, not counted compute.
__global__ void warmupKernel(unsigned int* p) {
    if (threadIdx.x == 0 && blockIdx.x == 0 && blockIdx.y == 0) p[0] = p[0];
}

// ---------------------------------------------------------------- host ----
bool validateResult(const std::vector<unsigned int>& dist, const size_t numNodes) {
    bool ok = true;
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < numNodes; ++i) {
        if (dist[idx2(i, i, numNodes)] != 0) {
#pragma omp critical
            { printf("Validation failed: diagonal element [%zu,%zu] is not zero\n", i, i); }
#pragma omp atomic write
            ok = false;
        }
    }
    if (!ok) return false;
#pragma omp parallel for collapse(2) schedule(dynamic, 1)
    for (size_t i = 0; i < std::min(numNodes, static_cast<size_t>(10)); ++i) {
        for (size_t j = 0; j < std::min(numNodes, static_cast<size_t>(10)); ++j) {
            for (size_t k = 0; k < numNodes; ++k) {
                const unsigned int distIJ = dist[idx2(j, i, numNodes)];
                const unsigned int distIK = dist[idx2(k, i, numNodes)];
                const unsigned int distKJ = dist[idx2(j, k, numNodes)];
                if (distIK < INF && distKJ < INF && distIK + distKJ < distIJ) {
#pragma omp critical
                    {
                        printf("Validation failed: triangle inequality violated at [%zu,%zu,%zu]\n",
                               i, j, k);
                    }
#pragma omp atomic write
                    ok = false;
                }
            }
        }
    }
    return ok;
}

void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -n <num>     Number of nodes in the graph (default: 512)\n");
    printf("  -v           Enable validation\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

#define CUDACHECK(call)                                                     \
    do {                                                                    \
        cudaError_t e_ = (call);                                            \
        if (e_ != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA error %s at %s:%d (rank %d)\n",           \
                    cudaGetErrorString(e_), __FILE__, __LINE__, rank);      \
            failed = true;                                                  \
        }                                                                   \
    } while (0)

int main(int argc, char** argv) {
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
    int rank = 0, world = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world);
    const bool isRoot = (rank == 0);

    size_t numNodes = 512;
    bool validate = false;
    bool printResults = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            numNodes = (size_t)atoi(argv[++i]);
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            printResults = true;
        } else if (strcmp(argv[i], "-h") == 0) {
            if (isRoot) printUsage(argv[0]);
            MPI_Finalize();
            return 0;
        } else {
            if (isRoot) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 1;
        }
    }
    if (numNodes == 0) {
        if (isRoot) printf("Invalid number of nodes: 0\n");
        MPI_Finalize();
        return 1;
    }
    const size_t n = numNodes;
    const int ni = (int)n;
    const size_t numTiles = (n + BTILE - 1) / BTILE;

    // One MPI rank per GPU: local rank within the shared-memory node.
    MPI_Comm nodeComm = MPI_COMM_NULL;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &nodeComm);
    int nodeRank = 0;
    MPI_Comm_rank(nodeComm, &nodeRank);
    int devCount = 0;
    if (cudaGetDeviceCount(&devCount) != cudaSuccess || devCount <= 0) {
        fprintf(stderr, "No CUDA device available (rank %d)\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    const int gpuId = nodeRank % devCount;

    if (isRoot) {
        printf("Floyd-Warshall All-Pairs Shortest Path Benchmark\n");
        printf("Number of nodes: %zu\n", numNodes);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing graph...\n");
    }

    // ---- Initialise on rank 0 (identical sequence to serial), scatter. ----
    std::vector<unsigned int> fullDist, fullPath;  // rank 0 only
    if (isRoot) {
        fullDist.resize(n * n);
        fullPath.resize(n * n);
        initializeDistanceMatrix(fullDist, n, 1, MAX_DISTANCE);
        initializePathMatrix(fullPath, n);
    }
    // Rank tile ranges (whole tiles -> diag tile never split across ranks)
    const auto [tile0, tile1] = sliceRange((size_t)rank, (size_t)world, numTiles);
    const size_t j0 = tile0 * BTILE;
    const size_t j1 = std::min(n, tile1 * BTILE);
    const size_t localCols = (tile1 > tile0) ? (j1 - j0) : 0;
    std::vector<unsigned int> localDist(localCols * n), localPath(localCols * n);
    {
        std::vector<int> counts((size_t)world), displs((size_t)world);
        for (int r = 0; r < world; ++r) {
            const auto [b, e] = sliceRange((size_t)r, (size_t)world, numTiles);
            const size_t rb = b * BTILE, re = std::min(n, e * BTILE);
            counts[(size_t)r] = (int)((e > b ? re - rb : 0) * n);
            displs[(size_t)r] = (int)(rb * n);
        }
        MPI_Scatterv(isRoot ? fullDist.data() : nullptr, counts.data(), displs.data(),
                     MPI_UNSIGNED, localDist.data(), (int)(localCols * n),
                     MPI_UNSIGNED, 0, MPI_COMM_WORLD);
        MPI_Scatterv(isRoot ? fullPath.data() : nullptr, counts.data(), displs.data(),
                     MPI_UNSIGNED, localPath.data(), (int)(localCols * n),
                     MPI_UNSIGNED, 0, MPI_COMM_WORLD);
    }

    // Host staging buffers (plain malloc: copies are stream-synchronised;
    // a pinned cudaHostAlloc costs ~270 ms/call on this platform).
    unsigned int* diagHost = (unsigned int*)std::malloc(BTILE * BTILE * sizeof(unsigned int));
    unsigned int* colStripHost =
        (unsigned int*)std::malloc((size_t)BTILE * n * sizeof(unsigned int));
    if (!diagHost || !colStripHost) {
        fprintf(stderr, "malloc failed (rank %d)\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    auto rankOfTile = [&](const size_t t) {
        for (int r = 0; r < world; ++r) {
            const auto [b, e] = sliceRange((size_t)r, (size_t)world, numTiles);
            if (t >= b && t < e) return r;
        }
        return 0;
    };
    MPI_Bcast(colStripHost, 1, MPI_UNSIGNED, 0, MPI_COMM_WORLD);  // touch buffer

    // OpenMP sub-slabs (streams) per rank, tile-aligned.
    const size_t rankTiles = tile1 - tile0;
    int numStreams = std::min(omp_get_max_threads(), 2);
    if (rankTiles > 0) numStreams = std::min(numStreams, (int)rankTiles);
    numStreams = std::max(numStreams, 1);
    bool failed = false;

    if (isRoot) printf("Computing shortest paths...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    // Timer starts inside the parallel region after allocation, initial
    // H2D and warmup (setup excluded, as in the serial original).
    std::chrono::steady_clock::time_point start;

#pragma omp parallel num_threads(numStreams)
    {
        const int tid = omp_get_thread_num();
        const int nthr = omp_get_num_threads();
        const auto [tt0, tt1] = sliceRange((size_t)tid, (size_t)nthr, rankTiles);
        const size_t subJ0g = j0 + tt0 * BTILE;
        const size_t subJ1g = std::min(n, j0 + tt1 * BTILE);
        const size_t subCols = (tt1 > tt0) ? (subJ1g - subJ0g) : 0;
        unsigned int *dDist = nullptr, *dPath = nullptr, *dDiag = nullptr,
                     *dColStrip = nullptr, *dRowSeg = nullptr;
        cudaStream_t stream = nullptr;

        CUDACHECK(cudaSetDevice(gpuId));
        if (subCols > 0 && !failed) {
            CUDACHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
            CUDACHECK(cudaMalloc(&dDist, subCols * n * sizeof(unsigned int)));
            CUDACHECK(cudaMalloc(&dPath, subCols * n * sizeof(unsigned int)));
            CUDACHECK(cudaMalloc(&dDiag, BTILE * BTILE * sizeof(unsigned int)));
            CUDACHECK(cudaMalloc(&dColStrip, (size_t)BTILE * n * sizeof(unsigned int)));
            CUDACHECK(cudaMalloc(&dRowSeg, subCols * BTILE * sizeof(unsigned int)));
            if (!failed) {
                CUDACHECK(cudaMemcpyAsync(dDist, localDist.data() + (subJ0g - j0) * n,
                                          subCols * n * sizeof(unsigned int),
                                          cudaMemcpyHostToDevice, stream));
                CUDACHECK(cudaMemcpyAsync(dPath, localPath.data() + (subJ0g - j0) * n,
                                          subCols * n * sizeof(unsigned int),
                                          cudaMemcpyHostToDevice, stream));
                warmupKernel<<<1, 32, 0, stream>>>(dDist);
                CUDACHECK(cudaStreamSynchronize(stream));
            }
        }
#pragma omp barrier
        if (tid == 0) start = std::chrono::steady_clock::now();
#pragma omp barrier

        const dim3 tileBlock(BTILE, BTILE);
        const dim3 elemBlock(32, 8);
        for (size_t bt = 0; bt < numTiles; ++bt) {
            const int kbGlobal = (int)(bt * BTILE);
            const int Bp = (int)std::min((size_t)BTILE, n - bt * BTILE);
            const bool mine = (bt >= tile0 && bt < tile1);
            int diagTid = -1;
            if (mine) {
                for (int t = 0; t < nthr; ++t) {
                    const auto [b, e] = sliceRange((size_t)t, (size_t)nthr, rankTiles);
                    if (bt - tile0 >= b && bt - tile0 < e) { diagTid = t; break; }
                }
            }
            const int kbLocalCol = (int)(kbGlobal - (int)subJ0g);  // valid if tid==diagTid

            // Drain own stream: previous phase-3 and host-buffer reads done.
            if (stream && !failed) CUDACHECK(cudaStreamSynchronize(stream));
#pragma omp barrier

            // ---- Phase 1: diagonal tile (owner thread only) ----
            if (tid == diagTid && stream && !failed) {
                tileUpdate<<<1, tileBlock, 0, stream>>>(
                    dDist, dPath, nullptr, ni, (int)subCols, kbLocalCol, Bp, kbGlobal, 0);
                packDiag<<<1, tileBlock, 0, stream>>>(dDist, dDiag, ni, kbLocalCol, kbGlobal, Bp);
                CUDACHECK(cudaStreamSynchronize(stream));
                CUDACHECK(cudaMemcpyAsync(diagHost, dDiag, (size_t)Bp * Bp * sizeof(unsigned int),
                                          cudaMemcpyDeviceToHost, stream));
                CUDACHECK(cudaStreamSynchronize(stream));
            }
#pragma omp barrier
            if (tid == 0 && world > 1 && !failed)
                MPI_Bcast(diagHost, Bp * Bp, MPI_INT, rankOfTile(bt), MPI_COMM_WORLD);
#pragma omp barrier
            if (stream && subCols > 0 && !failed)
                CUDACHECK(cudaMemcpyAsync(dDiag, diagHost, (size_t)Bp * Bp * sizeof(unsigned int),
                                          cudaMemcpyHostToDevice, stream));

            // ---- Phase 2a: column strip D(:,K) (owner thread only) ----
            if (tid == diagTid && stream && !failed) {
                const unsigned int gridX = (unsigned)((n + BTILE - 1) / BTILE);
                tileUpdate<<<gridX, tileBlock, 0, stream>>>(
                    dDist, dPath, dDiag, ni, (int)subCols, kbLocalCol, Bp, kbGlobal, 1);
            }
            // ---- Phase 2b: row strip D(K,:) segment (every thread) ----
            if (stream && subCols > 0 && !failed) {
                const unsigned int gridY = (unsigned)((subCols + BTILE - 1) / BTILE);
                tileUpdate<<<dim3(1, gridY), tileBlock, 0, stream>>>(
                    dDist, dPath, dDiag, ni, (int)subCols, kbLocalCol, Bp, kbGlobal, 2);
                // Pack own row-strip segment for phase 3 (same stream,
                // ordered after the row-strip kernel; no host sync needed).
                const dim3 pg((unsigned)((Bp + 31) / 32), (unsigned)((subCols + 7) / 8));
                packRowSeg<<<pg, elemBlock, 0, stream>>>(dDist, dRowSeg, (int)subCols, ni,
                                                         kbGlobal, Bp);
            }
            // ---- Stage column strip for broadcast (owner thread) ----
            if (tid == diagTid && stream && !failed) {
                CUDACHECK(cudaStreamSynchronize(stream));  // phase 2a done
                const dim3 pg((unsigned)((n + 31) / 32), (unsigned)((Bp + 7) / 8));
                packColStrip<<<pg, elemBlock, 0, stream>>>(dDist, dColStrip, ni, kbLocalCol, Bp);
                CUDACHECK(cudaMemcpyAsync(colStripHost, dColStrip,
                                          (size_t)Bp * n * sizeof(unsigned int),
                                          cudaMemcpyDeviceToHost, stream));
                CUDACHECK(cudaStreamSynchronize(stream));
            }
#pragma omp barrier
            if (tid == 0 && world > 1 && !failed)
                MPI_Bcast(colStripHost, Bp * ni, MPI_INT, rankOfTile(bt), MPI_COMM_WORLD);
#pragma omp barrier

            // ---- Phase 3: all elements of this sub-slab ----
            if (stream && subCols > 0 && !failed) {
                CUDACHECK(cudaMemcpyAsync(dColStrip, colStripHost,
                                          (size_t)Bp * n * sizeof(unsigned int),
                                          cudaMemcpyHostToDevice, stream));
                const dim3 grid((unsigned)((n + elemBlock.x - 1) / elemBlock.x),
                                (unsigned)((subCols + elemBlock.y - 1) / elemBlock.y));
                phase3Update<<<grid, elemBlock, 0, stream>>>(
                    dDist, dPath, dColStrip, dRowSeg, (int)subCols, ni, Bp, kbGlobal);
            }
        }

        if (stream) CUDACHECK(cudaStreamSynchronize(stream));
        if (subCols > 0 && stream && !failed) {
            CUDACHECK(cudaMemcpyAsync(localDist.data() + (subJ0g - j0) * n, dDist,
                                      subCols * n * sizeof(unsigned int),
                                      cudaMemcpyDeviceToHost, stream));
            CUDACHECK(cudaStreamSynchronize(stream));
        }
#pragma omp barrier  // no sibling kernel reads another sub-slab's buffers
        if (dDist) cudaFree(dDist);
        if (dPath) cudaFree(dPath);
        if (dDiag) cudaFree(dDiag);
        if (dColStrip) cudaFree(dColStrip);
        if (dRowSeg) cudaFree(dRowSeg);
        if (stream) cudaStreamDestroy(stream);
    }
    MPI_Barrier(MPI_COMM_WORLD);  // rank 0's end time covers the slowest rank
    const auto end = std::chrono::steady_clock::now();
    std::free(diagHost);
    std::free(colStripHost);

    if (failed) {
        int anyFailed = 0;
        MPI_Allreduce(&failed, &anyFailed, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        if (anyFailed) {
            fprintf(stderr, "CUDA failure, aborting\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    // ---- Gather full result on rank 0 for printing / validation. ----
    if (validate || printResults) {
        std::vector<int> counts((size_t)world), displs((size_t)world);
        for (int r = 0; r < world; ++r) {
            const auto [b, e] = sliceRange((size_t)r, (size_t)world, numTiles);
            const size_t rb = b * BTILE, re = std::min(n, e * BTILE);
            counts[(size_t)r] = (int)((e > b ? re - rb : 0) * n);
            displs[(size_t)r] = (int)(rb * n);
        }
        if (isRoot) fullDist.assign(n * n, 0);
        MPI_Gatherv(localDist.data(), (int)(localCols * n), MPI_UNSIGNED,
                    isRoot ? fullDist.data() : nullptr, counts.data(), displs.data(),
                    MPI_UNSIGNED, 0, MPI_COMM_WORLD);
    }

    if (isRoot) {
        const auto duration =
            std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
        const double secs = duration.count() / 1000.0;
        printf("Computation time: %ld ms\n", duration.count());
        const double ops = (double)n * (double)n * (double)n;
        printf("Performance: %.3f GOPS\n", secs > 0.0 ? ops / secs / 1e9 : 0.0);
        if (printResults) print_results_int(fullDist, "DistanceMatrix");
        if (validate) {
            printf("Validating result...\n");
            const bool valid = validateResult(fullDist, n);
            printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
            MPI_Comm_free(&nodeComm);
            MPI_Finalize();
            return valid ? 0 : 1;
        }
    }
    MPI_Comm_free(&nodeComm);
    MPI_Finalize();
    return 0;
}
