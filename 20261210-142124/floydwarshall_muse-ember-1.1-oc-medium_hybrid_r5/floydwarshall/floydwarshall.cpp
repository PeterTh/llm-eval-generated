// Floyd-Warshall all-pairs shortest paths -- hybrid MPI + OpenMP + CUDA,
// blocked formulation.
//
// Parallelization strategy (used unconditionally):
//   * MPI (cluster level): rows are block-distributed over ranks in units
//     of the FW block size, so every diagonal block belongs to one rank.
//     Per diagonal block there are only two broadcasts -- the closed
//     b x b pivot block and the b x n pivot row block -- i.e. O(n^2 / b)
//     synchronisation points instead of one per intermediate node k.
//     Total communication is O(n^2) against O(n^3) work.
//   * CUDA (node level): each rank owns one GPU (rank % deviceCount). Its
//     row block of both matrices lives persistently in device memory.
//     Per diagonal block: (A) pivot block closure on its owning rank,
//     (B) one-shot min-plus products updating the pivot row/column blocks,
//     (C) one kernel over the remaining owned submatrix, each thread
//     minimising over the b intermediates of the block. Inputs of (C) are
//     disjoint from its outputs, so the k-loop inside the kernel is
//     race-free; (B) reads snapshot copies for the same reason.
//   * OpenMP (host level): the bulk O(n^3) sweep runs on the GPU, so host
//     threads perform the O(n^2) host-side work in parallel -- initial
//     path-matrix fill, diagonal zeroing, the (small) pivot-block closure
//     is scalar, and the validation sweep. If a node exposes no GPU at
//     all, the identical blocked algorithm runs on the host matrices with
//     OpenMP row parallelism instead (the CUDA path is always taken when
//     a device exists).
//
// The initial distance matrix is bit-identical to the sequential code
// (same rand_r stream on rank 0, scattered afterwards) and the blocked
// update computes exactly the same distances, so the result matrix and
// its hash match the original program.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <mpi.h>
#include <omp.h>
#include <cuda_runtime.h>

#include "../common/results_output.hpp"

constexpr unsigned int INF = 1000000000;
constexpr unsigned int MAX_DISTANCE = 200;
constexpr int BLOCK = 64;  // FW block size b (rows per diagonal block)

// Row-major element (i,j). With a = i, b = j this is the original
// idx2(i, j, n) = j*n+i indexing read as (source, destination), i.e.
// dist[i][j] = min(dist[i][j], dist[i][k] + dist[k][j]).
inline constexpr size_t idx2(const size_t i, const size_t j, const size_t n) noexcept {
    return i * n + j;
}

// ---------------------------------------------------------------------------
// CUDA kernels. All take the pivot block piv[b*b] (row-major) in device
// memory. Paths record the argmin intermediate of the block; distances are
// identical to the sequential/blocked scalar algorithm.
// ---------------------------------------------------------------------------

// (B-column) For owned rows i outside the pivot block and columns jj in it:
//   dist[i][k0+jj] = min over t of colSnap[i][t] + piv[t][jj]
// colSnap is a snapshot of the owned columns [k0, k0+b) taken before launch.
__global__ void fwColKernel(unsigned int* __restrict__ dist,
                            unsigned int* __restrict__ path,
                            const unsigned int* __restrict__ colSnap,
                            const unsigned int* __restrict__ piv,
                            const int localRows, const int n,
                            const int k0, const int b, const int rowStart) {
    const int i = blockIdx.y * blockDim.y + threadIdx.y;
    const int jj = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= localRows || jj >= b) return;
    const int gi = rowStart + i;
    if (gi >= k0 && gi < k0 + b) return;

    unsigned int best = dist[i * n + k0 + jj];
    int arg = -1;
    for (int t = 0; t < b; ++t) {
        const unsigned int cand = colSnap[i * b + t] + piv[t * b + jj];
        if (cand < best) {
            best = cand;
            arg = k0 + t;
        }
    }
    if (arg >= 0) {
        dist[i * n + k0 + jj] = best;
        path[i * n + k0 + jj] = static_cast<unsigned int>(arg);
    }
}

// (B-row) Pivot rank only, rows ii in the pivot block, columns j outside it:
//   dist[k0+ii][j] = min over t of piv[ii][t] + rowSnap[t][j]
// dist/path point at this rank's first pivot row.
__global__ void fwRowKernel(unsigned int* __restrict__ dist,
                            unsigned int* __restrict__ path,
                            const unsigned int* __restrict__ rowSnap,
                            const unsigned int* __restrict__ piv,
                            const int n, const int k0, const int b) {
    const int ii = blockIdx.y * blockDim.y + threadIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (ii >= b || j >= n) return;
    if (j >= k0 && j < k0 + b) return;

    unsigned int best = dist[ii * n + j];
    int arg = -1;
    for (int t = 0; t < b; ++t) {
        const unsigned int cand = piv[ii * b + t] + rowSnap[t * n + j];
        if (cand < best) {
            best = cand;
            arg = k0 + t;
        }
    }
    if (arg >= 0) {
        dist[ii * n + j] = best;
        path[ii * n + j] = static_cast<unsigned int>(arg);
    }
}

// (C) Remaining owned submatrix (rows and columns outside the pivot block):
//   dist[i][j] = min over t of dist[i][k0+t] + rowBlock[t][j]
// dist[i][k0+t] (column block) and rowBlock are inputs only in this phase.
__global__ void fwRestKernel(unsigned int* __restrict__ dist,
                             unsigned int* __restrict__ path,
                             const unsigned int* __restrict__ rowBlock,
                             const int localRows, const int n,
                             const int k0, const int b, const int rowStart) {
    const int i = blockIdx.y * blockDim.y + threadIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= localRows || j >= n) return;
    const int gi = rowStart + i;
    if (gi >= k0 && gi < k0 + b) return;
    if (j >= k0 && j < k0 + b) return;

    unsigned int best = dist[i * n + j];
    int arg = -1;
    for (int t = 0; t < b; ++t) {
        const unsigned int cand = dist[i * n + k0 + t] + rowBlock[t * n + j];
        if (cand < best) {
            best = cand;
            arg = k0 + t;
        }
    }
    if (arg >= 0) {
        dist[i * n + j] = best;
        path[i * n + j] = static_cast<unsigned int>(arg);
    }
}

// Sequential generation identical to the original code (rank 0 only). The
// rand_r stream is inherently serial; at O(n^2) it is negligible next to
// the O(n^3) blocked sweep and the matrix is then scattered block-wise.
void initializeDistanceMatrix(std::vector<unsigned int>& dist, const size_t numNodes,
                              const unsigned int rangeMin, const unsigned int rangeMax) {
    unsigned int seed = 42;
    const double range = static_cast<double>(rangeMax - rangeMin) + 1.0;

    for (size_t i = 0; i < numNodes * numNodes; ++i) {
        dist[i] = rangeMin + (unsigned int)(range * rand_r(&seed) / (double)RAND_MAX);
    }

#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < numNodes; ++i) {
        dist[idx2(i, i, numNodes)] = 0;
    }
}

// Scalar Floyd-Warshall closure of one b x b pivot block (owning rank).
void closePivotBlock(unsigned int* piv, unsigned int* pivPath, const int b) {
    for (int k = 0; k < b; ++k) {
        for (int i = 0; i < b; ++i) {
            const unsigned int dik = piv[i * b + k];
            if (dik >= INF) continue;
            for (int j = 0; j < b; ++j) {
                const unsigned int nd = dik + piv[k * b + j];
                if (nd < piv[i * b + j]) {
                    piv[i * b + j] = nd;
                    pivPath[i * b + j] = static_cast<unsigned int>(k);
                }
            }
        }
    }
}

bool validateResult(const std::vector<unsigned int>& dist, const size_t numNodes) {
    int ok = 1;
#pragma omp parallel for schedule(static) reduction(min : ok)
    for (size_t i = 0; i < numNodes; ++i) {
        if (dist[idx2(i, i, numNodes)] != 0) ok = 0;
    }
    if (!ok) {
        printf("Validation failed: diagonal element is not zero\n");
        return false;
    }

    const size_t lim = std::min(numNodes, static_cast<size_t>(10));
    int fail = 1;  // min-reduction: any violation drives it to 0
#pragma omp parallel for collapse(2) schedule(static) reduction(min : fail)
    for (size_t i = 0; i < lim; ++i) {
        for (size_t j = 0; j < lim; ++j) {
            for (size_t k = 0; k < numNodes; ++k) {
                const unsigned int distIJ = dist[idx2(i, j, numNodes)];
                const unsigned int distIK = dist[idx2(i, k, numNodes)];
                const unsigned int distKJ = dist[idx2(k, j, numNodes)];
                if (distIK < INF && distKJ < INF && distIK + distKJ < distIJ) {
                    fail = 0;
                    break;
                }
            }
        }
    }
    return fail != 0;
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
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    const bool isRoot = (rank == 0);

    size_t numNodes = 512;
    bool validate = false;
    bool printResults = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            numNodes = static_cast<size_t>(atoi(argv[++i]));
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
    const int n = static_cast<int>(numNodes);

    // Row distribution in whole FW blocks: rank r owns a contiguous chunk
    // whose boundaries are multiples of BLOCK (except at n), so every
    // diagonal block lies entirely within its owning rank.
    const int numBlocks = (n + BLOCK - 1) / BLOCK;
    const int blocksPerRank = std::max(1, (numBlocks + size - 1) / size);
    const int chunkRows = blocksPerRank * BLOCK;
    const int rowStart = std::min(rank * chunkRows, n);
    const int rowEnd = std::min(rowStart + chunkRows, n);
    const int rows = std::max(0, rowEnd - rowStart);
    auto rankOfRow = [&](int r) { return (r / BLOCK) / blocksPerRank; };

    if (isRoot) {
        printf("Floyd-Warshall All-Pairs Shortest Path Benchmark\n");
        printf("Number of nodes: %zu\n", numNodes);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing graph...\n");
        fflush(stdout);
    }

    std::vector<unsigned int> dist;
    if (isRoot) {
        dist.assign(static_cast<size_t>(n) * n, 0u);
        initializeDistanceMatrix(dist, numNodes, 1, MAX_DISTANCE);
    }

    std::vector<int> sendCounts(size), displs(size);
    for (int r = 0; r < size; ++r) {
        const int s = std::min(r * chunkRows, n);
        const int e = std::min(s + chunkRows, n);
        sendCounts[r] = std::max(0, e - s) * n;
        displs[r] = s * n;
    }

    std::vector<unsigned int> localDist(static_cast<size_t>(rows) * n);
    MPI_Scatterv(isRoot ? dist.data() : nullptr, sendCounts.data(), displs.data(),
                 MPI_UNSIGNED, localDist.data(), rows * n, MPI_UNSIGNED, 0, MPI_COMM_WORLD);

    // Path matrix: the original nested-loop initialisation leaves
    // path[x][y] = x for every element; fill this rank's rows in parallel.
    std::vector<unsigned int> localPath(static_cast<size_t>(rows) * n);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < rows; ++i) {
        const unsigned int g = static_cast<unsigned int>(rowStart + i);
        unsigned int* row = &localPath[static_cast<size_t>(i) * n];
        for (int j = 0; j < n; ++j) row[j] = g;
    }

    // ---- CUDA setup: one device per rank (round-robin over the node) ----
    int deviceCount = 0;
    cudaGetDeviceCount(&deviceCount);
    const bool useGPU = deviceCount > 0;

    unsigned int* distDev = nullptr;
    unsigned int* pathDev = nullptr;
    unsigned int* pivDev = nullptr;
    unsigned int* rowBlockDev = nullptr;
    unsigned int* colSnapDev = nullptr;
    unsigned int* rowSnapDev = nullptr;

    std::vector<unsigned int> pivStorage(static_cast<size_t>(BLOCK * BLOCK), 0u);
    std::vector<unsigned int> rowBlockStorage(
        static_cast<size_t>(BLOCK) * std::max(n, 1), 0u);
    std::vector<unsigned int> rowSnapStorage(
        static_cast<size_t>(BLOCK) * std::max(n, 1), 0u);
    unsigned int* pivHost = pivStorage.data();
    unsigned int* rowBlockHost = rowBlockStorage.data();

    if (useGPU) {
        cudaSetDevice(rank % deviceCount);
        cudaFree(0);
        if (rows > 0) {
            cudaMalloc(&distDev, static_cast<size_t>(rows) * n * sizeof(unsigned int));
            cudaMalloc(&pathDev, static_cast<size_t>(rows) * n * sizeof(unsigned int));
            cudaMalloc(&colSnapDev, static_cast<size_t>(rows) * BLOCK * sizeof(unsigned int));
            cudaMemcpy(distDev, localDist.data(),
                       static_cast<size_t>(rows) * n * sizeof(unsigned int),
                       cudaMemcpyHostToDevice);
            cudaMemcpy(pathDev, localPath.data(),
                       static_cast<size_t>(rows) * n * sizeof(unsigned int),
                       cudaMemcpyHostToDevice);
        }
        cudaMalloc(&pivDev, static_cast<size_t>(BLOCK * BLOCK) * sizeof(unsigned int));
        cudaMalloc(&rowBlockDev,
                   static_cast<size_t>(BLOCK) * std::max(n, 1) * sizeof(unsigned int));
        cudaMalloc(&rowSnapDev,
                   static_cast<size_t>(BLOCK) * std::max(n, 1) * sizeof(unsigned int));
        cudaMallocHost(&pivHost, static_cast<size_t>(BLOCK * BLOCK) * sizeof(unsigned int));
        cudaMallocHost(&rowBlockHost,
                       static_cast<size_t>(BLOCK) * std::max(n, 1) * sizeof(unsigned int));
    }

    if (isRoot) {
        printf("Computing shortest paths...\n");
        fflush(stdout);
    }
    MPI_Barrier(MPI_COMM_WORLD);
    const auto start = std::chrono::high_resolution_clock::now();

    const dim3 block(32, 8);
    std::vector<unsigned int> pivPath(BLOCK * BLOCK);

    for (int k0 = 0; k0 < n; k0 += BLOCK) {
        const int b = std::min(BLOCK, n - k0);
        const int pivotRank = rankOfRow(k0);
        const bool isPivot = (rank == pivotRank);
        const int localBlockRow = k0 - rowStart;  // valid on the pivot rank

        // (A) Close the pivot block on its owning rank.
        if (isPivot) {
            if (useGPU) {
                cudaMemcpy2D(pivHost, b * sizeof(unsigned int),
                             distDev + static_cast<size_t>(localBlockRow) * n + k0,
                             static_cast<size_t>(n) * sizeof(unsigned int),
                             static_cast<size_t>(b) * sizeof(unsigned int), b,
                             cudaMemcpyDeviceToHost);
                cudaMemcpy2D(pivPath.data(), b * sizeof(unsigned int),
                             pathDev + static_cast<size_t>(localBlockRow) * n + k0,
                             static_cast<size_t>(n) * sizeof(unsigned int),
                             static_cast<size_t>(b) * sizeof(unsigned int), b,
                             cudaMemcpyDeviceToHost);
                closePivotBlock(pivHost, pivPath.data(), b);
                cudaMemcpy2D(distDev + static_cast<size_t>(localBlockRow) * n + k0,
                             static_cast<size_t>(n) * sizeof(unsigned int), pivHost,
                             b * sizeof(unsigned int),
                             static_cast<size_t>(b) * sizeof(unsigned int), b,
                             cudaMemcpyHostToDevice);
                cudaMemcpy2D(pathDev + static_cast<size_t>(localBlockRow) * n + k0,
                             static_cast<size_t>(n) * sizeof(unsigned int), pivPath.data(),
                             b * sizeof(unsigned int),
                             static_cast<size_t>(b) * sizeof(unsigned int), b,
                             cudaMemcpyHostToDevice);
            } else {
                for (int ii = 0; ii < b; ++ii) {
                    memcpy(&pivHost[ii * b],
                           &localDist[static_cast<size_t>(localBlockRow + ii) * n + k0],
                           static_cast<size_t>(b) * sizeof(unsigned int));
                    memcpy(&pivPath[ii * b],
                           &localPath[static_cast<size_t>(localBlockRow + ii) * n + k0],
                           static_cast<size_t>(b) * sizeof(unsigned int));
                }
                closePivotBlock(pivHost, pivPath.data(), b);
                for (int ii = 0; ii < b; ++ii) {
                    memcpy(&localDist[static_cast<size_t>(localBlockRow + ii) * n + k0],
                           &pivHost[ii * b], static_cast<size_t>(b) * sizeof(unsigned int));
                    memcpy(&localPath[static_cast<size_t>(localBlockRow + ii) * n + k0],
                           &pivPath[ii * b], static_cast<size_t>(b) * sizeof(unsigned int));
                }
            }
        }
        MPI_Bcast(pivHost, b * b, MPI_UNSIGNED, pivotRank, MPI_COMM_WORLD);

        if (useGPU) {
            if (rows > 0) {
                cudaMemcpy(pivDev, pivHost, static_cast<size_t>(b * b) * sizeof(unsigned int),
                           cudaMemcpyHostToDevice);
                // Snapshot of owned pivot columns for the (B-column) phase.
                cudaMemcpy2D(colSnapDev, static_cast<size_t>(b) * sizeof(unsigned int),
                             distDev + k0,
                             static_cast<size_t>(n) * sizeof(unsigned int),
                             static_cast<size_t>(b) * sizeof(unsigned int), rows,
                             cudaMemcpyDeviceToDevice);
                const dim3 gcol((b + block.x - 1) / block.x,
                                (rows + block.y - 1) / block.y);
                fwColKernel<<<gcol, block>>>(distDev, pathDev, colSnapDev, pivDev,
                                             rows, n, k0, b, rowStart);
            }
            if (isPivot) {
                // Snapshot pivot rows, update them, stage for broadcast.
                cudaMemcpy(rowSnapDev, distDev + static_cast<size_t>(localBlockRow) * n,
                           static_cast<size_t>(b) * n * sizeof(unsigned int),
                           cudaMemcpyDeviceToDevice);
                const dim3 grow((n + block.x - 1) / block.x, (b + block.y - 1) / block.y);
                fwRowKernel<<<grow, block>>>(distDev + static_cast<size_t>(localBlockRow) * n,
                                             pathDev + static_cast<size_t>(localBlockRow) * n,
                                             rowSnapDev, pivDev, n, k0, b);
                cudaMemcpy(rowBlockHost, distDev + static_cast<size_t>(localBlockRow) * n,
                           static_cast<size_t>(b) * n * sizeof(unsigned int),
                           cudaMemcpyDeviceToHost);
            }
        } else {
            // (B-column) on host rows; each thread owns one row.
            if (rows > 0) {
#pragma omp parallel for schedule(static)
                for (int i = 0; i < rows; ++i) {
                    const int gi = rowStart + i;
                    if (gi >= k0 && gi < k0 + b) continue;
                    unsigned int* drow = &localDist[static_cast<size_t>(i) * n];
                    unsigned int* prow = &localPath[static_cast<size_t>(i) * n];
                    unsigned int snap[BLOCK];
                    memcpy(snap, &drow[k0], static_cast<size_t>(b) * sizeof(unsigned int));
                    for (int jj = 0; jj < b; ++jj) {
                        unsigned int best = drow[k0 + jj];
                        int arg = -1;
                        for (int t = 0; t < b; ++t) {
                            const unsigned int cand = snap[t] + pivHost[t * b + jj];
                            if (cand < best) {
                                best = cand;
                                arg = k0 + t;
                            }
                        }
                        if (arg >= 0) {
                            drow[k0 + jj] = best;
                            prow[k0 + jj] = static_cast<unsigned int>(arg);
                        }
                    }
                }
            }
            if (isPivot) {
                memcpy(rowSnapStorage.data(),
                       &localDist[static_cast<size_t>(localBlockRow) * n],
                       static_cast<size_t>(b) * n * sizeof(unsigned int));
#pragma omp parallel for schedule(static)
                for (int ii = 0; ii < b; ++ii) {
                    unsigned int* drow = &localDist[static_cast<size_t>(localBlockRow + ii) * n];
                    unsigned int* prow = &localPath[static_cast<size_t>(localBlockRow + ii) * n];
                    for (int j = 0; j < n; ++j) {
                        if (j >= k0 && j < k0 + b) continue;
                        unsigned int best = drow[j];
                        int arg = -1;
                        for (int t = 0; t < b; ++t) {
                            const unsigned int cand =
                                pivHost[ii * b + t] + rowSnapStorage[static_cast<size_t>(t) * n + j];
                            if (cand < best) {
                                best = cand;
                                arg = k0 + t;
                            }
                        }
                        if (arg >= 0) {
                            drow[j] = best;
                            prow[j] = static_cast<unsigned int>(arg);
                        }
                    }
                }
                memcpy(rowBlockHost, &localDist[static_cast<size_t>(localBlockRow) * n],
                       static_cast<size_t>(b) * n * sizeof(unsigned int));
            }
        }
        MPI_Bcast(rowBlockHost, b * n, MPI_UNSIGNED, pivotRank, MPI_COMM_WORLD);

        // (C) Remaining owned submatrix.
        if (useGPU) {
            if (rows > 0) {
                cudaMemcpy(rowBlockDev, rowBlockHost,
                           static_cast<size_t>(b) * n * sizeof(unsigned int),
                           cudaMemcpyHostToDevice);
                const dim3 grest((n + block.x - 1) / block.x,
                                 (rows + block.y - 1) / block.y);
                fwRestKernel<<<grest, block>>>(distDev, pathDev, rowBlockDev,
                                               rows, n, k0, b, rowStart);
            }
        } else if (rows > 0) {
#pragma omp parallel for schedule(static)
            for (int i = 0; i < rows; ++i) {
                const int gi = rowStart + i;
                if (gi >= k0 && gi < k0 + b) continue;
                unsigned int* drow = &localDist[static_cast<size_t>(i) * n];
                unsigned int* prow = &localPath[static_cast<size_t>(i) * n];
                for (int j = 0; j < n; ++j) {
                    if (j >= k0 && j < k0 + b) continue;
                    unsigned int best = drow[j];
                    int arg = -1;
                    for (int t = 0; t < b; ++t) {
                        const unsigned int cand =
                            drow[k0 + t] + rowBlockHost[static_cast<size_t>(t) * n + j];
                        if (cand < best) {
                            best = cand;
                            arg = k0 + t;
                        }
                    }
                    if (arg >= 0) {
                        drow[j] = best;
                        prow[j] = static_cast<unsigned int>(arg);
                    }
                }
            }
        }
    }

    if (useGPU) {
        cudaDeviceSynchronize();
        if (rows > 0) {
            cudaMemcpy(localDist.data(), distDev,
                       static_cast<size_t>(rows) * n * sizeof(unsigned int),
                       cudaMemcpyDeviceToHost);
            cudaMemcpy(localPath.data(), pathDev,
                       static_cast<size_t>(rows) * n * sizeof(unsigned int),
                       cudaMemcpyDeviceToHost);
            cudaFree(distDev);
            cudaFree(pathDev);
            cudaFree(colSnapDev);
        }
        cudaFree(pivDev);
        cudaFree(rowBlockDev);
        cudaFree(rowSnapDev);
        cudaFreeHost(pivHost);
        cudaFreeHost(rowBlockHost);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    const auto end = std::chrono::high_resolution_clock::now();

    MPI_Gatherv(localDist.data(), rows * n, MPI_UNSIGNED,
                isRoot ? dist.data() : nullptr,
                sendCounts.data(), displs.data(), MPI_UNSIGNED, 0, MPI_COMM_WORLD);

    int exitCode = 0;
    if (isRoot) {
        const auto micros =
            std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
        printf("Computation time: %ld ms\n", static_cast<long>(micros / 1000));
        const double seconds = std::max(static_cast<double>(micros) / 1e6, 1e-9);
        const double ops = static_cast<double>(n) * n * n;
        printf("Performance: %.3f GOPS\n", ops / seconds / 1e9);

        if (printResults) print_results_int(dist, "DistanceMatrix");
        if (validate) {
            printf("Validating result...\n");
            const bool valid = validateResult(dist, numNodes);
            printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
            if (!valid) exitCode = 1;
        }
    }

    MPI_Finalize();
    return exitCode;
}
