#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>
#include <mpi.h>
#include <omp.h>
#include <sched.h>

#include "../common/results_output.hpp"

// Hybrid MPI + OpenMP + CUDA blocked (right-looking) Cholesky.
//
// Decomposition A = L * L^T (lower triangular), A row-major n x n.
//
//   MPI   : block rows of width NB are distributed block-cyclically
//           (block row b is owned by rank b % P), which contains every
//           diagonal tile on a single rank and balances the trailing
//           update work.  Each panel step broadcasts the factored diagonal
//           tile and all-gathers the solved panel column, so every rank
//           can update the trailing block rows it owns.
//   OpenMP: matrix generation (each output element keeps the original
//           sequential summation order, so A is bit-identical to the serial
//           code), upper-triangle zeroing, and validation reconstruction.
//           Thread count per rank is sized from the number of ranks that
//           share the node, so ranks on one node do not oversubscribe.
//   CUDA  : each rank owns one GPU (local rank modulo device count) and its
//           block rows stay resident on the device.  The panel triangular
//           solves (shared-memory tile chunks) and the trailing SYRK/GEMM
//           updates (C -= X_i * X_j^T, 64x64 tiles, 16-deep K blocking,
//           registers) run on the GPU; only the small (NB x NB) diagonal
//           tile is factored on the host.
//
// Semantics are those of the original code: same generated matrix, same
// validation criterion, upper triangle of the result is zero, and results
// are printed only by rank 0.

namespace {

constexpr int kBlock = 128;       // panel (block row/column) width
constexpr int kTile = 64;         // trailing-update tile
constexpr int kTileK = 16;        // trailing-update K blocking depth

[[noreturn]] void cudaDie(const char* what, const char* file, int line) {
    const cudaError_t err = cudaGetLastError();
    int r = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &r);
    std::fprintf(stderr, "[rank %d] CUDA error %s (%s:%d): %s\n", r, what,
                 file, line, cudaGetErrorString(err));
    MPI_Abort(MPI_COMM_WORLD, 1);
    std::abort();
}

#define CUDA_CHECK(expr)                                                     \
    do {                                                                     \
        if ((expr) != cudaSuccess) cudaDie(#expr, __FILE__, __LINE__);      \
    } while (0)

inline int blockHeight(int br, int n) {
    return std::min(kBlock, n - br * kBlock);
}

// ---------------------------------------------------------------------------
// CUDA kernels
// ---------------------------------------------------------------------------

// Forward solve of panel-column block tiles:
//   X[i][c] = (A[i][c] - sum_{t<c} L_kk[c][t] * X[i][t]) / L_kk[c][c]
// One block per owned block row below the panel.  The tile is processed in
// 64-row chunks held in shared memory (padded rows avoid bank conflicts);
// pairs of threads split each row's t-reduction (warp shuffle) while L_kk
// rows are broadcast from cache.
__global__ void triangularSolveKernel(const double* __restrict__ Lkk,
                                       double* __restrict__ A,
                                       const int* __restrict__ myBlocks,
                                       const int* __restrict__ blockLo,
                                       int pitch, int startBelow,
                                       int col0, int w, int n) {
    extern __shared__ double Xs[];  // 64 rows, pitch kBlock+1
    const int br = myBlocks[startBelow + (int)blockIdx.x];
    const int bh = min(kBlock, n - br * kBlock);
    const int lo = blockLo[br];
    const int tid = threadIdx.x;
    for (int chunk = 0; chunk < bh; chunk += 64) {
        const int ch = min(64, bh - chunk);
        for (int idx = tid; idx < ch * w; idx += blockDim.x) {
            const int r = idx / w;
            const int c = idx % w;
            Xs[r * (kBlock + 1) + c] =
                A[(size_t)(lo + chunk + r) * pitch + col0 + c];
        }
        __syncthreads();
        // One thread per row would leave 3/4 of the block idle, so row pairs
        // of threads split the t-reduction and combine with a warp shuffle
        // (partners are even/odd neighbours, always in the same warp).
        const int active = ch * 2;
        if (tid < active) {
            const int rowIdx = tid / 2;
            const int g = tid % 2;
            const int lane = tid % 32;
            const int warpActive = min(32, active - (tid - lane));
            const unsigned mask =
                (warpActive >= 32) ? 0xffffffffu : ((1u << warpActive) - 1u);
            double* row = Xs + (size_t)rowIdx * (kBlock + 1);
            for (int c = 0; c < w; ++c) {
                const double* Lrow = Lkk + (size_t)c * w;
                const int mid = c / 2;
                const int t0 = g * mid;
                const int t1 = (g == 0) ? mid : c;
                double sum = 0.0;
#pragma unroll 8
                for (int t = t0; t < t1; ++t) sum += Lrow[t] * row[t];
                sum += __shfl_xor_sync(mask, sum, 1);
                if (g == 0) row[c] = (row[c] - sum) / Lrow[c];
                __syncwarp(mask);
            }
        }
        __syncthreads();
        for (int idx = tid; idx < ch * w; idx += blockDim.x) {
            const int r = idx / w;
            const int c = idx % w;
            A[(size_t)(lo + chunk + r) * pitch + col0 + c] =
                Xs[r * (kBlock + 1) + c];
        }
        __syncthreads();
    }
}

// Trailing update for one owned block row: for every column tile at or left
// of this block row, A[rowTile][colTile] -= X_row * X_col^T, where X is the
// solved panel column in `panel` (segments concatenated in rank order;
// blockPanelOff[br] is the element offset of block row br's X tile).
// 64x64 output tile, 4x4 register blocking per thread, K panel loaded
// through shared memory in chunks.  `acc` accumulates -(X_row * X_col^T).
__global__ void __launch_bounds__(256) trailingUpdateKernel(
    const double* __restrict__ panel, const int* __restrict__ blockPanelOff,
    const int4* __restrict__ tiles, double* __restrict__ A, int pitch,
    int panelEnd, int w, int n) {
    const int tile = (int)blockIdx.y;
    const int4 tp = tiles[tile];  // (local0, th, colEnd, panelOff)
    const int colStart = panelEnd + (int)blockIdx.x * kTile;
    if (colStart >= tp.z) return;
    const int th = tp.y;
    const int tw = min(kTile, n - colStart);

    __shared__ double As[kTile][kTileK + 1];
    __shared__ double Bs[kTileK][kTile + 1];

    const int tx = threadIdx.x;  // 16
    const int ty = threadIdx.y;  // 16

    double acc[4][4] = {};

    const double* panelRow = panel + tp.w;
    const int brCol = colStart / kBlock;
    const double* panelCol =
        panel + blockPanelOff[brCol] + (size_t)(colStart - brCol * kBlock) * w;

    for (int kb = 0; kb < w; kb += kTileK) {
        const int kkValid = min(kTileK, w - kb);
#pragma unroll
        for (int idx = ty * 16 + tx; idx < kTile * kkValid; idx += 256) {
            const int i = idx / kkValid;
            const int k = idx % kkValid;
            As[i][k] = (i < th) ? panelRow[(size_t)i * w + kb + k] : 0.0;
        }
#pragma unroll
        for (int idx = ty * 16 + tx; idx < kkValid * kTile; idx += 256) {
            const int k = idx / kTile;
            const int j = idx % kTile;
            Bs[k][j] = (j < tw) ? panelCol[(size_t)j * w + kb + k] : 0.0;
        }
        __syncthreads();

        for (int k = 0; k < kkValid; ++k) {
            double a[4], b[4];
#pragma unroll
            for (int ii = 0; ii < 4; ++ii) a[ii] = As[ty * 4 + ii][k];
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) b[jj] = Bs[k][tx * 4 + jj];
#pragma unroll
            for (int ii = 0; ii < 4; ++ii)
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) acc[ii][jj] -= a[ii] * b[jj];
        }
        __syncthreads();
    }

    // acc holds -(X_row * X_col^T); add it into A.
    double* Atile = A + (size_t)tp.x * pitch + colStart;
#pragma unroll
    for (int ii = 0; ii < 4; ++ii) {
        const int i = ty * 4 + ii;
        if (i >= th) continue;
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
            const int j = tx * 4 + jj;
            if (j < tw) Atile[(size_t)i * pitch + j] += acc[ii][jj];
        }
    }
}

// ---------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------

// Cholesky of one small diagonal tile (packed w x w, row-major), in place,
// with exactly the arithmetic of the original unblocked code.  Returns the
// offending diagonal index on failure, -1 on success.
int factorDiagonalTile(double* T, int w) {
    for (int i = 0; i < w; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = 0.0;
            if (i == j) {
                for (int k = 0; k < j; ++k) sum += T[j * w + k] * T[j * w + k];
                const double val = T[j * w + j] - sum;
                if (val <= 0.0) return j;
                T[j * w + j] = std::sqrt(val);
            } else {
                for (int k = 0; k < j; ++k) sum += T[i * w + k] * T[j * w + k];
                T[i * w + j] = (T[i * w + j] - sum) / T[j * w + j];
            }
        }
    }
    return -1;
}

// Generate this rank's block rows of A = B * B^T + n I into local storage
// (rows given by grow[], in storage order).  B is generated with the
// identical rand_r stream as the serial code (seed 42, same order), and each
// A element accumulates over k in the original order, so the matrix is
// bit-identical; only the rows are split across ranks/threads.
void generateBlocks(std::vector<double>& A, int n,
                    const std::vector<int>& grow) {
    std::vector<double> B((size_t)n * n);
    unsigned int seed = 42;
    for (size_t i = 0; i < (size_t)n * n; ++i) {
        B[i] = (rand_r(&seed) / (double)RAND_MAX) - 0.5;
    }
    const int lr = (int)grow.size();
#pragma omp parallel for schedule(static)
    for (int li = 0; li < lr; ++li) {
        const int i = grow[li];
        double* Arow = &A[(size_t)li * n];
        const double* Brow = &B[(size_t)i * n];
        for (int j = 0; j < n; ++j) {
            const double* Bj = &B[(size_t)j * n];
            double sum = 0.0;
            for (int k = 0; k < n; ++k) sum += Brow[k] * Bj[k];
            Arow[j] = sum;
        }
        Arow[i] += n;
    }
}

// Validation identical to the original (reconstruct L*L^T, compare), with the
// reconstruction parallelised over rows (same per-element summation order).
bool validateCholesky(const std::vector<double>& L,
                      const std::vector<double>& A_orig, size_t n) {
    std::vector<double> reconstructed(n * n);

#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            double sum = 0.0;
            for (size_t k = 0; k < n; ++k) sum += L[i * n + k] * L[j * n + k];
            reconstructed[i * n + j] = sum;
        }
    }

    double maxError = 0.0;
    double relError = 0.0;
#pragma omp parallel for reduction(max : maxError, relError) schedule(static)
    for (size_t i = 0; i < n * n; ++i) {
        const double error = std::fabs(reconstructed[i] - A_orig[i]);
        maxError = std::max(maxError, error);
        const double rel = error / (std::fabs(A_orig[i]) + 1e-10);
        relError = std::max(relError, rel);
    }

    printf("Max absolute error: %.10e\n", maxError);
    printf("Max relative error: %.10e\n", relError);
    if (relError > 1e-6) {
        printf("Validation failed: relative error too large\n");
        return false;
    }
    return true;
}

void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -n <num>     Matrix size (default: 512)\n");
    printf("  -v           Enable validation\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

}  // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, worldSize = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &worldSize);
    const bool isRoot = (rank == 0);

    // Ranks sharing this node (for thread sizing and GPU selection).
    MPI_Comm nodeComm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank,
                        MPI_INFO_NULL, &nodeComm);
    int nodeRank = 0, nodeSize = 1;
    MPI_Comm_rank(nodeComm, &nodeRank);
    MPI_Comm_size(nodeComm, &nodeSize);

    // OpenMP threads per rank: share this node's cores among its ranks
    // (an explicit OMP_NUM_THREADS in the environment is honoured).
    // MPI launchers commonly bind each rank to a single core, which would
    // throttle the OpenMP teams to that core; lift the restriction to the
    // node's processors first (if the OS refuses, e.g. a cgroup cpuset,
    // fall back to sizing from the affinity mask that remains in force).
    if (std::getenv("OMP_NUM_THREADS") == nullptr) {
        int avail = omp_get_num_procs();
        cpu_set_t full;
        CPU_ZERO(&full);
        for (int i = 0; i < avail; ++i) CPU_SET(i, &full);
        if (sched_setaffinity(0, sizeof(full), &full) != 0) {
            cpu_set_t mask;
            if (sched_getaffinity(0, sizeof(mask), &mask) == 0) {
                const int cnt = CPU_COUNT(&mask);
                if (cnt > 0) avail = cnt;
            }
        }
        const int perRank = std::max(1, avail / nodeSize);
        omp_set_num_threads(perRank);
    }

    size_t nSize = 512;
    bool validate = false;
    bool printResults = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            nSize = (size_t)std::atoi(argv[++i]);
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            printResults = true;
        } else if (strcmp(argv[i], "-h") == 0) {
            if (isRoot) printUsage(argv[0]);
            MPI_Comm_free(&nodeComm);
            MPI_Finalize();
            return 0;
        } else {
            if (isRoot) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Comm_free(&nodeComm);
            MPI_Finalize();
            return 1;
        }
    }
    if (nSize == 0) nSize = 1;
    const int n = (int)nSize;
    const int nb = (n + kBlock - 1) / kBlock;
    const int P = worldSize;

    if (isRoot) {
        printf("Cholesky Decomposition Benchmark\n");
        printf("Matrix size: %zu x %zu\n", nSize, nSize);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // One GPU per rank: local rank modulo the node's device count.
    int numDevices = 0;
    CUDA_CHECK(cudaGetDeviceCount(&numDevices));
    if (numDevices <= 0) {
        std::fprintf(stderr, "[rank %d] No CUDA device available\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    CUDA_CHECK(cudaSetDevice(nodeRank % numDevices));

    // This rank's block rows (block-cyclic) and their storage layout:
    // grow[li] is the global row stored at local row li; blockLo[b] is the
    // local row offset of owned block b (only for owned b).
    std::vector<int> myBlocks;
    for (int b = rank; b < nb; b += P) myBlocks.push_back(b);
    std::vector<int> grow;
    std::vector<int> blockLo(nb, -1);
    for (int b : myBlocks) {
        blockLo[b] = (int)grow.size();
        for (int i = 0; i < blockHeight(b, n); ++i) grow.push_back(b * kBlock + i);
    }
    const int lr = (int)grow.size();

    // Rows of the panel column (blocks > panel) owned by a hypothetical rank.
    auto panelSegmentRows = [&](int r, int panel) {
        int rows = 0;
        for (int b = r; b < nb; b += P)
            if (b > panel) rows += blockHeight(b, n);
        return rows;
    };

    // Host local storage (+ saved copy for validation), generated identically
    // to the serial program.
    if (isRoot) printf("Generating positive definite matrix...\n");
    std::vector<double> hLocal((size_t)lr * n);
    generateBlocks(hLocal, n, grow);
    std::vector<double> hOrig;
    if (validate) hOrig = hLocal;

    // Device buffers: local block rows, gathered panel column, per-block
    // panel offsets, diagonal tile copy.
    double* dA = nullptr;
    double* dPanel = nullptr;
    double* dLkk = nullptr;
    int* dBlockOff = nullptr;
    int* dMyBlocks = nullptr;
    int* dBlockLo = nullptr;
    const int maxTiles = lr / kTile + 1;
    int4* dTiles = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, (size_t)std::max(lr, 1) * (size_t)n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dPanel, (size_t)n * kBlock * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dLkk, (size_t)kBlock * kBlock * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dBlockOff, (size_t)std::max(nb, 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&dMyBlocks,
                          (size_t)std::max((int)myBlocks.size(), 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&dBlockLo, (size_t)std::max(nb, 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&dTiles, (size_t)maxTiles * sizeof(int4)));
    if (!myBlocks.empty()) {
        CUDA_CHECK(cudaMemcpy(dMyBlocks, myBlocks.data(),
                              myBlocks.size() * sizeof(int),
                              cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMemcpy(dBlockLo, blockLo.data(), (size_t)nb * sizeof(int),
                          cudaMemcpyHostToDevice));
    if (lr > 0) {
        CUDA_CHECK(cudaMemcpy(dA, hLocal.data(), (size_t)lr * n * sizeof(double),
                              cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaFuncSetAttribute(
        triangularSolveKernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
        (int)((size_t)64 * (kBlock + 1) * sizeof(double))));

    // Pinned host staging buffers for the per-panel device<->host transfers.
    double* hPanel = nullptr;  // gathered panel, segments in rank order
    double* hSeg = nullptr;    // own panel segment
    double* hLkk = nullptr;    // diagonal tile
    CUDA_CHECK(cudaHostAlloc(&hPanel, (size_t)n * kBlock * sizeof(double),
                             cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&hSeg,
                             (size_t)std::max(lr, 1) * kBlock * sizeof(double),
                             cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&hLkk, (size_t)kBlock * kBlock * sizeof(double),
                             cudaHostAllocDefault));
    std::vector<int> blockOff(nb, -1);

    if (isRoot) printf("Computing Cholesky decomposition...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    const auto start = std::chrono::high_resolution_clock::now();

    bool success = true;

    for (int panel = 0; panel < nb && success; ++panel) {
        const int kcol0 = panel * kBlock;
        const int w = blockHeight(panel, n);
        const int panelEnd = kcol0 + w;
        const int owner = panel % P;

        // 1. Factor the diagonal tile on its owner, broadcast L_kk, and let
        //    the owner store it back as this panel's rows of L.
        int badLocal = -1;
        if (rank == owner) {
            CUDA_CHECK(cudaMemcpy2D(hLkk, (size_t)w * sizeof(double),
                                    dA + (size_t)blockLo[panel] * n + kcol0,
                                    (size_t)n * sizeof(double),
                                    (size_t)w * sizeof(double), w,
                                    cudaMemcpyDeviceToHost));
            badLocal = factorDiagonalTile(hLkk, w);
        }
        MPI_Bcast(hLkk, w * w, MPI_DOUBLE, owner, MPI_COMM_WORLD);
        int badGlobal = badLocal;
        MPI_Allreduce(&badLocal, &badGlobal, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        if (badGlobal >= 0) {
            if (isRoot)
                printf("Error: Matrix is not positive definite at diagonal element %d\n",
                       kcol0 + badGlobal);
            success = false;
            break;
        }
        CUDA_CHECK(cudaMemcpy(dLkk, hLkk, (size_t)w * w * sizeof(double),
                              cudaMemcpyHostToDevice));
        if (rank == owner) {
            CUDA_CHECK(cudaMemcpy2D(dA + (size_t)blockLo[panel] * n + kcol0,
                                    (size_t)n * sizeof(double), hLkk,
                                    (size_t)w * sizeof(double),
                                    (size_t)w * sizeof(double), w,
                                    cudaMemcpyHostToDevice));
        }

        // 2. Triangular solve of owned panel-column block tiles on GPU
        //    (one launch; one block per owned block row below the panel).
        int segRows = 0;
        int segLocalRow0 = lr;
        for (int b : myBlocks) {
            if (b <= panel) continue;
            if (segRows == 0) segLocalRow0 = blockLo[b];
            segRows += blockHeight(b, n);
        }
        {
            int startBelow = 0;
            while (startBelow < (int)myBlocks.size() &&
                   myBlocks[startBelow] <= panel)
                ++startBelow;
            const int cnt = (int)myBlocks.size() - startBelow;
            if (cnt > 0) {
                triangularSolveKernel<<<cnt, kBlock,
                                        (size_t)64 * (kBlock + 1) *
                                            sizeof(double)>>>(
                    dLkk, dA, dMyBlocks, dBlockLo, n, startBelow, kcol0, w, n);
            }
        }

        // 3. Stage the solved segment on the host (one strided copy: owned
        //    blocks below the panel form a contiguous suffix of local
        //    storage; the synchronous copy also waits for the previous
        //    panel's asynchronous upload) and all-gather the panel column
        //    (segments concatenated in rank order) for the trailing updates.
        if (segRows > 0) {
            CUDA_CHECK(cudaMemcpy2D(hSeg, (size_t)w * sizeof(double),
                                    dA + (size_t)segLocalRow0 * n + kcol0,
                                    (size_t)n * sizeof(double),
                                    (size_t)w * sizeof(double), segRows,
                                    cudaMemcpyDeviceToHost));
        } else {
            CUDA_CHECK(cudaDeviceSynchronize());
        }
        std::vector<int> counts(P), displs(P);
        int totalElems = 0;
        for (int s = 0; s < P; ++s) {
            counts[s] = panelSegmentRows(s, panel) * w;
            displs[s] = totalElems;
            totalElems += counts[s];
        }
        MPI_Allgatherv(hSeg, segRows * w, MPI_DOUBLE, hPanel, counts.data(),
                       displs.data(), MPI_DOUBLE, MPI_COMM_WORLD);
        if (totalElems > 0) {
            // Ordered on the stream before the trailing-update kernel; the
            // next panel's synchronous staging copy waits for it.
            CUDA_CHECK(cudaMemcpyAsync(dPanel, hPanel,
                                       (size_t)totalElems * sizeof(double),
                                       cudaMemcpyHostToDevice));
        }
        // Element offset of every block row's X tile inside the panel.
        for (int b = panel + 1; b < nb; ++b) {
            const int o = b % P;
            int within = 0;
            for (int bb = o; bb < b; bb += P)
                if (bb > panel) within += blockHeight(bb, n);
            blockOff[b] = displs[o] + within * w;
        }
        for (int b = 0; b <= panel; ++b) blockOff[b] = -1;
        if (totalElems > 0) {
            CUDA_CHECK(cudaMemcpy(dBlockOff, blockOff.data(),
                                  (size_t)nb * sizeof(int),
                                  cudaMemcpyHostToDevice));
        }

        // 4. Trailing updates of owned block rows on GPU (one launch over
        //    all 64-row tiles of this rank's storage x all column tiles).
        if (totalElems > 0 && panelEnd < n) {
            std::vector<int4> tiles;
            for (int b : myBlocks) {
                if (b <= panel) continue;
                const int bh = blockHeight(b, n);
                for (int within = 0; within < bh; within += kTile) {
                    tiles.push_back(make_int4(
                        blockLo[b] + within, std::min(kTile, bh - within),
                        std::min(n, (b + 1) * kBlock),
                        blockOff[b] + within * w));
                }
            }
            const int nt = (int)tiles.size();
            if (nt > 0) {
                CUDA_CHECK(cudaMemcpy(dTiles, tiles.data(),
                                      (size_t)nt * sizeof(int4),
                                      cudaMemcpyHostToDevice));
                dim3 grid((n - panelEnd + kTile - 1) / kTile, (unsigned)nt);
                dim3 block(16, 16);
                trailingUpdateKernel<<<grid, block>>>(dPanel, dBlockOff,
                                                      dTiles, dA, n, panelEnd,
                                                      w, n);
            }
        }
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    MPI_Barrier(MPI_COMM_WORLD);
    const auto end = std::chrono::high_resolution_clock::now();
    const double seconds =
        std::chrono::duration_cast<std::chrono::duration<double>>(end - start).count();

    if (!success && isRoot) printf("Cholesky decomposition failed\n");

    int result = success ? 0 : 1;
    if (success) {
        if (isRoot) {
            const long ms = (long)(seconds * 1000.0);
            printf("Computation time: %ld ms\n", ms);
            const double ops = (double)n * n * n / 3.0;
            const double gflops = (seconds > 0.0) ? ops / seconds / 1e9 : 0.0;
            printf("Performance: %.3f GFLOPS\n", gflops);
        }

        // Gather the finished factor to rank 0 only when it must be printed
        // or validated (outside the timed region, as in the original).
        if (validate || printResults) {
            std::vector<double> hOut((size_t)lr * n);
            if (lr > 0) {
                CUDA_CHECK(cudaMemcpy(hOut.data(), dA,
                                      (size_t)lr * n * sizeof(double),
                                      cudaMemcpyDeviceToHost));
            }
            // Zero the strictly upper triangle, as the serial code does.
#pragma omp parallel for schedule(static)
            for (int li = 0; li < lr; ++li) {
                const int gi = grow[li];
                double* row = &hOut[(size_t)li * n];
                for (int j = gi + 1; j < n; ++j) row[j] = 0.0;
            }

            // Block-cyclic gather: rank 0 receives each owned block chunk
            // (contiguous in both local and global storage) in a fixed order.
            auto gatherFull = [&](const std::vector<double>& local,
                                  std::vector<double>& full) {
                if (isRoot) full.assign((size_t)n * n, 0.0);
                if (isRoot) {
                    for (int s = 0; s < P; ++s) {
                        for (int b = s; b < nb; b += P) {
                            const int bh = blockHeight(b, n);
                            double* dst = full.data() + (size_t)b * kBlock * n;
                            if (s == 0) {
                                std::memcpy(dst, local.data() + (size_t)blockLo[b] * n,
                                            (size_t)bh * n * sizeof(double));
                            } else {
                                MPI_Recv(dst, bh * n, MPI_DOUBLE, s, 77,
                                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                            }
                        }
                    }
                } else {
                    for (int b : myBlocks) {
                        const int bh = blockHeight(b, n);
                        MPI_Send(local.data() + (size_t)blockLo[b] * n, bh * n,
                                 MPI_DOUBLE, 0, 77, MPI_COMM_WORLD);
                    }
                }
            };

            std::vector<double> fullL, fullOrig;
            gatherFull(hOut, fullL);
            if (validate) gatherFull(hOrig, fullOrig);

            if (isRoot) {
                if (printResults) print_results(fullL, "CholeskyL");
                if (validate) {
                    printf("Validating result...\n");
                    const bool valid = validateCholesky(fullL, fullOrig, (size_t)n);
                    printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
                    result = valid ? 0 : 1;
                }
            }
            MPI_Bcast(&result, 1, MPI_INT, 0, MPI_COMM_WORLD);
        }
    }

    cudaFree(dA);
    cudaFree(dPanel);
    cudaFree(dLkk);
    cudaFree(dBlockOff);
    cudaFree(dTiles);
    cudaFree(dMyBlocks);
    cudaFree(dBlockLo);
    cudaFreeHost(hPanel);
    cudaFreeHost(hSeg);
    cudaFreeHost(hLkk);
    MPI_Comm_free(&nodeComm);
    MPI_Finalize();
    return result;
}
