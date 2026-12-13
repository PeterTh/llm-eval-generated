#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

#include <mpi.h>
#include <omp.h>
#include <cuda_runtime.h>

#include "../common/results_output.hpp"

// Hybrid MPI + OpenMP + CUDA blocked (right-looking) Cholesky.
//
//   A = L * L^T,  A row-major, SPD.  Block size BMAX (last block partial).
//
// Parallelisation (unconditional):
//   * MPI:  block-rows are assigned contiguously to ranks.  Each step the
//     factored diagonal block is broadcast and the solved block column
//     "panel" is all-gathered (MPI_Allgatherv over pinned host buffers);
//     the trailing-submatrix update is then purely local.  Matrix
//     generation (A = B*B^T) is likewise distributed on GPU, and the final
//     L / original A are gathered to rank 0 for output/validation.
//   * CUDA: one GPU per MPI rank (rank % device_count).  The local row
//     block lives permanently on the device; the factored panel update is
//     a tiled shared-memory SYRK (trailing update), the panel triangular
//     solve is a warp-per-row TRSM, and generation is a tiled GEMM.
//   * OpenMP: host-side assembly on rank 0 and (when -v) validation are
//     OpenMP-parallel; thread count defaults to (#cores / #ranks, <=64),
//     honouring an explicit OMP_NUM_THREADS.  The diagonal-block POTF2
//     runs as a single-block CUDA kernel on its owner GPU (host team
//     barriers per column measured far slower for a 128x128 block).

namespace {

constexpr int kBMax = 128;   // maximum block size (panel width)
constexpr int kTile = 32;    // CUDA tile edge

int g_rank = 0;
int g_world = 1;

#define CUDA_CHECK(expr)                                                       \
    do {                                                                       \
        cudaError_t err_ = (expr);                                             \
        if (err_ != cudaSuccess) {                                             \
            if (g_rank == 0)                                                   \
                std::fprintf(stderr, "CUDA error %s at %s:%d\n",               \
                             cudaGetErrorString(err_), __FILE__, __LINE__);    \
            MPI_Abort(MPI_COMM_WORLD, 1);                                      \
        }                                                                      \
    } while (0)

// ---------------------------------------------------------------------------
// CUDA kernels
// ---------------------------------------------------------------------------

// C_local[M x N] = Brow[brow0 : brow0+M, :] * Brow[:, :]^T   (row-major)
__global__ void gemmBBtKernel(const double* __restrict__ B,
                              double* __restrict__ C,
                              int brow0, int M, int N) {
    __shared__ double As[kTile][kTile + 1];
    __shared__ double Bs[kTile][kTile + 1];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int grow = brow0 + blockIdx.y * kTile + ty;
    const int gcol = blockIdx.x * kTile + tx;
    double acc = 0.0;
    for (int k0 = 0; k0 < N; k0 += kTile) {
        const int kk = k0 + tx;
        As[ty][tx] = (grow < N && kk < N) ? B[grow * N + kk] : 0.0;
        const int kk2 = k0 + tx;
        const int grow2 = blockIdx.x * kTile + ty;
        Bs[tx][ty] = (grow2 < N && kk2 < N) ? B[grow2 * N + kk2] : 0.0;
        __syncthreads();
#pragma unroll
        for (int t = 0; t < kTile; ++t)
            if (k0 + t < N) acc += As[ty][t] * Bs[t][tx];
        __syncthreads();
    }
    if (grow - brow0 < M && gcol < N) C[(grow - brow0) * N + gcol] = acc;
}

// Trailing update on the local row block:
//   C[i,j] -=  sum_t Panel[i,t] * Panel[j,t],   c0 <= j <= i,  bcur terms.
__global__ void trailKernel(const double* __restrict__ Panel,
                            double* __restrict__ C,
                            int r0, int r1, int N,
                            int c0, int bcur, int panelStride) {
    __shared__ double Ps[kTile][kTile + 1];
    __shared__ double Qs[kTile][kTile + 1];
    const int tx = threadIdx.x, ty = threadIdx.y;
    // r0 = first updated global row; caller rebases C to that row.
    const int i = r0 + blockIdx.y * kTile + ty;
    const int j = c0 + blockIdx.x * kTile + tx;
    const int tileRow0 = r0 + blockIdx.y * kTile;
    if (c0 + (int)blockIdx.x * kTile > tileRow0 + kTile - 1) return;
    double acc = 0.0;
    for (int k0 = 0; k0 < bcur; k0 += kTile) {
        const int tt = k0 + tx;
        Ps[ty][tx] = (i < r1 && tt < bcur) ? Panel[i * panelStride + tt] : 0.0;
        const int tt2 = k0 + tx;
        const int j2 = c0 + blockIdx.x * kTile + ty;
        Qs[tx][ty] = (j2 < N && tt2 < bcur) ? Panel[j2 * panelStride + tt2] : 0.0;
        __syncthreads();
#pragma unroll
        for (int t = 0; t < kTile; ++t)
            if (k0 + t < bcur) acc += Ps[ty][t] * Qs[t][tx];
        __syncthreads();
    }
    if (i < r1 && j < N && j <= i) C[(i - r0) * N + j] -= acc;
}

// Warp-per-row triangular solve:  X * L^T = S  for each panel row in C.
// xs[] lives in shared memory so the lane-0 update is visible warp-wide.
__global__ void trsmKernel(double* __restrict__ C,
                           const double* __restrict__ Lkk,
                           int r0, int rowStart, int rowEnd,
                           int N, int c0, int bcur, int lkkStride) {
    __shared__ double xs[8][kBMax];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int i = rowStart + (blockIdx.x * 8 + warp);
    if (i >= rowEnd) return;
    double* rowPtr = C + (i - r0) * N + c0;
    for (int t = lane; t < bcur; t += 32) xs[warp][t] = rowPtr[t];
    __syncwarp();
    for (int j = 0; j < bcur; ++j) {
        double s = 0.0;
        for (int t = lane; t < j; t += 32)
            s += xs[warp][t] * Lkk[j * lkkStride + t];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            s += __shfl_down_sync(0xffffffffu, s, off);
        if (lane == 0) {
            const double v = (xs[warp][j] - s) / Lkk[j * lkkStride + j];
            xs[warp][j] = v;
        }
        __syncwarp();
    }
    for (int t = lane; t < bcur; t += 32) rowPtr[t] = xs[warp][t];
}

// In-place POTF2 of one b x b block (stride entries apart), one thread
// block: thread i owns row i, columns are processed in order with block
// syncs between them.  Sets *fail=1 if a pivot is not positive.
__global__ void potfKernel(double* __restrict__ D, int b, int stride,
                           int* __restrict__ fail) {
    __shared__ int sFail;
    const int i = threadIdx.x;
    if (i == 0) sFail = 0;
    __syncthreads();
    for (int j = 0; j < b; ++j) {
        if (i == j) {
            double sum = 0.0;
            for (int t = 0; t < j; ++t) {
                const double v = D[j * stride + t];
                sum += v * v;
            }
            const double val = D[j * stride + j] - sum;
            if (!(val > 0.0)) sFail = 1;
            else D[j * stride + j] = sqrt(val);
        }
        __syncthreads();
        if (sFail) break;
        if (i > j && i < b) {
            double sum = 0.0;
            for (int t = 0; t < j; ++t) sum += D[i * stride + t] * D[j * stride + t];
            D[i * stride + j] = (D[i * stride + j] - sum) / D[j * stride + j];
        }
        __syncthreads();
    }
    if (i == 0 && sFail) *fail = 1;
    if (i < b) {
        for (int t = i + 1; t < b; ++t) D[i * stride + t] = 0.0;
    }
}

// Pack panel rows [row0, row0+rows) x [c0, c0+bcur) of the local block
// into a contiguous rows*bcur device buffer (coalesced vs strided copy).
__global__ void packPanelKernel(const double* __restrict__ C,
                                double* __restrict__ out,
                                int localR0, int row0, int rows,
                                int N, int c0, int bcur) {
    const int r = blockIdx.x;
    const int t = threadIdx.x;
    if (r >= rows || t >= bcur) return;
    out[r * bcur + t] = C[(size_t)(row0 + r - localR0) * N + c0 + t];
}

// Zero the strict upper triangle of the local row block.
__global__ void zeroUpperKernel(double* __restrict__ C, int r0, int M, int N) {
    const int iLocal = blockIdx.x * blockDim.x + threadIdx.x;
    if (iLocal >= M) return;
    const int i = r0 + iLocal;
    double* row = C + iLocal * N;
    for (int j = i + 1; j < N; ++j) row[j] = 0.0;
}

// ---------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------

struct BlockPartition {
    int bmax;
    int nb;
    int blocksPerRank;
    int br0, br1;     // owned block-row range [br0, br1)
    int r0, r1;       // owned global row range
    int owner(int blk) const { return blk / blocksPerRank; }
};

BlockPartition makePartition(int n, int world) {
    BlockPartition p;
    p.bmax = kBMax;
    while (p.bmax > 16 && (n + p.bmax - 1) / p.bmax < world) p.bmax /= 2;
    p.nb = (n + p.bmax - 1) / p.bmax;
    p.blocksPerRank = (p.nb + world - 1) / world;
    p.br0 = g_rank * p.blocksPerRank;
    p.br1 = std::min(p.nb, p.br0 + p.blocksPerRank);
    if (p.br0 > p.nb) p.br0 = p.nb;
    if (p.br1 < p.br0) p.br1 = p.br0;
    p.r0 = p.br0 * p.bmax;
    p.r1 = std::min(n, p.br1 * p.bmax);
    if (p.r1 < p.r0) p.r1 = p.r0;
    return p;
}

// Generate B exactly as the sequential code (rand_r, seed 42, row-major),
// then A = B * B^T on the GPU for this rank's row block.  Bgpu freed here.
void generateLocal(double* AlocalGpu, double* AlocalHost, int n,
                   const BlockPartition& part) {
    const size_t nn = (size_t)n * (size_t)n;
    std::vector<double> B(nn);
    if (g_rank == 0) {
        unsigned int seed = 42;
        for (size_t i = 0; i < nn; ++i)
            B[i] = (rand_r(&seed) / (double)RAND_MAX) - 0.5;
    }
    MPI_Bcast(B.data(), (int)(nn * sizeof(double)), MPI_BYTE, 0, MPI_COMM_WORLD);

    double* Bgpu = nullptr;
    CUDA_CHECK(cudaMalloc(&Bgpu, nn * sizeof(double)));
    CUDA_CHECK(cudaMemcpy(Bgpu, B.data(), nn * sizeof(double),
                          cudaMemcpyHostToDevice));
    B.clear();
    B.shrink_to_fit();

    const int M = part.r1 - part.r0;
    if (M > 0) {
        dim3 block(kTile, kTile);
        dim3 grid((n + kTile - 1) / kTile, (M + kTile - 1) / kTile);
        gemmBBtKernel<<<grid, block>>>(Bgpu, AlocalGpu, part.r0, M, n);
        CUDA_CHECK(cudaGetLastError());
        // Diagonal dominance: += n on the diagonal (exact same values).
        CUDA_CHECK(cudaMemcpy(AlocalHost, AlocalGpu, (size_t)M * n * sizeof(double),
                              cudaMemcpyDeviceToHost));
        for (int i = 0; i < M; ++i) AlocalHost[(size_t)i * n + (part.r0 + i)] += (double)n;
        CUDA_CHECK(cudaMemcpy(AlocalGpu, AlocalHost, (size_t)M * n * sizeof(double),
                              cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaFree(Bgpu));
}

bool validateCholeskyOmp(const std::vector<double>& L,
                         const std::vector<double>& Aorig, int n) {
    std::vector<double> rec((size_t)n * n);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            double sum = 0.0;
            const double* li = &L[(size_t)i * n];
            const double* lj = &L[(size_t)j * n];
            for (int k = 0; k < n; ++k) sum += li[k] * lj[k];
            rec[(size_t)i * n + j] = sum;
        }
    }
    double maxError = 0.0, relError = 0.0;
#pragma omp parallel for reduction(max : maxError, relError) schedule(static)
    for (size_t i = 0; i < (size_t)n * n; ++i) {
        const double e = std::fabs(rec[i] - Aorig[i]);
        maxError = std::max(maxError, e);
        relError = std::max(relError, e / (std::fabs(Aorig[i]) + 1e-10));
    }
    std::printf("Max absolute error: %.10e\n", maxError);
    std::printf("Max relative error: %.10e\n", relError);
    if (relError > 1e-6) {
        std::printf("Validation failed: relative error too large\n");
        return false;
    }
    return true;
}

void printUsage(const char* prog) {
    std::printf("Usage: %s [options]\n", prog);
    std::printf("Options:\n");
    std::printf("  -n <num>     Matrix size (default: 512)\n");
    std::printf("  -v           Enable validation\n");
    std::printf("  -r           Print results for external validation\n");
    std::printf("  -h           Show this help message\n");
}

}  // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &g_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &g_world);

    // --- CUDA device (round-robin); CUDA is mandatory. --------------------
    int devCount = 0;
    if (cudaGetDeviceCount(&devCount) != cudaSuccess || devCount <= 0) {
        if (g_rank == 0) std::fprintf(stderr, "Error: no CUDA device available\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    const int dev = g_rank % devCount;
    CUDA_CHECK(cudaSetDevice(dev));

    // --- OpenMP threads: honour OMP_NUM_THREADS, else cores/ranks. -------
    if (!std::getenv("OMP_NUM_THREADS")) {
        const int procs = omp_get_num_procs();
        const int t = std::min(64, std::max(1, procs / std::max(1, g_world)));
        omp_set_num_threads(t);
    }

    // --- Arguments (identical on every rank). -----------------------------
    int n = 512;
    bool validate = false, printResults = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            n = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (std::strcmp(argv[i], "-r") == 0) {
            printResults = true;
        } else if (std::strcmp(argv[i], "-h") == 0) {
            if (g_rank == 0) printUsage(argv[0]);
            MPI_Finalize();
            return 0;
        } else {
            if (g_rank == 0) {
                std::printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 1;
        }
    }
    if (n <= 0) {
        if (g_rank == 0) std::printf("Error: matrix size must be positive\n");
        MPI_Finalize();
        return 1;
    }

    const BlockPartition part = makePartition(n, g_world);
    const int Mloc = part.r1 - part.r0;
    const int Bmax = part.bmax;

    if (g_rank == 0) {
        std::printf("Cholesky Decomposition Benchmark\n");
        std::printf("Matrix size: %d x %d\n", n, n);
        std::printf("Validation: %s\n", validate ? "enabled" : "disabled");
        std::printf("Hybrid: MPI ranks=%d, OpenMP threads/rank=%d, CUDA devices=%d (block=%d)\n",
                    g_world, omp_get_max_threads(), devCount, Bmax);
        std::printf("Generating positive definite matrix...\n");
    }

    // --- Local matrix on GPU (+ host copy for gather / original). ---------
    double* Agpu = nullptr;
    CUDA_CHECK(cudaMalloc(&Agpu, std::max<size_t>(1, (size_t)Mloc * n) * sizeof(double)));
    std::vector<double> Alocal((size_t)std::max(0, Mloc) * n);
    generateLocal(Agpu, Alocal.data(), n, part);
    // MPI_Barrier inside generate via Bcast already synchronises generation.

    std::vector<double> AorigLocal;
    if (validate) AorigLocal = Alocal;

    // --- Pinned + device scratch. -----------------------------------------
    double *diagPin = nullptr, *panelSendPin = nullptr, *panelRecvPin = nullptr;
    double *panelGpu = nullptr, *lkkGpu = nullptr, *panelPackGpu = nullptr;
    int* failGpu = nullptr;
    CUDA_CHECK(cudaHostAlloc(&diagPin, (size_t)kBMax * kBMax * sizeof(double), 0));
    CUDA_CHECK(cudaHostAlloc(&panelSendPin, (size_t)std::max(1, n) * kBMax * sizeof(double), 0));
    CUDA_CHECK(cudaHostAlloc(&panelRecvPin, (size_t)n * kBMax * sizeof(double), 0));
    CUDA_CHECK(cudaMalloc(&panelGpu, (size_t)n * kBMax * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&lkkGpu, (size_t)kBMax * kBMax * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&panelPackGpu, (size_t)n * kBMax * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&failGpu, sizeof(int)));

    if (g_rank == 0) std::printf("Computing Cholesky decomposition...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    const auto t0 = std::chrono::high_resolution_clock::now();

    bool failed = false;
    int failBlk = -1;

    for (int kb = 0; kb < part.nb && !failed; ++kb) {
        const int c0 = kb * Bmax;
        const int bcur = std::min(Bmax, n - c0);
        const int owner = part.owner(kb);

        // 1) Factor diagonal block on its owner GPU (single-block POTF2),
        //    write it back locally and stage it in pinned host memory.
        int myFail = 0;
        if (owner == g_rank) {
            CUDA_CHECK(cudaMemcpy2D(lkkGpu, (size_t)kBMax * sizeof(double),
                                    Agpu + (size_t)(c0 - part.r0) * n + c0,
                                    (size_t)n * sizeof(double),
                                    (size_t)bcur * sizeof(double), bcur,
                                    cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemset(failGpu, 0, sizeof(int)));
            potfKernel<<<1, kBMax>>>(lkkGpu, bcur, kBMax, failGpu);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy2D(Agpu + (size_t)(c0 - part.r0) * n + c0,
                                    (size_t)n * sizeof(double), lkkGpu,
                                    (size_t)kBMax * sizeof(double),
                                    (size_t)bcur * sizeof(double), bcur,
                                    cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy2D(diagPin, (size_t)bcur * sizeof(double),
                                    lkkGpu, (size_t)kBMax * sizeof(double),
                                    (size_t)bcur * sizeof(double), bcur,
                                    cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&myFail, failGpu, sizeof(int),
                                  cudaMemcpyDeviceToHost));
            if (myFail) myFail = c0 + 1;  // report block column on failure
        }
        MPI_Allreduce(&myFail, &failBlk, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        if (failBlk > 0) { failed = true; break; }
        // 2) Broadcast factored block; stage it on every GPU.
        MPI_Bcast(diagPin, bcur * bcur, MPI_DOUBLE, owner, MPI_COMM_WORLD);
        CUDA_CHECK(cudaMemcpy2D(lkkGpu, (size_t)kBMax * sizeof(double), diagPin,
                                (size_t)bcur * sizeof(double),
                                (size_t)bcur * sizeof(double), bcur,
                                cudaMemcpyHostToDevice));

        const int panelRow0 = std::max(c0 + bcur, part.r0);
        const int panelRowsLocal = std::max(0, part.r1 - panelRow0);

        // 3) TRSM: solve local panel block rows on GPU.
        if (panelRowsLocal > 0) {
            trsmKernel<<<(panelRowsLocal + 7) / 8, 256>>>(
                Agpu, lkkGpu, part.r0, panelRow0, part.r1, n, c0, bcur, kBMax);
            CUDA_CHECK(cudaGetLastError());
        }

        // 4) All-gather the solved panel column segment of this rank.
        //    Contribution = local rows in [c0+bcur, r1); rows above are
        //    never read by the trailing update.  Displacements are by
        //    global row so every rank assembles panel rows [0, n).
        const int myPanelRow0 = std::max(c0 + bcur, part.r0);
        const int myPanelRows = std::max(0, part.r1 - myPanelRow0);
        if (myPanelRows > 0) {
            packPanelKernel<<<myPanelRows, kBMax>>>(
                Agpu, panelPackGpu, part.r0, myPanelRow0, myPanelRows, n, c0, bcur);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(panelSendPin, panelPackGpu,
                                  (size_t)myPanelRows * bcur * sizeof(double),
                                  cudaMemcpyDeviceToHost));
        }
        std::vector<int> counts(g_world), displs(g_world);
        for (int r = 0; r < g_world; ++r) {
            const int br0 = std::min(part.nb, r * part.blocksPerRank);
            const int br1 = std::min(part.nb, br0 + part.blocksPerRank);
            const int rr0 = br0 * Bmax, rr1 = std::min(n, br1 * Bmax);
            const int p0 = std::max(c0 + bcur, rr0);
            const int rows = (rr1 > p0) ? (rr1 - p0) : 0;
            counts[r] = rows * bcur;
            displs[r] = p0 * bcur;
        }
        MPI_Allgatherv(panelSendPin, myPanelRows * bcur, MPI_DOUBLE,
                       panelRecvPin, counts.data(), displs.data(), MPI_DOUBLE,
                       MPI_COMM_WORLD);

        // 5) Trailing update of local rows [c0+bcur, r1) x [c0+bcur, n).
        if (panelRowsLocal > 0) {
            CUDA_CHECK(cudaMemcpy(panelGpu, panelRecvPin,
                                  (size_t)n * bcur * sizeof(double),
                                  cudaMemcpyHostToDevice));
            dim3 block(kTile, kTile);
            dim3 grid((n - (c0 + bcur) + kTile - 1) / kTile,
                      (panelRowsLocal + kTile - 1) / kTile);
            // Kernel tiles rows from panelRow0; rebase C to that row and
            // pack panel with stride bcur (the all-gather layout).
            trailKernel<<<grid, block>>>(
                panelGpu, Agpu + (size_t)(panelRow0 - part.r0) * n,
                panelRow0, part.r1, n, c0 + bcur, bcur, bcur);
            CUDA_CHECK(cudaGetLastError());
        }
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    MPI_Barrier(MPI_COMM_WORLD);
    const auto t1 = std::chrono::high_resolution_clock::now();

    if (failed) {
        if (g_rank == 0)
            std::printf("Error: Matrix is not positive definite at diagonal element %d\n",
                        failBlk);
        CUDA_CHECK(cudaFree(Agpu));
        MPI_Finalize();
        return 1;
    }

    // Zero strict upper triangle locally, then stage result on host.
    if (Mloc > 0) {
        zeroUpperKernel<<<(Mloc + 255) / 256, 256>>>(Agpu, part.r0, Mloc, n);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(Alocal.data(), Agpu, (size_t)Mloc * n * sizeof(double),
                              cudaMemcpyDeviceToHost));
    }

    if (g_rank == 0) {
        const long ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
        std::printf("Computation time: %ld ms\n", ms);
        const double ops = (double)n * n * n / 3.0;
        const double secs = std::chrono::duration<double>(t1 - t0).count();
        std::printf("Performance: %.3f GFLOPS\n", secs > 0 ? ops / secs / 1e9 : 0.0);
    }

    CUDA_CHECK(cudaFreeHost(diagPin));
    CUDA_CHECK(cudaFreeHost(panelSendPin));
    CUDA_CHECK(cudaFreeHost(panelRecvPin));
    CUDA_CHECK(cudaFree(panelGpu));
    CUDA_CHECK(cudaFree(panelPackGpu));
    CUDA_CHECK(cudaFree(failGpu));
    CUDA_CHECK(cudaFree(lkkGpu));
    CUDA_CHECK(cudaFree(Agpu));

    // Gather full L (and A_orig) to rank 0 for results / validation.
    std::vector<double> Lfull, Afull;
    {
        std::vector<int> counts(g_world), displs(g_world);
        for (int r = 0; r < g_world; ++r) {
            const int br0 = std::min(part.nb, r * part.blocksPerRank);
            const int br1 = std::min(part.nb, br0 + part.blocksPerRank);
            const int rows = std::max(0, std::min(n, br1 * Bmax) - br0 * Bmax);
            counts[r] = rows * n;
        }
        displs[0] = 0;
        for (int r = 1; r < g_world; ++r) displs[r] = displs[r - 1] + counts[r - 1];
        if (g_rank == 0) {
            Lfull.assign((size_t)n * n, 0.0);
            if (validate) Afull.assign((size_t)n * n, 0.0);
        }
        MPI_Gatherv(Alocal.data(), Mloc * n, MPI_DOUBLE,
                    g_rank == 0 ? Lfull.data() : nullptr, counts.data(),
                    displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        if (validate) {
            MPI_Gatherv(AorigLocal.data(), Mloc * n, MPI_DOUBLE,
                        g_rank == 0 ? Afull.data() : nullptr, counts.data(),
                        displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        }
    }

    int rc = 0;
    if (g_rank == 0) {
        // OpenMP host assembly guarantee: strict upper triangle is zero.
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i)
            for (int j = i + 1; j < n; ++j) Lfull[(size_t)i * n + j] = 0.0;
        if (printResults) print_results(Lfull, "CholeskyL");
        if (validate) {
            std::printf("Validating result...\n");
            const bool ok = validateCholeskyOmp(Lfull, Afull, n);
            std::printf("Validation: %s\n", ok ? "PASSED" : "FAILED");
            rc = ok ? 0 : 1;
        }
    }
    MPI_Finalize();
    return rc;
}
