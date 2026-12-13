#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <mpi.h>
#include <omp.h>
#include <cuda_runtime.h>

#include "../common/results_output.hpp"

// ---------------------------------------------------------------------------
// Hybrid parallel DGEMM:  C = A * B   (all NxN, row-major, double)
//
//  * MPI  : row-block decomposition. Rank 0 initializes the full matrices
//           (OpenMP-parallel), B is broadcast to every rank, A rows are
//           scattered (MPI_Scatterv), each rank computes its C row block on
//           its node-local GPU, and C blocks are gathered back
//           (MPI_Gatherv) to rank 0 for printing / validation.
//  * OpenMP: parallel host-side initialization and staging copies.
//  * CUDA : one GPU per MPI rank (node-local rank modulo device count).
//           A register-blocked, shared-memory-tiled DGEMM kernel computes
//           the local panel; local rows are processed in panels on two
//           streams so H2D/D2H transfers of later panels overlap compute
//           of earlier panels. Host buffers for A/B/C panels are pinned
//           (cudaHostAlloc) so the async transfers are truly asynchronous.
// ---------------------------------------------------------------------------

namespace {

constexpr int TILE_M = 64;
constexpr int TILE_N = 64;
constexpr int TILE_K = 32;
constexpr int THREADS_X = 16;  // 16x16 = 256 threads, each owns a 4x4 tile
constexpr int THREADS_Y = 16;
constexpr int REG_M = TILE_M / THREADS_Y;  // 4
constexpr int REG_N = TILE_N / THREADS_X;  // 4

int g_rank = 0;
int g_size = 1;

#define CUDA_CHECK(expr)                                                     \
    do {                                                                     \
        cudaError_t err_ = (expr);                                           \
        if (err_ != cudaSuccess) {                                           \
            std::fprintf(stderr, "Rank %d: CUDA error at %s:%d: %s\n",       \
                         g_rank, __FILE__, __LINE__,                         \
                         cudaGetErrorString(err_));                          \
            MPI_Abort(MPI_COMM_WORLD, 1);                                    \
        }                                                                    \
    } while (0)

// Generate pseudo-random values for matrix initialization (unchanged formula).
constexpr double getPseudoRndValue(const size_t N, const size_t i,
                                   const size_t j) noexcept {
    return (((i + 1) * (i + j + 1) * 1299709) % (N * N)) /
           static_cast<double>(N * N);
}

// OpenMP-parallel initialization into a (possibly pinned) buffer.
void initMatrix(double* data, const size_t N) {
#pragma omp parallel for collapse(2) schedule(static)
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            data[i * N + j] = getPseudoRndValue(N, i, j);
        }
    }
}

// OpenMP-parallel bulk copy (host staging).
void parallelCopy(double* dst, const double* src, size_t count) {
    if (count == 0) return;
#pragma omp parallel for schedule(static)
    for (long long block = 0; block < static_cast<long long>((count + 1048575) / 1048576); ++block) {
        const size_t off = static_cast<size_t>(block) * 1048576;
        const size_t len = std::min<size_t>(1048576, count - off);
        std::memcpy(dst + off, src + off, len * sizeof(double));
    }
}

// Simple validation: compute a single element and compare (unchanged logic).
bool validateResult(const std::vector<double>& A, const std::vector<double>& B,
                    const std::vector<double>& C, const size_t N) {
    constexpr size_t checkPoints[] = {0, 1, 2, 3, 4};

    for (size_t pi = 0; pi < 5; ++pi) {
        for (size_t pj = 0; pj < 5; ++pj) {
            const size_t i = checkPoints[pi] % N;
            const size_t j = checkPoints[pj] % N;

            double expected = 0.0;
            for (size_t k = 0; k < N; ++k) {
                expected += A[i * N + k] * B[k * N + j];
            }

            const double actual = C[i * N + j];
            const double relError =
                std::abs((actual - expected) / (expected + 1e-10));

            if (relError > 1e-6) {
                printf("Validation failed at (%zu, %zu): expected %.10f, got %.10f (error: %.10e)\n",
                       i, j, expected, actual, relError);
                return false;
            }
        }
    }
    return true;
}

void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -n <num>     Matrix size N (computes NxN * NxN) (default: 512)\n");
    printf("  -v           Enable validation\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

// ---------------------------------------------------------------------------
// Register-blocked, shared-memory tiled DGEMM kernel.
//   A: Mp x N (row-major), B: N x N (row-major), C: Mp x N (row-major)
// Each 256-thread block computes a 64x64 tile; every thread accumulates a
// 4x4 register tile. Tiles are staged through shared memory with padded
// leading dimensions; out-of-range elements are zero-filled / not stored,
// so arbitrary M and N are handled exactly.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(THREADS_X * THREADS_Y)
tiledDgemm(const double* __restrict__ A, const double* __restrict__ B,
           double* __restrict__ C, const int Mp, const int N) {
    __shared__ double As[TILE_K][TILE_M + 1];
    __shared__ double Bs[TILE_K][TILE_N + 1];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * THREADS_X + tx;
    const int blockRow = blockIdx.y * TILE_M;
    const int blockCol = blockIdx.x * TILE_N;
    const int row0 = blockRow + ty * REG_M;
    const int col0 = blockCol + tx * REG_N;

    double acc[REG_M][REG_N];
#pragma unroll
    for (int i = 0; i < REG_M; ++i)
#pragma unroll
        for (int j = 0; j < REG_N; ++j) acc[i][j] = 0.0;

    for (int k0 = 0; k0 < N; k0 += TILE_K) {
        // Stage A tile (TILE_M x TILE_K), coalesced along k.
#pragma unroll
        for (int idx = tid; idx < TILE_M * TILE_K; idx += THREADS_X * THREADS_Y) {
            const int r = idx / TILE_K;
            const int c = idx % TILE_K;
            const int gr = blockRow + r;
            As[c][r] = (gr < Mp && k0 + c < N)
                           ? A[static_cast<size_t>(gr) * N + (k0 + c)]
                           : 0.0;
        }
        // Stage B tile (TILE_K x TILE_N), coalesced along columns.
#pragma unroll
        for (int idx = tid; idx < TILE_K * TILE_N; idx += THREADS_X * THREADS_Y) {
            const int r = idx / TILE_N;
            const int c = idx % TILE_N;
            const int gk = k0 + r;
            const int gc = blockCol + c;
            Bs[r][c] = (gk < N && gc < N)
                           ? B[static_cast<size_t>(gk) * N + gc]
                           : 0.0;
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < TILE_K; ++kk) {
            double a[REG_M];
            double b[REG_N];
#pragma unroll
            for (int i = 0; i < REG_M; ++i) a[i] = As[kk][ty * REG_M + i];
#pragma unroll
            for (int j = 0; j < REG_N; ++j) b[j] = Bs[kk][tx * REG_N + j];
#pragma unroll
            for (int i = 0; i < REG_M; ++i)
#pragma unroll
                for (int j = 0; j < REG_N; ++j) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < REG_M; ++i) {
#pragma unroll
        for (int j = 0; j < REG_N; ++j) {
            const int r = row0 + i;
            const int c = col0 + j;
            if (r < Mp && c < N) C[static_cast<size_t>(r) * N + c] = acc[i][j];
        }
    }
}

// Pinned host buffer allocation (nullptr for zero elements).
double* pinAlloc(size_t elems) {
    if (elems == 0) return nullptr;
    double* p = nullptr;
    CUDA_CHECK(cudaHostAlloc(&p, elems * sizeof(double), cudaHostAllocDefault));
    return p;
}

// Device workspace, allocated and warmed up before the timed region so
// allocation / module-load costs are not charged to the computation.
struct GpuWorkspace {
    double* dA = nullptr;
    double* dB = nullptr;
    double* dC = nullptr;
    cudaStream_t streams[2] = {nullptr, nullptr};
    bool active = false;
};

GpuWorkspace makeWorkspace(size_t rows_local, size_t N) {
    GpuWorkspace ws;
    if (rows_local == 0 || N == 0) return ws;
    CUDA_CHECK(cudaMalloc(&ws.dA, rows_local * N * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&ws.dB, N * N * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&ws.dC, rows_local * N * sizeof(double)));
    CUDA_CHECK(cudaStreamCreateWithFlags(&ws.streams[0], cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&ws.streams[1], cudaStreamNonBlocking));
    // Warm-up launch: forces CUDA context / module load before timing.
    const dim3 block(THREADS_X, THREADS_Y);
    tiledDgemm<<<dim3(1, 1), block, 0, ws.streams[0]>>>(ws.dA, ws.dB, ws.dC, 1, 1);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(ws.streams[0]));
    ws.active = true;
    return ws;
}

void freeWorkspace(GpuWorkspace& ws) {
    if (!ws.active) return;
    CUDA_CHECK(cudaStreamDestroy(ws.streams[0]));
    CUDA_CHECK(cudaStreamDestroy(ws.streams[1]));
    CUDA_CHECK(cudaFree(ws.dA));
    CUDA_CHECK(cudaFree(ws.dB));
    CUDA_CHECK(cudaFree(ws.dC));
    ws.active = false;
}

// OpenMP-parallel zeroing: pre-touches pinned buffers before timing.
void parallelZero(double* dst, size_t count) {
    if (dst == nullptr || count == 0) return;
#pragma omp parallel for schedule(static) if (count > (1u << 20))
    for (long long i = 0; i < static_cast<long long>(count); ++i) dst[i] = 0.0;
}

// Compute C_local (rows_local x N) = A_local * B on this rank's GPU.
// A_local/B/C_local are pinned host buffers. Rows are processed in panels
// over two streams so panel transfers overlap panel compute.
void gpuCompute(const GpuWorkspace& ws, const double* A_local, const double* B,
                double* C_local, size_t rows_local, size_t N) {
    if (!ws.active || rows_local == 0 || N == 0) return;
    const int Ni = static_cast<int>(N);

    // B is needed in full by every panel: upload it once, up front.
    CUDA_CHECK(cudaMemcpy(ws.dB, B, N * N * sizeof(double),
                          cudaMemcpyHostToDevice));

    constexpr size_t PANEL_ROWS = 256;
    const dim3 block(THREADS_X, THREADS_Y);
    const dim3 grid_template((Ni + TILE_N - 1) / TILE_N, 1);

    for (size_t rowOff = 0, panel = 0; rowOff < rows_local;
         rowOff += PANEL_ROWS, ++panel) {
        const size_t cur = std::min(PANEL_ROWS, rows_local - rowOff);
        cudaStream_t st = ws.streams[panel % 2];
        const size_t off = rowOff * N;
        CUDA_CHECK(cudaMemcpyAsync(ws.dA + off, A_local + off,
                                   cur * N * sizeof(double),
                                   cudaMemcpyHostToDevice, st));
        dim3 grid = grid_template;
        grid.y = static_cast<unsigned>((cur + TILE_M - 1) / TILE_M);
        tiledDgemm<<<grid, block, 0, st>>>(ws.dA + off, ws.dB, ws.dC + off,
                                           static_cast<int>(cur), Ni);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(C_local + off, ws.dC + off,
                                   cur * N * sizeof(double),
                                   cudaMemcpyDeviceToHost, st));
    }

    CUDA_CHECK(cudaStreamSynchronize(ws.streams[0]));
    CUDA_CHECK(cudaStreamSynchronize(ws.streams[1]));
}

}  // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &g_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &g_size);
    const bool isRoot = (g_rank == 0);

    // Hybrid thread budget: share the node's cores evenly between MPI
    // ranks (unless the user set OMP_NUM_THREADS explicitly) so OpenMP
    // workers cannot oversubscribe/starve MPI progress threads.
    if (std::getenv("OMP_NUM_THREADS") == nullptr) {
        const int budget = std::max(1, omp_get_num_procs() / g_size);
        omp_set_num_threads(budget);
    }

    size_t N = 512;
    bool validate = false;
    bool printResults = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            N = static_cast<size_t>(std::atoi(argv[++i]));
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
    if (N == 0) {
        if (isRoot) printf("Matrix size must be positive.\n");
        MPI_Finalize();
        return 1;
    }

    // One GPU per MPI rank: node-local rank modulo the device count.
    int nodeRank = 0, nodeSize = 1;
    {
        MPI_Comm shared;
        MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, g_rank,
                            MPI_INFO_NULL, &shared);
        MPI_Comm_rank(shared, &nodeRank);
        MPI_Comm_size(shared, &nodeSize);
        MPI_Comm_free(&shared);
    }
    int devCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&devCount));
    if (devCount == 0) {
        std::fprintf(stderr, "Rank %d: no CUDA device available\n", g_rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    (void)nodeSize;
    CUDA_CHECK(cudaSetDevice(nodeRank % devCount));

    // Balanced row-block decomposition.
    const size_t rowsBase = N / static_cast<size_t>(g_size);
    const size_t rowsRem = N % static_cast<size_t>(g_size);
    const size_t rowsLocal =
        rowsBase + (static_cast<size_t>(g_rank) < rowsRem ? 1 : 0);

    std::vector<int> sendCounts(g_size), displs(g_size);
    {
        size_t running = 0;
        for (int r = 0; r < g_size; ++r) {
            const size_t rr = rowsBase +
                              (static_cast<size_t>(r) < rowsRem ? 1 : 0);
            sendCounts[r] = static_cast<int>(rr * N);
            displs[r] = static_cast<int>(running);
            running += rr * N;
        }
    }

    // Rank 0 builds the full matrices (in pinned memory, so every MPI
    // buffer in the distribution/gather is pinned) with OpenMP. Its pinned
    // B copy is the broadcast source for the GPU path.
    std::vector<double> A_full, B_full, C_full;  // root only, filled after timing if needed
    double *rootA = nullptr, *rootB = nullptr, *rootC = nullptr;
    double* pinnedB = nullptr;
    if (isRoot) {
        rootA = pinAlloc(N * N);
        rootB = pinAlloc(N * N);
        rootC = pinAlloc(N * N);
        pinnedB = rootB;
        printf("Matrix Multiplication Benchmark\n");
        printf("Matrix size: %zu x %zu\n", N, N);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing matrices...\n");
        initMatrix(rootA, N);
        initMatrix(rootB, N);
    } else {
        pinnedB = pinAlloc(N * N);
    }

    double* pinnedA = pinAlloc(rowsLocal * N);
    double* pinnedC = pinAlloc(rowsLocal * N);
    parallelZero(pinnedA, rowsLocal * N);
    parallelZero(pinnedC, rowsLocal * N);

    // Allocate device buffers and load the kernel before the timed region.
    GpuWorkspace ws = makeWorkspace(rowsLocal, N);

    if (isRoot) printf("Computing matrix multiplication...\n");

    // ---- Timed hybrid compute: MPI distribution + CUDA GEMM + gather ----
    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    // B to every rank (into pinned memory), then A row blocks to each rank.
    // With a single rank the distribution is degenerate, so a local
    // OpenMP copy replaces the self-collectives.
    if (g_size == 1) {
        parallelCopy(pinnedA, rootA, rowsLocal * N);
    } else {
        MPI_Bcast(pinnedB, static_cast<int>(N * N), MPI_DOUBLE, 0,
                  MPI_COMM_WORLD);
        MPI_Scatterv(isRoot ? rootA : nullptr, sendCounts.data(),
                     displs.data(), MPI_DOUBLE, pinnedA,
                     static_cast<int>(rowsLocal * N), MPI_DOUBLE, 0,
                     MPI_COMM_WORLD);
    }

    // Local row block on this rank's GPU.
    gpuCompute(ws, pinnedA, pinnedB, pinnedC, rowsLocal, N);

    // Gather C row blocks back to rank 0.
    if (g_size == 1) {
        parallelCopy(rootC, pinnedC, rowsLocal * N);
    } else {
        MPI_Gatherv(pinnedC, static_cast<int>(rowsLocal * N), MPI_DOUBLE,
                    isRoot ? rootC : nullptr, sendCounts.data(),
                    displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
    }

    auto end = std::chrono::high_resolution_clock::now();
    // -----------------------------------------------------------------------

    freeWorkspace(ws);
    if (pinnedA) CUDA_CHECK(cudaFreeHost(pinnedA));
    if (pinnedC) CUDA_CHECK(cudaFreeHost(pinnedC));
    if (!isRoot && pinnedB) CUDA_CHECK(cudaFreeHost(pinnedB));

    if (isRoot) {
        // Materialize host vectors for printing/validation (outside the
        // timed region, as in the original program).
        if (validate || printResults) {
            A_full.assign(N * N, 0.0);
            B_full.assign(N * N, 0.0);
            C_full.assign(N * N, 0.0);
            parallelCopy(A_full.data(), rootA, N * N);
            parallelCopy(B_full.data(), rootB, N * N);
            parallelCopy(C_full.data(), rootC, N * N);
        }
        if (rootA) CUDA_CHECK(cudaFreeHost(rootA));
        if (rootB) CUDA_CHECK(cudaFreeHost(rootB));
        if (rootC) CUDA_CHECK(cudaFreeHost(rootC));
        const double seconds =
            std::chrono::duration_cast<std::chrono::duration<double>>(
                end - start)
                .count();
        const long ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(end - start)
                .count();
        printf("Computation time: %ld ms\n", ms);

        double gflops = (seconds > 0.0)
                            ? (2.0 * static_cast<double>(N) * N * N) /
                                  seconds / 1e9
                            : 0.0;
        printf("Performance: %.3f GFLOPS\n", gflops);

        if (printResults) {
            print_results(C_full, "MatrixC");
        }

        int exitCode = 0;
        if (validate) {
            printf("Validating result...\n");
            const bool valid = validateResult(A_full, B_full, C_full, N);
            if (valid) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
                exitCode = 1;
            }
            MPI_Finalize();
            return exitCode;
        }
    }

    MPI_Finalize();
    return 0;
}
