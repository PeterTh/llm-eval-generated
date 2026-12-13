#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "../common/results_output.hpp"

// Generate pseudo-random values for matrix initialization
constexpr double getPseudoRndValue(const size_t N, const size_t i, const size_t j) noexcept {
    return (((i + 1) * (i + j + 1) * 1299709) % (N * N)) / static_cast<double>(N * N);
}

void initMatrix(std::vector<double>& mat, const size_t N) {
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            mat[i * N + j] = getPseudoRndValue(N, i, j);
        }
    }
}

// ---------------------------------------------------------------------------
// CUDA kernel: register-blocked, shared-memory tiled GEMM (double precision).
//
// Block tile 128x128, K-tile 16, 256 threads (16x16). Each thread computes an
// interleaved 8x8 microtile (rows tr, tr+16, ...; cols tc, tc+16, ...).
// Interleaving makes B-fragment reads from shared memory coalesced across a
// warp (consecutive columns) and A-fragment reads broadcast, avoiding the
// severe bank conflicts a contiguous 8x8 microtile would incur for doubles.
// 64 independent accumulators provide enough ILP to saturate the FP64 pipe
// at low occupancy, which is ideal on consumer GPUs where FP64 throughput
// (not memory bandwidth) is the bottleneck once tiles are reused.
// ---------------------------------------------------------------------------
namespace {

constexpr int BK = 16;
constexpr int PAD = 4;

// Templated on the block tile and the per-thread microtile. TR/TC are the
// thread-grid dimensions; rows/cols of a microtile are strided by TR/TC.
// Split-K: blockIdx.z selects the K chunk; partials go to separate slabs
// of C (stride outStride) for the reduction kernel to sum.
template <bool FULL, int BM, int BN, int TR, int TC, int TM, int TN>
__global__ void __launch_bounds__(TR * TC)
matmulKernel(const double* __restrict__ A, const double* __restrict__ B,
             double* __restrict__ C, int N, int rows, int kTilesPerSplit,
             size_t outStride) {
    constexpr int NTHREADS = TR * TC;
    __shared__ double As[BM][BK + PAD];
    __shared__ double Bs[BK][BN + PAD];

    const int tid = threadIdx.x;
    const int tr = tid / TC;
    const int tc = tid % TC;
    const int blockRow = blockIdx.y * BM;
    const int blockCol = blockIdx.x * BN;

    double acc[TM][TN];
#pragma unroll
    for (int m = 0; m < TM; ++m)
#pragma unroll
        for (int n = 0; n < TN; ++n) acc[m][n] = 0.0;

    const int kTiles = (N + BK - 1) / BK;
    const int ktBegin = blockIdx.z * kTilesPerSplit;
    int ktEnd = ktBegin + kTilesPerSplit;
    if (ktEnd > kTiles) ktEnd = kTiles;
    double* Csplit = C + static_cast<size_t>(blockIdx.z) * outStride;
    for (int kt = ktBegin; kt < ktEnd; ++kt) {
        const int k0 = kt * BK;
        // Load A tile [BM x BK].
#pragma unroll
        for (int i = 0; i < BM * BK / NTHREADS; ++i) {
            const int idx = tid + i * NTHREADS;
            const int r = idx / BK;
            const int c = idx % BK;
            double v = 0.0;
            if (FULL || (blockRow + r < rows && k0 + c < N))
                v = A[static_cast<size_t>(blockRow + r) * N + (k0 + c)];
            As[r][c] = v;
        }
        // Load B tile [BK x BN].
#pragma unroll
        for (int i = 0; i < BK * BN / NTHREADS; ++i) {
            const int idx = tid + i * NTHREADS;
            const int r = idx / BN;
            const int c = idx % BN;
            double v = 0.0;
            if (FULL || (k0 + r < N && blockCol + c < N))
                v = B[static_cast<size_t>(k0 + r) * N + (blockCol + c)];
            Bs[r][c] = v;
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            double aFrag[TM];
            double bFrag[TN];
#pragma unroll
            for (int m = 0; m < TM; ++m) aFrag[m] = As[tr + TR * m][kk];
#pragma unroll
            for (int n = 0; n < TN; ++n) bFrag[n] = Bs[kk][tc + TC * n];
#pragma unroll
            for (int m = 0; m < TM; ++m)
#pragma unroll
                for (int n = 0; n < TN; ++n) acc[m][n] += aFrag[m] * bFrag[n];
        }
        __syncthreads();
    }

#pragma unroll
    for (int m = 0; m < TM; ++m) {
#pragma unroll
        for (int n = 0; n < TN; ++n) {
            const int r = blockRow + tr + TR * m;
            const int c = blockCol + tc + TC * n;
            if (FULL || (r < rows && c < N))
                Csplit[static_cast<size_t>(r) * N + c] = acc[m][n];
        }
    }
}

template <int BM, int BN, int TR, int TC, int TM, int TN>
void launchKernel(const double* dA, const double* dB, double* dC, int N,
                  int rows, int splits, int kTilesPerSplit,
                  cudaStream_t stream) {
    const dim3 block(TR * TC);
    const dim3 grid(static_cast<unsigned>((N + BN - 1) / BN),
                    static_cast<unsigned>((rows + BM - 1) / BM),
                    static_cast<unsigned>(splits));
    const int kTiles = (N + BK - 1) / BK;
    const bool full = (N % BM == 0) && (rows % BM == 0) && (N % BN == 0) &&
                      (N % BK == 0) && (kTiles % kTilesPerSplit == 0);
    const size_t outStride = static_cast<size_t>(rows) * N;
    if (full) {
        matmulKernel<true, BM, BN, TR, TC, TM, TN><<<grid, block, 0, stream>>>(
            dA, dB, dC, N, rows, kTilesPerSplit, outStride);
    } else {
        matmulKernel<false, BM, BN, TR, TC, TM, TN><<<grid, block, 0, stream>>>(
            dA, dB, dC, N, rows, kTilesPerSplit, outStride);
    }
}

__global__ void reduceKernel(const double* __restrict__ P, double* __restrict__ C,
                             size_t total, int splits) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    double sum = 0.0;
    for (int s = 0; s < splits; ++s) sum += P[static_cast<size_t>(s) * total + idx];
    C[idx] = sum;
}

void checkCuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        printf("CUDA error (%s): %s\n", what, cudaGetErrorString(err));
        exit(1);
    }
}

struct DeviceWork {
    int device = 0;
    double* dA = nullptr;
    double* dB = nullptr;
    double* dC = nullptr;
    size_t row0 = 0;
    size_t rows = 0;
    cudaStream_t stream = nullptr;
};

struct Workspace {
    std::vector<DeviceWork> work;
    int smCount = 82;
    int splits = 1;
    int kTilesPerSplit = 0;
    double* dP = nullptr;  // split-K partials, splits slabs of NxN
    void* pinned[3] = {nullptr, nullptr, nullptr};
};

// Choose the split-K factor so total blocks (128-tiles x splits) reach
// roughly 4 blocks per SM, smoothing wave quantization for small N.
void computeSplits(const size_t N, const int smCount, Workspace& ws) {
    const size_t tilesPerRow = (N + 127) / 128;
    const size_t blocks = tilesPerRow * tilesPerRow;
    const int kTiles = static_cast<int>((N + BK - 1) / BK);
    int splits = 1;
    if (N >= 256) {
        const size_t target = 4 * static_cast<size_t>(smCount > 0 ? smCount : 82);
        splits = static_cast<int>((target + blocks - 1) / blocks);
        if (splits > 16) splits = 16;
        if (splits < 1) splits = 1;
    }
    int chunk = (kTiles + splits - 1) / splits;
    if (chunk < 1) chunk = 1;
    ws.splits = (kTiles + chunk - 1) / chunk;
    ws.kTilesPerSplit = chunk;
}

// Allocate device buffers on a single GPU. (Splitting rows over several
// GPUs was measured to be slower here: pageable async copies serialise
// the launches, B would need replication, and extra context creation
// costs seconds of wall time.)
Workspace initWorkspace(const size_t N, const std::vector<double>& A,
                        const std::vector<double>& B, std::vector<double>& C) {
    Workspace ws;
    if (N == 0) return ws;

    int devCount = 0;
    checkCuda(cudaGetDeviceCount(&devCount), "cudaGetDeviceCount");
    if (devCount <= 0) {
        printf("No CUDA devices available\n");
        exit(1);
    }
    checkCuda(cudaSetDevice(0), "cudaSetDevice");
    checkCuda(cudaDeviceGetAttribute(&ws.smCount,
                                     cudaDevAttrMultiProcessorCount, 0),
              "cudaDeviceGetAttribute");
    if (ws.smCount <= 0) ws.smCount = 82;

    DeviceWork w;
    w.device = 0;
    w.row0 = 0;
    w.rows = N;
    checkCuda(cudaStreamCreateWithFlags(&w.stream, cudaStreamNonBlocking),
              "cudaStreamCreate");
    checkCuda(cudaMalloc(&w.dB, N * N * sizeof(double)), "cudaMalloc B");
    checkCuda(cudaMalloc(&w.dA, N * N * sizeof(double)), "cudaMalloc A");
    checkCuda(cudaMalloc(&w.dC, N * N * sizeof(double)), "cudaMalloc C");
    // Pin host matrices so cudaMemcpyAsync transfers at full PCIe speed
    // without pageable staging synchronisation (which otherwise dominates
    // the timed region for small/medium N).
    ws.pinned[0] = const_cast<double*>(A.data());
    ws.pinned[1] = const_cast<double*>(B.data());
    ws.pinned[2] = C.data();
    for (int i = 0; i < 3; ++i) {
        if (ws.pinned[i])
            checkCuda(cudaHostRegister(ws.pinned[i], N * N * sizeof(double),
                                       cudaHostRegisterDefault),
                      "cudaHostRegister");
    }
    computeSplits(N, ws.smCount, ws);
    if (ws.splits > 1) {
        checkCuda(cudaMalloc(&ws.dP,
                             static_cast<size_t>(ws.splits) * N * N * sizeof(double)),
                  "cudaMalloc P");
    }
    ws.work.push_back(w);
    return ws;
}

void freeWorkspace(Workspace& ws) {
    for (auto& w : ws.work) {
        checkCuda(cudaSetDevice(w.device), "cudaSetDevice");
        cudaFree(w.dA);
        cudaFree(w.dB);
        cudaFree(w.dC);
        cudaStreamDestroy(w.stream);
    }
    cudaFree(ws.dP);
    ws.dP = nullptr;
    for (int i = 0; i < 3; ++i) {
        if (ws.pinned[i]) cudaHostUnregister(ws.pinned[i]);
        ws.pinned[i] = nullptr;
    }
    ws.work.clear();
}

void matrixMultiplyCUDA(Workspace& ws, const std::vector<double>& A,
                        const std::vector<double>& B, std::vector<double>& C,
                        const size_t N) {
    if (N == 0) return;
    const int nInt = static_cast<int>(N);
    const size_t bytesB = N * N * sizeof(double);

    for (auto& w : ws.work) {
        checkCuda(cudaSetDevice(w.device), "cudaSetDevice");
        const size_t bytesA = w.rows * N * sizeof(double);
        checkCuda(cudaMemcpyAsync(w.dA, A.data() + w.row0 * N, bytesA,
                                  cudaMemcpyHostToDevice, w.stream),
                  "cudaMemcpyAsync A");
        checkCuda(cudaMemcpyAsync(w.dB, B.data(), bytesB,
                                  cudaMemcpyHostToDevice, w.stream),
                  "cudaMemcpyAsync B");

        // 128x128 tile with split-K sized in initWorkspace so the grid
        // fills the SMs even for small N (e.g. only 16 blocks at N=512
        // on an 82-SM GPU without splitting the K dimension).
        const int rowsInt = static_cast<int>(w.rows);
        if (ws.splits > 1) {
            launchKernel<128, 128, 16, 16, 8, 8>(w.dA, w.dB, ws.dP, nInt, rowsInt,
                                                 ws.splits, ws.kTilesPerSplit, w.stream);
            checkCuda(cudaGetLastError(), "kernel launch");
            const size_t total = N * N;
            const unsigned redBlocks =
                static_cast<unsigned>((total + 255) / 256);
            reduceKernel<<<redBlocks, 256, 0, w.stream>>>(
                ws.dP, w.dC, total, ws.splits);
        } else {
            launchKernel<128, 128, 16, 16, 8, 8>(w.dA, w.dB, w.dC, nInt, rowsInt,
                                                 1, ws.kTilesPerSplit, w.stream);
        }
        checkCuda(cudaGetLastError(), "kernel launch");

        checkCuda(cudaMemcpyAsync(C.data() + w.row0 * N, w.dC, bytesA,
                                  cudaMemcpyDeviceToHost, w.stream),
                  "cudaMemcpyAsync C");
    }
    for (auto& w : ws.work) {
        checkCuda(cudaSetDevice(w.device), "cudaSetDevice");
        checkCuda(cudaStreamSynchronize(w.stream), "cudaStreamSynchronize");
    }
}

}  // namespace

// Simple validation: compute a single element and compare
bool validateResult(const std::vector<double>& A, const std::vector<double>& B,
                   const std::vector<double>& C, const size_t N) {
    if (N == 0) return true;
    // Check a few random positions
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
            const double relError = std::abs((actual - expected) / (expected + 1e-10));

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

int main(int argc, char** argv) {
    size_t N = 512;
    bool validate = false;
    bool printResults = false;

    // Parse command line arguments
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            N = atoi(argv[++i]);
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

    printf("Matrix Multiplication Benchmark\n");
    printf("Matrix size: %zu x %zu\n", N, N);
    printf("Validation: %s\n", validate ? "enabled" : "disabled");

    // Allocate matrices
    std::vector<double> A(N * N);
    std::vector<double> B(N * N);
    std::vector<double> C(N * N);

    // Initialize matrices
    printf("Initializing matrices...\n");
    initMatrix(A, N);
    initMatrix(B, N);

    // Allocate CUDA device buffers and initialise contexts before timing
    // (analogous to the host allocations above, which are also untimed).
    Workspace ws = initWorkspace(N, A, B, C);

    // Perform matrix multiplication
    printf("Computing matrix multiplication...\n");
    auto start = std::chrono::high_resolution_clock::now();

    matrixMultiplyCUDA(ws, A, B, C, N);

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    const double seconds =
        std::chrono::duration_cast<std::chrono::duration<double>>(end - start).count();

    printf("Computation time: %ld ms\n", duration.count());

    // Calculate GFLOPS
    double gflops = (seconds > 0.0) ? (2.0 * N * N * N) / seconds / 1e9 : 0.0;
    printf("Performance: %.3f GFLOPS\n", gflops);

    freeWorkspace(ws);

    // Print results for external validation
    if (printResults) {
        print_results(C, "MatrixC");
    }

    // Validation
    if (validate) {
        printf("Validating result...\n");
        bool valid = validateResult(A, B, C, N);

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
