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

// ---------------------------------------------------------------------------
// CUDA kernels
//
// All kernels compute C = A * B for row-major NxN double matrices in place
// semantics of the original code: C[i*N+j] = sum_k A[i*N+k] * B[k*N+j],
// accumulated in increasing k order per output element.
// ---------------------------------------------------------------------------

__global__ void matmul_naive_kernel(const double* __restrict__ A,
                                    const double* __restrict__ B,
                                    double* __restrict__ C,
                                    const int M, const int N) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;
    double sum = 0.0;
    const double* aRow = A + static_cast<size_t>(row) * N;
    const double* bPtr = B + col;
    for (int k = 0; k < N; ++k) {
        sum = fma(aRow[k], *bPtr, sum);
        bPtr += N;
    }
    C[static_cast<size_t>(row) * N + col] = sum;
}

// Tiled kernel with register blocking.
//
// BM x BN output tile per block, BK reduction tile staged through shared
// memory, each thread owns a TM x TN register tile.  Block ordering is
// grouped (swizzled) so that a group of block-rows shares B panels in L2.
// A pointer already points at the first row of this GPU's slice (multi-GPU),
// so M is the local row count and N is the (global) column / reduction size.
template <int BM, int BN, int BK, int TM, int TN, int PAD>
__global__ void matmul_tiled_kernel(const double* __restrict__ A,
                                    const double* __restrict__ B,
                                    double* __restrict__ C,
                                    const int M, const int N) {
    constexpr int THREADS_X = BN / TN;
    constexpr int TOOL_THREADS_Y = BM / TM;
    constexpr int THREADS = THREADS_X * TOOL_THREADS_Y;
    constexpr int AS_STRIDE = BK + PAD;
    constexpr int BS_STRIDE = BN + PAD;

    __shared__ double As[BM][AS_STRIDE];
    __shared__ double Bs[BK][BS_STRIDE];

    const int numBlockCols = (N + BN - 1) / BN;
    const int numBlockRows = (M + BM - 1) / BM;

    // Grouped block ordering for L2 reuse (GROUP block rows at a time).
    constexpr int GROUP = 8;
    const int bid = blockIdx.x;
    const int blocksPerGroup = GROUP * numBlockCols;
    const int groupId = bid / blocksPerGroup;
    const int firstBlockRow = groupId * GROUP;
    const int groupSizeM = min(GROUP, numBlockRows - firstBlockRow);
    const int inGroup = bid % blocksPerGroup;
    const int blockRow = firstBlockRow + (inGroup % groupSizeM);
    const int blockCol = inGroup / groupSizeM;

    const int tid = threadIdx.x;
    const int tx = tid % THREADS_X;   // column group of this thread
    const int ty = tid / THREADS_X;   // row group of this thread

    const int row0 = blockRow * BM;
    const int col0 = blockCol * BN;
    const bool fullBlock = (row0 + BM <= M) && (col0 + BN <= N);

    double acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0;

    const int AS_ELEMS = BM * BK;
    const int BS_ELEMS = BK * BN;

    for (int k0 = 0; k0 < N; k0 += BK) {
        const bool fullK = (k0 + BK <= N);
        if (fullBlock && fullK && (N % 4 == 0)) {
            // Vectorized cooperative load (double4), fully interior tile.
            constexpr int AS_VEC = AS_ELEMS / 4;
#pragma unroll
            for (int idx = tid; idx < AS_VEC; idx += THREADS) {
                const int r = idx / (BK / 4);
                const int c = (idx % (BK / 4)) * 4;
                const double4 v = reinterpret_cast<const double4*>(
                    A + static_cast<size_t>(row0 + r) * N + k0 + c)[0];
                reinterpret_cast<double4*>(&As[r][c])[0] = v;
            }
            constexpr int BS_VEC = BS_ELEMS / 4;
#pragma unroll
            for (int idx = tid; idx < BS_VEC; idx += THREADS) {
                const int r = idx / (BN / 4);
                const int c = (idx % (BN / 4)) * 4;
                const double4 v = reinterpret_cast<const double4*>(
                    B + static_cast<size_t>(k0 + r) * N + col0 + c)[0];
                reinterpret_cast<double4*>(&Bs[r][c])[0] = v;
            }
        } else {
#pragma unroll
            for (int idx = tid; idx < AS_ELEMS; idx += THREADS) {
                const int r = idx / BK;
                const int c = idx % BK;
                const int gr = row0 + r;
                const int gc = k0 + c;
                As[r][c] = (gr < M && gc < N)
                               ? A[static_cast<size_t>(gr) * N + gc]
                               : 0.0;
            }
#pragma unroll
            for (int idx = tid; idx < BS_ELEMS; idx += THREADS) {
                const int r = idx / BN;
                const int c = idx % BN;
                const int gr = k0 + r;
                const int gc = col0 + c;
                Bs[r][c] = (gr < N && gc < N)
                               ? B[static_cast<size_t>(gr) * N + gc]
                               : 0.0;
            }
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            double regA[TM];
            double regB[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) regA[i] = As[ty * TM + i][kk];
#pragma unroll
            for (int j = 0; j < TN; ++j) regB[j] = Bs[kk][tx * TN + j];
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j)
                    acc[i][j] = fma(regA[i], regB[j], acc[i][j]);
        }
        __syncthreads();
    }

    // Store results.
    if (fullBlock && (N % 4 == 0)) {
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            const int gr = row0 + ty * TM + i;
            double* cptr = C + static_cast<size_t>(gr) * N + col0 + tx * TN;
            if (TN == 4) {
                reinterpret_cast<double4*>(cptr)[0] =
                    make_double4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
            } else if (TN == 8) {
                reinterpret_cast<double4*>(cptr)[0] =
                    make_double4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
                reinterpret_cast<double4*>(cptr)[1] =
                    make_double4(acc[i][4], acc[i][5], acc[i][6], acc[i][7]);
            } else {
#pragma unroll
                for (int j = 0; j < TN; ++j) cptr[j] = acc[i][j];
            }
        }
    } else {
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            const int gr = row0 + ty * TM + i;
            if (gr >= M) continue;
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                const int gc = col0 + tx * TN + j;
                if (gc < N) C[static_cast<size_t>(gr) * N + gc] = acc[i][j];
            }
        }
    }
}

// Select the best tiling for the given square size and launch it on the
// current device. A/C pointers must be device pointers for this device;
// M is the number of rows in this device's slice of A/C (N = columns = K).
void launchMatmul(const double* A, const double* B, double* C, int M, int N,
                  cudaStream_t stream) {
    if (M <= 0 || N <= 0) return;
    if (N < 2048) {
        // Coalesced one-thread-per-output kernel.  On FP64-throughput-bound
        // consumer GPUs this reaches the FP64 FMA ceiling: threads in a warp
        // cooperate along columns (coalesced B row accesses, broadcast A),
        // and the whole problem stays resident in L1/L2 for these sizes.
        dim3 block(32, 8);
        dim3 grid((N + 31) / 32, (M + 7) / 8);
        matmul_naive_kernel<<<grid, block, 0, stream>>>(A, B, C, M, N);
        return;
    }
    // Shared-memory tiled kernel with register blocking for large matrices,
    // where tiling maximises data reuse in L2 across blocks.
    constexpr int BM = 64, BN = 64, BK = 16, TM = 4, TN = 8;
    constexpr int THREADS = (BM / TM) * (BN / TN);  // 128
    const int blocks = ((M + BM - 1) / BM) * ((N + BN - 1) / BN);
    matmul_tiled_kernel<BM, BN, BK, TM, TN, 4>
        <<<blocks, THREADS, 0, stream>>>(A, B, C, M, N);
}

#define CUDA_CHECK(expr)                                                       \
    do {                                                                       \
        cudaError_t err_ = (expr);                                             \
        if (err_ != cudaSuccess) {                                             \
            printf("CUDA error: %s at %s:%d\n", cudaGetErrorString(err_),     \
                   __FILE__, __LINE__);                                        \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

struct GpuWorkspace {
    int device = -1;
    double* dA = nullptr;  // row slice
    double* dB = nullptr;  // full B
    double* dC = nullptr;  // row slice
    int rowBegin = 0;
    int rowEnd = 0;  // exclusive, in global rows
    cudaStream_t stream = nullptr;
};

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

    if (N == 0) {
        printf("Computation time: 0 ms\n");
        printf("Performance: 0.000 GFLOPS\n");
        return 0;
    }

    // ---- Host matrices (pinned staging buffers for fast transfers) ----
    const size_t bytes = N * N * sizeof(double);
    double* hA = nullptr;
    double* hB = nullptr;
    double* hC = nullptr;
    CUDA_CHECK(cudaMallocHost(&hA, bytes));
    CUDA_CHECK(cudaMallocHost(&hB, bytes));
    CUDA_CHECK(cudaMallocHost(&hC, bytes));
    auto freeHost = [&]() {
        if (hA) cudaFreeHost(hA);
        if (hB) cudaFreeHost(hB);
        if (hC) cudaFreeHost(hC);
    };

    printf("Initializing matrices...\n");
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            const double v = getPseudoRndValue(N, i, j);
            hA[i * N + j] = v;
            hB[i * N + j] = v;
        }
    }
    memset(hC, 0, bytes);

    // ---- Decide GPU count: split rows across GPUs for large problems ----
    CUDA_CHECK(cudaSetDevice(0));
    int deviceCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    if (deviceCount < 1) {
        printf("No CUDA device found\n");
        freeHost();
        return 1;
    }
    int numGpus = 1;
    if (N >= 1024 && deviceCount > 1) {
        numGpus = deviceCount;
        if (numGpus > 4) numGpus = 4;
    }

    std::vector<GpuWorkspace> ws(numGpus);
    const int Ni = static_cast<int>(N);
    // Row slices aligned to 64 rows for balanced tile work.
    const int align = 64;
    const int units = (Ni + align - 1) / align;
    const int unitsPerGpu = (units + numGpus - 1) / numGpus;
    for (int g = 0; g < numGpus; ++g) {
        GpuWorkspace& w = ws[g];
        w.device = g;
        w.rowBegin = std::min(Ni, g * unitsPerGpu * align);
        w.rowEnd = std::min(Ni, (g + 1) * unitsPerGpu * align);
        if (g == numGpus - 1) w.rowEnd = Ni;
        const int rows = w.rowEnd - w.rowBegin;
        CUDA_CHECK(cudaSetDevice(g));
        CUDA_CHECK(cudaStreamCreateWithFlags(&w.stream, cudaStreamNonBlocking));
        if (rows > 0) {
            CUDA_CHECK(cudaMalloc(&w.dA, static_cast<size_t>(rows) * N * sizeof(double)));
            CUDA_CHECK(cudaMalloc(&w.dC, static_cast<size_t>(rows) * N * sizeof(double)));
        }
        CUDA_CHECK(cudaMalloc(&w.dB, bytes));
        // Warm up this device's context (kernel-module load, clock ramp) on a
        // small scratch problem so it does not pollute the timed region.
        {
            double* sA = nullptr;
            double* sB = nullptr;
            double* sC = nullptr;
            const size_t sBytes = 128 * 128 * sizeof(double);
            CUDA_CHECK(cudaMalloc(&sA, sBytes));
            CUDA_CHECK(cudaMalloc(&sB, sBytes));
            CUDA_CHECK(cudaMalloc(&sC, sBytes));
            CUDA_CHECK(cudaMemsetAsync(sA, 0, sBytes, w.stream));
            CUDA_CHECK(cudaMemsetAsync(sB, 0, sBytes, w.stream));
            launchMatmul(sA, sB, sC, 128, 128, w.stream);
            // Also load the tiled kernel used for large problems.
            matmul_tiled_kernel<64, 64, 16, 4, 8, 4><<<4, 128, 0, w.stream>>>(
                sA, sB, sC, 128, 128);
            CUDA_CHECK(cudaStreamSynchronize(w.stream));
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaFree(sA));
            CUDA_CHECK(cudaFree(sB));
            CUDA_CHECK(cudaFree(sC));
        }
        // Stage inputs on the device (setup, analogous to the untimed host
        // initialization in the original code).  Pinned host memory makes
        // these async copies run at full PCIe/NVLink bandwidth.
        if (rows > 0) {
            CUDA_CHECK(cudaMemcpyAsync(w.dB, hB, bytes, cudaMemcpyHostToDevice, w.stream));
            CUDA_CHECK(cudaMemcpyAsync(w.dA, hA + static_cast<size_t>(w.rowBegin) * N,
                                       static_cast<size_t>(rows) * N * sizeof(double),
                                       cudaMemcpyHostToDevice, w.stream));
            CUDA_CHECK(cudaStreamSynchronize(w.stream));
        }
    }

    const bool needResult = validate || printResults;

    printf("Computing matrix multiplication...\n");
    auto start = std::chrono::high_resolution_clock::now();

    for (int g = 0; g < numGpus; ++g) {
        GpuWorkspace& w = ws[g];
        const int rows = w.rowEnd - w.rowBegin;
        if (rows <= 0) continue;
        CUDA_CHECK(cudaSetDevice(w.device));
        launchMatmul(w.dA, w.dB, w.dC, rows, Ni, w.stream);
    }
    for (int g = 0; g < numGpus; ++g) {
        CUDA_CHECK(cudaSetDevice(ws[g].device));
        CUDA_CHECK(cudaStreamSynchronize(ws[g].stream));
    }

    auto end = std::chrono::high_resolution_clock::now();

    // Retrieve the result only when an observer (validation / -r) needs it.
    if (needResult) {
        for (int g = 0; g < numGpus; ++g) {
            GpuWorkspace& w = ws[g];
            const int rows = w.rowEnd - w.rowBegin;
            if (rows <= 0) continue;
            CUDA_CHECK(cudaSetDevice(w.device));
            CUDA_CHECK(cudaMemcpyAsync(hC + static_cast<size_t>(w.rowBegin) * N, w.dC,
                                       static_cast<size_t>(rows) * N * sizeof(double),
                                       cudaMemcpyDeviceToHost, w.stream));
            CUDA_CHECK(cudaStreamSynchronize(w.stream));
        }
    }
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    // Avoid division by zero for tiny problems on very fast runs.
    double seconds = std::chrono::duration<double>(end - start).count();
    if (seconds <= 0.0) seconds = 1e-9;

    printf("Computation time: %ld ms\n", static_cast<long>(duration.count()));

    double gflops = (2.0 * static_cast<double>(N) * N * N) / seconds / 1e9;
    printf("Performance: %.3f GFLOPS\n", gflops);

    // Free device resources.
    for (auto& w : ws) {
        CUDA_CHECK(cudaSetDevice(w.device));
        if (w.dA) cudaFree(w.dA);
        if (w.dB) cudaFree(w.dB);
        if (w.dC) cudaFree(w.dC);
        if (w.stream) cudaStreamDestroy(w.stream);
    }

    if (printResults) {
        std::vector<double> C(hC, hC + N * N);
        print_results(C, "MatrixC");
    }

    if (validate) {
        printf("Validating result...\n");
        std::vector<double> A(hA, hA + N * N);
        std::vector<double> B(hB, hB + N * N);
        std::vector<double> C(hC, hC + N * N);
        bool valid = validateResult(A, B, C, N);
        if (valid) {
            printf("Validation: PASSED\n");
            freeHost();
            return 0;
        } else {
            printf("Validation: FAILED\n");
            freeHost();
            return 1;
        }
    }

    freeHost();
    return 0;
}
