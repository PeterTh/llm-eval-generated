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
// CUDA matrix multiplication.
//
// Double precision is preserved and each output element is accumulated
// sequentially over k (no split-K / tree reduction), so the summation order
// for every element matches the original serial code.
//
// The kernel uses 2D shared-memory tiling (A tile and transposed B tile,
// padded by one element to reduce bank conflicts), register blocking
// (each thread owns a TM x TN sub-tile, with the sub-tile elements
// interleaved across threads to make shared-memory fragment accesses
// conflict-free), and coalesced global tile loads.  Several tile
// configurations are instantiated and selected from N so that there are
// enough thread blocks to occupy the GPU both for small and large N.
// ---------------------------------------------------------------------------

#define CUDA_CHECK(expr)                                                          \
    do {                                                                          \
        cudaError_t err_ = (expr);                                                \
        if (err_ != cudaSuccess) {                                                \
            printf("CUDA error %s at %s:%d: %s\n", #expr, __FILE__, __LINE__,     \
                   cudaGetErrorString(err_));                                     \
            std::exit(1);                                                         \
        }                                                                         \
    } while (0)

template <int BM, int BN, int BK, int TM, int TN>
__global__ void __launch_bounds__((BM / TM) * (BN / TN))
matmulKernel(const double* __restrict__ A, const double* __restrict__ B,
             double* __restrict__ C, const int N) {
    constexpr int THREADS_X = BN / TN;  // threads along columns
    constexpr int THREADS_Y = BM / TM;  // threads along rows
    constexpr int STRIDE = BK + 1;      // padded shared-memory stride

    __shared__ double As[BM * STRIDE];
    __shared__ double Bs[BN * STRIDE];  // transposed: Bs[col * STRIDE + k]

    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid % THREADS_X;
    const int ty = tid / THREADS_X;

    const int rowTile = static_cast<int>(blockIdx.y) * BM;
    const int colTile = static_cast<int>(blockIdx.x) * BN;

    double accum[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) accum[i][j] = 0.0;

    for (int kTile = 0; kTile < N; kTile += BK) {
        // Load A tile BM x BK into shared memory (zero-filled out of bounds).
#pragma unroll 4
        for (int idx = tid; idx < BM * BK; idx += (THREADS_X * THREADS_Y)) {
            const int r = idx / BK;
            const int c = idx % BK;
            const int gr = rowTile + r;
            const int gc = kTile + c;
            As[r * STRIDE + c] = (gr < N && gc < N) ? A[gr * N + gc] : 0.0;
        }
        // Load B tile BK x BN, stored transposed.
#pragma unroll 4
        for (int idx = tid; idx < BN * BK; idx += (THREADS_X * THREADS_Y)) {
            const int r = idx / BN;
            const int c = idx % BN;
            const int gr = kTile + r;
            const int gc = colTile + c;
            Bs[c * STRIDE + r] = (gr < N && gc < N) ? B[gr * N + gc] : 0.0;
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            double aFrag[TM];
            double bFrag[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) aFrag[i] = As[(ty + i * THREADS_Y) * STRIDE + kk];
#pragma unroll
            for (int j = 0; j < TN; ++j) bFrag[j] = Bs[(tx + j * THREADS_X) * STRIDE + kk];
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) accum[i][j] += aFrag[i] * bFrag[j];
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int gr = rowTile + ty + i * THREADS_Y;
        if (gr >= N) continue;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int gc = colTile + tx + j * THREADS_X;
            if (gc < N) C[gr * N + gc] = accum[i][j];
        }
    }
}

enum class KernelCfg { k64x64_4x4, k32x64_2x2, k32x32_2x2 };

// Tile sizes are chosen so that even moderate N launches enough thread
// blocks to fill the GPU, while large N uses the bigger tile.
KernelCfg selectConfig(const size_t N) {
    if (N >= 512) return KernelCfg::k64x64_4x4;
    if (N >= 193) return KernelCfg::k32x64_2x2;
    return KernelCfg::k32x32_2x2;
}

template <int BM, int BN, int BK, int TM, int TN>
void launchTiled(const double* dA, const double* dB, double* dC, const int N) {
    constexpr int threads = (BM / TM) * (BN / TN);
    dim3 block(threads);
    dim3 grid((N + BN - 1) / BN, (N + BM - 1) / BM);
    matmulKernel<BM, BN, BK, TM, TN><<<grid, block>>>(dA, dB, dC, N);
}

void launchMatmul(const double* dA, const double* dB, double* dC, const int N,
                  const KernelCfg cfg) {
    switch (cfg) {
        case KernelCfg::k64x64_4x4: launchTiled<64, 64, 16, 4, 4>(dA, dB, dC, N); break;
        case KernelCfg::k32x64_2x2: launchTiled<32, 64, 16, 2, 2>(dA, dB, dC, N); break;
        case KernelCfg::k32x32_2x2: launchTiled<32, 32, 16, 2, 2>(dA, dB, dC, N); break;
    }
}

// Device buffers, allocated once and reused.
static double* g_dA = nullptr;
static double* g_dB = nullptr;
static double* g_dC = nullptr;
static size_t g_capacity = 0;  // elements per buffer
static bool g_hostPinned = false;

void ensureBuffers(const size_t elems) {
    if (elems <= g_capacity) return;
    CUDA_CHECK(cudaFree(g_dA));
    CUDA_CHECK(cudaFree(g_dB));
    CUDA_CHECK(cudaFree(g_dC));
    CUDA_CHECK(cudaMalloc(&g_dA, elems * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&g_dB, elems * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&g_dC, elems * sizeof(double)));
    g_capacity = elems;
}

// One-time CUDA setup (device context, buffer allocation, pinned host
// memory, kernel-module warmup on a tiny problem).  Kept outside the
// timed region, mirroring how the serial code excludes initialization.
void prepareCuda(std::vector<double>& A, std::vector<double>& B,
                 std::vector<double>& C, const size_t N) {
    if (N == 0) return;
    int devCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&devCount));
    if (devCount < 1) {
        printf("No CUDA device available\n");
        std::exit(1);
    }
    CUDA_CHECK(cudaSetDevice(0));
    ensureBuffers(N * N);
    if (!g_hostPinned) {
        const size_t bytes = N * N * sizeof(double);
        CUDA_CHECK(cudaHostRegister(A.data(), bytes, cudaHostRegisterDefault));
        CUDA_CHECK(cudaHostRegister(B.data(), bytes, cudaHostRegisterDefault));
        CUDA_CHECK(cudaHostRegister(C.data(), bytes, cudaHostRegisterDefault));
        g_hostPinned = true;
    }
    const int warmN = static_cast<int>(N < 32 ? N : 32);
    launchMatmul(g_dA, g_dB, g_dC, warmN, selectConfig(N));
    CUDA_CHECK(cudaDeviceSynchronize());
}

void matrixMultiply(const std::vector<double>& A, const std::vector<double>& B,
                    std::vector<double>& C, const size_t N) {
    if (N == 0) return;
    const size_t bytes = N * N * sizeof(double);
    const int n = static_cast<int>(N);
    CUDA_CHECK(cudaMemcpyAsync(g_dA, A.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpyAsync(g_dB, B.data(), bytes, cudaMemcpyHostToDevice));
    launchMatmul(g_dA, g_dB, g_dC, n, selectConfig(N));
    CUDA_CHECK(cudaMemcpyAsync(C.data(), g_dC, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());
}

// Simple validation: compute a single element and compare
bool validateResult(const std::vector<double>& A, const std::vector<double>& B,
                   const std::vector<double>& C, const size_t N) {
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

    // One-time CUDA setup, outside the timed region.
    prepareCuda(A, B, C, N);

    // Perform matrix multiplication
    printf("Computing matrix multiplication...\n");
    auto start = std::chrono::high_resolution_clock::now();

    matrixMultiply(A, B, C, N);

    auto end = std::chrono::high_resolution_clock::now();
    const double durationMs =
        std::chrono::duration<double, std::milli>(end - start).count();

    printf("Computation time: %.3f ms\n", durationMs);

    // Calculate GFLOPS
    double gflops = (2.0 * N * N * N) / (durationMs / 1000.0) / 1e9;
    printf("Performance: %.3f GFLOPS\n", gflops);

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
