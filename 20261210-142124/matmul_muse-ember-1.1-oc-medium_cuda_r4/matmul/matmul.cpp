#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "../common/results_output.hpp"

#define CUDA_CHECK(expr)                                                        \
    do {                                                                        \
        cudaError_t err_ = (expr);                                              \
        if (err_ != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                         \
                    cudaGetErrorString(err_), __FILE__, __LINE__);              \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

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
// CUDA kernel: register-blocked, shared-memory tiled FP64 GEMM.
//
// C (NxN) = A (NxN) * B (NxN), double precision throughout (same semantics
// as the serial version: every output element accumulates sum_k A[i,k]*B[k,j]
// in increasing k order, using FMA).
//
// Blocking:
//   Block tile   BM x BN, stepped over k in BK-wide tiles held in shared
//                memory so each global element is reused across a whole
//                block tile.
//   Thread tile  TM x TN accumulators held in registers; the BK loop loads
//                TM A-values and TN B-values once and forms TM*TN FMAs,
//                giving high instruction-level parallelism which is
//                important for FP64 latency hiding.
//   Padding on the shared-memory rows reduces bank conflicts.
// Handles arbitrary N (edge tiles are zero-filled / bounds-checked on store).
// ---------------------------------------------------------------------------

namespace {

constexpr int BM = 64;
constexpr int BN = 64;
constexpr int BK = 16;
constexpr int TM = 4;
constexpr int TN = 4;
constexpr int PAD = 4;                       // doubles of row padding
constexpr int THREADS_X = BN / TN;           // 16
constexpr int THREADS_Y = BM / TM;           // 16
constexpr int NUM_THREADS = THREADS_X * THREADS_Y;  // 256

__global__ void __launch_bounds__(NUM_THREADS)
matmulKernel(const double* __restrict__ A,
             const double* __restrict__ B,
             double* __restrict__ C,
             const int N)
{
    __shared__ double As[BM][BK + PAD];
    __shared__ double Bs[BK][BN + PAD];

    const int blockRow = blockIdx.y * BM;
    const int blockCol = blockIdx.x * BN;
    const int threadRow = threadIdx.y * TM;
    const int threadCol = threadIdx.x * TN;
    const int tid = threadIdx.y * blockDim.y + threadIdx.x;

    double acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j)
            acc[i][j] = 0.0;

    for (int k0 = 0; k0 < N; k0 += BK) {
        // Load A tile (BM x BK) into shared memory.
#pragma unroll
        for (int idx = tid; idx < BM * BK; idx += NUM_THREADS) {
            const int r = idx / BK;
            const int c = idx % BK;
            const int gr = blockRow + r;
            const int gc = k0 + c;
            As[r][c] = (gr < N && gc < N)
                           ? A[static_cast<size_t>(gr) * N + gc]
                           : 0.0;
        }
        // Load B tile (BK x BN) into shared memory.
#pragma unroll
        for (int idx = tid; idx < BK * BN; idx += NUM_THREADS) {
            const int r = idx / BN;
            const int c = idx % BN;
            const int gr = k0 + r;
            const int gc = blockCol + c;
            Bs[r][c] = (gr < N && gc < N)
                           ? B[static_cast<size_t>(gr) * N + gc]
                           : 0.0;
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            double aReg[TM];
            double bReg[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) aReg[i] = As[threadRow + i][kk];
#pragma unroll
            for (int j = 0; j < TN; ++j) bReg[j] = Bs[kk][threadCol + j];
#pragma unroll
            for (int i = 0; i < TM; ++i) {
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    acc[i][j] = fma(aReg[i], bReg[j], acc[i][j]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int gr = blockRow + threadRow + i;
        if (gr >= N) continue;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int gc = blockCol + threadCol + j;
            if (gc < N) {
                C[static_cast<size_t>(gr) * N + gc] = acc[i][j];
            }
        }
    }
}

__global__ void warmupKernel(double* x) {
    if (threadIdx.x == 0 && blockIdx.x == 0) x[0] += 1.0;
}

// Initialize CUDA context / load kernel module outside the timed region.
void ensureCudaInitialized() {
    CUDA_CHECK(cudaSetDevice(0));
    double* tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&tmp, sizeof(double)));
    warmupKernel<<<1, 32>>>(tmp);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(tmp));
}

}  // namespace

void matrixMultiply(const std::vector<double>& A, const std::vector<double>& B,
                    std::vector<double>& C, const size_t N) {
    if (N == 0) return;

    const size_t bytes = N * N * sizeof(double);
    const int n = static_cast<int>(N);

    double* dA = nullptr;
    double* dB = nullptr;
    double* dC = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, bytes));
    CUDA_CHECK(cudaMalloc(&dB, bytes));
    CUDA_CHECK(cudaMalloc(&dC, bytes));

    CUDA_CHECK(cudaMemcpy(dA, A.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, B.data(), bytes, cudaMemcpyHostToDevice));

    const dim3 blockDim(THREADS_X, THREADS_Y);
    const dim3 gridDim((n + BN - 1) / BN, (n + BM - 1) / BM);
    matmulKernel<<<gridDim, blockDim>>>(dA, dB, dC, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(C.data(), dC, bytes, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));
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

    ensureCudaInitialized();

    // Perform matrix multiplication
    printf("Computing matrix multiplication...\n");
    auto start = std::chrono::high_resolution_clock::now();

    matrixMultiply(A, B, C, N);

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    printf("Computation time: %ld ms\n", duration.count());

    // Calculate GFLOPS
    double gflops = (2.0 * N * N * N) / (duration.count() / 1000.0) / 1e9;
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
