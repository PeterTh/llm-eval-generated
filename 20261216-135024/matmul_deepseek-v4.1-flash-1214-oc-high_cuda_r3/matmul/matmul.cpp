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

namespace {

constexpr int kBlockK = 16;

template <int BM, int BN, int TX, int TY>
__global__ void __launch_bounds__(TX * TY)
matrixMulKernel(const double* __restrict__ A, const double* __restrict__ B,
                 double* __restrict__ C, const size_t N) {
    constexpr int kDimThreads = TX * TY;
    constexpr int kRegM = BM / TY;
    constexpr int kRegN = BN / TX;

    __shared__ double As[kBlockK][BM + 1];
    __shared__ double Bs[kBlockK][BN + 1];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * TX + tx;

    const size_t blockRow = static_cast<size_t>(blockIdx.y) * BM;
    const size_t blockCol = static_cast<size_t>(blockIdx.x) * BN;

    double acc[kRegM][kRegN];
#pragma unroll
    for (int r = 0; r < kRegM; ++r) {
#pragma unroll
        for (int c = 0; c < kRegN; ++c) {
            acc[r][c] = 0.0;
        }
    }

    for (size_t k0 = 0; k0 < N; k0 += kBlockK) {
        // Load A tile (BM x kBlockK) with coalesced global reads.
#pragma unroll
        for (int idx = tid; idx < BM * kBlockK; idx += kDimThreads) {
            const int m = idx / kBlockK;
            const int k = idx % kBlockK;
            const size_t row = blockRow + static_cast<size_t>(m);
            const size_t col = k0 + static_cast<size_t>(k);
            const double val = (row < N && col < N) ? A[row * N + col] : 0.0;
            As[k][m] = val;
        }

        // Load B tile (kBlockK x BN) with coalesced global reads.
#pragma unroll
        for (int idx = tid; idx < kBlockK * BN; idx += kDimThreads) {
            const int k = idx / BN;
            const int n = idx % BN;
            const size_t row = k0 + static_cast<size_t>(k);
            const size_t col = blockCol + static_cast<size_t>(n);
            const double val = (row < N && col < N) ? B[row * N + col] : 0.0;
            Bs[k][n] = val;
        }

        __syncthreads();

#pragma unroll
        for (int k = 0; k < kBlockK; ++k) {
            double a[kRegM];
            double b[kRegN];
#pragma unroll
            for (int r = 0; r < kRegM; ++r) {
                a[r] = As[k][ty + r * TY];
            }
#pragma unroll
            for (int c = 0; c < kRegN; ++c) {
                b[c] = Bs[k][tx + c * TX];
            }
#pragma unroll
            for (int r = 0; r < kRegM; ++r) {
#pragma unroll
                for (int c = 0; c < kRegN; ++c) {
                    acc[r][c] += a[r] * b[c];
                }
            }
        }

        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < kRegM; ++r) {
        const size_t row = blockRow + static_cast<size_t>(ty + r * TY);
        if (row < N) {
#pragma unroll
            for (int c = 0; c < kRegN; ++c) {
                const size_t col = blockCol + static_cast<size_t>(tx + c * TX);
                if (col < N) {
                    C[row * N + col] = acc[r][c];
                }
            }
        }
    }
}

double* g_dA = nullptr;
double* g_dB = nullptr;
double* g_dC = nullptr;
size_t g_capacity = 0;

void ensureDeviceBuffers(const size_t bytes) {
    if (bytes <= g_capacity) {
        return;
    }
    if (g_dC) cudaFree(g_dC);
    if (g_dB) cudaFree(g_dB);
    if (g_dA) cudaFree(g_dA);
    cudaMalloc(&g_dA, bytes);
    cudaMalloc(&g_dB, bytes);
    cudaMalloc(&g_dC, bytes);
    g_capacity = bytes;
}

void prepareDevice(const size_t N) {
    cudaFree(0);
    if (N > 0) {
        ensureDeviceBuffers(N * N * sizeof(double));
        if (N <= 512) {
            matrixMulKernel<32, 32, 16, 16><<<dim3(1, 1), dim3(16, 16)>>>(
                g_dA, g_dB, g_dC, 0);
        } else {
            matrixMulKernel<64, 64, 16, 16><<<dim3(1, 1), dim3(16, 16)>>>(
                g_dA, g_dB, g_dC, 0);
        }
        cudaDeviceSynchronize();
    }
}

} // namespace

void matrixMultiply(const std::vector<double>& A, const std::vector<double>& B,
                    std::vector<double>& C, const size_t N) {
    if (N == 0) {
        return;
    }

    const size_t bytes = N * N * sizeof(double);
    ensureDeviceBuffers(bytes);

    cudaMemcpy(g_dA, A.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(g_dB, B.data(), bytes, cudaMemcpyHostToDevice);

    if (N <= 512) {
        constexpr int BM = 32, BN = 32, TX = 16, TY = 16;
        const dim3 block(TX, TY);
        const dim3 grid(static_cast<unsigned int>((N + BN - 1) / BN),
                        static_cast<unsigned int>((N + BM - 1) / BM));
        matrixMulKernel<BM, BN, TX, TY><<<grid, block>>>(g_dA, g_dB, g_dC, N);
    } else {
        constexpr int BM = 64, BN = 64, TX = 16, TY = 16;
        const dim3 block(TX, TY);
        const dim3 grid(static_cast<unsigned int>((N + BN - 1) / BN),
                        static_cast<unsigned int>((N + BM - 1) / BM));
        matrixMulKernel<BM, BN, TX, TY><<<grid, block>>>(g_dA, g_dB, g_dC, N);
    }

    cudaMemcpy(C.data(), g_dC, bytes, cudaMemcpyDeviceToHost);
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
    
    // Perform matrix multiplication
    printf("Computing matrix multiplication...\n");
    prepareDevice(N);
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
