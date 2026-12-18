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

constexpr int TILE = 64;
constexpr int BK = 16;
constexpr int THREAD_DIM = 16;
constexpr int REG_TILE = TILE / THREAD_DIM;

__global__ __launch_bounds__(THREAD_DIM * THREAD_DIM)
void matmulKernel(const double* __restrict__ A, const double* __restrict__ B,
                  double* __restrict__ C, const size_t N) {
    __shared__ double As[TILE][BK + 1];
    __shared__ double Bs[BK][TILE + 1];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const size_t row0 = static_cast<size_t>(blockIdx.y) * TILE;
    const size_t col0 = static_cast<size_t>(blockIdx.x) * TILE;
    const int tid = ty * THREAD_DIM + tx;

    double acc[REG_TILE][REG_TILE];
#pragma unroll
    for (int i = 0; i < REG_TILE; ++i)
#pragma unroll
        for (int j = 0; j < REG_TILE; ++j)
            acc[i][j] = 0.0;

    for (size_t k0 = 0; k0 < N; k0 += BK) {
#pragma unroll
        for (int t = 0; t < (TILE * BK) / (THREAD_DIM * THREAD_DIM); ++t) {
            const int idx = tid + t * (THREAD_DIM * THREAD_DIM);
            const int ar = idx / BK;
            const int ac = idx % BK;
            const size_t gar = row0 + static_cast<size_t>(ar);
            const size_t gac = k0 + static_cast<size_t>(ac);
            As[ar][ac] = (gar < N && gac < N) ? A[gar * N + gac] : 0.0;

            const int br = idx / TILE;
            const int bc = idx % TILE;
            const size_t gbr = k0 + static_cast<size_t>(br);
            const size_t gbc = col0 + static_cast<size_t>(bc);
            Bs[br][bc] = (gbr < N && gbc < N) ? B[gbr * N + gbc] : 0.0;
        }
        __syncthreads();

#pragma unroll
        for (int k = 0; k < BK; ++k) {
            double a[REG_TILE];
            double b[REG_TILE];
#pragma unroll
            for (int i = 0; i < REG_TILE; ++i) {
                a[i] = As[ty + i * THREAD_DIM][k];
            }
#pragma unroll
            for (int j = 0; j < REG_TILE; ++j) {
                b[j] = Bs[k][tx + j * THREAD_DIM];
            }
#pragma unroll
            for (int i = 0; i < REG_TILE; ++i) {
#pragma unroll
                for (int j = 0; j < REG_TILE; ++j) {
                    acc[i][j] += a[i] * b[j];
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < REG_TILE; ++i) {
        const size_t gr = row0 + static_cast<size_t>(ty + i * THREAD_DIM);
#pragma unroll
        for (int j = 0; j < REG_TILE; ++j) {
            const size_t gc = col0 + static_cast<size_t>(tx + j * THREAD_DIM);
            if (gr < N && gc < N) {
                C[gr * N + gc] = acc[i][j];
            }
        }
    }
}

static void checkCuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error during %s: %s\n", what, cudaGetErrorString(err));
        std::exit(1);
    }
}

void matrixMultiply(const std::vector<double>& A, const std::vector<double>& B,
                    std::vector<double>& C, const size_t N) {
    if (N == 0) {
        return;
    }

    const size_t bytes = N * N * sizeof(double);
    double* dA = nullptr;
    double* dB = nullptr;
    double* dC = nullptr;
    checkCuda(cudaMalloc(&dA, bytes), "cudaMalloc A");
    checkCuda(cudaMalloc(&dB, bytes), "cudaMalloc B");
    checkCuda(cudaMalloc(&dC, bytes), "cudaMalloc C");

    checkCuda(cudaMemcpy(dA, A.data(), bytes, cudaMemcpyHostToDevice), "copy A");
    checkCuda(cudaMemcpy(dB, B.data(), bytes, cudaMemcpyHostToDevice), "copy B");

    const dim3 block(THREAD_DIM, THREAD_DIM);
    const dim3 grid(static_cast<unsigned int>((N + TILE - 1) / TILE),
                    static_cast<unsigned int>((N + TILE - 1) / TILE));
    matmulKernel<<<grid, block>>>(dA, dB, dC, N);
    checkCuda(cudaGetLastError(), "kernel launch");
    checkCuda(cudaDeviceSynchronize(), "kernel execution");

    checkCuda(cudaMemcpy(C.data(), dC, bytes, cudaMemcpyDeviceToHost), "copy C");

    checkCuda(cudaFree(dA), "free A");
    checkCuda(cudaFree(dB), "free B");
    checkCuda(cudaFree(dC), "free C");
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
    
    checkCuda(cudaFree(nullptr), "CUDA initialization");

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
