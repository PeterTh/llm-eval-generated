#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "../common/results_output.hpp"

namespace {

constexpr int BLOCK_DIM = 16;
constexpr int TILE = 32;
constexpr int BK = 16;

__global__ void matrixMultiplyKernel(const double* __restrict__ A,
                                     const double* __restrict__ B,
                                     double* __restrict__ C,
                                     const size_t N) {
    __shared__ double As[TILE][BK];
    __shared__ double Bs[BK][TILE];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * blockDim.x + tx;
    const size_t row0 = static_cast<size_t>(blockIdx.y) * TILE;
    const size_t col0 = static_cast<size_t>(blockIdx.x) * TILE;

    double acc00 = 0.0, acc01 = 0.0, acc10 = 0.0, acc11 = 0.0;

    for (size_t k0 = 0; k0 < N; k0 += BK) {
        for (int idx = tid; idx < TILE * BK; idx += BLOCK_DIM * BLOCK_DIM) {
            const int r = idx / BK;
            const int c = idx % BK;
            const size_t gr = row0 + static_cast<size_t>(r);
            const size_t gc = k0 + static_cast<size_t>(c);
            As[r][c] = (gr < N && gc < N) ? A[gr * N + gc] : 0.0;
        }
        for (int idx = tid; idx < BK * TILE; idx += BLOCK_DIM * BLOCK_DIM) {
            const int r = idx / TILE;
            const int c = idx % TILE;
            const size_t gr = k0 + static_cast<size_t>(r);
            const size_t gc = col0 + static_cast<size_t>(c);
            Bs[r][c] = (gr < N && gc < N) ? B[gr * N + gc] : 0.0;
        }
        __syncthreads();

#pragma unroll
        for (int k = 0; k < BK; ++k) {
            const double a0 = As[ty][k];
            const double a1 = As[ty + BLOCK_DIM][k];
            const double b0 = Bs[k][tx];
            const double b1 = Bs[k][tx + BLOCK_DIM];
            acc00 += a0 * b0;
            acc01 += a0 * b1;
            acc10 += a1 * b0;
            acc11 += a1 * b1;
        }
        __syncthreads();
    }

    const size_t r0 = row0 + static_cast<size_t>(ty);
    const size_t r1 = r0 + BLOCK_DIM;
    const size_t c0 = col0 + static_cast<size_t>(tx);
    const size_t c1 = c0 + BLOCK_DIM;

    if (r0 < N) {
        if (c0 < N) C[r0 * N + c0] = acc00;
        if (c1 < N) C[r0 * N + c1] = acc01;
    }
    if (r1 < N) {
        if (c0 < N) C[r1 * N + c0] = acc10;
        if (c1 < N) C[r1 * N + c1] = acc11;
    }
}

inline void cudaCheck(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(err));
        std::exit(1);
    }
}

} // namespace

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

void matrixMultiply(const std::vector<double>& A, const std::vector<double>& B, 
                    std::vector<double>& C, const size_t N) {
    if (N == 0) return;

    const size_t bytes = N * N * sizeof(double);
    double* dA = nullptr;
    double* dB = nullptr;
    double* dC = nullptr;

    cudaCheck(cudaMalloc(&dA, bytes), "cudaMalloc A");
    cudaCheck(cudaMalloc(&dB, bytes), "cudaMalloc B");
    cudaCheck(cudaMalloc(&dC, bytes), "cudaMalloc C");

    cudaCheck(cudaMemcpy(dA, A.data(), bytes, cudaMemcpyHostToDevice), "copy A");
    cudaCheck(cudaMemcpy(dB, B.data(), bytes, cudaMemcpyHostToDevice), "copy B");

    const dim3 block(BLOCK_DIM, BLOCK_DIM);
    const dim3 grid(static_cast<unsigned>((N + TILE - 1) / TILE),
                     static_cast<unsigned>((N + TILE - 1) / TILE));
    matrixMultiplyKernel<<<grid, block>>>(dA, dB, dC, N);
    cudaCheck(cudaGetLastError(), "kernel launch");
    cudaCheck(cudaDeviceSynchronize(), "kernel execution");

    cudaCheck(cudaMemcpy(C.data(), dC, bytes, cudaMemcpyDeviceToHost), "copy C");

    cudaCheck(cudaFree(dA), "free A");
    cudaCheck(cudaFree(dB), "free B");
    cudaCheck(cudaFree(dC), "free C");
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
    cudaCheck(cudaFree(nullptr), "context init");
    auto start = std::chrono::high_resolution_clock::now();
    
    matrixMultiply(A, B, C, N);
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    
    printf("Computation time: %ld ms\n", static_cast<long>(duration.count()));
    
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
