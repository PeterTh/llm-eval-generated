#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../common/results_output.hpp"

// Generate pseudo-random values for matrix initialization
__host__ __device__ constexpr double getPseudoRndValue(const size_t N, const size_t i, const size_t j) noexcept {
    return (((i + 1) * (i + j + 1) * 1299709) % (N * N)) / static_cast<double>(N * N);
}

void checkCuda(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

constexpr int tile = 32;
constexpr int blockRows = 8;
constexpr int rowsPerThread = tile / blockRows;

__global__ void initMatrix(double* input, size_t n) {
    const size_t j = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i < n && j < n)
        input[i * n + j] = getPseudoRndValue(n, i, j);
}

// Each warp computes four rows of a tile. Threads read consecutive columns
// of B and share each A value through a shared-memory broadcast.
template<bool exactProducts>
__global__ void matrixMultiply(const double* __restrict__ input,
                               double* __restrict__ output, size_t n) {
    __shared__ double a[tile][tile];
    __shared__ double b[tile][tile];
    const int x = threadIdx.x;
    const int y = threadIdx.y;
    const size_t row = blockIdx.y * tile + y;
    const size_t col = blockIdx.x * tile + x;
    double sums[rowsPerThread] = {};

    // Match the CPU loop's separately rounded pairs and fused odd tail.
    const size_t paired = exactProducts ? n : n - n % 2;
    for (size_t base = 0; base < paired; base += tile) {
        #pragma unroll
        for (int r = 0; r < tile; r += blockRows) {
            a[y + r][x] = row + r < n && base + x < paired
                ? input[(row + r) * n + base + x] : 0.0;
            b[y + r][x] = base + y + r < paired && col < n
                ? input[(base + y + r) * n + col] : 0.0;
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < tile; ++k) {
            #pragma unroll
            for (int t = 0; t < rowsPerThread; ++t) {
                const double left = a[y + t * blockRows][k];
                const double right = b[k][x];
                if (exactProducts)
                    sums[t] = __fma_rn(left, right, sums[t]);
                else
                    sums[t] += __dmul_rn(left, right);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int t = 0; t < rowsPerThread; ++t) {
        const size_t i = row + t * blockRows;
        if (i < n && col < n) {
            if (paired < n)
                sums[t] = __fma_rn(input[i * n + paired], input[paired * n + col], sums[t]);
            output[i * n + col] = sums[t];
        }
    }
}

constexpr size_t validationWidth = 5;

// Recompute the sampled dot products independently on the host.
bool validateResult(const std::vector<double>& C, size_t stride, size_t N) {
    const size_t checks = std::min(validationWidth, N);
    for (size_t i = 0; i < checks; ++i) {
        for (size_t j = 0; j < checks; ++j) {
            double expected = 0.0;
            for (size_t k = 0; k < N; ++k) {
                expected += getPseudoRndValue(N, i, k) * getPseudoRndValue(N, k, j);
            }
            
            const double actual = C[i * stride + j];
            const double relError = std::abs((actual - expected) / (expected + 1e-10));
            
            if (!std::isfinite(actual) || relError > 1e-6) {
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
    
    if (N == 0 || N > SIZE_MAX / sizeof(double) / N) {
        fprintf(stderr, "Invalid matrix size\n");
        return 1;
    }

    // Both operands have identical initialization. Keep a single device copy.
    const size_t bytes = N * N * sizeof(double);
    double *input, *output;
    checkCuda(cudaMalloc(&input, bytes));
    checkCuda(cudaMalloc(&output, bytes));
    const dim3 block(tile, blockRows);
    const unsigned tiles = (N + tile - 1) / tile;
    printf("Initializing matrices...\n");
    initMatrix<<<dim3(tiles, (N + blockRows - 1) / blockRows), block>>>(input, N);
    checkCuda(cudaGetLastError());
    checkCuda(cudaDeviceSynchronize());

    printf("Computing matrix multiplication...\n");
    const auto start = std::chrono::steady_clock::now();
    // For these powers of two each input has at most 26 significant bits,
    // so a double product is exact and fused accumulation gives the same sum.
    if ((N & (N - 1)) == 0 && N <= 8192)
        matrixMultiply<true><<<dim3(tiles, tiles), block>>>(input, output, N);
    else
        matrixMultiply<false><<<dim3(tiles, tiles), block>>>(input, output, N);
    checkCuda(cudaGetLastError());
    checkCuda(cudaDeviceSynchronize());
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    printf("Computation time: %.3f ms\n", elapsed.count() * 1000.0);
    printf("Performance: %.3f GFLOPS\n", 2.0 * N * N * N / elapsed.count() / 1e9);

    std::vector<double> C;
    // Validation alone only needs the upper-left corner.
    const size_t width = printResults ? N : std::min(validationWidth, N);
    if (printResults || validate) {
        C.resize(width * width);
        checkCuda(cudaMemcpy2D(C.data(), width * sizeof(double), output, N * sizeof(double),
                               width * sizeof(double), width, cudaMemcpyDeviceToHost));
    }
    checkCuda(cudaFree(output));
    checkCuda(cudaFree(input));

    // Print results for external validation
    if (printResults) {
        print_results(C, "MatrixC");
    }
    
    // Validation
    if (validate) {
        printf("Validating result...\n");
        bool valid = validateResult(C, width, N);
        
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
