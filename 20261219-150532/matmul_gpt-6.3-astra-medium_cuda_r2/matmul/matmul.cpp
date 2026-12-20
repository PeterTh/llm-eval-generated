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
        exit(EXIT_FAILURE);
    }
}

__global__ void initMatrix(double* matrix, size_t n) {
    const size_t i = blockIdx.y * blockDim.y + threadIdx.y;
    const size_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && j < n)
        matrix[i * n + j] = getPseudoRndValue(n, i, j);
}

// A 16 x 8 block computes a 32 x 32 tile. Each thread keeps eight
// independent dot products in registers, reusing both shared-memory tiles.
template<bool exactProducts>
__global__ void matrixMultiply(const double* input, double* output, size_t n,
                               size_t firstRow) {
    __shared__ double a[32][16];
    __shared__ double b[16][32];
    const int x = threadIdx.x, y = threadIdx.y;
    const size_t row = blockIdx.y * 32;
    const size_t col = blockIdx.x * 32;
    double sum[4][2] = {};

    // The original vectorized CPU loop rounds pairs of products before
    // addition and uses a fused multiply-add for an unpaired final term.
    const size_t paired = n - n % 2;
    for (size_t base = 0; base < paired; base += 16) {
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int r = y + 8 * t;
            const size_t i = firstRow + row + r;
            a[r][x] = i < n && base + x < paired ? input[i * n + base + x] : 0.0;
            const int br = r / 2, bc = (r % 2) * 16 + x;
            b[br][bc] = base + br < paired && col + bc < n
                            ? input[(base + br) * n + col + bc] : 0.0;
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const double left = a[y + 8 * i][k], right = b[k][x + 16 * j];
                    if constexpr (exactProducts)
                        sum[i][j] += left * right;
                    else
                        sum[i][j] += __dmul_rn(left, right);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const size_t r = row + y + 8 * i, c = col + x + 16 * j;
            if (firstRow + r < n && c < n) {
                if (n % 2)
                    sum[i][j] = __fma_rn(input[(firstRow + r) * n + paired],
                                         input[paired * n + c], sum[i][j]);
                output[r * n + c] = sum[i][j];
            }
        }
    }
}

struct Partition {
    size_t firstRow, rows;
    double *input, *output;
};

constexpr size_t validationWidth = 5;

bool validateResult(const std::vector<double>& C, const size_t N) {
    const size_t width = std::min(N, validationWidth);
    for (size_t i = 0; i < width; ++i) {
        for (size_t j = 0; j < width; ++j) {
            double expected = 0.0;
            for (size_t k = 0; k < N; ++k) {
                expected += getPseudoRndValue(N, i, k) * getPseudoRndValue(N, k, j);
            }
            
            const double actual = C[i * N + j];
            const double relError = std::abs((actual - expected) / (expected + 1e-10));
            
            if (!(relError <= 1e-6)) {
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
    
    if (!N || N > SIZE_MAX / sizeof(double) / N) {
        fprintf(stderr, "Invalid matrix size\n");
        return 1;
    }

    printf("Initializing matrices...\n");
    int devices;
    checkCuda(cudaGetDeviceCount(&devices));
    if (!devices) {
        fprintf(stderr, "No CUDA device available\n");
        return 1;
    }
    // Distribute whole tiles, keeping small jobs on one GPU.
    const size_t tiles = (N + 31) / 32;
    const int count = std::min<size_t>(devices, 1 + (N - 1) / 1024);
    std::vector<Partition> parts(count);
    for (int d = 0; d < count; ++d) {
        checkCuda(cudaSetDevice(d));
        auto& p = parts[d];
        p.firstRow = (tiles * d / count) * 32;
        p.rows = std::min(N, (tiles * (d + 1) / count) * 32) - p.firstRow;
        // Both operands have identical initialization.
        checkCuda(cudaMalloc(&p.input, N * N * sizeof(double)));
        checkCuda(cudaMalloc(&p.output, p.rows * N * sizeof(double)));
        initMatrix<<<dim3(tiles, (N + 7) / 8), dim3(32, 8)>>>(p.input, N);
        checkCuda(cudaGetLastError());
    }
    for (int d = 0; d < count; ++d) {
        checkCuda(cudaSetDevice(d));
        checkCuda(cudaDeviceSynchronize());
    }

    printf("Computing matrix multiplication...\n");
    auto start = std::chrono::steady_clock::now();
    for (int d = 0; d < count; ++d) {
        checkCuda(cudaSetDevice(d));
        const auto& p = parts[d];
        const dim3 grid(tiles, (p.rows + 31) / 32), block(16, 8);
        // For powers of two up to 8192, each input has at most 26
        // significant bits, so FP64 FMA preserves the rounded result.
        if (N <= 8192 && (N & (N - 1)) == 0)
            matrixMultiply<true><<<grid, block>>>(p.input, p.output, N, p.firstRow);
        else
            matrixMultiply<false><<<grid, block>>>(p.input, p.output, N, p.firstRow);
        checkCuda(cudaGetLastError());
    }
    for (int d = 0; d < count; ++d) {
        checkCuda(cudaSetDevice(d));
        checkCuda(cudaDeviceSynchronize());
    }
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    printf("Computation time: %.3f ms\n", elapsed.count() * 1000);
    printf("Performance: %.3f GFLOPS\n", 2.0 * N * N * N / elapsed.count() / 1e9);

    // Validation only reads the first few rows, all in the first partition.
    const size_t resultRows = printResults ? N : (validate ? std::min(N, validationWidth) : 0);
    std::vector<double> C(resultRows * N);
    for (int d = 0; d < count; ++d) {
        checkCuda(cudaSetDevice(d));
        const auto& p = parts[d];
        if (p.firstRow < resultRows) {
            const size_t rows = std::min(p.rows, resultRows - p.firstRow);
            checkCuda(cudaMemcpy(C.data() + p.firstRow * N, p.output,
                                 rows * N * sizeof(double), cudaMemcpyDeviceToHost));
        }
        checkCuda(cudaFree(p.output));
        checkCuda(cudaFree(p.input));
    }

    // Print results for external validation
    if (printResults) {
        print_results(C, "MatrixC");
    }
    
    // Validation
    if (validate) {
        printf("Validating result...\n");
        bool valid = validateResult(C, N);
        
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
