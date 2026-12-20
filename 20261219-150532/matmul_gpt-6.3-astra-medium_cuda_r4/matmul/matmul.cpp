#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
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

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

__global__ void initMatrix(double* input, size_t n) {
    const size_t i = blockIdx.y * blockDim.y + threadIdx.y;
    const size_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && j < n)
        input[i * n + j] = getPseudoRndValue(n, i, j);
}

constexpr int tile = 32;

// Each block computes a 32x32 tile. Each thread keeps a 4x2 patch in registers.
template<bool exactTiles>
__global__ void matrixMultiply(const double* __restrict__ input,
                               double* __restrict__ output, size_t n, size_t firstRow) {
    __shared__ double a[tile][17];
    __shared__ double b[16][tile];
    const int x = threadIdx.x, y = threadIdx.y;
    const int tid = y * 16 + x;
    const size_t row = blockIdx.y * tile;
    const size_t col = blockIdx.x * tile;
    double sum[4][2] = {};

    // Match the CPU loop's separately rounded products and fused odd tail.
    const size_t paired = n - n % 2;
    for (size_t k = 0; k < paired; k += 16) {
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int ar = y + t * 8;
            const int br = tid / 32 + t * 4, bc = tid % 32;
            a[ar][x] = (exactTiles || (firstRow + row + ar < n && k + x < paired))
                ? input[(firstRow + row + ar) * n + k + x] : 0.0;
            b[br][bc] = (exactTiles || (k + br < paired && col + bc < n))
                ? input[(k + br) * n + col + bc] : 0.0;
        }
        __syncthreads();
        #pragma unroll
        for (int l = 0; l < 16; ++l) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const double left = a[y + 8 * i][l], right = b[l][x + 16 * j];
                    if (exactTiles)
                        sum[i][j] = __fma_rn(left, right, sum[i][j]);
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
            if (exactTiles || (firstRow + r < n && c < n)) {
                if (!exactTiles && n % 2)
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

void synchronize(int devices) {
    for (int d = 0; d < devices; ++d) {
        check(cudaSetDevice(d));
        check(cudaDeviceSynchronize());
    }
}

// Regenerate the inputs independently on the host for validation.
bool validateResult(const std::vector<double>& C, const size_t N) {
    constexpr size_t checkPoints[] = {0, 1, 2, 3, 4};
    
    for (size_t pi = 0; pi < 5; ++pi) {
        for (size_t pj = 0; pj < 5; ++pj) {
            const size_t i = checkPoints[pi] % N;
            const size_t j = checkPoints[pj] % N;
            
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
    
    if (N == 0 || N > SIZE_MAX / sizeof(double) / N) {
        fprintf(stderr, "Invalid matrix size\n");
        return 1;
    }

    int devices;
    check(cudaGetDeviceCount(&devices));
    if (devices == 0) {
        fprintf(stderr, "No CUDA device available\n");
        return 1;
    }
    // Keep small jobs on one GPU and divide larger ones at tile boundaries.
    const size_t tiles = (N + tile - 1) / tile;
    devices = std::max<size_t>(1, std::min<size_t>(devices, tiles * tiles / 1024));
    std::vector<Partition> parts(devices);
    printf("Initializing matrices...\n");
    for (int d = 0; d < devices; ++d) {
        check(cudaSetDevice(d));
        auto& p = parts[d];
        p.firstRow = (tiles * d / devices) * tile;
        p.rows = std::min(N, (tiles * (d + 1) / devices) * tile) - p.firstRow;
        // A and B have identical initializers, so they share one read-only allocation.
        check(cudaMalloc(&p.input, N * N * sizeof(double)));
        check(cudaMalloc(&p.output, p.rows * N * sizeof(double)));
        initMatrix<<<dim3(tiles, (N + 7) / 8), dim3(32, 8)>>>(p.input, N);
        check(cudaGetLastError());
    }
    synchronize(devices);

    printf("Computing matrix multiplication...\n");
    const auto start = std::chrono::steady_clock::now();
    for (int d = 0; d < devices; ++d) {
        check(cudaSetDevice(d));
        const auto& p = parts[d];
        const dim3 grid(tiles, (p.rows + tile - 1) / tile), block(16, 8);
        // For N = 2^p the inputs have at most 2p significant bits.
        // Through p = 13 every product fits exactly in a double's 53 bits.
        if (N >= tile && N <= 8192 && (N & (N - 1)) == 0)
            matrixMultiply<true><<<grid, block>>>(p.input, p.output, N, p.firstRow);
        else
            matrixMultiply<false><<<grid, block>>>(p.input, p.output, N, p.firstRow);
        check(cudaGetLastError());
    }
    synchronize(devices);
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    printf("Computation time: %.3f ms\n", elapsed.count() * 1000.0);
    printf("Performance: %.3f GFLOPS\n", 2.0 * N * N * N / elapsed.count() / 1e9);

    const size_t rowsNeeded = printResults ? N : (validate ? std::min<size_t>(5, N) : 0);
    std::vector<double> C(rowsNeeded * N);
    for (int d = 0; d < devices; ++d) {
        check(cudaSetDevice(d));
        const auto& p = parts[d];
        if (p.firstRow < rowsNeeded) {
            const size_t rows = std::min(p.rows, rowsNeeded - p.firstRow);
            check(cudaMemcpy(C.data() + p.firstRow * N, p.output,
                             rows * N * sizeof(double), cudaMemcpyDeviceToHost));
        }
        check(cudaFree(p.output));
        check(cudaFree(p.input));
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
