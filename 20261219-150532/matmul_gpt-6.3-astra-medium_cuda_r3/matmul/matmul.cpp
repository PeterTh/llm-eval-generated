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

__global__ void initMatrix(double* input, size_t n) {
    const size_t j = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i < n && j < n)
        input[i * n + j] = getPseudoRndValue(n, i, j);
}

constexpr int tile = 32;
constexpr int depth = 16;
constexpr int warps = 4;
constexpr int rowsPerThread = tile / warps;

// Each warp covers 32 adjacent columns and keeps eight output rows in registers.
template<bool fullTiles, bool exactProducts>
__global__ void matrixMultiply(const double* a, const double* b,
                               double* __restrict__ c, int n, int rows) {
    __shared__ double left[tile][depth];
    __shared__ double right[depth][tile];
    const int x = threadIdx.x, y = threadIdx.y;
    const int row = blockIdx.y * tile;
    const int col = blockIdx.x * tile + x;
    double sums[rowsPerThread] = {};

    // The original optimized host loop rounds each pair of products
    // separately and uses one fused multiply-add for an odd final term.
    const int paired = n & ~1;
    for (int base = 0; base < paired; base += depth) {
        #pragma unroll
        for (int t = 0; t < depth; t += warps) {
            const int i = row + 2 * (y + t) + x / depth;
            const int k = base + x % depth;
            left[i - row][x % depth] = (fullTiles || (i < rows && k < paired))
                ? a[size_t(i) * n + k] : 0.0;
            right[y + t][x] = (fullTiles || (base + y + t < paired && col < n))
                ? b[size_t(base + y + t) * n + col] : 0.0;
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < depth; ++k) {
            const double v = right[k][x];
            #pragma unroll
            for (int r = 0; r < rowsPerThread; ++r) {
                const double u = left[y + r * warps][k];
                if constexpr (exactProducts)
                    sums[r] = __fma_rn(u, v, sums[r]);
                else
                    sums[r] += __dmul_rn(u, v);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < rowsPerThread; ++r) {
        const int i = row + y + r * warps;
        if (fullTiles || (i < rows && col < n)) {
            if (!fullTiles && (n & 1))
                sums[r] = __fma_rn(a[size_t(i) * n + paired],
                                   b[size_t(paired) * n + col], sums[r]);
            c[size_t(i) * n + col] = sums[r];
        }
    }
}

struct Partition {
    int first, rows;
    double *input, *output;
};

bool validateResult(const std::vector<double>& C, size_t stride, size_t N) {
    // Check the leading 5 by 5 region against independently generated inputs.
    constexpr size_t checkPoints[] = {0, 1, 2, 3, 4};
    
    for (size_t pi = 0; pi < 5; ++pi) {
        for (size_t pj = 0; pj < 5; ++pj) {
            const size_t i = checkPoints[pi] % N;
            const size_t j = checkPoints[pj] % N;
            
            double expected = 0.0;
            for (size_t k = 0; k < N; ++k) {
                expected += getPseudoRndValue(N, i, k) * getPseudoRndValue(N, k, j);
            }
            
            const double actual = C[i * stride + j];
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

    printf("Initializing matrices...\n");
    int available;
    checkCuda(cudaGetDeviceCount(&available));
    // Keep enough row tiles per device to amortize additional CUDA contexts.
    const int devices = std::min(available, std::max(1, int(N / 1024)));
    const int tiles = (N + tile - 1) / tile;
    std::vector<Partition> parts(devices);
    for (int d = 0; d < devices; ++d) {
        checkCuda(cudaSetDevice(d));
        auto& p = parts[d];
        p.first = (tiles * d / devices) * tile;
        p.rows = std::min(int(N), (tiles * (d + 1) / devices) * tile) - p.first;
        // A and B have identical initializers. Replicate their shared data
        // locally so devices never need to communicate during the product.
        checkCuda(cudaMalloc(&p.input, N * N * sizeof(double)));
        checkCuda(cudaMalloc(&p.output, p.rows * N * sizeof(double)));
        initMatrix<<<dim3(tiles, (N + 7) / 8), dim3(tile, 8)>>>(p.input, N);
        checkCuda(cudaGetLastError());
    }
    for (int d = 0; d < devices; ++d) {
        checkCuda(cudaSetDevice(d));
        checkCuda(cudaDeviceSynchronize());
    }

    printf("Computing matrix multiplication...\n");
    const auto start = std::chrono::steady_clock::now();
    for (int d = 0; d < devices; ++d) {
        checkCuda(cudaSetDevice(d));
        const auto& p = parts[d];
        const dim3 grid(tiles, (p.rows + tile - 1) / tile), block(tile, warps);
        const double* a = p.input + p.first * N;
        // For powers of two through 8192, each product has at most 52 bits.
        if (N % tile != 0)
            matrixMultiply<false, false><<<grid, block>>>(a, p.input, p.output, N, p.rows);
        else if ((N & (N - 1)) == 0 && N <= 8192)
            matrixMultiply<true, true><<<grid, block>>>(a, p.input, p.output, N, p.rows);
        else
            matrixMultiply<true, false><<<grid, block>>>(a, p.input, p.output, N, p.rows);
        checkCuda(cudaGetLastError());
    }
    for (int d = 0; d < devices; ++d) {
        checkCuda(cudaSetDevice(d));
        checkCuda(cudaDeviceSynchronize());
    }
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    printf("Computation time: %.3f ms\n", elapsed.count() * 1000);
    printf("Performance: %.3f GFLOPS\n", 2.0 * N * N * N / elapsed.count() / 1e9);

    const size_t stride = printResults ? N : std::min(N, size_t(5));
    std::vector<double> C((printResults || validate) ? stride * stride : 0);
    for (int d = 0; d < devices; ++d) {
        checkCuda(cudaSetDevice(d));
        const auto& p = parts[d];
        if (printResults)
            checkCuda(cudaMemcpy(C.data() + p.first * N, p.output,
                                 p.rows * N * sizeof(double), cudaMemcpyDeviceToHost));
        else if (validate && d == 0)
            checkCuda(cudaMemcpy2D(C.data(), stride * sizeof(double), p.output,
                                   N * sizeof(double), stride * sizeof(double), stride,
                                   cudaMemcpyDeviceToHost));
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
        bool valid = validateResult(C, stride, N);
        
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
