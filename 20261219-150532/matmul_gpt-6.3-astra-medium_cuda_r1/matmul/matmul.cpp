#include <cuda_runtime.h>
#include <chrono>
#include <limits>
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

// Both input matrices have identical entries. Generate one local copy per GPU.
__global__ void initMatrix(double* input, size_t n) {
    const size_t j = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i < n && j < n)
        input[i * n + j] = getPseudoRndValue(n, i, j);
}

// Each thread accumulates four rows and Tile/16 columns in registers.
// Consecutive lanes load consecutive columns of each input tile.
template<int Tile, bool ExactProduct>
__global__ void matrixMultiply(const double* __restrict__ input,
                               double* __restrict__ output, size_t n,
                               size_t firstRow, size_t rows) {
    constexpr int depth = 16;
    constexpr int cols = Tile / 16;
    __shared__ double a[Tile][depth + 1];
    __shared__ double b[depth][Tile];
    const int x = threadIdx.x, y = threadIdx.y;
    const size_t row = blockIdx.y * Tile;
    const size_t col = blockIdx.x * Tile;
    double sum[4][cols] = {};

    // Match the CPU vector loop's product rounding and fused odd tail.
    const size_t paired = n - (n & 1);
    for (size_t base = 0; base < paired; base += depth) {
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int r = y + t * (Tile / 4);
            const int k = r / cols;
            const int c = (r % cols) * 16 + x;
            a[r][x] = row + r < rows && base + x < paired
                ? input[(firstRow + row + r) * n + base + x] : 0.0;
            b[k][c] = base + k < paired && col + c < n
                ? input[(base + k) * n + col + c] : 0.0;
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < depth; ++k) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const double left = a[y + i * (Tile / 4)][k];
                #pragma unroll
                for (int j = 0; j < cols; ++j) {
                    const double right = b[k][x + j * 16];
                    if constexpr (ExactProduct)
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
        const size_t r = row + y + i * (Tile / 4);
        #pragma unroll
        for (int j = 0; j < cols; ++j) {
            const size_t c = col + x + j * 16;
            if (r < rows && c < n) {
                if (n & 1)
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

    template<int Tile>
    void launch(size_t n) const {
        const dim3 grid((n + Tile - 1) / Tile, (rows + Tile - 1) / Tile);
        const dim3 block(16, Tile / 4);
        // For these binary fractions the product fits in 52 bits.
        if ((n & (n - 1)) == 0 && n <= 8192)
            matrixMultiply<Tile, true><<<grid, block>>>(input, output, n, firstRow, rows);
        else
            matrixMultiply<Tile, false><<<grid, block>>>(input, output, n, firstRow, rows);
        check(cudaGetLastError());
    }
};

bool validateResult(const double* C, size_t stride, size_t N) {
    // Check the top-left corner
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
    
    if (!N || N > std::numeric_limits<size_t>::max() / sizeof(double) / N) {
        fprintf(stderr, "Invalid matrix size\n");
        return 1;
    }

    printf("Initializing matrices...\n");
    int available = 0;
    check(cudaGetDeviceCount(&available));
    if (!available) {
        fprintf(stderr, "No CUDA device available\n");
        return 1;
    }
    // Distribute whole tiles, keeping small problems on a single GPU.
    const size_t tiles = (N + 63) / 64;
    const int devices = std::min<size_t>({size_t(available), tiles, 1 + N * N / (1024 * 1024)});
    std::vector<Partition> parts(devices);
    for (int d = 0; d < devices; ++d) {
        check(cudaSetDevice(d));
        auto& p = parts[d];
        p.firstRow = (tiles * d / devices) * 64;
        p.rows = std::min(N, (tiles * (d + 1) / devices) * 64) - p.firstRow;
        check(cudaMalloc(&p.input, N * N * sizeof(double)));
        check(cudaMalloc(&p.output, p.rows * N * sizeof(double)));
        initMatrix<<<dim3((N + 31) / 32, (N + 7) / 8), dim3(32, 8)>>>(p.input, N);
        check(cudaGetLastError());
    }
    auto synchronize = [&] {
        for (int d = 0; d < devices; ++d) {
            check(cudaSetDevice(d));
            check(cudaDeviceSynchronize());
        }
    };
    synchronize();

    printf("Computing matrix multiplication...\n");
    const auto start = std::chrono::steady_clock::now();
    for (int d = 0; d < devices; ++d) {
        check(cudaSetDevice(d));
        if (N * parts[d].rows <= 1024 * 1024)
            parts[d].launch<32>(N);
        else
            parts[d].launch<64>(N);
    }
    synchronize();
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    printf("Computation time: %ld ms\n", static_cast<long>(elapsed.count() * 1000));
    printf("Performance: %.3f GFLOPS\n", 2.0 * N * N * N / elapsed.count() / 1e9);

    // Validation alone needs only the top-left corner of the first partition.
    const size_t stride = printResults ? N : std::min<size_t>(5, N);
    std::vector<double> C((printResults || validate) ? stride * stride : 0);
    for (int d = 0; d < devices; ++d) {
        check(cudaSetDevice(d));
        const auto& p = parts[d];
        if (printResults)
            check(cudaMemcpy(C.data() + p.firstRow * N, p.output,
                             p.rows * N * sizeof(double), cudaMemcpyDeviceToHost));
        else if (validate && d == 0)
            check(cudaMemcpy2D(C.data(), stride * sizeof(double), p.output,
                               N * sizeof(double), stride * sizeof(double), stride,
                               cudaMemcpyDeviceToHost));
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
        bool valid = validateResult(C.data(), stride, N);
        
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
