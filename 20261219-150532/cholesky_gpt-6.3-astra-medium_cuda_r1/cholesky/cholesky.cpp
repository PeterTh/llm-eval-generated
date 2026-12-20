#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../common/results_output.hpp"

#include <cuda_runtime.h>

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
        exit(EXIT_FAILURE);
    }
}

template<typename T>
class DeviceBuffer {
public:
    T* data = nullptr;
    explicit DeviceBuffer(size_t count) {
        if (count) check(cudaMalloc(&data, count * sizeof(T)));
    }
    ~DeviceBuffer() { cudaFree(data); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

// glibc rand_r advances its 32-bit LCG three times per sample. Compose
// powers of the affine recurrence to jump directly to each thread's seed.
__global__ void randomMatrix(double* b, size_t count) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    unsigned seed = 42, mul = 1103515245u, add = 12345u;
    for (size_t steps = 3 * i; steps; steps >>= 1) {
        if (steps & 1) seed = mul * seed + add;
        add *= mul + 1;
        mul *= mul;
    }
    unsigned value = 0;
    for (int j = 0; j < 3; ++j) {
        seed = 1103515245u * seed + 12345u;
        value = (value << 10) | ((seed >> 16) & (j ? 1023u : 2047u));
    }
    b[i] = double(value) / RAND_MAX - 0.5;
}

constexpr int tile = 32;
enum class Product { Generate, Update, Validate };

// Compute lower tiles of X X^T. Each thread accumulates a 4x4 patch.
// For Cholesky, extend the dot products by one completed panel at a time.
template<Product mode>
__global__ void product(const double* x, double* out, int n, int start,
                        const double* original = nullptr, unsigned long long* errors = nullptr) {
    if (blockIdx.x > blockIdx.y) return;
    const int row = start + blockIdx.y * tile, col = start + blockIdx.x * tile;
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int tid = ty * 8 + tx;
    __shared__ double left[tile][tile + 1], right[tile][tile + 1];
    double acc[4][4] = {};
    if constexpr (mode == Product::Update) {
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int r = row + ty + i * 8, c = col + tx + j * 8;
                if (r < n && c < n) acc[i][j] = out[size_t(r) * n + c];
            }
    }
    int begin = mode == Product::Update ? start - tile : 0;
    int end = mode == Product::Update ? start :
              (mode == Product::Validate ? min(n, col + tile) : n);
    for (int base = begin; base < end; base += tile) {
        #pragma unroll
        for (int t = tid; t < tile * tile; t += 64) {
            int r = t / tile, k = t % tile;
            left[r][k] = row + r < n && base + k < end ?
                x[size_t(row + r) * n + base + k] : 0;
            right[r][k] = col + r < n && base + k < end ?
                x[size_t(col + r) * n + base + k] : 0;
        }
        __syncthreads();
        #pragma unroll 4
        for (int k = 0; k < tile; ++k) {
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] += left[ty + i * 8][k] * right[tx + j * 8][k];
        }
        __syncthreads();
    }
    double absolute = 0, relative = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int r = row + ty + i * 8, c = col + tx + j * 8;
            if (r >= n || c > r) continue;
            size_t index = size_t(r) * n + c;
            if constexpr (mode == Product::Validate) {
                double ref = original[index], diff = fabs(acc[i][j] - ref);
                absolute = fmax(absolute, diff);
                relative = fmax(relative, diff / (fabs(ref) + 1e-10));
            } else {
                out[index] = acc[i][j] + (mode == Product::Generate && r == c ? n : 0);
            }
        }
    if constexpr (mode == Product::Validate) {
        for (int offset = 16; offset; offset /= 2) {
            absolute = fmax(absolute, __shfl_down_sync(0xffffffff, absolute, offset));
            relative = fmax(relative, __shfl_down_sync(0xffffffff, relative, offset));
        }
        // Nonnegative doubles have the same ordering as their unsigned bits.
        if (tid % 32 == 0) {
            atomicMax(errors, (unsigned long long)__double_as_longlong(absolute));
            atomicMax(errors + 1, (unsigned long long)__double_as_longlong(relative));
        }
    }
}

// One block factors the diagonal tile. Broadcast each newly solved
// column through shared memory before accumulating the next outer product.
__global__ void diagonal(double* a, const double* sums, int n, int base, int* failure) {
    // Each warp owns one column. Alternate buffers so the next warp
    // can publish its results while other warps still read this column.
    __shared__ double column[2][tile];
    int r = threadIdx.x, c = threadIdx.y;
    int width = min(tile, n - base);
    size_t idx = size_t(base + r) * n + base + c;
    bool active = r < width && c <= r;
    double value = active ? a[idx] : 0, sum = active ? sums[idx] : 0;
    for (int k = 0; k < width; ++k) {
        if (c == k) {
            double d = __shfl_sync(0xffffffff, value - sum, k);
            if (r == k && d <= 0) atomicMin(failure, base + k);
            double pivot = sqrt(d);
            if (active) {
                double entry = r == k ? pivot : (value - sum) / pivot;
                column[k & 1][r] = entry;
                a[idx] = entry;
            }
        }
        __syncthreads();
        if (active && c > k) sum += column[k & 1][r] * column[k & 1][c];
    }
}

// One warp solves each remaining row against the diagonal tile.
__global__ void solve(double* a, const double* sums, int n, int base) {
    __shared__ double diag[tile][tile + 1];
    int c = threadIdx.x;
    for (int i = threadIdx.y; i < tile; i += 8)
        diag[i][c] = a[size_t(base + i) * n + base + c];
    __syncthreads();
    int r = base + tile + blockIdx.x * 8 + threadIdx.y;
    if (r >= n) return;
    size_t idx = size_t(r) * n + base + c;
    double value = a[idx], sum = sums[idx];
    #pragma unroll
    for (int k = 0; k < tile; ++k) {
        double l = diag[c][k];
        double result = c == k ? (value - sum) / l : 0;
        double entry = __shfl_sync(0xffffffff, result, k);
        if (c == k) a[idx] = entry;
        if (c > k) sum += entry * l;
    }
}

bool choleskyDecomposition(double* a, double* sums, int n, int* failure) {
    for (int base = 0; base < n; base += tile) {
        diagonal<<<1, dim3(tile, tile)>>>(a, sums, n, base, failure);
        int remaining = n - base - tile;
        if (remaining <= 0) break;
        solve<<<(remaining + 7) / 8, dim3(tile, 8)>>>(a, sums, n, base);
        int blocks = (remaining + tile - 1) / tile;
        product<Product::Update><<<dim3(blocks, blocks), dim3(8, 8)>>>(a, sums, n, base + tile);
    }
    check(cudaGetLastError());
    int info;
    check(cudaMemcpy(&info, failure, sizeof(info), cudaMemcpyDeviceToHost));
    if (info < n) {
        printf("Error: Matrix is not positive definite at diagonal element %d\n", info);
        return false;
    }
    return true;
}

bool validateCholesky(const double* a, const double* original, int n) {
    DeviceBuffer<unsigned long long> errors(2);
    check(cudaMemset(errors.data, 0, 2 * sizeof(double)));
    int blocks = (n + tile - 1) / tile;
    if (n) product<Product::Validate><<<dim3(blocks, blocks), dim3(8, 8)>>>(
        a, nullptr, n, 0, original, errors.data);
    check(cudaGetLastError());
    double maxima[2];
    check(cudaMemcpy(maxima, errors.data, sizeof(maxima), cudaMemcpyDeviceToHost));
    double maxError = maxima[0], relError = maxima[1];
    printf("Max absolute error: %.10e\n", maxError);
    printf("Max relative error: %.10e\n", relError);
    
    // Check if error is within tolerance
    if (relError > 1e-6) {
        printf("Validation failed: relative error too large\n");
        return false;
    }
    
    return true;
}

void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -n <num>     Matrix size (default: 512)\n");
    printf("  -v           Enable validation\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

int main(int argc, char** argv) {
    size_t n = 512;
    bool validate = false;
    bool printResults = false;
    
    // Parse command line arguments
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            n = atoi(argv[++i]);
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
    
    printf("Cholesky Decomposition Benchmark\n");
    printf("Matrix size: %zu x %zu\n", n, n);
    printf("Validation: %s\n", validate ? "enabled" : "disabled");
    
    if (n > 65535 * tile) {
        fprintf(stderr, "Invalid matrix size\n");
        return 1;
    }
    const size_t count = n * n, bytes = count * sizeof(double);
    DeviceBuffer<double> A(count), scratch(count), original(validate ? count : 0);
    DeviceBuffer<int> failure(1);
    printf("Generating positive definite matrix...\n");
    int size = static_cast<int>(n);
    check(cudaMemcpy(failure.data, &size, sizeof(size), cudaMemcpyHostToDevice));
    if (n) {
        randomMatrix<<<(count + 255) / 256, 256>>>(scratch.data, count);
        int blocks = (n + tile - 1) / tile;
        check(cudaMemset(A.data, 0, bytes));
        product<Product::Generate><<<dim3(blocks, blocks), dim3(8, 8)>>>(
            scratch.data, A.data, size, 0);
        check(cudaGetLastError());
        if (validate) check(cudaMemcpy(original.data, A.data, bytes, cudaMemcpyDeviceToDevice));
        check(cudaMemset(scratch.data, 0, bytes));
    }
    check(cudaDeviceSynchronize());

    // Perform Cholesky decomposition
    printf("Computing Cholesky decomposition...\n");
    auto start = std::chrono::high_resolution_clock::now();
    
    bool success = choleskyDecomposition(A.data, scratch.data, size, failure.data);
    
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> duration = end - start;
    
    if (!success) {
        printf("Cholesky decomposition failed\n");
        return 1;
    }
    
    printf("Computation time: %.3f ms\n", duration.count() * 1000);
    
    // Calculate GFLOPS (approximately n³/3 operations for Cholesky)
    double ops = (double)n * n * n / 3.0;
    double gflops = ops / duration.count() / 1e9;
    printf("Performance: %.3f GFLOPS\n", gflops);
    
    // Print results for external validation
    if (printResults) {
        std::vector<double> result(count);
        if (n) check(cudaMemcpy(result.data(), A.data, bytes, cudaMemcpyDeviceToHost));
        print_results(result, "CholeskyL");
    }
    
    // Validation
    if (validate) {
        printf("Validating result...\n");
        bool valid = validateCholesky(A.data, original.data, size);
        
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
