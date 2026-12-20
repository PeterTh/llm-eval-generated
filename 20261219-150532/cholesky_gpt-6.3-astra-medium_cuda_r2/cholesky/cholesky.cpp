#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../common/results_output.hpp"

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cusolverDn.h>

#define CHECK(call) do {                                                       \
    const auto status = (call);                                                \
    if (status != 0) {                                                         \
        fprintf(stderr, "%s failed (status %d)\n", #call, int(status));         \
        std::exit(EXIT_FAILURE);                                               \
    }                                                                          \
} while (false)

template<class T>
struct DeviceBuffer {
    T* data = nullptr;
    explicit DeviceBuffer(size_t count) {
        if (count) CHECK(cudaMalloc(&data, count * sizeof(T)));
    }
    ~DeviceBuffer() { cudaFree(data); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

constexpr int threads = 256;

#ifdef __GLIBC__
// glibc rand_r consumes three LCG steps per sample. Compose affine maps
// modulo 2^32 to jump directly to each thread's position in the seed-42 stream.
__global__ void randomMatrix(double* b, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    constexpr unsigned a = 1103515245u, c = 12345u;
    unsigned seed = 42, mul = a, add = c;
    for (size_t steps = 3 * i; steps; steps >>= 1) {
        if (steps & 1) seed = mul * seed + add;
        add *= mul + 1;
        mul *= mul;
    }
    seed = a * seed + c;
    unsigned value = (seed >> 16) & 2047;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        seed = a * seed + c;
        value = (value << 10) | ((seed >> 16) & 1023);
    }
    b[i] = double(value) / RAND_MAX - 0.5;
}
#endif

__global__ void addDiagonal(double* matrix, size_t n) {
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) matrix[i * (n + 1)] += n;
}

// Row-major X is column-major X^T. The column-major upper triangle
// therefore holds the row-major lower triangle of X X^T.
void gramMatrix(cublasHandle_t blas, const double* x, double* result, int n) {
    const double one = 1.0, zero = 0.0;
    CHECK(cublasDsyrk(blas, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T,
                      n, n, &one, x, n, &zero, result, n));
}

void generatePositiveDefiniteMatrix(cublasHandle_t blas, double* matrix,
                                    double* random, int n) {
    const size_t count = size_t(n) * n;
#ifdef __GLIBC__
    randomMatrix<<<(count + threads - 1) / threads, threads>>>(random, count);
    CHECK(cudaGetLastError());
#else
    // Other C libraries may define a different rand_r sequence.
    std::vector<double> samples(count);
    unsigned seed = 42;
    for (double& x : samples) x = double(rand_r(&seed)) / RAND_MAX - 0.5;
    CHECK(cudaMemcpy(random, samples.data(), count * sizeof(double), cudaMemcpyHostToDevice));
#endif
    // Both SYRK and POTRF leave the opposite triangle untouched.
    CHECK(cudaMemset(matrix, 0, count * sizeof(double)));
    gramMatrix(blas, random, matrix, n);
    addDiagonal<<<(n + threads - 1) / threads, threads>>>(matrix, n);
    CHECK(cudaGetLastError());
}

__global__ void compareMatrices(const double* reconstructed, const double* original,
                                size_t n, double* errors) {
    const size_t row = blockIdx.y;
    const size_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (blockIdx.x * blockDim.x > row) return;
    double absolute = 0, relative = 0;
    if (col <= row) {
        const size_t i = row * n + col;
        absolute = fabs(reconstructed[i] - original[i]);
        relative = absolute / (fabs(original[i]) + 1e-10);
        if (!isfinite(relative)) absolute = relative = INFINITY;
    }
    for (int offset = 16; offset; offset /= 2) {
        absolute = fmax(absolute, __shfl_down_sync(0xffffffff, absolute, offset));
        relative = fmax(relative, __shfl_down_sync(0xffffffff, relative, offset));
    }
    // Nonnegative IEEE doubles have the same ordering as their unsigned bits.
    if (threadIdx.x % 32 == 0) {
        auto bits = reinterpret_cast<unsigned long long*>(errors);
        atomicMax(bits, __double_as_longlong(absolute));
        atomicMax(bits + 1, __double_as_longlong(relative));
    }
}

bool validateCholesky(cublasHandle_t blas, const double* factor, const double* original,
                      double* scratch, int n) {
    double errors[2] = {};
    if (n) {
        gramMatrix(blas, factor, scratch, n);
        DeviceBuffer<double> maxima(2);
        CHECK(cudaMemset(maxima.data, 0, sizeof(errors)));
        dim3 grid((n + threads - 1) / threads, n);
        compareMatrices<<<grid, threads>>>(scratch, original, n, maxima.data);
        CHECK(cudaGetLastError());
        CHECK(cudaMemcpy(errors, maxima.data, sizeof(errors), cudaMemcpyDeviceToHost));
    }
    printf("Max absolute error: %.10e\n", errors[0]);
    printf("Max relative error: %.10e\n", errors[1]);
    if (errors[1] > 1e-6) {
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
    
    if (n > INT_MAX || (n && n > SIZE_MAX / sizeof(double) / n)) {
        fprintf(stderr, "Invalid matrix size\n");
        return 1;
    }
    const size_t count = n * n;
    const size_t bytes = count * sizeof(double);
    cublasHandle_t blas;
    cusolverDnHandle_t solver;
    CHECK(cublasCreate(&blas));
    CHECK(cusolverDnCreate(&solver));
    DeviceBuffer<double> matrix(count), original(validate ? count : 0);
    printf("Generating positive definite matrix...\n");
    int workspaceSize = 0;
    if (n) {
        CHECK(cusolverDnDpotrf_bufferSize(solver, CUBLAS_FILL_MODE_UPPER,
                                          n, matrix.data, n, &workspaceSize));
    }
    // Reuse the random matrix allocation for solver workspace and validation.
    DeviceBuffer<double> scratch(std::max(count, size_t(workspaceSize)));
    DeviceBuffer<int> info(1);
    if (n) {
        generatePositiveDefiniteMatrix(blas, matrix.data, scratch.data, n);
        if (validate) CHECK(cudaMemcpy(original.data, matrix.data, bytes, cudaMemcpyDeviceToDevice));
    }
    CHECK(cudaDeviceSynchronize());

    printf("Computing Cholesky decomposition...\n");
    const auto start = std::chrono::steady_clock::now();
    int statusCode = 0;
    if (n) {
        CHECK(cusolverDnDpotrf(solver, CUBLAS_FILL_MODE_UPPER, n, matrix.data, n,
                               scratch.data, workspaceSize, info.data));
        // The blocking status copy also waits for the factorization to finish.
        CHECK(cudaMemcpy(&statusCode, info.data, sizeof(int), cudaMemcpyDeviceToHost));
    }
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    if (statusCode != 0) {
        if (statusCode > 0)
            printf("Error: Matrix is not positive definite at diagonal element %d\n", statusCode - 1);
        printf("Cholesky decomposition failed\n");
        return 1;
    }
    printf("Computation time: %.3f ms\n", elapsed.count() * 1000);
    const double ops = double(n) * n * n / 3.0;
    printf("Performance: %.3f GFLOPS\n", ops / elapsed.count() / 1e9);

    if (printResults) {
        std::vector<double> result(count);
        if (n) CHECK(cudaMemcpy(result.data(), matrix.data, bytes, cudaMemcpyDeviceToHost));
        print_results(result, "CholeskyL");
    }
    bool valid = true;
    if (validate) {
        printf("Validating result...\n");
        valid = validateCholesky(blas, matrix.data, original.data, scratch.data, n);
        printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
    }
    CHECK(cusolverDnDestroy(solver));
    CHECK(cublasDestroy(blas));
    return valid ? 0 : 1;
}
