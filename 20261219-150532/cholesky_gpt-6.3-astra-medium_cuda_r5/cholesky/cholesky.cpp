#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../common/results_output.hpp"

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cusolverDn.h>

template<class Status>
void check(Status status, const char* operation) {
    if (status != 0) {
        fprintf(stderr, "%s failed (status %d)\n", operation, int(status));
        exit(EXIT_FAILURE);
    }
}

#define CHECK(call) check((call), #call)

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

// Row-major lower triangles are column-major upper triangles to CUDA libraries.
// Only this half of each symmetric product is needed, including for validation.
void symmetricProduct(cublasHandle_t blas, int n, const double* input, double* output) {
    const double one = 1.0, zero = 0.0;
    CHECK(cublasDsyrk(blas, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T,
                      n, n, &one, input, n, &zero, output, n));
}

#ifdef __GLIBC__
// glibc rand_r advances a 32-bit linear congruential generator three times
// per sample. Compose powers of the affine map to start at sample i without
// a serial dependency between threads. Unsigned arithmetic wraps modulo 2^32.
__global__ void generateRandom(double* input, size_t count) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    constexpr unsigned a = 1103515245u, b = 12345u;
    unsigned seed = 42, multiplier = a, increment = b;
    for (unsigned steps = 3u * unsigned(i); steps; steps >>= 1) {
        if (steps & 1) seed = multiplier * seed + increment;
        increment *= multiplier + 1;
        multiplier *= multiplier;
    }
    seed = a * seed + b;
    unsigned value = (seed >> 16) & 2047;
    for (int j = 0; j < 2; ++j) {
        seed = a * seed + b;
        value = (value << 10) | ((seed >> 16) & 1023);
    }
    input[i] = value / double(RAND_MAX) - 0.5;
}
#endif

void fillRandom(double* input, size_t count) {
#ifdef __GLIBC__
    generateRandom<<<(count + 255) / 256, 256>>>(input, count);
    CHECK(cudaGetLastError());
#else
    // Other C libraries may implement a different rand_r sequence.
    std::vector<double> random(count);
    unsigned int seed = 42;
    for (double& value : random)
        value = rand_r(&seed) / double(RAND_MAX) - 0.5;
    CHECK(cudaMemcpy(input, random.data(), count * sizeof(double), cudaMemcpyHostToDevice));
#endif
}

__global__ void shiftDiagonal(double* a, int n) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size_t(n)) a[i * (n + 1)] += n;
}

__global__ void measureErrors(const double* original, const double* product,
                              unsigned n, unsigned long long* errors) {
    double absolute = 0, relative = 0;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size_t(n) * n;
         i += gridDim.x * blockDim.x) {
        if (i % n > i / n) continue;
        double error = fabs(product[i] - original[i]);
        if (!isfinite(error)) error = INFINITY;
        absolute = fmax(absolute, error);
        relative = fmax(relative, error / (fabs(original[i]) + 1e-10));
    }
    for (int offset = 16; offset; offset /= 2) {
        absolute = fmax(absolute, __shfl_down_sync(0xffffffff, absolute, offset));
        relative = fmax(relative, __shfl_down_sync(0xffffffff, relative, offset));
    }
    // Unsigned bit order matches numerical order for nonnegative doubles.
    if (threadIdx.x % 32 == 0) {
        atomicMax(errors, (unsigned long long)__double_as_longlong(absolute));
        atomicMax(errors + 1, (unsigned long long)__double_as_longlong(relative));
    }
}

bool validateCholesky(cublasHandle_t blas, const double* factor, const double* original,
                      double* product, size_t n) {
    DeviceBuffer<unsigned long long> maxima(2);
    double errors[2] = {};
    if (n) {
        symmetricProduct(blas, n, factor, product);
        CHECK(cudaMemset(maxima.data, 0, sizeof(errors)));
        int blocks = std::min<size_t>(4096, (n * n + 255) / 256);
        measureErrors<<<blocks, 256>>>(original, product, n, maxima.data);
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
    cublasHandle_t blas;
    cusolverDnHandle_t solver;
    CHECK(cublasCreate(&blas));
    CHECK(cusolverDnCreate(&solver));
    const size_t bytes = n * n * sizeof(double);
    DeviceBuffer<double> factor(n * n), original(validate ? n * n : 0);
    printf("Generating positive definite matrix...\n");
    if (n) {
        // Reuse the validation buffer for B until the product is complete.
        DeviceBuffer<double> temporary(validate ? 0 : n * n);
        double* input = validate ? original.data : temporary.data;
        fillRandom(input, n * n);
        // SYRK and POTRF leave the opposite triangle untouched.
        CHECK(cudaMemset(factor.data, 0, bytes));
        symmetricProduct(blas, n, input, factor.data);
        shiftDiagonal<<<(n + 255) / 256, 256>>>(factor.data, n);
        CHECK(cudaGetLastError());
        if (validate)
            CHECK(cudaMemcpy(original.data, factor.data, bytes, cudaMemcpyDeviceToDevice));
    }

    int workspaceSize = 0;
    if (n)
        CHECK(cusolverDnDpotrf_bufferSize(solver, CUBLAS_FILL_MODE_UPPER, n,
                                          factor.data, n, &workspaceSize));
    DeviceBuffer<double> workspace(workspaceSize);
    DeviceBuffer<int> info(1);
    CHECK(cudaDeviceSynchronize());
    printf("Computing Cholesky decomposition...\n");
    auto start = std::chrono::steady_clock::now();
    int status = 0;
    if (n) {
        CHECK(cusolverDnDpotrf(solver, CUBLAS_FILL_MODE_UPPER, n, factor.data, n,
                               workspace.data, workspaceSize, info.data));
        CHECK(cudaMemcpy(&status, info.data, sizeof(status), cudaMemcpyDeviceToHost));
    }
    std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    if (status != 0) {
        if (status > 0)
            printf("Error: Matrix is not positive definite at diagonal element %d\n", status - 1);
        printf("Cholesky decomposition failed\n");
        return 1;
    }
    printf("Computation time: %.3f ms\n", elapsed.count() * 1000);
    double ops = double(n) * n * n / 3.0;
    printf("Performance: %.3f GFLOPS\n", ops / elapsed.count() / 1e9);

    if (printResults) {
        std::vector<double> result(n * n);
        if (n) CHECK(cudaMemcpy(result.data(), factor.data, bytes, cudaMemcpyDeviceToHost));
        print_results(result, "CholeskyL");
    }

    bool valid = true;
    if (validate) {
        printf("Validating result...\n");
        DeviceBuffer<double> product(n * n);
        valid = validateCholesky(blas, factor.data, original.data, product.data, n);
        printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
    }
    CHECK(cusolverDnDestroy(solver));
    CHECK(cublasDestroy(blas));
    return valid ? 0 : 1;
}
