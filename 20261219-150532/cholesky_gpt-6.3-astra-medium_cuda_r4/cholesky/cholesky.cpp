#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>
#include <math_constants.h>
#include <cublas_v2.h>
#include <cusolverDn.h>

#include "../common/results_output.hpp"

template<class Status>
void check(Status status, const char* operation) {
    if (status != 0) {
        fprintf(stderr, "%s failed (status %d)\n", operation, int(status));
        std::exit(EXIT_FAILURE);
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

// glibc rand_r advances its 32-bit LCG three times per result. Exponentiate
// the affine map modulo 2^32 to start each thread at its own sequence index.
__global__ void generateRandom(double* b, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    constexpr unsigned a = 1103515245u, c = 12345u;
    unsigned mul = a * a * a, add = (a * a + a + 1u) * c;
    unsigned state = 42;
    for (size_t offset = i; offset; offset >>= 1) {
        if (offset & 1) state = state * mul + add;
        add *= mul + 1u;
        mul *= mul;
    }
    state = a * state + c;
    unsigned value = (state >> 16) & 2047u;
    state = a * state + c;
    value = (value << 10) | ((state >> 16) & 1023u);
    state = a * state + c;
    value = (value << 10) | ((state >> 16) & 1023u);
    b[i] = double(value) / 2147483647.0 - 0.5;
}

__global__ void shiftDiagonal(double* matrix, int n) {
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size_t(n)) matrix[i * (n + 1ull)] += n;
}

// Row-major X is column-major X^T. SYRK writes just the column-major
// upper triangle, which is the row-major lower triangle used by the benchmark.
void gram(cublasHandle_t blas, const double* x, double* result, int n) {
    const double one = 1.0, zero = 0.0;
    CHECK(cublasDsyrk(blas, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T,
                      n, n, &one, x, n, &zero, result, n));
}

__global__ void compare(const double* original, const double* product,
                        int n, unsigned long long* maxima) {
    const int row = blockIdx.x;
    const int col = blockIdx.y * blockDim.x + threadIdx.x;
    if (blockIdx.y * blockDim.x > unsigned(row)) return;
    double absolute = 0, relative = 0;
    if (col <= row) {
        const size_t i = size_t(row) * n + col;
        absolute = fabs(product[i] - original[i]);
        relative = absolute / (fabs(original[i]) + 1e-10);
        if (!isfinite(relative)) relative = CUDART_INF;
    }
    for (int step = 16; step; step >>= 1) {
        absolute = fmax(absolute, __shfl_down_sync(0xffffffff, absolute, step));
        relative = fmax(relative, __shfl_down_sync(0xffffffff, relative, step));
    }
    // Nonnegative IEEE doubles have the same ordering as unsigned integers.
    if (threadIdx.x % 32 == 0) {
        atomicMax(maxima, (unsigned long long)__double_as_longlong(absolute));
        atomicMax(maxima + 1, (unsigned long long)__double_as_longlong(relative));
    }
}

bool validateCholesky(cublasHandle_t blas, const double* factor,
                      const double* original, int n) {
    DeviceBuffer<double> product(size_t(n) * n);
    DeviceBuffer<unsigned long long> maxima(2);
    CHECK(cudaMemset(maxima.data, 0, 2 * sizeof(double)));
    gram(blas, factor, product.data, n);
    // Both matrices are symmetric, so the lower triangle covers all errors.
    compare<<<dim3(n, (n + 255) / 256), 256>>>(original, product.data, n, maxima.data);
    CHECK(cudaGetLastError());
    double errors[2];
    CHECK(cudaMemcpy(errors, maxima.data, sizeof(errors), cudaMemcpyDeviceToHost));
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
        fprintf(stderr, "Matrix size too large\n");
        return 1;
    }
    const size_t count = n * n;
    const size_t bytes = count * sizeof(double);
    cublasHandle_t blas;
    cusolverDnHandle_t solver;
    CHECK(cublasCreate(&blas));
    CHECK(cusolverDnCreate(&solver));

    printf("Generating positive definite matrix...\n");
    DeviceBuffer<double> matrix(count);
    DeviceBuffer<double> scratch(count);
    DeviceBuffer<int> info(1);
    int workspaceSize = 0;
    if (n) {
        generateRandom<<<(count + 255) / 256, 256>>>(scratch.data, count);
        CHECK(cudaGetLastError());
        // The unused triangle stays zero throughout SYRK and POTRF.
        CHECK(cudaMemset(matrix.data, 0, bytes));
        gram(blas, scratch.data, matrix.data, n);
        shiftDiagonal<<<(n + 255) / 256, 256>>>(matrix.data, n);
        CHECK(cudaGetLastError());
        if (validate) {
            CHECK(cudaMemcpyAsync(scratch.data, matrix.data, bytes, cudaMemcpyDeviceToDevice));
        }
        CHECK(cusolverDnDpotrf_bufferSize(solver, CUBLAS_FILL_MODE_UPPER, n,
                                          matrix.data, n, &workspaceSize));
    }
    // Without validation the random input is dead and can back POTRF's workspace.
    const bool reuse = !validate && size_t(workspaceSize) <= count;
    DeviceBuffer<double> workspace(reuse ? 0 : workspaceSize);
    double* work = reuse ? scratch.data : workspace.data;
    CHECK(cudaDeviceSynchronize());

    printf("Computing Cholesky decomposition...\n");
    const auto start = std::chrono::steady_clock::now();
    int status = 0;
    if (n) {
        CHECK(cusolverDnDpotrf(solver, CUBLAS_FILL_MODE_UPPER, n, matrix.data, n,
                               work, workspaceSize, info.data));
        CHECK(cudaMemcpy(&status, info.data, sizeof(status), cudaMemcpyDeviceToHost));
    }
    const double seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start).count();
    if (status != 0) {
        if (status > 0) {
            printf("Error: Matrix is not positive definite at diagonal element %d\n", status - 1);
        }
        printf("Cholesky decomposition failed\n");
        return 1;
    }
    printf("Computation time: %.3f ms\n", seconds * 1000);
    printf("Performance: %.3f GFLOPS\n", n ? double(n) * n * n / (3e9 * seconds) : 0.0);

    if (printResults) {
        std::vector<double> result(count);
        if (n) CHECK(cudaMemcpy(result.data(), matrix.data, bytes, cudaMemcpyDeviceToHost));
        print_results(result, "CholeskyL");
    }
    bool valid = true;
    if (validate) {
        printf("Validating result...\n");
        if (n) valid = validateCholesky(blas, matrix.data, scratch.data, n);
        else printf("Max absolute error: %.10e\nMax relative error: %.10e\n", 0.0, 0.0);
        printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
    }
    CHECK(cusolverDnDestroy(solver));
    CHECK(cublasDestroy(blas));
    return valid ? 0 : 1;
}
