#include <cstdint>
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

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
        exit(EXIT_FAILURE);
    }
}

void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cuBLAS error %d\n", int(status));
        exit(EXIT_FAILURE);
    }
}

void check(cusolverStatus_t status) {
    if (status != CUSOLVER_STATUS_SUCCESS) {
        fprintf(stderr, "cuSOLVER error %d\n", int(status));
        exit(EXIT_FAILURE);
    }
}

template<class T>
struct DeviceBuffer {
    T* data = nullptr;
    explicit DeviceBuffer(size_t count) {
        if (count) check(cudaMalloc(&data, count * sizeof(T)));
    }
    ~DeviceBuffer() { cudaFree(data); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

// Advance the glibc rand_r linear congruential generator by exponentiating
// its affine step modulo 2^32. Each output consumes three consecutive steps.
__global__ void generateRandom(double* b, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    constexpr unsigned a = 1103515245u, c = 12345u;
    unsigned state = 42, mul = a, add = c;
    for (unsigned steps = unsigned(3 * i); steps; steps >>= 1) {
        if (steps & 1) state = state * mul + add;
        add *= mul + 1;
        mul *= mul;
    }
    state = a * state + c;
    unsigned value = (state >> 16) & 2047;
    for (int j = 0; j < 2; ++j) {
        state = a * state + c;
        value = (value << 10) | ((state >> 16) & 1023);
    }
    b[i] = double(value) / RAND_MAX - 0.5;
}

// Row-major lower triangles are column-major upper triangles to both libraries.
// Form only the independent entries of X X^T.
void gramMatrix(cublasHandle_t blas, const double* x, double* result, int n) {
    const double one = 1, zero = 0;
    check(cublasDsyrk(blas, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T,
                      n, n, &one, x, n, &zero, result, n));
}

__global__ void addDiagonal(double* matrix, int n) {
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) matrix[i * (n + 1ull)] += n;
}

__global__ void zeroUpper(double* matrix, int n) {
    const size_t row = blockIdx.x * blockDim.y + threadIdx.y;
    const size_t col = blockIdx.y * blockDim.x + threadIdx.x;
    if (row < col && col < n) matrix[row * n + col] = 0;
}

__global__ void compareLower(const double* orig, const double* product,
                             int n, double* maxima) {
    const size_t row = blockIdx.x;
    if (blockIdx.y * blockDim.x > row) return;
    double absolute = 0, relative = 0;
    for (size_t col = blockIdx.y * blockDim.x + threadIdx.x; col <= row;
         col += gridDim.y * blockDim.x) {
        const size_t i = row * n + col;
        const double error = fabs(product[i] - orig[i]);
        absolute = fmax(absolute, isfinite(error) ? error : HUGE_VAL);
        relative = fmax(relative, isfinite(error) ? error / (fabs(orig[i]) + 1e-10) : HUGE_VAL);
    }
    for (int offset = 16; offset; offset /= 2) {
        absolute = fmax(absolute, __shfl_down_sync(0xffffffff, absolute, offset));
        relative = fmax(relative, __shfl_down_sync(0xffffffff, relative, offset));
    }
    // Nonnegative doubles have the same ordering as their unsigned bit patterns.
    if (threadIdx.x % 32 == 0) {
        auto bits = reinterpret_cast<unsigned long long*>(maxima);
        atomicMax(bits, __double_as_longlong(absolute));
        atomicMax(bits + 1, __double_as_longlong(relative));
    }
}

bool validateCholesky(cublasHandle_t blas, const double* factor, const double* orig, int n) {
    DeviceBuffer<double> product(size_t(n) * n), maxima(2);
    gramMatrix(blas, factor, product.data, n);
    check(cudaMemset(maxima.data, 0, 2 * sizeof(double)));
    compareLower<<<dim3(n, (n + 1023) / 1024), 256>>>(orig, product.data, n, maxima.data);
    check(cudaGetLastError());
    double errors[2];
    check(cudaMemcpy(errors, maxima.data, sizeof(errors), cudaMemcpyDeviceToHost));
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
    
    if (n == 0 || n > SIZE_MAX / sizeof(double) / n) {
        fprintf(stderr, "Invalid matrix size\n");
        return 1;
    }
    const size_t count = n * n;
    cublasHandle_t blas;
    cusolverDnHandle_t solver;
    check(cublasCreate(&blas));
    check(cusolverDnCreate(&solver));
    // scratch holds B during generation and the original matrix during validation.
    DeviceBuffer<double> factor(count), scratch(count);
    DeviceBuffer<int> info(1);
    int workspaceSize;
    check(cusolverDnDpotrf_bufferSize(solver, CUBLAS_FILL_MODE_UPPER, n,
                                      factor.data, n, &workspaceSize));
    DeviceBuffer<double> workspace(workspaceSize);

    printf("Generating positive definite matrix...\n");

    generateRandom<<<(count + 255) / 256, 256>>>(scratch.data, count);
    check(cudaGetLastError());
    gramMatrix(blas, scratch.data, factor.data, n);
    addDiagonal<<<(n + 255) / 256, 256>>>(factor.data, n);
    check(cudaGetLastError());
    if (validate) {
        check(cudaMemcpy(scratch.data, factor.data, count * sizeof(double),
                         cudaMemcpyDeviceToDevice));
    }
    check(cudaDeviceSynchronize());
    printf("Computing Cholesky decomposition...\n");
    const auto start = std::chrono::steady_clock::now();
    check(cusolverDnDpotrf(solver, CUBLAS_FILL_MODE_UPPER, n, factor.data, n,
                           workspace.data, workspaceSize, info.data));
    zeroUpper<<<dim3((n + 7) / 8, (n + 31) / 32), dim3(32, 8)>>>(factor.data, n);
    check(cudaGetLastError());
    int status;
    check(cudaMemcpy(&status, info.data, sizeof(status), cudaMemcpyDeviceToHost));
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    if (status != 0) {
        if (status > 0) {
            printf("Error: Matrix is not positive definite at diagonal element %d\n", status - 1);
        }
        printf("Cholesky decomposition failed\n");
        return 1;
    }
    printf("Computation time: %.3f ms\n", elapsed.count() * 1000);
    const double ops = double(n) * n * n / 3.0;
    printf("Performance: %.3f GFLOPS\n", ops / elapsed.count() / 1e9);

    if (printResults) {
        std::vector<double> host(count);
        check(cudaMemcpy(host.data(), factor.data, count * sizeof(double), cudaMemcpyDeviceToHost));
        print_results(host, "CholeskyL");
    }
    bool valid = true;
    if (validate) {
        printf("Validating result...\n");
        valid = validateCholesky(blas, factor.data, scratch.data, n);
        printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
    }
    check(cusolverDnDestroy(solver));
    check(cublasDestroy(blas));
    return valid ? 0 : 1;
}
