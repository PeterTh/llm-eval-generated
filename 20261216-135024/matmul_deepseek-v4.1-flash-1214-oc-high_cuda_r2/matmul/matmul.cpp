#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "../common/results_output.hpp"

// Generate pseudo-random values for matrix initialization
constexpr double getPseudoRndValue(const size_t N, const size_t i, const size_t j) noexcept {
    return (((i + 1) * (i + j + 1) * 1299709) % (N * N)) / static_cast<double>(N * N);
}

void initMatrix(std::vector<double>& mat, const size_t N) {
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            mat[i * N + j] = getPseudoRndValue(N, i, j);
        }
    }
}

namespace {

constexpr int kBlockSize = 64;
constexpr int kBlockK = 32;
constexpr int kThreads = 16;
constexpr int kThreadTile = 4;

__global__ __launch_bounds__(kThreads * kThreads)
void matmulKernel(const double* __restrict__ A,
                  const double* __restrict__ B,
                  double* __restrict__ C,
                  const size_t N) {
    __shared__ double As[kBlockK][kBlockSize + 1];
    __shared__ double Bs[kBlockK][kBlockSize + 1];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * kThreads + tx;
    const size_t rowBase = static_cast<size_t>(blockIdx.y) * kBlockSize;
    const size_t colBase = static_cast<size_t>(blockIdx.x) * kBlockSize;

    double acc[kThreadTile][kThreadTile];
    #pragma unroll
    for (int i = 0; i < kThreadTile; ++i) {
        #pragma unroll
        for (int j = 0; j < kThreadTile; ++j) {
            acc[i][j] = 0.0;
        }
    }

    for (size_t k0 = 0; k0 < N; k0 += kBlockK) {
        #pragma unroll
        for (int l = tid; l < kBlockSize * kBlockK; l += kThreads * kThreads) {
            const int m = l / kBlockK;
            const int k = l % kBlockK;
            const size_t gm = rowBase + static_cast<size_t>(m);
            const size_t gk = k0 + static_cast<size_t>(k);
            As[k][m] = (gm < N && gk < N) ? A[gm * N + gk] : 0.0;
        }

        #pragma unroll
        for (int l = tid; l < kBlockSize * kBlockK; l += kThreads * kThreads) {
            const int k = l / kBlockSize;
            const int n = l % kBlockSize;
            const size_t gk = k0 + static_cast<size_t>(k);
            const size_t gn = colBase + static_cast<size_t>(n);
            Bs[k][n] = (gk < N && gn < N) ? B[gk * N + gn] : 0.0;
        }

        __syncthreads();

        #pragma unroll 1
        for (int k = 0; k < kBlockK; ++k) {
            double a[kThreadTile];
            double b[kThreadTile];
            #pragma unroll
            for (int i = 0; i < kThreadTile; ++i) {
                a[i] = As[k][ty + i * kThreads];
            }
            #pragma unroll
            for (int j = 0; j < kThreadTile; ++j) {
                b[j] = Bs[k][tx + j * kThreads];
            }
            #pragma unroll
            for (int i = 0; i < kThreadTile; ++i) {
                #pragma unroll
                for (int j = 0; j < kThreadTile; ++j) {
                    acc[i][j] = fma(a[i], b[j], acc[i][j]);
                }
            }
        }

        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < kThreadTile; ++i) {
        const size_t row = rowBase + static_cast<size_t>(ty + i * kThreads);
        if (row >= N) {
            continue;
        }
        #pragma unroll
        for (int j = 0; j < kThreadTile; ++j) {
            const size_t col = colBase + static_cast<size_t>(tx + j * kThreads);
            if (col < N) {
                C[row * N + col] = acc[i][j];
            }
        }
    }
}

struct DeviceState {
    double* a = nullptr;
    double* b = nullptr;
    double* c = nullptr;
    double* pinnedA = nullptr;
    double* pinnedB = nullptr;
    double* pinnedC = nullptr;
    size_t capacity = 0;
    cudaStream_t stream = nullptr;
};

DeviceState& deviceState() {
    static DeviceState state;
    return state;
}

bool ensureCapacity(size_t elements, bool needPinned) {
    DeviceState& s = deviceState();
    if (s.capacity >= elements && s.stream != nullptr && (!needPinned || s.pinnedA != nullptr)) {
        return true;
    }
    if (s.capacity < elements) {
        if (s.a != nullptr) cudaFree(s.a);
        if (s.b != nullptr) cudaFree(s.b);
        if (s.c != nullptr) cudaFree(s.c);
        if (s.pinnedA != nullptr) cudaFreeHost(s.pinnedA);
        if (s.pinnedB != nullptr) cudaFreeHost(s.pinnedB);
        if (s.pinnedC != nullptr) cudaFreeHost(s.pinnedC);
        s.a = s.b = s.c = nullptr;
        s.pinnedA = s.pinnedB = s.pinnedC = nullptr;
        s.capacity = 0;

        const size_t bytes = elements * sizeof(double);
        if (cudaMalloc(&s.a, bytes) != cudaSuccess ||
            cudaMalloc(&s.b, bytes) != cudaSuccess ||
            cudaMalloc(&s.c, bytes) != cudaSuccess) {
            return false;
        }
        s.capacity = elements;
    }
    if (needPinned && s.pinnedA == nullptr) {
        const size_t bytes = s.capacity * sizeof(double);
        if (cudaMallocHost(&s.pinnedA, bytes) != cudaSuccess ||
            cudaMallocHost(&s.pinnedB, bytes) != cudaSuccess ||
            cudaMallocHost(&s.pinnedC, bytes) != cudaSuccess) {
            return false;
        }
    }
    if (s.stream == nullptr) {
        if (cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking) != cudaSuccess) {
            return false;
        }
    }
    return true;
}

void prepareCuda(size_t N) {
    if (N > 0) {
        ensureCapacity(N * N, false);
    }
}

void launchMultiply(const double* hA, const double* hB, double* hC, size_t N) {
    DeviceState& s = deviceState();
    const size_t bytes = N * N * sizeof(double);
    cudaMemcpyAsync(s.a, hA, bytes, cudaMemcpyHostToDevice, s.stream);
    cudaMemcpyAsync(s.b, hB, bytes, cudaMemcpyHostToDevice, s.stream);

    const dim3 block(kThreads, kThreads);
    const dim3 grid(static_cast<unsigned int>((N + kBlockSize - 1) / kBlockSize),
                    static_cast<unsigned int>((N + kBlockSize - 1) / kBlockSize));
    matmulKernel<<<grid, block, 0, s.stream>>>(s.a, s.b, s.c, N);

    cudaMemcpyAsync(hC, s.c, bytes, cudaMemcpyDeviceToHost, s.stream);
    cudaStreamSynchronize(s.stream);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
    }
}

void initMatrixRaw(double* mat, const size_t N) {
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            mat[i * N + j] = getPseudoRndValue(N, i, j);
        }
    }
}

bool validateResultRaw(const double* A, const double* B, const double* C, const size_t N) {
    if (N == 0) {
        return true;
    }
    constexpr size_t checkPoints[] = {0, 1, 2, 3, 4};
    for (size_t pi = 0; pi < 5; ++pi) {
        for (size_t pj = 0; pj < 5; ++pj) {
            const size_t i = checkPoints[pi] % N;
            const size_t j = checkPoints[pj] % N;
            double expected = 0.0;
            for (size_t k = 0; k < N; ++k) {
                expected += A[i * N + k] * B[k * N + j];
            }
            const double actual = C[i * N + j];
            const double relError = std::abs((actual - expected) / (expected + 1e-10));
            if (relError > 1e-6) {
                printf("Validation failed at (%zu, %zu): expected %.10f, got %.10f (error: %.10e)\n",
                       i, j, expected, actual, relError);
                return false;
            }
        }
    }
    return true;
}

} // namespace

void matrixMultiply(const std::vector<double>& A, const std::vector<double>& B,
                    std::vector<double>& C, const size_t N) {
    if (N == 0) {
        return;
    }
    if (!ensureCapacity(N * N, true)) {
        fprintf(stderr, "CUDA allocation failed\n");
        return;
    }
    DeviceState& s = deviceState();
    const size_t bytes = N * N * sizeof(double);
    std::memcpy(s.pinnedA, A.data(), bytes);
    std::memcpy(s.pinnedB, B.data(), bytes);
    launchMultiply(s.pinnedA, s.pinnedB, s.pinnedC, N);
    std::memcpy(C.data(), s.pinnedC, bytes);
}

// Simple validation: compute a single element and compare
bool validateResult(const std::vector<double>& A, const std::vector<double>& B,
                   const std::vector<double>& C, const size_t N) {
    // Check a few random positions
    constexpr size_t checkPoints[] = {0, 1, 2, 3, 4};
    
    for (size_t pi = 0; pi < 5; ++pi) {
        for (size_t pj = 0; pj < 5; ++pj) {
            const size_t i = checkPoints[pi] % N;
            const size_t j = checkPoints[pj] % N;
            
            double expected = 0.0;
            for (size_t k = 0; k < N; ++k) {
                expected += A[i * N + k] * B[k * N + j];
            }
            
            const double actual = C[i * N + j];
            const double relError = std::abs((actual - expected) / (expected + 1e-10));
            
            if (relError > 1e-6) {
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
    
    // Allocate pinned host matrices and device work buffers
    double* hA = nullptr;
    double* hB = nullptr;
    double* hC = nullptr;
    const size_t elements = N * N;
    if (elements > 0) {
        if (cudaMallocHost(&hA, elements * sizeof(double)) != cudaSuccess ||
            cudaMallocHost(&hB, elements * sizeof(double)) != cudaSuccess ||
            cudaMallocHost(&hC, elements * sizeof(double)) != cudaSuccess) {
            fprintf(stderr, "Host allocation failed\n");
            return 1;
        }
    }
    prepareCuda(N);

    // Initialize matrices
    printf("Initializing matrices...\n");
    initMatrixRaw(hA, N);
    initMatrixRaw(hB, N);

    // Perform matrix multiplication
    printf("Computing matrix multiplication...\n");
    auto start = std::chrono::high_resolution_clock::now();

    if (N > 0) {
        launchMultiply(hA, hB, hC, N);
    }

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    printf("Computation time: %ld ms\n", duration.count());

    // Calculate GFLOPS
    double gflops = (2.0 * N * N * N) / (duration.count() / 1000.0) / 1e9;
    printf("Performance: %.3f GFLOPS\n", gflops);

    // Print results for external validation
    if (printResults) {
        std::vector<double> C;
        if (elements > 0) {
            C.assign(hC, hC + elements);
        }
        print_results(C, "MatrixC");
    }

    // Validation
    int status = 0;
    if (validate) {
        printf("Validating result...\n");
        bool valid = validateResultRaw(hA, hB, hC, N);

        if (valid) {
            printf("Validation: PASSED\n");
        } else {
            printf("Validation: FAILED\n");
            status = 1;
        }
    }

    if (elements > 0) {
        cudaFreeHost(hA);
        cudaFreeHost(hB);
        cudaFreeHost(hC);
    }
    return status;
}
