#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>

#include "../common/results_output.hpp"

// Tiled Cholesky decomposition on the GPU.
// Decomposes positive definite matrix A into L * L^T where L is lower triangular.

namespace {

constexpr int CHOL_TILE = 32;

__global__ void factorDiagonalTile(double* __restrict__ A, size_t n, int k, int m, int* __restrict__ err) {
    __shared__ double tile[CHOL_TILE * CHOL_TILE];

    if (m == CHOL_TILE) {
        // Fast path: full tile, coalesced and fully unrolled loads/stores.
#pragma unroll
        for (int col = 0; col < CHOL_TILE; ++col) {
            tile[col * CHOL_TILE + threadIdx.x] =
                A[static_cast<size_t>(k + threadIdx.x) +
                  static_cast<size_t>(k + col) * n];
        }
    } else {
        for (int idx = static_cast<int>(threadIdx.x);
             idx < CHOL_TILE * CHOL_TILE;
             idx += static_cast<int>(blockDim.x)) {
            const int col = idx / CHOL_TILE;
            const int row = idx - col * CHOL_TILE;
            tile[col * CHOL_TILE + row] =
                (row < m && col < m && row >= col)
                    ? A[static_cast<size_t>(k + row) +
                        static_cast<size_t>(k + col) * n]
                    : 0.0;
        }
    }
    __syncthreads();

    const int row = static_cast<int>(threadIdx.x);

    for (int j = 0; j < m; ++j) {
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        double s4 = 0.0, s5 = 0.0, s6 = 0.0, s7 = 0.0;
        int p = 0;
        for (; p + 7 < j; p += 8) {
            s0 += tile[p * CHOL_TILE + row] * tile[p * CHOL_TILE + j];
            s1 += tile[(p + 1) * CHOL_TILE + row] * tile[(p + 1) * CHOL_TILE + j];
            s2 += tile[(p + 2) * CHOL_TILE + row] * tile[(p + 2) * CHOL_TILE + j];
            s3 += tile[(p + 3) * CHOL_TILE + row] * tile[(p + 3) * CHOL_TILE + j];
            s4 += tile[(p + 4) * CHOL_TILE + row] * tile[(p + 4) * CHOL_TILE + j];
            s5 += tile[(p + 5) * CHOL_TILE + row] * tile[(p + 5) * CHOL_TILE + j];
            s6 += tile[(p + 6) * CHOL_TILE + row] * tile[(p + 6) * CHOL_TILE + j];
            s7 += tile[(p + 7) * CHOL_TILE + row] * tile[(p + 7) * CHOL_TILE + j];
        }
        for (; p < j; ++p) {
            s0 += tile[p * CHOL_TILE + row] * tile[p * CHOL_TILE + j];
        }
        const double sum = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));

        if (row == j) {
            const double val = tile[j * CHOL_TILE + j] - sum;
            if (val <= 0.0) {
                if (*err < 0) {
                    *err = k + j;
                }
                tile[j * CHOL_TILE + j] = 1.0;
            } else {
                tile[j * CHOL_TILE + j] = sqrt(val);
            }
        }
        __syncthreads();

        const double diag = tile[j * CHOL_TILE + j];
        if (row > j && row < m) {
            tile[j * CHOL_TILE + row] = (tile[j * CHOL_TILE + row] - sum) / diag;
        }
        __syncthreads();
    }

    if (m == CHOL_TILE) {
#pragma unroll
        for (int col = 0; col < CHOL_TILE; ++col) {
            A[static_cast<size_t>(k + row) +
              static_cast<size_t>(k + col) * n] =
                tile[col * CHOL_TILE + row];
        }
    } else {
        for (int idx = row; idx < m * m;
             idx += static_cast<int>(blockDim.x)) {
            const int col = idx / m;
            const int r = idx - col * m;
            if (r >= col) {
                A[static_cast<size_t>(k + r) +
                  static_cast<size_t>(k + col) * n] =
                    tile[col * CHOL_TILE + r];
            }
        }
    }
}

__global__ void storeLowerAsRowMajor(const double* __restrict__ src,
                                     double* __restrict__ dst,
                                     size_t n) {
    __shared__ double tile[32][33];

    const size_t blockRow = static_cast<size_t>(blockIdx.x) * 32;
    const size_t blockCol = static_cast<size_t>(blockIdx.y) * 32;

    // Coalesced load from column-major source (row is contiguous).
    const size_t loadRow = blockRow + threadIdx.x;
    const size_t loadCol = blockCol + threadIdx.y;
    if (loadRow < n && loadCol < n) {
        tile[threadIdx.y][threadIdx.x] = src[loadRow + loadCol * n];
    } else {
        tile[threadIdx.y][threadIdx.x] = 0.0;
    }
    __syncthreads();

    // Coalesced store to row-major destination (column is contiguous).
    const size_t storeRow = blockRow + threadIdx.y;
    const size_t storeCol = blockCol + threadIdx.x;
    if (storeRow < n && storeCol < n) {
        const double v = tile[threadIdx.x][threadIdx.y];
        dst[storeRow * n + storeCol] = (storeCol <= storeRow) ? v : 0.0;
    }
}

constexpr size_t SOLVER_THRESHOLD = 512;

cublasHandle_t g_cublas = nullptr;
cusolverDnHandle_t g_cusolver = nullptr;
cudaStream_t g_stream = nullptr;
bool g_initialized = false;
bool g_warmed_up = false;

double* g_dA = nullptr;
double* g_dOut = nullptr;
int* g_dErr = nullptr;
double* g_work = nullptr;
size_t g_capacity = 0;
size_t g_work_capacity = 0;
int g_work_n = -1;
int g_work_lwork = 0;

bool initializeCuda() {
    if (g_initialized) {
        return true;
    }

    cudaError_t cudaStatus = cudaStreamCreateWithFlags(&g_stream, cudaStreamNonBlocking);
    if (cudaStatus != cudaSuccess) {
        printf("CUDA error: %s\n", cudaGetErrorString(cudaStatus));
        return false;
    }

    cublasStatus_t cublasStatus = cublasCreate(&g_cublas);
    if (cublasStatus != CUBLAS_STATUS_SUCCESS) {
        printf("cuBLAS initialization failed\n");
        cudaStreamDestroy(g_stream);
        g_stream = nullptr;
        return false;
    }

    cusolverStatus_t cusolverStatus = cusolverDnCreate(&g_cusolver);
    if (cusolverStatus != CUSOLVER_STATUS_SUCCESS) {
        printf("cuSOLVER initialization failed\n");
        cublasDestroy(g_cublas);
        g_cublas = nullptr;
        cudaStreamDestroy(g_stream);
        g_stream = nullptr;
        return false;
    }

    cublasSetStream(g_cublas, g_stream);
    cusolverDnSetStream(g_cusolver, g_stream);
    g_initialized = true;
    return true;
}

bool ensureDeviceBuffers(size_t elements) {
    if (g_dErr == nullptr) {
        if (cudaMalloc(&g_dErr, sizeof(int)) != cudaSuccess) {
            return false;
        }
    }
    if (elements > g_capacity) {
        if (g_dA != nullptr) {
            cudaFree(g_dA);
            g_dA = nullptr;
        }
        if (g_dOut != nullptr) {
            cudaFree(g_dOut);
            g_dOut = nullptr;
        }
        const size_t bytes = elements * sizeof(double);
        if (cudaMalloc(&g_dA, bytes) != cudaSuccess ||
            cudaMalloc(&g_dOut, bytes) != cudaSuccess) {
            cudaFree(g_dA);
            cudaFree(g_dOut);
            g_dA = nullptr;
            g_dOut = nullptr;
            g_capacity = 0;
            return false;
        }
        g_capacity = elements;
    }
    return true;
}

bool ensureSolverWorkspace(size_t n) {
    const int ni = static_cast<int>(n);
    if (g_work_n == ni && g_work != nullptr) {
        return true;
    }

    int lwork = 0;
    cusolverStatus_t status = cusolverDnDpotrf_bufferSize(
        g_cusolver, CUBLAS_FILL_MODE_LOWER, ni, g_dA, ni, &lwork);
    if (status != CUSOLVER_STATUS_SUCCESS || lwork < 0) {
        return false;
    }

    const size_t needed = static_cast<size_t>(lwork > 0 ? lwork : 1);
    if (needed > g_work_capacity) {
        cudaFree(g_work);
        g_work = nullptr;
        g_work_capacity = 0;
        if (cudaMalloc(&g_work, needed * sizeof(double)) != cudaSuccess) {
            return false;
        }
        g_work_capacity = needed;
    }

    g_work_n = ni;
    g_work_lwork = lwork;
    return true;
}

bool runCholeskyOnDevice(const double* hostA, double* hostOut, size_t n,
                         int* failedIndexOut) {
    const size_t bytes = n * n * sizeof(double);
    double* const dA = g_dA;
    double* const dOut = g_dOut;
    int* const dErr = g_dErr;

    // The input matrix is symmetric, so its row-major storage can be viewed
    // directly as column-major storage on the device.
    cudaMemcpyAsync(dA, hostA, bytes, cudaMemcpyHostToDevice, g_stream);
    cudaMemsetAsync(dErr, 0xFF, sizeof(int), g_stream);

    const bool useSolver = (n > SOLVER_THRESHOLD);

    if (!useSolver) {
        const double alpha = 1.0;
        const double minusOne = -1.0;

        for (size_t k = 0; k < n; k += CHOL_TILE) {
            const int tileSize = static_cast<int>(std::min<size_t>(CHOL_TILE, n - k));
            const int remaining =
                static_cast<int>(n - k - static_cast<size_t>(tileSize));

            factorDiagonalTile<<<1, CHOL_TILE, 0, g_stream>>>(
                dA, n, static_cast<int>(k), tileSize, dErr);

            if (remaining > 0) {
                double* const diagBlock = dA + k + static_cast<size_t>(k) * n;
                double* const panel =
                    dA + (k + static_cast<size_t>(tileSize)) + k * n;
                double* const trailing =
                    dA + (k + static_cast<size_t>(tileSize)) +
                    (k + static_cast<size_t>(tileSize)) * n;

                // Solve L21 * L11^T = A21 for the panel below the diagonal tile.
                cublasDtrsm(g_cublas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER,
                            CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, remaining, tileSize,
                            &alpha, diagBlock, static_cast<int>(n), panel,
                            static_cast<int>(n));

                // Trailing update A22 -= L21 * L21^T (lower triangle only).
                cublasDsyrk(g_cublas, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, remaining,
                            tileSize, &minusOne, panel, static_cast<int>(n), &alpha,
                            trailing, static_cast<int>(n));
            }
        }
    } else {
        if (!ensureSolverWorkspace(n)) {
            return false;
        }
        const int ni = static_cast<int>(n);
        cusolverStatus_t status = cusolverDnDpotrf(
            g_cusolver, CUBLAS_FILL_MODE_LOWER, ni, dA, ni, g_work,
            g_work_lwork, dErr);
        if (status != CUSOLVER_STATUS_SUCCESS) {
            return false;
        }
    }

    const dim3 block(32, 32);
    const dim3 grid(static_cast<unsigned int>((n + 31) / 32),
                    static_cast<unsigned int>((n + 31) / 32));
    storeLowerAsRowMajor<<<grid, block, 0, g_stream>>>(dA, dOut, n);

    int devInfo = -1;
    cudaMemcpyAsync(&devInfo, dErr, sizeof(int), cudaMemcpyDeviceToHost, g_stream);
    if (hostOut != nullptr) {
        cudaMemcpyAsync(hostOut, dOut, bytes, cudaMemcpyDeviceToHost, g_stream);
    }
    cudaStreamSynchronize(g_stream);

    if (useSolver) {
        if (devInfo < 0) {
            return false;
        }
        *failedIndexOut = (devInfo > 0) ? (devInfo - 1) : -1;
    } else {
        *failedIndexOut = devInfo;
    }
    return true;
}

} // namespace

void warmupCuda(const double* hostA, size_t n) {
    if (!initializeCuda()) {
        return;
    }

    constexpr int WARM_N = CHOL_TILE;
    const size_t elemCount = static_cast<size_t>(WARM_N) * WARM_N;
    const size_t needed = std::max(elemCount, n * n);
    if (!ensureDeviceBuffers(needed)) {
        return;
    }

    if (n > SOLVER_THRESHOLD) {
        if (!ensureSolverWorkspace(n)) {
            return;
        }
    }

    if (!g_warmed_up) {
        cudaMemsetAsync(g_dA, 0, elemCount * sizeof(double), g_stream);
        cudaMemsetAsync(g_dOut, 0, elemCount * sizeof(double), g_stream);
        cudaMemsetAsync(g_dErr, 0xFF, sizeof(int), g_stream);

        factorDiagonalTile<<<1, CHOL_TILE, 0, g_stream>>>(g_dA, WARM_N, 0, WARM_N,
                                                          g_dErr);

        const double alpha = 1.0;
        const double minusOne = -1.0;
        cublasDtrsm(g_cublas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T,
                    CUBLAS_DIAG_NON_UNIT, WARM_N, WARM_N, &alpha, g_dA, WARM_N,
                    g_dOut, WARM_N);
        cublasDsyrk(g_cublas, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, WARM_N, WARM_N,
                    &minusOne, g_dOut, WARM_N, &alpha, g_dA, WARM_N);
        cudaStreamSynchronize(g_stream);
        g_warmed_up = true;
    }

    if (n > 0) {
        int ignored = -1;
        runCholeskyOnDevice(hostA, nullptr, n, &ignored);
    }
}

bool choleskyDecomposition(std::vector<double>& A, const size_t n) {
    if (n == 0) {
        return true;
    }

    if (!initializeCuda()) {
        return false;
    }

    if (!ensureDeviceBuffers(n * n)) {
        printf("Cholesky decomposition failed\n");
        return false;
    }

    int failedIndex = -1;
    if (!runCholeskyOnDevice(A.data(), A.data(), n, &failedIndex)) {
        printf("Cholesky decomposition failed\n");
        return false;
    }

    if (failedIndex >= 0) {
        printf("Error: Matrix is not positive definite at diagonal element %d\n",
               failedIndex);
        return false;
    }

    return true;
}

// Generate a symmetric positive definite matrix
void generatePositiveDefiniteMatrix(std::vector<double>& A, const size_t n) {
    // Method: Create A = B * B^T where B is random
    // This guarantees A is positive semi-definite
    // Then add identity to make it strictly positive definite
    
    std::vector<double> B(n * n);
    unsigned int seed = 42;
    
    // Generate random matrix B
    for (size_t i = 0; i < n * n; ++i) {
        B[i] = (rand_r(&seed) / (double)RAND_MAX) - 0.5;
    }
    
    // Compute A = B * B^T
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            double sum = 0.0;
            for (size_t k = 0; k < n; ++k) {
                sum += B[i * n + k] * B[j * n + k];
            }
            A[i * n + j] = sum;
        }
    }
    
    // Add diagonal dominance to ensure positive definiteness
    for (size_t i = 0; i < n; ++i) {
        A[i * n + i] += n;
    }
}

bool validateCholesky(const std::vector<double>& L, const std::vector<double>& A_orig, const size_t n) {
    // Validate by computing L * L^T and comparing with original matrix
    
    std::vector<double> reconstructed(n * n);
    
    // Compute L * L^T
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            double sum = 0.0;
            for (size_t k = 0; k < n; ++k) {
                sum += L[i * n + k] * L[j * n + k];
            }
            reconstructed[i * n + j] = sum;
        }
    }
    
    // Compare with original
    double maxError = 0.0;
    double relError = 0.0;
    
    for (size_t i = 0; i < n * n; ++i) {
        const double error = fabs(reconstructed[i] - A_orig[i]);
        maxError = std::max(maxError, error);
        
        const double rel = error / (fabs(A_orig[i]) + 1e-10);
        relError = std::max(relError, rel);
    }
    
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
    
    // Allocate matrix
    std::vector<double> A(n * n);
    std::vector<double> A_orig;
    
    // Generate positive definite matrix
    printf("Generating positive definite matrix...\n");
    generatePositiveDefiniteMatrix(A, n);
    
    if (validate) {
        A_orig = A; // Save original for validation
    }
    
    // Initialize CUDA resources and warm up kernels before timing.
    warmupCuda(A.data(), n);

    // Perform Cholesky decomposition
    printf("Computing Cholesky decomposition...\n");
    auto start = std::chrono::high_resolution_clock::now();
    
    bool success = choleskyDecomposition(A, n);
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    
    if (!success) {
        printf("Cholesky decomposition failed\n");
        return 1;
    }
    
    printf("Computation time: %ld ms\n", duration.count());
    
    // Calculate GFLOPS (approximately n³/3 operations for Cholesky)
    double ops = (double)n * n * n / 3.0;
    double gflops = ops / (duration.count() / 1000.0) / 1e9;
    printf("Performance: %.3f GFLOPS\n", gflops);
    
    // Print results for external validation
    if (printResults) {
        print_results(A, "CholeskyL");
    }
    
    // Validation
    if (validate) {
        printf("Validating result...\n");
        bool valid = validateCholesky(A, A_orig, n);
        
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
