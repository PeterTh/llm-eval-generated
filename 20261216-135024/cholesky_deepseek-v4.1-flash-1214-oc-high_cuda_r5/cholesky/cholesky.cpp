#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <climits>
#include <vector>

#include <cuda_runtime.h>

#include "../common/results_output.hpp"

// Blocked, right-looking Cholesky decomposition on the GPU.
// Decomposes positive definite matrix A into L * L^T where L is lower triangular.

namespace {

constexpr int CHOL_BLOCK = 32;
constexpr int GEMM_BM = 64;
constexpr int GEMM_BN = 64;
constexpr int GEMM_BK = 32;
constexpr int TRSM_ROWS = 16;

__global__ void diagonalFactorKernel(double* __restrict__ A, size_t n,
                                     size_t ib, int m, int* __restrict__ failIdx) {
    __shared__ double s[CHOL_BLOCK][CHOL_BLOCK + 1];
    __shared__ double sInvDiag;
    const int tid = threadIdx.x;

    for (int idx = tid; idx < CHOL_BLOCK * CHOL_BLOCK; idx += blockDim.x) {
        const int r = idx / CHOL_BLOCK;
        const int c = idx - r * CHOL_BLOCK;
        double v = 0.0;
        if (r < m && c < m) {
            v = A[(ib + r) * n + ib + c];
        }
        s[r][c] = v;
    }
    __syncthreads();

    const int tx = tid & 31;
    const int ty = tid >> 5;

    for (int k = 0; k < m; ++k) {
        if (tid == 0) {
            const double val = s[k][k];
            if (val <= 0.0) {
                atomicMin(failIdx, static_cast<int>(ib + k));
                s[k][k] = 1.0;
            } else {
                s[k][k] = sqrt(val);
            }
            sInvDiag = 1.0 / s[k][k];
        }
        __syncthreads();

        const double invDiag = sInvDiag;
        for (int i = k + 1 + tid; i < m; i += blockDim.x) {
            s[i][k] *= invDiag;
        }
        __syncthreads();

        for (int i = k + 1 + ty; i < m; i += 8) {
            for (int j = k + 1 + tx; j <= i; j += 32) {
                s[i][j] -= s[i][k] * s[j][k];
            }
        }
        __syncthreads();
    }

    for (int idx = tid; idx < CHOL_BLOCK * CHOL_BLOCK; idx += blockDim.x) {
        const int r = idx / CHOL_BLOCK;
        const int c = idx - r * CHOL_BLOCK;
        if (r < m && c <= r) {
            A[(ib + r) * n + ib + c] = s[r][c];
        }
    }
}

__global__ void panelTrsmKernel(double* __restrict__ A, size_t n,
                                size_t ib, size_t base, int m) {
    __shared__ double sD[CHOL_BLOCK][CHOL_BLOCK + 1];
    __shared__ double sP[TRSM_ROWS][CHOL_BLOCK + 1];
    __shared__ double sInv[CHOL_BLOCK];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t rowBase = base + static_cast<size_t>(blockIdx.x) * TRSM_ROWS;
    const int rows = static_cast<int>((n - rowBase < TRSM_ROWS) ? (n - rowBase) : TRSM_ROWS);

    for (int idx = tid; idx < CHOL_BLOCK * CHOL_BLOCK; idx += blockDim.x) {
        const int r = idx / CHOL_BLOCK;
        const int c = idx - r * CHOL_BLOCK;
        double v = 0.0;
        if (r < m && c <= r) {
            v = A[(ib + r) * n + ib + c];
        }
        sD[r][c] = v;
    }
    if (tid < m) {
        sInv[tid] = 1.0 / A[(ib + tid) * n + ib + tid];
    }
    for (int idx = tid; idx < TRSM_ROWS * CHOL_BLOCK; idx += blockDim.x) {
        const int r = idx / CHOL_BLOCK;
        const int c = idx - r * CHOL_BLOCK;
        double v = 0.0;
        if (r < rows && c < m) {
            v = A[(rowBase + r) * n + ib + c];
        }
        sP[r][c] = v;
    }
    __syncthreads();

    if (warp < rows) {
        double* rowp = sP[warp];
        for (int k = 0; k < m; ++k) {
            const double x = rowp[k] * sInv[k];
            if (lane == 0) {
                rowp[k] = x;
            }
            __syncwarp();
            for (int j = k + 1 + lane; j < m; j += 32) {
                rowp[j] -= x * sD[j][k];
            }
            __syncwarp();
        }
    }
    __syncthreads();

    for (int idx = tid; idx < rows * m; idx += blockDim.x) {
        const int r = idx / m;
        const int c = idx - r * m;
        A[(rowBase + r) * n + ib + c] = sP[r][c];
    }
}

__global__ void __launch_bounds__(256, 2) trailingUpdateKernel(double* __restrict__ A, size_t n,
                                     size_t base, size_t ib, int m) {
    const int tileCol = blockIdx.x;
    const int tileRow = blockIdx.y;
    if (tileRow < tileCol) {
        return;
    }
    const size_t row0 = base + static_cast<size_t>(tileRow) * GEMM_BM;
    const size_t col0 = base + static_cast<size_t>(tileCol) * GEMM_BN;
    if (row0 >= n || col0 >= n) {
        return;
    }

    __shared__ double sA[GEMM_BM][GEMM_BK + 1];
    __shared__ double sB[GEMM_BN][GEMM_BK + 1];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * blockDim.x + tx;

    double acc[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            acc[r][c] = 0.0;
        }
    }

    for (int k0 = 0; k0 < m; k0 += GEMM_BK) {
        const int kchunk = (m - k0 < GEMM_BK) ? (m - k0) : GEMM_BK;
        for (int idx = tid; idx < GEMM_BM * GEMM_BK; idx += 256) {
            const int r = idx / GEMM_BK;
            const int k = idx - r * GEMM_BK;
            double v = 0.0;
            if (k < kchunk && row0 + r < n) {
                v = A[(row0 + r) * n + ib + k0 + k];
            }
            sA[r][k] = v;
        }
        for (int idx = tid; idx < GEMM_BN * GEMM_BK; idx += 256) {
            const int r = idx / GEMM_BK;
            const int k = idx - r * GEMM_BK;
            double v = 0.0;
            if (k < kchunk && col0 + r < n) {
                v = A[(col0 + r) * n + ib + k0 + k];
            }
            sB[r][k] = v;
        }
        __syncthreads();

        for (int k = 0; k < kchunk; ++k) {
            double a[4];
            double b[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                a[r] = sA[ty + r * 16][k];
            }
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                b[c] = sB[tx + c * 16][k];
            }
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    acc[r][c] += a[r] * b[c];
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const size_t gr = row0 + ty + r * 16;
        if (gr < n) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const size_t gc = col0 + tx + c * 16;
                if (gc < n) {
                    A[gr * n + gc] -= acc[r][c];
                }
            }
        }
    }
}

__global__ void zeroUpperKernel(double* __restrict__ A, size_t n) {
    const size_t row = blockIdx.x;
    if (row >= n) {
        return;
    }
    for (size_t col = row + 1 + threadIdx.x; col < n; col += blockDim.x) {
        A[row * n + col] = 0.0;
    }
}

} // namespace

void warmupCuda() {
    cudaFuncSetAttribute(trailingUpdateKernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    void* dummy = nullptr;
    cudaMalloc(&dummy, sizeof(double));
    cudaFree(dummy);
    cudaFree(0);
    int* dDummy = nullptr;
    cudaMalloc(&dDummy, sizeof(int));
    diagonalFactorKernel<<<1, 256>>>(nullptr, 0, 0, 0, dDummy);
    panelTrsmKernel<<<1, TRSM_ROWS * 32>>>(nullptr, 0, 0, 0, 0);
    trailingUpdateKernel<<<dim3(1, 1), dim3(16, 16)>>>(nullptr, 0, 0, 0, 0);
    zeroUpperKernel<<<1, 1>>>(nullptr, 0);
    cudaDeviceSynchronize();
    cudaFree(dDummy);
}

bool choleskyDecomposition(std::vector<double>& A, const size_t n) {
    if (n == 0) {
        return true;
    }

    const size_t count = n * n;
    double* dA = nullptr;
    int* dFail = nullptr;
    if (cudaMalloc(&dA, count * sizeof(double)) != cudaSuccess) {
        printf("CUDA error: device allocation failed\n");
        return false;
    }
    if (cudaMalloc(&dFail, sizeof(int)) != cudaSuccess) {
        printf("CUDA error: device allocation failed\n");
        cudaFree(dA);
        return false;
    }

    cudaMemcpy(dA, A.data(), count * sizeof(double), cudaMemcpyHostToDevice);
    const int initFail = INT_MAX;
    cudaMemcpy(dFail, &initFail, sizeof(int), cudaMemcpyHostToDevice);

    for (size_t ib = 0; ib < n; ib += CHOL_BLOCK) {
        const int m = static_cast<int>((n - ib < CHOL_BLOCK) ? (n - ib) : CHOL_BLOCK);
        diagonalFactorKernel<<<1, 256>>>(dA, n, ib, m, dFail);

        const size_t base = ib + static_cast<size_t>(m);
        if (base < n) {
            const size_t rem = n - base;
            const unsigned int rowBlocks = static_cast<unsigned int>((rem + TRSM_ROWS - 1) / TRSM_ROWS);
            panelTrsmKernel<<<rowBlocks, TRSM_ROWS * 32>>>(dA, n, ib, base, m);

            const unsigned int tiles = static_cast<unsigned int>((rem + GEMM_BM - 1) / GEMM_BM);
            trailingUpdateKernel<<<dim3(tiles, tiles), dim3(16, 16)>>>(dA, n, base, ib, m);
        }
    }

    zeroUpperKernel<<<static_cast<unsigned int>(n), 256>>>(dA, n);

    int failIdx = INT_MAX;
    cudaMemcpy(&failIdx, dFail, sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(A.data(), dA, count * sizeof(double), cudaMemcpyDeviceToHost);

    cudaFree(dFail);
    cudaFree(dA);

    if (failIdx != INT_MAX) {
        printf("Error: Matrix is not positive definite at diagonal element %d\n", failIdx);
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
    
    // Perform Cholesky decomposition
    warmupCuda();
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
