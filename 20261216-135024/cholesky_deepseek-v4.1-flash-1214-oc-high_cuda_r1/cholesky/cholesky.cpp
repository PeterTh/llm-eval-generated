#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "../common/results_output.hpp"

// Blocked Cholesky decomposition (parallelized with CUDA)
// Decomposes positive definite matrix A into L * L^T where L is lower triangular

namespace {

constexpr int BS = 32; // Tile / block size

__device__ __forceinline__ double fast_rcp(double x) {
    double r = static_cast<double>(1.0f / static_cast<float>(x));
    r = r * (2.0 - x * r);
    return r;
}

__device__ __forceinline__ double fast_sqrt_rcp(double x, double& rcp) {
    double r = static_cast<double>(1.0f / sqrtf(static_cast<float>(x)));
    const double rr = r * r;
    r = r * __fma_rn(-0.5 * x, rr, 1.5);
    rcp = r;
    return x * r;
}

__global__ void potrf_diag_kernel(double* __restrict__ A, const int n,
                                  const int tile, int* __restrict__ err) {
    const int tid = threadIdx.x;
    const int m = min(BS, n - tile * BS);
    const int base = tile * BS;

    __shared__ double s[BS][BS + 1];

    for (int idx = tid; idx < BS * BS; idx += BS) {
        const int r = idx / BS;
        const int c = idx % BS;
        s[r][c] = (r < m && c < m)
                      ? A[(size_t)(base + r) * n + base + c]
                      : 0.0;
    }
    __syncwarp();

    for (int j = 0; j < m; ++j) {
        double sum = 0.0;
        if (tid >= j && tid < m) {
            double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
            int p = 0;
            for (; p + 3 < j; p += 4) {
                a0 += s[tid][p] * s[j][p];
                a1 += s[tid][p + 1] * s[j][p + 1];
                a2 += s[tid][p + 2] * s[j][p + 2];
                a3 += s[tid][p + 3] * s[j][p + 3];
            }
            for (; p < j; ++p) {
                a0 += s[tid][p] * s[j][p];
            }
            sum = (a0 + a1) + (a2 + a3);
        }

        double inv = 0.0;
        if (tid == j) {
            const double val = s[j][j] - sum;
            if (val <= 0.0) {
                if (*err < 0) {
                    *err = base + j;
                }
                s[j][j] = 0.0;
            } else {
                s[j][j] = fast_sqrt_rcp(val, inv);
            }
        }
        inv = __shfl_sync(0xFFFFFFFFu, inv, j);
        if (tid > j && tid < m) {
            s[tid][j] = (s[tid][j] - sum) * inv;
        }
        __syncwarp();
    }

    for (int idx = tid; idx < m * m; idx += BS) {
        const int r = idx / m;
        const int c = idx % m;
        A[(size_t)(base + r) * n + base + c] = s[r][c];
    }
}

__global__ void trsm_panel_kernel(double* __restrict__ A, const int n,
                                  const int k) {
    const int ti = k + 1 + blockIdx.x;
    const int k0 = k * BS;
    const int r0 = ti * BS;
    const int validRows = min(BS, n - r0);
    const int tid = threadIdx.x;

    __shared__ double sL[BS][BS + 1];
    __shared__ double sX[BS][BS + 1];
    __shared__ double sInvL[BS];

    for (int idx = tid; idx < BS * BS; idx += BS) {
        const int r = idx / BS;
        const int c = idx % BS;
        sL[r][c] = A[(size_t)(k0 + r) * n + k0 + c];
        sX[r][c] = (r < validRows)
                       ? A[(size_t)(r0 + r) * n + k0 + c]
                       : 0.0;
    }
    __syncwarp();
    sInvL[tid] = fast_rcp(sL[tid][tid]);
    __syncwarp();

    if (tid < validRows) {
        for (int j = 0; j < BS; ++j) {
            double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
            int p = 0;
            for (; p + 3 < j; p += 4) {
                a0 += sX[tid][p] * sL[j][p];
                a1 += sX[tid][p + 1] * sL[j][p + 1];
                a2 += sX[tid][p + 2] * sL[j][p + 2];
                a3 += sX[tid][p + 3] * sL[j][p + 3];
            }
            for (; p < j; ++p) {
                a0 += sX[tid][p] * sL[j][p];
            }
            const double sum = (a0 + a1) + (a2 + a3);
            sX[tid][j] = (sX[tid][j] - sum) * sInvL[j];
        }
        for (int j = 0; j < BS; ++j) {
            A[(size_t)(r0 + tid) * n + k0 + j] = sX[tid][j];
        }
    }
}

__global__ void trailing_update_kernel(double* __restrict__ A, const int n,
                                       const int k) {
    const int rowOff = blockIdx.y;
    const int colOff = blockIdx.x;
    if (rowOff < colOff) {
        return;
    }

    const int ri = k + 1 + rowOff;
    const int cj = k + 1 + colOff;
    const int k0 = k * BS;
    const int rA = ri * BS;
    const int rB = cj * BS;
    const int validA = min(BS, n - rA);
    const int validB = min(BS, n - rB);

    __shared__ double sA[BS][BS + 1];
    __shared__ double sB[BS][BS + 1];

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    for (int idx = tid; idx < BS * BS; idx += 256) {
        const int r = idx / BS;
        const int c = idx % BS;
        sA[r][c] = (r < validA)
                       ? A[(size_t)(rA + r) * n + k0 + c]
                       : 0.0;
        sB[r][c] = (r < validB)
                       ? A[(size_t)(rB + r) * n + k0 + c]
                       : 0.0;
    }
    __syncthreads();

    const int ty = threadIdx.y;
    const int tx = threadIdx.x;

    double c00 = 0.0, c01 = 0.0, c10 = 0.0, c11 = 0.0;
    for (int kk = 0; kk < BS; ++kk) {
        const double a0 = sA[ty][kk];
        const double a1 = sA[ty + 16][kk];
        const double b0 = sB[tx][kk];
        const double b1 = sB[tx + 16][kk];
        c00 += a0 * b0;
        c01 += a0 * b1;
        c10 += a1 * b0;
        c11 += a1 * b1;
    }

    if (ty < validA) {
        if (tx < validB) {
            A[(size_t)(rA + ty) * n + rB + tx] -= c00;
        }
        if (tx + 16 < validB) {
            A[(size_t)(rA + ty) * n + rB + tx + 16] -= c01;
        }
    }
    if (ty + 16 < validA) {
        if (tx < validB) {
            A[(size_t)(rA + ty + 16) * n + rB + tx] -= c10;
        }
        if (tx + 16 < validB) {
            A[(size_t)(rA + ty + 16) * n + rB + tx + 16] -= c11;
        }
    }
}

__global__ void zero_upper_kernel(double* __restrict__ A, const int n) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r < n && c < n && c > r) {
        A[(size_t)r * n + c] = 0.0;
    }
}

__global__ void gram_matrix_kernel(const double* __restrict__ X,
                                   double* __restrict__ C, const int n) {
    const int r0 = blockIdx.y * 32;
    const int c0 = blockIdx.x * 32;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * 16 + tx;

    __shared__ double sA[32][17];
    __shared__ double sB[32][17];

    double c00 = 0.0, c01 = 0.0, c10 = 0.0, c11 = 0.0;

    for (int k0 = 0; k0 < n; k0 += 16) {
        for (int idx = tid; idx < 32 * 16; idx += 256) {
            const int r = idx / 16;
            const int c = idx % 16;
            const int gr = r0 + r;
            const int gc = k0 + c;
            sA[r][c] = (gr < n && gc < n)
                           ? X[(size_t)gr * n + gc]
                           : 0.0;
            const int gj = c0 + r;
            sB[r][c] = (gj < n && gc < n)
                           ? X[(size_t)gj * n + gc]
                           : 0.0;
        }
        __syncthreads();

        const int kmax = min(16, n - k0);
        for (int kk = 0; kk < kmax; ++kk) {
            const double a0 = sA[ty][kk];
            const double a1 = sA[ty + 16][kk];
            const double b0 = sB[tx][kk];
            const double b1 = sB[tx + 16][kk];
            c00 += a0 * b0;
            c01 += a0 * b1;
            c10 += a1 * b0;
            c11 += a1 * b1;
        }
        __syncthreads();
    }

    if (r0 + ty < n) {
        if (c0 + tx < n) {
            C[(size_t)(r0 + ty) * n + c0 + tx] = c00;
        }
        if (c0 + tx + 16 < n) {
            C[(size_t)(r0 + ty) * n + c0 + tx + 16] = c01;
        }
    }
    if (r0 + ty + 16 < n) {
        if (c0 + tx < n) {
            C[(size_t)(r0 + ty + 16) * n + c0 + tx] = c10;
        }
        if (c0 + tx + 16 < n) {
            C[(size_t)(r0 + ty + 16) * n + c0 + tx + 16] = c11;
        }
    }
}

} // namespace

bool choleskyDecomposition(std::vector<double>& A, const size_t n) {
    if (n == 0) {
        return true;
    }

    const int N = static_cast<int>(n);
    const size_t bytes = n * n * sizeof(double);

    double* dA = nullptr;
    int* dErr = nullptr;

    if (cudaMalloc(&dA, bytes) != cudaSuccess) {
        printf("Error: CUDA failed to allocate device memory\n");
        return false;
    }
    if (cudaMalloc(&dErr, sizeof(int)) != cudaSuccess) {
        cudaFree(dA);
        printf("Error: CUDA failed to allocate device memory\n");
        return false;
    }

    cudaMemcpy(dA, A.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemset(dErr, 0xFF, sizeof(int));

    const int nb = (N + BS - 1) / BS;
    for (int k = 0; k < nb; ++k) {
        potrf_diag_kernel<<<1, BS>>>(dA, N, k, dErr);

        const int m = nb - k - 1;
        if (m > 0) {
            trsm_panel_kernel<<<m, BS>>>(dA, N, k);
            const dim3 grid(m, m);
            const dim3 block(16, 16);
            trailing_update_kernel<<<grid, block>>>(dA, N, k);
        }
    }

    const dim3 zeroBlock(32, 8);
    const dim3 zeroGrid((N + 31) / 32, (N + 7) / 8);
    zero_upper_kernel<<<zeroGrid, zeroBlock>>>(dA, N);

    cudaMemcpy(A.data(), dA, bytes, cudaMemcpyDeviceToHost);

    int err = -1;
    cudaMemcpy(&err, dErr, sizeof(int), cudaMemcpyDeviceToHost);

    cudaFree(dErr);
    cudaFree(dA);

    if (err >= 0) {
        printf("Error: Matrix is not positive definite at diagonal element %d\n",
               err);
        return false;
    }

    return true;
}

// Generate a symmetric positive definite matrix
void generatePositiveDefiniteMatrix(std::vector<double>& A, const size_t n) {
    if (n == 0) {
        return;
    }

    // Method: Create A = B * B^T where B is random
    // This guarantees A is positive semi-definite
    // Then add identity to make it strictly positive definite

    std::vector<double> B(n * n);
    unsigned int seed = 42;

    // Generate random matrix B
    for (size_t i = 0; i < n * n; ++i) {
        B[i] = (rand_r(&seed) / (double)RAND_MAX) - 0.5;
    }

    // Compute A = B * B^T on the GPU
    double* dX = nullptr;
    double* dC = nullptr;
    const size_t bytes = n * n * sizeof(double);
    cudaMalloc(&dX, bytes);
    cudaMalloc(&dC, bytes);
    cudaMemcpy(dX, B.data(), bytes, cudaMemcpyHostToDevice);

    const int N = static_cast<int>(n);
    const dim3 grid((N + 31) / 32, (N + 31) / 32);
    const dim3 block(16, 16);
    gram_matrix_kernel<<<grid, block>>>(dX, dC, N);

    cudaMemcpy(A.data(), dC, bytes, cudaMemcpyDeviceToHost);
    cudaFree(dC);
    cudaFree(dX);

    // Add diagonal dominance to ensure positive definiteness
    for (size_t i = 0; i < n; ++i) {
        A[i * n + i] += n;
    }
}

bool validateCholesky(const std::vector<double>& L, const std::vector<double>& A_orig, const size_t n) {
    // Validate by computing L * L^T and comparing with original matrix
    
    std::vector<double> reconstructed(n * n);
    
    // Compute L * L^T on the GPU
    if (n > 0) {
        double* dX = nullptr;
        double* dC = nullptr;
        const size_t bytes = n * n * sizeof(double);
        cudaMalloc(&dX, bytes);
        cudaMalloc(&dC, bytes);
        cudaMemcpy(dX, L.data(), bytes, cudaMemcpyHostToDevice);

        const int N = static_cast<int>(n);
        const dim3 grid((N + 31) / 32, (N + 31) / 32);
        const dim3 block(16, 16);
        gram_matrix_kernel<<<grid, block>>>(dX, dC, N);

        cudaMemcpy(reconstructed.data(), dC, bytes, cudaMemcpyDeviceToHost);
        cudaFree(dC);
        cudaFree(dX);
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
    
    // Initialize the CUDA context before timing the decomposition
    cudaFree(0);

    // Perform Cholesky decomposition
    printf("Computing Cholesky decomposition...\n");
    auto start = std::chrono::high_resolution_clock::now();
    
    bool success = choleskyDecomposition(A, n);
    
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> duration = end - start;
    
    if (!success) {
        printf("Cholesky decomposition failed\n");
        return 1;
    }
    
    printf("Computation time: %.3f ms\n", duration.count());
    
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
