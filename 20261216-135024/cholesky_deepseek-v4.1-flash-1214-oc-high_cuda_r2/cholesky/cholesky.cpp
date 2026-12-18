#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "../common/results_output.hpp"

namespace {

constexpr int BLOCK = 32;
constexpr int TILE = 32;

__device__ __forceinline__ void recordError(int* err, int col) {
    if (*err == -1) {
        atomicCAS(err, -1, col);
    }
}

__global__ void diagonalBlockFactor(double* __restrict__ A, int n, int k, int m, int* err) {
    __shared__ double S[BLOCK * (BLOCK + 1)];
    __shared__ double sharedDiag;
    __shared__ double sharedInv;

    const int tid = threadIdx.x;
    constexpr int STRIDE = BLOCK + 1;

    for (int idx = tid; idx < m * m; idx += blockDim.x) {
        const int c = idx / m;
        const int r = idx % m;
        if (r >= c) {
            S[c * STRIDE + r] = A[static_cast<size_t>(k + c) * n + (k + r)];
        } else {
            S[c * STRIDE + r] = 0.0;
        }
    }
    __syncthreads();

    for (int j = 0; j < m; ++j) {
        if (tid == 0) {
            const double val = S[j * STRIDE + j];
            if (val <= 0.0) {
                recordError(err, k + j);
            }
            const double inv = rsqrt(val);
            sharedDiag = val * inv;
            sharedInv = inv;
        }
        __syncthreads();

        const double diagVal = sharedDiag;
        const double inv = sharedInv;

        for (int i = j + tid; i < m; i += blockDim.x) {
            const double v = (i == j) ? diagVal : (S[j * STRIDE + i] * inv);
            A[static_cast<size_t>(k + j) * n + (k + i)] = v;
        }

        const int t = m - j - 1;
        if (t > 0) {
            const int sub = tid & 15;
            const int grp = tid >> 4;
            const int ngroups = blockDim.x >> 4;
            for (int cOff = grp; cOff < t; cOff += ngroups) {
                const int c = j + 1 + cOff;
                const double lc = S[j * STRIDE + c] * inv;
                for (int iOff = cOff + sub; iOff < t; iOff += 16) {
                    const int i = j + 1 + iOff;
                    S[c * STRIDE + i] -= (S[j * STRIDE + i] * inv) * lc;
                }
            }
        }
        __syncthreads();
    }
}

__global__ void trsmPanel(double* __restrict__ A, int n, int k, int rowStart) {
    __shared__ double LT[BLOCK * (BLOCK + 1)];
    __shared__ double invDiag[BLOCK];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    constexpr int STRIDE = BLOCK + 1;

    for (int idx = tid; idx < BLOCK * BLOCK; idx += blockDim.x) {
        const int p = idx / BLOCK;
        const int r = idx % BLOCK;
        LT[r * STRIDE + p] =
            (r >= p) ? A[static_cast<size_t>(k + p) * n + (k + r)] : 0.0;
    }
    if (tid < BLOCK) {
        invDiag[tid] = 1.0 / A[static_cast<size_t>(k + tid) * n + (k + tid)];
    }
    __syncthreads();

    const int laneIn = lane & 7;
    const int group = lane >> 3;
    const int warp = tid >> 5;
    const int warpsPerBlock = blockDim.x >> 5;
    const int rowsPerBlock = warpsPerBlock * 4;

    for (int row = rowStart + blockIdx.x * rowsPerBlock + warp * 4 + group;
         row < n;
         row += gridDim.x * rowsPerBlock) {
        double lv0 = 0.0, lv1 = 0.0, lv2 = 0.0, lv3 = 0.0;
        #pragma unroll
        for (int j = 0; j < BLOCK; ++j) {
            double part = 0.0;
            if (laneIn + 0 < j) part -= lv0 * LT[j * STRIDE + laneIn + 0];
            if (laneIn + 8 < j) part -= lv1 * LT[j * STRIDE + laneIn + 8];
            if (laneIn + 16 < j) part -= lv2 * LT[j * STRIDE + laneIn + 16];
            if (laneIn + 24 < j) part -= lv3 * LT[j * STRIDE + laneIn + 24];
            part += __shfl_xor_sync(0xffffffffu, part, 4);
            part += __shfl_xor_sync(0xffffffffu, part, 2);
            part += __shfl_xor_sync(0xffffffffu, part, 1);
            const double v =
                (A[static_cast<size_t>(k + j) * n + row] + part) * invDiag[j];
            if (j < 8) {
                if (laneIn == j) lv0 = v;
            } else if (j < 16) {
                if (laneIn == j - 8) lv1 = v;
            } else if (j < 24) {
                if (laneIn == j - 16) lv2 = v;
            } else {
                if (laneIn == j - 24) lv3 = v;
            }
            if (laneIn == 0) {
                A[static_cast<size_t>(k + j) * n + row] = v;
            }
        }
    }
}

__global__ void syrkUpdate(double* __restrict__ A, int n, int k, int cstart) {
    __shared__ double SA[BLOCK * (TILE + 1)];
    __shared__ double SB[BLOCK * (TILE + 1)];

    const int id = static_cast<int>(blockIdx.x);
    int tileRow = __float2int_rd((sqrtf(8.0f * static_cast<float>(id) + 1.0f) - 1.0f) * 0.5f);
    while ((tileRow + 1) * (tileRow + 2) / 2 <= id) ++tileRow;
    while (tileRow * (tileRow + 1) / 2 > id) --tileRow;
    const int tileCol = id - tileRow * (tileRow + 1) / 2;

    const int row0 = cstart + tileRow * TILE;
    const int col0 = cstart + tileCol * TILE;

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * blockDim.x + tx;

    const int total = BLOCK * TILE;
    for (int idx = tid; idx < total; idx += blockDim.x * blockDim.y) {
        const int p = idx / TILE;
        const int off = idx % TILE;
        const int r = row0 + off;
        const int c = col0 + off;
        const double* col = A + static_cast<size_t>(k + p) * n;
        SA[p * (TILE + 1) + off] = (r < n) ? col[r] : 0.0;
        SB[p * (TILE + 1) + off] = (c < n) ? col[c] : 0.0;
    }
    __syncthreads();

    const int row = row0 + tx;
    const int baseCol = col0 + ty * 4;
    if (row >= n || baseCol >= n) {
        return;
    }

    double acc0 = 0.0;
    double acc1 = 0.0;
    double acc2 = 0.0;
    double acc3 = 0.0;

    #pragma unroll
    for (int p = 0; p < BLOCK; ++p) {
        const double a = SA[p * (TILE + 1) + tx];
        const int sb = p * (TILE + 1) + ty * 4;
        acc0 += a * SB[sb + 0];
        acc1 += a * SB[sb + 1];
        acc2 += a * SB[sb + 2];
        acc3 += a * SB[sb + 3];
    }

    const bool onDiagonal = (tileRow == tileCol);
    int c = baseCol;
    if (c + 0 < n && (!onDiagonal || row >= c + 0)) {
        A[static_cast<size_t>(c + 0) * n + row] -= acc0;
    }
    c = baseCol + 1;
    if (c < n && (!onDiagonal || row >= c)) {
        A[static_cast<size_t>(c) * n + row] -= acc1;
    }
    c = baseCol + 2;
    if (c < n && (!onDiagonal || row >= c)) {
        A[static_cast<size_t>(c) * n + row] -= acc2;
    }
    c = baseCol + 3;
    if (c < n && (!onDiagonal || row >= c)) {
        A[static_cast<size_t>(c) * n + row] -= acc3;
    }
}

__global__ void transposeAndZero(const double* __restrict__ src, double* __restrict__ dst,
                                 int n) {
    __shared__ double tile[TILE][TILE + 1];

    const int bx = blockIdx.x * TILE;
    const int by = blockIdx.y * TILE;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    const int rIdx = by + tx;
    const int cIdx = bx + ty;
    if (rIdx < n && cIdx < n) {
        tile[ty][tx] = (rIdx >= cIdx) ? src[static_cast<size_t>(cIdx) * n + rIdx] : 0.0;
    } else {
        tile[ty][tx] = 0.0;
    }
    __syncthreads();

    const int outRow = by + ty;
    const int outCol = bx + tx;
    if (outRow < n && outCol < n) {
        dst[static_cast<size_t>(outRow) * n + outCol] = tile[tx][ty];
    }
}

double* g_dA = nullptr;
double* g_dOut = nullptr;
int* g_dErr = nullptr;
size_t g_capacity = 0;

bool ensureDeviceBuffers(size_t count) {
    if (count <= g_capacity) {
        return true;
    }
    if (g_dA) cudaFree(g_dA);
    if (g_dOut) cudaFree(g_dOut);
    if (g_dErr) cudaFree(g_dErr);
    g_dA = nullptr;
    g_dOut = nullptr;
    g_dErr = nullptr;
    g_capacity = 0;
    if (cudaMalloc(&g_dA, count * sizeof(double)) != cudaSuccess) return false;
    if (cudaMalloc(&g_dOut, count * sizeof(double)) != cudaSuccess) return false;
    if (cudaMalloc(&g_dErr, sizeof(int)) != cudaSuccess) return false;
    g_capacity = count;
    return true;
}

bool choleskyDecomposition(std::vector<double>& A, const size_t n) {
    if (n == 0) {
        return true;
    }
    if (n > static_cast<size_t>(INT32_MAX)) {
        return false;
    }
    const int N = static_cast<int>(n);
    const size_t count = n * n;

    if (!ensureDeviceBuffers(count)) {
        return false;
    }
    double* dA = g_dA;
    double* dOut = g_dOut;
    int* dErr = g_dErr;

    const size_t bytes = count * sizeof(double);
    cudaMemcpy(dA, A.data(), bytes, cudaMemcpyHostToDevice);
    const int initErr = -1;
    cudaMemcpy(dErr, &initErr, sizeof(int), cudaMemcpyHostToDevice);

    for (int k = 0; k < N; k += BLOCK) {
        const int m = std::min(BLOCK, N - k);
        const int cstart = k + m;

        diagonalBlockFactor<<<1, 512>>>(dA, N, k, m, dErr);

        if (cstart < N) {
            const int rows = N - cstart;
            const int threads = 256;
            const int rowsPerBlock = (threads / 32) * 4;
            int blocks = (rows + rowsPerBlock - 1) / rowsPerBlock;
            if (blocks > 65535) {
                blocks = 65535;
            }
            trsmPanel<<<blocks, threads>>>(dA, N, k, cstart);

            const int ntiles = (rows + TILE - 1) / TILE;
            const int triTiles = ntiles * (ntiles + 1) / 2;
            if (triTiles > 0) {
                dim3 block(TILE, 8);
                syrkUpdate<<<triTiles, block>>>(dA, N, k, cstart);
            }
        }
    }

    dim3 tblock(TILE, TILE);
    dim3 tgrid((N + TILE - 1) / TILE, (N + TILE - 1) / TILE);
    transposeAndZero<<<tgrid, tblock>>>(dA, dOut, N);

    cudaDeviceSynchronize();

    int errVal = -1;
    cudaMemcpy(&errVal, dErr, sizeof(int), cudaMemcpyDeviceToHost);

    bool ok = true;
    if (errVal != -1) {
        printf("Error: Matrix is not positive definite at diagonal element %d\n", errVal);
        ok = false;
    } else {
        cudaMemcpy(A.data(), dOut, bytes, cudaMemcpyDeviceToHost);
    }

    return ok;
}

}  // namespace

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

    cudaFree(0);
    if (n > 0 && !ensureDeviceBuffers(n * n)) {
        printf("Cholesky decomposition failed\n");
        return 1;
    }
    {
        std::vector<double> warm(64 * 64, 0.0);
        for (size_t i = 0; i < 64; ++i) {
            warm[i * 64 + i] = 1.0;
        }
        choleskyDecomposition(warm, 64);
    }

    // Generate positive definite matrix
    printf("Generating positive definite matrix...\n");
    generatePositiveDefiniteMatrix(A, n);

    if (validate) {
        A_orig = A; // Save original for validation
    }

    // Perform Cholesky decomposition
    printf("Computing Cholesky decomposition...\n");
    auto start = std::chrono::high_resolution_clock::now();

    bool success = choleskyDecomposition(A, n);

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    auto durationUs = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

    if (!success) {
        printf("Cholesky decomposition failed\n");
        return 1;
    }

    printf("Computation time: %ld ms\n", duration.count());

    // Calculate GFLOPS (approximately n³/3 operations for Cholesky)
    double ops = (double)n * n * n / 3.0;
    double elapsedSec = durationUs.count() / 1e6;
    double gflops = (elapsedSec > 0.0) ? (ops / elapsedSec / 1e9) : 0.0;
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
