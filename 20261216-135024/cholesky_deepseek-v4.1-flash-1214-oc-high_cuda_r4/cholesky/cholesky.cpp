#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "../common/results_output.hpp"

// ---------------------------------------------------------------------------
// CUDA blocked Cholesky decomposition of a symmetric positive definite matrix.
//
// A is stored in row-major order and only its lower triangle is updated.
// The lower-triangular factor L overwrites the lower triangle of A, and the
// upper triangle is zeroed, matching the semantics of the original code.
// ---------------------------------------------------------------------------

#define CHOL_BLOCK_SIZE 64
#define CHOL_SHARED_STRIDE (CHOL_BLOCK_SIZE + 1)
#define SYRK_TILE_SIZE 64
#define SYRK_BLOCK_K 16

__device__ __forceinline__ double warp_reduce_sum(double v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

// Factor the diagonal block A[k:k+nb, k:k+nb] (lower triangle) with a single
// thread block.  Several lanes cooperate on each row's dot products.
__global__ void factorDiagBlockKernel(double* __restrict__ A,
                                       int n,
                                       int k,
                                       int nb,
                                       double* __restrict__ invDiag,
                                       unsigned long long* __restrict__ errIdx) {
    constexpr int LANES = 4;
    constexpr int THREADS = LANES * CHOL_BLOCK_SIZE;
    __shared__ double sD[CHOL_BLOCK_SIZE * CHOL_SHARED_STRIDE];
    __shared__ double sInvDiag[CHOL_BLOCK_SIZE];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int nbb = nb * nb;

    for (int idx = tid; idx < nbb; idx += THREADS) {
        const int r = idx / nb;
        const int c = idx - r * nb;
        sD[r * CHOL_SHARED_STRIDE + c] =
            A[static_cast<size_t>(k + r) * n + (k + c)];
    }
    __syncthreads();

    for (int j = 0; j < nb; ++j) {
        if (tid < 32) {
            double sum = 0.0;
            const double* rowj = sD + j * CHOL_SHARED_STRIDE;
            for (int p = lane; p < j; p += 32) {
                const double v = rowj[p];
                sum += v * v;
            }
            sum = warp_reduce_sum(sum);
            if (lane == 0) {
                double* rowjd = sD + j * CHOL_SHARED_STRIDE;
                const double val = rowjd[j] - sum;
                if (val <= 0.0) {
                    atomicMin(errIdx, static_cast<unsigned long long>(k + j));
                    rowjd[j] = 0.0;
                    sInvDiag[j] = 0.0;
                    invDiag[k + j] = 0.0;
                } else {
                    const double d = sqrt(val);
                    rowjd[j] = d;
                    const double inv = 1.0 / d;
                    sInvDiag[j] = inv;
                    invDiag[k + j] = inv;
                }
            }
        }
        __syncthreads();

        const double invD = sInvDiag[j];
        const int row = tid / LANES;
        const int par = tid & (LANES - 1);
        if (row > j && row < nb) {
            const double* rowj = sD + j * CHOL_SHARED_STRIDE;
            double* rowi = sD + row * CHOL_SHARED_STRIDE;
            double sum = 0.0;
            for (int p = par; p < j; p += LANES) {
                sum += rowi[p] * rowj[p];
            }
            const unsigned mask = __activemask();
#pragma unroll
            for (int off = 1; off < LANES; off <<= 1) {
                sum += __shfl_xor_sync(mask, sum, off);
            }
            if (par == (j & (LANES - 1))) {
                rowi[j] = (rowi[j] - sum) * invD;
            }
        }
        __syncthreads();
    }

    // Write back the lower triangle of the factored diagonal block.
    for (int idx = tid; idx < nbb; idx += THREADS) {
        const int r = idx / nb;
        const int c = idx - r * nb;
        if (r >= c) {
            A[static_cast<size_t>(k + r) * n + (k + c)] =
                sD[r * CHOL_SHARED_STRIDE + c];
        }
    }
}

// Solve L21 * L11^T = A21 for the panel below the current diagonal block.
// Two lanes cooperate on each panel row, splitting the row elements between
// them and keeping the row in registers for the entire solve.
__global__ void trsmPanelKernel(double* __restrict__ A,
                                 int n,
                                 int k,
                                 int nb,
                                 int rowStart,
                                 const double* __restrict__ invDiag) {
    constexpr int NB = CHOL_BLOCK_SIZE;
    constexpr int ROWS_PER_BLOCK = 16;
    __shared__ double sL[NB * (NB + 1) / 2];
    __shared__ double sInvDiag[NB];

    const int tid = threadIdx.x;
    const int parity = tid & 1;
    const int rloc = tid >> 1;
    const int blockRow = rowStart + static_cast<int>(blockIdx.x) * ROWS_PER_BLOCK;

    for (int r = 0; r < NB; ++r) {
        const int off = r * (r + 1) / 2;
        for (int c = tid; c <= r; c += 32) {
            sL[off + c] = A[static_cast<size_t>(k + r) * n + (k + c)];
        }
    }
    for (int t = tid; t < NB; t += 32) {
        sInvDiag[t] = invDiag[k + t];
    }

    double x[NB / 2];
    const int row = blockRow + rloc;
    if (row < n) {
#pragma unroll
        for (int q = 0; q < NB / 2; ++q) {
            const int p = parity + 2 * q;
            x[q] = A[static_cast<size_t>(row) * n + (k + p)];
        }
    } else {
#pragma unroll
        for (int q = 0; q < NB / 2; ++q) {
            x[q] = 0.0;
        }
    }
    __syncthreads();

#pragma unroll
    for (int j = 0; j < NB; ++j) {
        const double* lrow = sL + j * (j + 1) / 2;
        double sum = 0.0;
#pragma unroll
        for (int q = 0; q < NB / 2; ++q) {
            const int p = parity + 2 * q;
            if (p < j) {
                sum += x[q] * lrow[p];
            }
        }
        const double other = __shfl_xor_sync(0xffffffffu, sum, 1);
        const double tot = sum + other;
        if (parity == (j & 1)) {
            x[j >> 1] = (x[j >> 1] - tot) * sInvDiag[j];
        }
    }

    if (row < n) {
#pragma unroll
        for (int q = 0; q < NB / 2; ++q) {
            const int p = parity + 2 * q;
            A[static_cast<size_t>(row) * n + (k + p)] = x[q];
        }
    }
}

// Trailing symmetric rank-nb update:
//   A[start:,start:] -= A[start:,k:k+nb] * A[start:,k:k+nb]^T  (lower part)
// Each block computes one TS x TS tile of the trailing lower triangle.
template <int TS>
__global__ void syrkTrailingKernel(double* __restrict__ A,
                                    int n,
                                    int k,
                                    int nb,
                                    int start) {
    constexpr int BK = SYRK_BLOCK_K;
    constexpr int ROWS_PER_THREAD = 4;
    constexpr int COLS_PER_THREAD = TS / 32;
    constexpr int BLOCK_Y = TS / ROWS_PER_THREAD;
    constexpr int THREADS = 32 * BLOCK_Y;
    __shared__ double sA[BK][TS + 1];
    __shared__ double sB[BK][TS + 1];

    const int colTile = static_cast<int>(blockIdx.x);
    const int rowTile = static_cast<int>(blockIdx.y);
    if (colTile > rowTile) {
        return;
    }

    const int tx = threadIdx.x; // 0..31
    const int ty = threadIdx.y; // 0..BLOCK_Y-1
    const int tid = ty * 32 + tx;

    const int rowBase = start + rowTile * TS;
    const int colBase = start + colTile * TS;

    double acc[ROWS_PER_THREAD][COLS_PER_THREAD];
#pragma unroll
    for (int r = 0; r < ROWS_PER_THREAD; ++r) {
#pragma unroll
        for (int c = 0; c < COLS_PER_THREAD; ++c) {
            acc[r][c] = 0.0;
        }
    }

    for (int kk = 0; kk < nb; kk += BK) {
        constexpr int LOADS_PER_THREAD = (TS * BK) / THREADS;
#pragma unroll
        for (int t = 0; t < LOADS_PER_THREAD; ++t) {
            const int idx = tid + t * THREADS;
            const int r = idx >> 4; // idx / BK (BK == 16)
            const int p = idx & 15; // idx % BK
            const int gcol = k + kk + p;

            double va = 0.0;
            const int growA = rowBase + r;
            if (growA < n && gcol < k + nb) {
                va = A[static_cast<size_t>(growA) * n + gcol];
            }
            sA[p][r] = va;

            double vb = 0.0;
            const int growB = colBase + r;
            if (growB < n && gcol < k + nb) {
                vb = A[static_cast<size_t>(growB) * n + gcol];
            }
            sB[p][r] = vb;
        }
        __syncthreads();

        const int rowOff = ty * ROWS_PER_THREAD;
#pragma unroll
        for (int p = 0; p < BK; ++p) {
            double a[ROWS_PER_THREAD];
#pragma unroll
            for (int r = 0; r < ROWS_PER_THREAD; ++r) {
                a[r] = sA[p][rowOff + r];
            }
#pragma unroll
            for (int c = 0; c < COLS_PER_THREAD; ++c) {
                const double b = sB[p][tx + c * 32];
#pragma unroll
                for (int r = 0; r < ROWS_PER_THREAD; ++r) {
                    acc[r][c] += a[r] * b;
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int c = 0; c < COLS_PER_THREAD; ++c) {
        const int col = colBase + tx + c * 32;
        if (col < n) {
#pragma unroll
            for (int r = 0; r < ROWS_PER_THREAD; ++r) {
                const int row = rowBase + ty * ROWS_PER_THREAD + r;
                if (row < n && row >= col) {
                    A[static_cast<size_t>(row) * n + col] -= acc[r][c];
                }
            }
        }
    }
}

// Compute the lower triangle of C = B * B^T (optionally adding diagAdd to
// the diagonal).  Accumulation follows the original k-ascending order.
template <int TS>
__global__ void gramLowerKernel(const double* __restrict__ B,
                                 double* __restrict__ C,
                                 int n,
                                 double diagAdd) {
    constexpr int BK = SYRK_BLOCK_K;
    constexpr int ROWS_PER_THREAD = 4;
    constexpr int COLS_PER_THREAD = TS / 32;
    constexpr int BLOCK_Y = TS / ROWS_PER_THREAD;
    constexpr int THREADS = 32 * BLOCK_Y;
    __shared__ double sA[BK][TS + 1];
    __shared__ double sB[BK][TS + 1];

    const int colTile = static_cast<int>(blockIdx.x);
    const int rowTile = static_cast<int>(blockIdx.y);
    if (colTile > rowTile) {
        return;
    }

    const int tx = threadIdx.x; // 0..31
    const int ty = threadIdx.y;
    const int tid = ty * 32 + tx;

    const int rowBase = rowTile * TS;
    const int colBase = colTile * TS;

    double acc[ROWS_PER_THREAD][COLS_PER_THREAD];
#pragma unroll
    for (int r = 0; r < ROWS_PER_THREAD; ++r) {
#pragma unroll
        for (int c = 0; c < COLS_PER_THREAD; ++c) {
            acc[r][c] = 0.0;
        }
    }

    for (int kk = 0; kk < n; kk += BK) {
        constexpr int LOADS_PER_THREAD = (TS * BK) / THREADS;
#pragma unroll
        for (int t = 0; t < LOADS_PER_THREAD; ++t) {
            const int idx = tid + t * THREADS;
            const int r = idx >> 4;
            const int p = idx & 15;
            const int gcol = kk + p;

            double va = 0.0;
            const int growA = rowBase + r;
            if (growA < n && gcol < n) {
                va = B[static_cast<size_t>(growA) * n + gcol];
            }
            sA[p][r] = va;

            double vb = 0.0;
            const int growB = colBase + r;
            if (growB < n && gcol < n) {
                vb = B[static_cast<size_t>(growB) * n + gcol];
            }
            sB[p][r] = vb;
        }
        __syncthreads();

        const int rowOff = ty * ROWS_PER_THREAD;
#pragma unroll
        for (int p = 0; p < BK; ++p) {
            double a[ROWS_PER_THREAD];
#pragma unroll
            for (int r = 0; r < ROWS_PER_THREAD; ++r) {
                a[r] = sA[p][rowOff + r];
            }
#pragma unroll
            for (int c = 0; c < COLS_PER_THREAD; ++c) {
                const double b = sB[p][tx + c * 32];
#pragma unroll
                for (int r = 0; r < ROWS_PER_THREAD; ++r) {
                    acc[r][c] += a[r] * b;
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int c = 0; c < COLS_PER_THREAD; ++c) {
        const int col = colBase + tx + c * 32;
        if (col < n) {
#pragma unroll
            for (int r = 0; r < ROWS_PER_THREAD; ++r) {
                const int row = rowBase + ty * ROWS_PER_THREAD + r;
                if (row < n && row >= col) {
                    double v = acc[r][c];
                    if (row == col) {
                        v += diagAdd;
                    }
                    C[static_cast<size_t>(row) * n + col] = v;
                }
            }
        }
    }
}

__global__ void mirrorUpperKernel(double* __restrict__ A, int n) {
    const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int r = static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (r < n && c < n && c > r) {
        A[static_cast<size_t>(r) * n + c] =
            A[static_cast<size_t>(c) * n + r];
    }
}

__global__ void compareLowerMaxKernel(const double* __restrict__ recon,
                                       const double* __restrict__ orig,
                                       int n,
                                       unsigned long long* __restrict__ outAbs,
                                       unsigned long long* __restrict__ outRel) {
    __shared__ double sAbs[256];
    __shared__ double sRel[256];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * 32 + tx;
    const int c = static_cast<int>(blockIdx.x) * 32 + tx;
    const int r = static_cast<int>(blockIdx.y) * 8 + ty;

    double e = 0.0;
    double rel = 0.0;
    if (r < n && c < n && r >= c) {
        const size_t idx = static_cast<size_t>(r) * n + c;
        const double diff = fabs(recon[idx] - orig[idx]);
        e = diff;
        rel = diff / (fabs(orig[idx]) + 1e-10);
    }
    sAbs[tid] = e;
    sRel[tid] = rel;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sAbs[tid] = (sAbs[tid] > sAbs[tid + stride]) ? sAbs[tid] : sAbs[tid + stride];
            sRel[tid] = (sRel[tid] > sRel[tid + stride]) ? sRel[tid] : sRel[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        if (sAbs[0] > 0.0) {
            atomicMax(outAbs, static_cast<unsigned long long>(__double_as_longlong(sAbs[0])));
        }
        if (sRel[0] > 0.0) {
            atomicMax(outRel, static_cast<unsigned long long>(__double_as_longlong(sRel[0])));
        }
    }
}

__global__ void zeroUpperKernel(double* __restrict__ A, int n) {
    const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int r = static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (r < n && c < n && c > r) {
        A[static_cast<size_t>(r) * n + c] = 0.0;
    }
}

static bool choleskyDecompositionCUDA(std::vector<double>& A, const size_t n) {
    if (n == 0) {
        return true;
    }
    const int ni = static_cast<int>(n);
    const size_t bytes = n * n * sizeof(double);

    double* dA = nullptr;
    double* dInvDiag = nullptr;
    unsigned long long* dErr = nullptr;
    if (cudaMalloc(&dA, bytes) != cudaSuccess) {
        printf("CUDA error: failed to allocate device matrix\n");
        return false;
    }
    if (cudaMalloc(&dInvDiag, n * sizeof(double)) != cudaSuccess) {
        cudaFree(dA);
        printf("CUDA error: failed to allocate inverse diagonal\n");
        return false;
    }
    if (cudaMalloc(&dErr, sizeof(unsigned long long)) != cudaSuccess) {
        cudaFree(dA);
        cudaFree(dInvDiag);
        printf("CUDA error: failed to allocate error flag\n");
        return false;
    }
    cudaMemcpy(dA, A.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemset(dErr, 0xFF, sizeof(unsigned long long));

    for (int k = 0; k < ni; k += CHOL_BLOCK_SIZE) {
        const int nb = (ni - k < CHOL_BLOCK_SIZE) ? (ni - k) : CHOL_BLOCK_SIZE;
        factorDiagBlockKernel<<<1, 4 * CHOL_BLOCK_SIZE>>>(dA, ni, k, nb, dInvDiag, dErr);

        const int rowStart = k + nb;
        if (rowStart < ni) {
            const int rows = ni - rowStart;
            const int blocks = (rows + 15) / 16;
            trsmPanelKernel<<<blocks, 32>>>(dA, ni, k, nb, rowStart, dInvDiag);

            if (rowStart + 512 >= ni) {
                const int ntiles = (ni - rowStart + 31) / 32;
                const dim3 grid(ntiles, ntiles);
                const dim3 block(32, 8);
                syrkTrailingKernel<32><<<grid, block>>>(dA, ni, k, nb, rowStart);
            } else {
                const int ntiles = (ni - rowStart + 63) / 64;
                const dim3 grid(ntiles, ntiles);
                const dim3 block(32, 16);
                syrkTrailingKernel<64><<<grid, block>>>(dA, ni, k, nb, rowStart);
            }
        }
    }

    const dim3 zeroBlock(32, 8);
    const dim3 zeroGrid((ni + 31) / 32, (ni + 7) / 8);
    zeroUpperKernel<<<zeroGrid, zeroBlock>>>(dA, ni);

    cudaError_t syncErr = cudaDeviceSynchronize();
    unsigned long long hErr = ULLONG_MAX;
    cudaMemcpy(&hErr, dErr, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
    cudaMemcpy(A.data(), dA, bytes, cudaMemcpyDeviceToHost);

    cudaFree(dA);
    cudaFree(dInvDiag);
    cudaFree(dErr);

    if (syncErr != cudaSuccess) {
        printf("CUDA error during Cholesky decomposition: %s\n",
               cudaGetErrorString(syncErr));
        return false;
    }
    if (hErr != ULLONG_MAX) {
        printf("Error: Matrix is not positive definite at diagonal element %llu\n",
               hErr);
        return false;
    }
    return true;
}

bool choleskyDecomposition(std::vector<double>& A, const size_t n) {
    return choleskyDecompositionCUDA(A, n);
}

// Generate a symmetric positive definite matrix on the GPU
void generatePositiveDefiniteMatrix(std::vector<double>& A, const size_t n) {
    if (n == 0) {
        return;
    }
    const int ni = static_cast<int>(n);
    const size_t bytes = n * n * sizeof(double);

    // Generate random matrix B on the host using the original PRNG sequence.
    double* hB = nullptr;
    if (cudaHostAlloc(&hB, bytes, cudaHostAllocDefault) != cudaSuccess) {
        printf("CUDA error: failed to allocate pinned memory for generation\n");
        return;
    }
    unsigned int seed = 42;
    for (size_t i = 0; i < n * n; ++i) {
        hB[i] = (rand_r(&seed) / (double)RAND_MAX) - 0.5;
    }

    double* dB = nullptr;
    double* dA = nullptr;
    if (cudaMalloc(&dB, bytes) != cudaSuccess ||
        cudaMalloc(&dA, bytes) != cudaSuccess) {
        cudaFree(dB);
        cudaFree(dA);
        cudaFreeHost(hB);
        printf("CUDA error: failed to allocate device memory for generation\n");
        return;
    }
    cudaMemcpy(dB, hB, bytes, cudaMemcpyHostToDevice);
    cudaFreeHost(hB);

    if (n <= 512) {
        const int ntiles = (ni + 31) / 32;
        const dim3 grid(ntiles, ntiles);
        const dim3 block(32, 8);
        gramLowerKernel<32><<<grid, block>>>(dB, dA, ni, static_cast<double>(n));
    } else {
        const int ntiles = (ni + 63) / 64;
        const dim3 grid(ntiles, ntiles);
        const dim3 block(32, 16);
        gramLowerKernel<64><<<grid, block>>>(dB, dA, ni, static_cast<double>(n));
    }

    const dim3 mirrorBlock(32, 8);
    const dim3 mirrorGrid((ni + 31) / 32, (ni + 7) / 8);
    mirrorUpperKernel<<<mirrorGrid, mirrorBlock>>>(dA, ni);

    cudaMemcpy(A.data(), dA, bytes, cudaMemcpyDeviceToHost);
    cudaFree(dB);
    cudaFree(dA);
}

bool validateCholesky(const std::vector<double>& L, const std::vector<double>& A_orig, const size_t n) {
    if (n == 0) {
        printf("Max absolute error: %.10e\n", 0.0);
        printf("Max relative error: %.10e\n", 0.0);
        return true;
    }
    const int ni = static_cast<int>(n);
    const size_t bytes = n * n * sizeof(double);

    double* dL = nullptr;
    double* dOrig = nullptr;
    double* dRecon = nullptr;
    unsigned long long* dMaxAbs = nullptr;
    unsigned long long* dMaxRel = nullptr;
    bool ok = true;
    if (cudaMalloc(&dL, bytes) != cudaSuccess ||
        cudaMalloc(&dOrig, bytes) != cudaSuccess ||
        cudaMalloc(&dRecon, bytes) != cudaSuccess ||
        cudaMalloc(&dMaxAbs, sizeof(unsigned long long)) != cudaSuccess ||
        cudaMalloc(&dMaxRel, sizeof(unsigned long long)) != cudaSuccess) {
        ok = false;
    }
    if (ok) {
        cudaMemcpy(dL, L.data(), bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(dOrig, A_orig.data(), bytes, cudaMemcpyHostToDevice);
        cudaMemset(dMaxAbs, 0, sizeof(unsigned long long));
        cudaMemset(dMaxRel, 0, sizeof(unsigned long long));

        if (n <= 512) {
            const int ntiles = (ni + 31) / 32;
            const dim3 grid(ntiles, ntiles);
            const dim3 block(32, 8);
            gramLowerKernel<32><<<grid, block>>>(dL, dRecon, ni, 0.0);
        } else {
            const int ntiles = (ni + 63) / 64;
            const dim3 grid(ntiles, ntiles);
            const dim3 block(32, 16);
            gramLowerKernel<64><<<grid, block>>>(dL, dRecon, ni, 0.0);
        }

        const dim3 cmpBlock(32, 8);
        const dim3 cmpGrid((ni + 31) / 32, (ni + 7) / 8);
        compareLowerMaxKernel<<<cmpGrid, cmpBlock>>>(dRecon, dOrig, ni, dMaxAbs, dMaxRel);

        cudaDeviceSynchronize();
        unsigned long long hMaxAbs = 0;
        unsigned long long hMaxRel = 0;
        cudaMemcpy(&hMaxAbs, dMaxAbs, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
        cudaMemcpy(&hMaxRel, dMaxRel, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
        double maxError = 0.0;
        double relError = 0.0;
        std::memcpy(&maxError, &hMaxAbs, sizeof(double));
        std::memcpy(&relError, &hMaxRel, sizeof(double));

        printf("Max absolute error: %.10e\n", maxError);
        printf("Max relative error: %.10e\n", relError);

        if (relError > 1e-6) {
            printf("Validation failed: relative error too large\n");
            ok = false;
        }
    } else {
        printf("CUDA error: failed to allocate validation buffers\n");
    }

    cudaFree(dL);
    cudaFree(dOrig);
    cudaFree(dRecon);
    cudaFree(dMaxAbs);
    cudaFree(dMaxRel);
    return ok;
}

void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -n <num>     Matrix size (default: 512)\n");
    printf("  -v           Enable validation\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

struct PinnedHostBuffer {
    void* ptr = nullptr;
    bool pinned = false;
    ~PinnedHostBuffer() {
        if (pinned) {
            cudaHostUnregister(ptr);
        }
    }
    void pin(void* p, size_t bytes) {
        if (p != nullptr && bytes > 0 &&
            cudaHostRegister(p, bytes, cudaHostRegisterDefault) == cudaSuccess) {
            ptr = p;
            pinned = true;
        }
    }
};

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
    PinnedHostBuffer pinnedA;
    pinnedA.pin(A.data(), A.size() * sizeof(double));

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
