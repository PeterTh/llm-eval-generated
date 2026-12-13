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

// Blocked right-looking Cholesky decomposition on the GPU.
// Decomposes a symmetric positive definite matrix A (row-major, double)
// into L * L^T where L is lower triangular.  The trailing submatrix of A
// is held in Schur-complement form: for every panel of width NB,
//
//   1. factor the NB x NB diagonal panel (one thread block, row by row),
//   2. solve the NB-wide panel below it (one thread per row, parallel
//      forward substitution over the panel columns),
//   3. apply a symmetric rank-NB update to the whole trailing submatrix
//      with a shared-memory tiled kernel (register micro-tiling).
//
// Matrix generation (A = B * B^T + n*I) and validation (max |L*L^T - A|)
// are also performed on the GPU with tiled kernels; the same random
// sequence as the original code is used on the host to build B.

#ifndef NB
#define NB 32
#endif

#define CUDA_CHECK(expr)                                                       \
    do {                                                                       \
        cudaError_t err_ = (expr);                                             \
        if (err_ != cudaSuccess) {                                             \
            printf("CUDA error %s at %s:%d\n", cudaGetErrorString(err_),       \
                   __FILE__, __LINE__);                                        \
            return false;                                                      \
        }                                                                      \
    } while (0)

#define CUDA_CHECK_VOID(expr)                                                  \
    do {                                                                       \
        cudaError_t err_ = (expr);                                             \
        if (err_ != cudaSuccess) {                                             \
            printf("CUDA error %s at %s:%d\n", cudaGetErrorString(err_),       \
                   __FILE__, __LINE__);                                        \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

// ---------------------------------------------------------------------------
// Diagonal panel factorization: a single block.  The NB x NB panel is
// staged in shared memory; columns are then processed in increasing order
// entirely from shared memory -- for each column the pivot is computed by
// thread 0 and the entries below it in parallel (one thread per row), with
// a block barrier per column so that every dependency (same-row left
// entries, pivot row above) is satisfied.  The factored panel is written
// back to the lower triangle of A.
// ---------------------------------------------------------------------------
__global__ void panelFactorKernel(double* __restrict__ A, const int n,
                                  const int p, const int nb,
                                  int* __restrict__ errFlag,
                                  int* __restrict__ errIdx) {
    const int tid = threadIdx.x;
    __shared__ double sT[NB][NB + 1];
    __shared__ int s_fail;
    __shared__ double s_rcp;
    if (tid == 0) s_fail = 0;

    for (int idx = tid; idx < nb * nb; idx += blockDim.x) {
        const int r = idx / nb;
        const int c = idx % nb;
        sT[r][c] = A[(size_t)(p + r) * n + (p + c)];
    }
    __syncthreads();

    for (int jj = 0; jj < nb; ++jj) {
        if (tid == 0) {
            // Four partial sums break the dependent FMA chain.
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            int k = 0;
            for (; k + 3 < jj; k += 4) {
                s0 += sT[jj][k] * sT[jj][k];
                s1 += sT[jj][k + 1] * sT[jj][k + 1];
                s2 += sT[jj][k + 2] * sT[jj][k + 2];
                s3 += sT[jj][k + 3] * sT[jj][k + 3];
            }
            for (; k < jj; ++k) s0 += sT[jj][k] * sT[jj][k];
            const double sum = (s0 + s1) + (s2 + s3);
            const double val = sT[jj][jj] - sum;
            if (val <= 0.0) {
                s_fail = 1;
                *errIdx = p + jj;
                sT[jj][jj] = 0.0;
                s_rcp = 0.0;
            } else {
                const double d = sqrt(val);
                sT[jj][jj] = d;
                s_rcp = 1.0 / d;
            }
        }
        __syncthreads();
        if (s_fail) {
            if (tid == 0) *errFlag = 1;
            return;
        }
        const int i = jj + 1 + tid;
        if (i < nb) {
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            int k = 0;
            for (; k + 3 < jj; k += 4) {
                s0 += sT[i][k] * sT[jj][k];
                s1 += sT[i][k + 1] * sT[jj][k + 1];
                s2 += sT[i][k + 2] * sT[jj][k + 2];
                s3 += sT[i][k + 3] * sT[jj][k + 3];
            }
            for (; k < jj; ++k) s0 += sT[i][k] * sT[jj][k];
            const double sum = (s0 + s1) + (s2 + s3);
            sT[i][jj] = (sT[i][jj] - sum) * s_rcp;
        }
        __syncthreads();
    }
    if (!s_fail) {
        for (int idx = tid; idx < nb * nb; idx += blockDim.x) {
            const int r = idx / nb;
            const int c = idx % nb;
            if (c <= r) {
                A[(size_t)(p + r) * n + (p + c)] = sT[r][c];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Panel solve: for every row below the diagonal panel, forward-substitute
// L[i][p..p+nb) against the factored diagonal panel.  The diagonal panel
// is staged in shared memory by each block; one thread per row then
// processes the panel columns in ascending order (sequential formula),
// reading the already-factored pivot rows from shared memory.
// ---------------------------------------------------------------------------
__global__ void panelSolveKernel(double* __restrict__ A, const int n,
                                 const int p, const int nb) {
    __shared__ double sL[NB][NB + 1];
    const int tid = threadIdx.x;
    for (int idx = tid; idx < nb * nb; idx += blockDim.x) {
        const int r = idx / nb;
        const int c = idx % nb;
        sL[r][c] = A[(size_t)(p + r) * n + (p + c)];
    }
    __syncthreads();

    __shared__ double sInv[NB];
    if (tid < nb) sInv[tid] = 1.0 / sL[tid][tid];
    __syncthreads();

    const int row = p + nb + blockIdx.x * blockDim.x + tid;
    if (row >= n) return;
    double* __restrict__ Ai = A + (size_t)row * n;
    for (int t = 0; t < nb; ++t) {
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        int k = 0;
        for (; k + 3 < t; k += 4) {
            s0 += Ai[p + k] * sL[t][k];
            s1 += Ai[p + k + 1] * sL[t][k + 1];
            s2 += Ai[p + k + 2] * sL[t][k + 2];
            s3 += Ai[p + k + 3] * sL[t][k + 3];
        }
        for (; k < t; ++k) s0 += Ai[p + k] * sL[t][k];
        const double sum = (s0 + s1) + (s2 + s3);
        Ai[p + t] = (Ai[p + t] - sum) * sInv[t];
    }
}

// ---------------------------------------------------------------------------
// Trailing symmetric rank-NB update:
//   A[q..n)[q..n) -= L[q..n)[p..p+nb) * L[q..n)[p..p+nb)^T ,  q = p+nb
// Tiled with 64x64 output tiles, BK-wide strips of the panel staged in
// shared memory, and a 4x4 register micro-tile per thread (256 threads).
// Only the lower triangle is read/written.
// ---------------------------------------------------------------------------
#define TILE 64
#define BK 16
#define MICRO 4

__global__ void trailingUpdateKernel(double* __restrict__ A, const int n,
                                     const int p, const int nb) {
    const int q = p + nb;
    const int tileRow = blockIdx.y * TILE;
    const int tileCol = blockIdx.x * TILE;
    const int tid = threadIdx.x;  // 256 threads: 16x16, each owns 4x4

    const int ty = tid >> 4;  // 0..15
    const int tx = tid & 15;  // 0..15
    const int row0 = q + tileRow + ty * MICRO;
    const int col0 = q + tileCol + tx * MICRO;

    __shared__ double As[TILE][BK + 1];
    __shared__ double Bs[BK][TILE + 1];

    double acc[MICRO][MICRO];
#pragma unroll
    for (int r = 0; r < MICRO; ++r)
#pragma unroll
        for (int c = 0; c < MICRO; ++c) acc[r][c] = 0.0;

    for (int kk = 0; kk < nb; kk += BK) {
        const int kb = (nb - kk < BK) ? (nb - kk) : BK;
        // Stage L[tileRow..][p+kk..) (coalesced along k) -- row strip.
#pragma unroll
        for (int idx = tid; idx < TILE * BK; idx += 256) {
            const int r = idx / BK;
            const int c = idx % BK;
            const int gr = q + tileRow + r;
            const int gk = p + kk + c;
            As[r][c] = (gr < n && c < kb) ? A[(size_t)gr * n + gk] : 0.0;
        }
        // Stage L[tileCol..][p+kk..), stored transposed (coalesced along k).
#pragma unroll
        for (int idx = tid; idx < TILE * BK; idx += 256) {
            const int r = idx / BK;  // row within tile (= column of C tile)
            const int c = idx % BK;  // panel column
            const int gr = q + tileCol + r;
            const int gk = p + kk + c;
            Bs[c][r] = (gr < n && c < kb) ? A[(size_t)gr * n + gk] : 0.0;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < BK; ++k) {
#pragma unroll
            for (int r = 0; r < MICRO; ++r) {
                const double a = As[ty * MICRO + r][k];
#pragma unroll
                for (int c = 0; c < MICRO; ++c) {
                    acc[r][c] -= a * Bs[k][tx * MICRO + c];
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < MICRO; ++r) {
#pragma unroll
        for (int c = 0; c < MICRO; ++c) {
            const int gr = row0 + r;
            const int gc = col0 + c;
            if (gr < n && gc < n && gr >= gc) {
                A[(size_t)gr * n + gc] += acc[r][c];
            }
        }
    }
}

// Full symmetric product C = X * X^T (+ n on the diagonal when addDiag),
// tiled exactly like the trailing update but over the whole K dimension.
// Used for matrix generation (X = B, addDiag) and validation (X = L).
__global__ void syrkFullKernel(const double* __restrict__ X, double* __restrict__ C,
                               const int n, const int addDiag) {
    const int tileRow = blockIdx.y * TILE;
    const int tileCol = blockIdx.x * TILE;
    const int tid = threadIdx.x;
    const int ty = tid >> 4;
    const int tx = tid & 15;
    const int row0 = tileRow + ty * MICRO;
    const int col0 = tileCol + tx * MICRO;

    __shared__ double As[TILE][BK + 1];
    __shared__ double Bs[BK][TILE + 1];

    double acc[MICRO][MICRO];
#pragma unroll
    for (int r = 0; r < MICRO; ++r)
#pragma unroll
        for (int c = 0; c < MICRO; ++c) acc[r][c] = 0.0;

    for (int kk = 0; kk < n; kk += BK) {
        const int kb = (n - kk < BK) ? (n - kk) : BK;
#pragma unroll
        for (int idx = tid; idx < TILE * BK; idx += 256) {
            const int r = idx / BK;
            const int c = idx % BK;
            const int gr = tileRow + r;
            const int gk = kk + c;
            As[r][c] = (gr < n && c < kb) ? X[(size_t)gr * n + gk] : 0.0;
        }
#pragma unroll
        for (int idx = tid; idx < TILE * BK; idx += 256) {
            const int r = idx / BK;
            const int c = idx % BK;
            const int gr = tileCol + r;
            const int gk = kk + c;
            Bs[c][r] = (gr < n && c < kb) ? X[(size_t)gr * n + gk] : 0.0;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < BK; ++k) {
#pragma unroll
            for (int r = 0; r < MICRO; ++r) {
                const double a = As[ty * MICRO + r][k];
#pragma unroll
                for (int c = 0; c < MICRO; ++c) {
                    acc[r][c] += a * Bs[k][tx * MICRO + c];
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < MICRO; ++r) {
#pragma unroll
        for (int c = 0; c < MICRO; ++c) {
            const int gr = row0 + r;
            const int gc = col0 + c;
            if (gr < n && gc < n) {
                double v = acc[r][c];
                if (addDiag && gr == gc) v += (double)n;
                C[(size_t)gr * n + gc] = v;
            }
        }
    }
}

// Zero the strict upper triangle (the blocked algorithm only touches the
// lower triangle).  Coalesced 32x8 thread blocks over the full matrix.
__global__ void zeroUpperKernel(double* __restrict__ A, const int n) {
    const int i = blockIdx.y * blockDim.y + threadIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && j < n && j > i) {
        A[(size_t)i * n + j] = 0.0;
    }
}

// Per-element comparison of a reconstructed matrix against the original,
// block-reduced maxima of absolute and relative error.  Non-negative
// doubles compare monotonically as unsigned integers, so atomicMax on the
// bit pattern implements a double atomicMax.
__device__ inline void atomicMaxDouble(double* addr, double val) {
    atomicMax(reinterpret_cast<unsigned long long*>(addr),
              __double_as_longlong(val));
}

__global__ void compareKernel(const double* __restrict__ rec,
                              const double* __restrict__ orig,
                              const size_t total,
                              double* __restrict__ maxAbsDev,
                              double* __restrict__ maxRelDev) {
    __shared__ double sAbs[32];
    __shared__ double sRel[32];
    double mAbs = 0.0, mRel = 0.0;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += stride) {
        const double o = orig[idx];
        const double err = fabs(rec[idx] - o);
        const double rel = err / (fabs(o) + 1e-10);
        mAbs = fmax(mAbs, err);
        mRel = fmax(mRel, rel);
    }
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        mAbs = fmax(mAbs, __shfl_down_sync(0xffffffffu, mAbs, off));
        mRel = fmax(mRel, __shfl_down_sync(0xffffffffu, mRel, off));
    }
    if (lane == 0) {
        sAbs[wid] = mAbs;
        sRel[wid] = mRel;
    }
    __syncthreads();
    if (wid == 0) {
        mAbs = (lane < (int)blockDim.x / 32) ? sAbs[lane] : 0.0;
        mRel = (lane < (int)blockDim.x / 32) ? sRel[lane] : 0.0;
        for (int off = 16; off > 0; off >>= 1) {
            mAbs = fmax(mAbs, __shfl_down_sync(0xffffffffu, mAbs, off));
            mRel = fmax(mRel, __shfl_down_sync(0xffffffffu, mRel, off));
        }
        if (lane == 0) {
            atomicMaxDouble(maxAbsDev, mAbs);
            atomicMaxDouble(maxRelDev, mRel);
        }
    }
}

// ---------------------------------------------------------------------------
// Host-side blocked Cholesky driver (device-resident matrix).
// ---------------------------------------------------------------------------
bool choleskyOnDevice(double* dA, const int n) {
    int* dErrFlag = nullptr;
    int* dErrIdx = nullptr;
    CUDA_CHECK(cudaMalloc(&dErrFlag, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&dErrIdx, sizeof(int)));
    CUDA_CHECK(cudaMemset(dErrFlag, 0, sizeof(int)));

    const int threads = 256;
    bool ok = true;

    for (int p = 0; p < n; p += NB) {
        const int nb = (n - p < NB) ? (n - p) : NB;
        const int q = p + nb;

        panelFactorKernel<<<1, (nb > threads ? threads : nb)>>>(
            dA, n, p, nb, dErrFlag, dErrIdx);
        CUDA_CHECK_VOID(cudaGetLastError());

        int hostFlag = 0;
        CUDA_CHECK(cudaMemcpy(&hostFlag, dErrFlag, sizeof(int),
                              cudaMemcpyDeviceToHost));
        if (hostFlag) {
            int hostIdx = p;
            CUDA_CHECK(cudaMemcpy(&hostIdx, dErrIdx, sizeof(int),
                                  cudaMemcpyDeviceToHost));
            printf("Error: Matrix is not positive definite at diagonal element %d\n",
                   hostIdx);
            ok = false;
            break;
        }

        if (q >= n) break;

        const int rows = n - q;
        panelSolveKernel<<<(rows + threads - 1) / threads, threads>>>(dA, n, p, nb);
        CUDA_CHECK_VOID(cudaGetLastError());

        const int tr = n - q;
        dim3 grid((tr + TILE - 1) / TILE, (tr + TILE - 1) / TILE);
        trailingUpdateKernel<<<grid, 256>>>(dA, n, p, nb);
        CUDA_CHECK_VOID(cudaGetLastError());
    }

    if (ok) {
        dim3 zblock(32, 8);
        dim3 zgrid((n + 31) / 32, (n + 7) / 8);
        zeroUpperKernel<<<zgrid, zblock>>>(dA, n);
        CUDA_CHECK_VOID(cudaGetLastError());
        CUDA_CHECK_VOID(cudaDeviceSynchronize());
    }

    cudaFree(dErrFlag);
    cudaFree(dErrIdx);
    return ok;
}

bool choleskyDecomposition(std::vector<double>& A, const size_t n) {
    if (n == 0) return true;
    if (n > (size_t)INT_MAX) return false;
    const int ni = (int)n;
    const size_t bytes = n * n * sizeof(double);

    double* dA = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, bytes));
    CUDA_CHECK(cudaMemcpy(dA, A.data(), bytes, cudaMemcpyHostToDevice));

    const bool ok = choleskyOnDevice(dA, ni);

    if (ok) {
        CUDA_CHECK(cudaMemcpy(A.data(), dA, bytes, cudaMemcpyDeviceToHost));
    }
    cudaFree(dA);
    return ok;
}

// Generate a symmetric positive definite matrix: A = B * B^T + n*I with
// the same host-side random sequence as the original implementation.
void generatePositiveDefiniteMatrix(std::vector<double>& A, const size_t n) {
    if (n == 0) return;
    const int ni = (int)n;
    const size_t bytes = n * n * sizeof(double);

    std::vector<double> B(n * n);
    unsigned int seed = 42;
    for (size_t i = 0; i < n * n; ++i) {
        B[i] = (rand_r(&seed) / (double)RAND_MAX) - 0.5;
    }

    double* dB = nullptr;
    double* dA = nullptr;
    CUDA_CHECK_VOID(cudaMalloc(&dB, bytes));
    CUDA_CHECK_VOID(cudaMalloc(&dA, bytes));
    CUDA_CHECK_VOID(cudaMemcpy(dB, B.data(), bytes, cudaMemcpyHostToDevice));

    dim3 grid((ni + TILE - 1) / TILE, (ni + TILE - 1) / TILE);
    syrkFullKernel<<<grid, 256>>>(dB, dA, ni, 1);
    CUDA_CHECK_VOID(cudaGetLastError());
    CUDA_CHECK_VOID(cudaMemcpy(A.data(), dA, bytes, cudaMemcpyDeviceToHost));

    cudaFree(dB);
    cudaFree(dA);
}

bool validateCholesky(const std::vector<double>& L, const std::vector<double>& A_orig,
                      const size_t n) {
    if (n == 0) return true;
    const int ni = (int)n;
    const size_t bytes = n * n * sizeof(double);

    double* dL = nullptr;
    double* dOrig = nullptr;
    double* dRec = nullptr;
    double* dMaxAbs = nullptr;
    double* dMaxRel = nullptr;
    CUDA_CHECK(cudaMalloc(&dL, bytes));
    CUDA_CHECK(cudaMalloc(&dOrig, bytes));
    CUDA_CHECK(cudaMalloc(&dRec, bytes));
    CUDA_CHECK(cudaMalloc(&dMaxAbs, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dMaxRel, sizeof(double)));
    CUDA_CHECK(cudaMemcpy(dL, L.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dOrig, A_orig.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(dMaxAbs, 0, sizeof(double)));
    CUDA_CHECK(cudaMemset(dMaxRel, 0, sizeof(double)));

    dim3 grid((ni + TILE - 1) / TILE, (ni + TILE - 1) / TILE);
    syrkFullKernel<<<grid, 256>>>(dL, dRec, ni, 0);
    CUDA_CHECK_VOID(cudaGetLastError());

    const int blocks = 512;
    compareKernel<<<blocks, 256>>>(dRec, dOrig, n * n, dMaxAbs, dMaxRel);
    CUDA_CHECK_VOID(cudaGetLastError());

    double maxAbs = 0.0, relError = 0.0;
    CUDA_CHECK(cudaMemcpy(&maxAbs, dMaxAbs, sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&relError, dMaxRel, sizeof(double), cudaMemcpyDeviceToHost));

    cudaFree(dL);
    cudaFree(dOrig);
    cudaFree(dRec);
    cudaFree(dMaxAbs);
    cudaFree(dMaxRel);

    printf("Max absolute error: %.10e\n", maxAbs);
    printf("Max relative error: %.10e\n", relError);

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

    std::vector<double> A(n * n);
    std::vector<double> A_orig;

    // Matrix generation (also initialises the CUDA context / warms up the
    // first-launch path, so the timed region measures the decomposition).
    printf("Generating positive definite matrix...\n");
    generatePositiveDefiniteMatrix(A, n);

    if (validate) {
        A_orig = A;
    }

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

    double ops = (double)n * n * n / 3.0;
    double secs = duration.count() / 1000.0;
    double gflops = secs > 0.0 ? ops / secs / 1e9 : 0.0;
    printf("Performance: %.3f GFLOPS\n", gflops);

    if (printResults) {
        print_results(A, "CholeskyL");
    }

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
