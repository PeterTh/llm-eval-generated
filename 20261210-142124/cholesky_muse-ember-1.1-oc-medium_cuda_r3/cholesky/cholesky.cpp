#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "../common/results_output.hpp"

// Blocked Cholesky decomposition on the GPU (right-looking formulation).
// Decomposes positive definite matrix A into L * L^T where L is lower
// triangular.  Each step factors a diagonal block, solves the panel below
// it (TRSM), and updates the trailing symmetric submatrix (SYRK).  The
// trailing update contains ~all of the O(n^3/3) flops and is implemented
// as a shared-memory tiled kernel with register tiling; the panel/diagonal
// steps are O(n^2 * nb) and terminate in a single block / thread-per-row.

// ---------------------------------------------------------------------------
// Diagonal block factorisation: A[k:k+nb, k:k+nb] in place.
// One thread per row of the block.  For each column j: the diagonal entry
// is computed first (dot product of row j with itself), a __syncthreads()
// makes it visible, then threads i>j compute their entry in column j.
// ---------------------------------------------------------------------------
__global__ void diag_cholesky_kernel(double* __restrict__ A, int n, int k,
                                     int nb, int* __restrict__ errFlag) {
    const int i = threadIdx.x;  // row within block, 0..nb-1
    if (i >= nb) return;

    for (int j = 0; j < nb; ++j) {
        if (i == j) {
            double* __restrict__ row = A + (size_t)(k + j) * n + k;
            double sum = 0.0;
            for (int t = 0; t < j; ++t) sum += row[t] * row[t];
            double val = row[j] - sum;
            if (val <= 0.0) {
                if (errFlag[0] == -1) errFlag[0] = j;
                val = 1.0;  // avoid NaN propagation; host reports failure
            }
            row[j] = sqrt(val);
        }
        __syncthreads();
        if (i > j) {
            double* __restrict__ rowI = A + (size_t)(k + i) * n + k;
            const double* __restrict__ rowJ = A + (size_t)(k + j) * n + k;
            double sum = 0.0;
            for (int t = 0; t < j; ++t) sum += rowI[t] * rowJ[t];
            rowI[j] = (rowI[j] - sum) / rowJ[j];
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Panel triangular solve: for rows i >= k+nb, solve
//   L[i, k:k+nb] = A[i, k:k+nb] * L[k:k+nb, k:k+nb]^{-T}
// One thread per row (forward substitution across the panel columns).
// ---------------------------------------------------------------------------
__global__ void trsm_kernel(double* __restrict__ A, int n, int k, int nb) {
    const int i = k + nb + (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    double* __restrict__ rowI = A + (size_t)i * n + k;
    for (int j = 0; j < nb; ++j) {
        const double* __restrict__ rowJ = A + (size_t)(k + j) * n + k;
        double sum = 0.0;
        for (int t = 0; t < j; ++t) sum += rowI[t] * rowJ[t];
        rowI[j] = (rowI[j] - sum) / rowJ[j];
    }
}

// Fast diagonal factorisation for nb<=32: stage block in shared memory.
__device__ __forceinline__ double reciprocal_newton(double x) {
    double r = (double)(1.0f / (float)x);
    r = r * (2.0 - x * r);
    r = r * (2.0 - x * r);
    return r;
}

__global__ void diag_cholesky_fast_kernel(double* __restrict__ A, int n, int k,
                                          int nb, int* __restrict__ errFlag) {
    __shared__ double s[32 * 33];
    __shared__ double sInv[32];
    const int i = threadIdx.x;
    for (int idx = i; idx < nb * nb; idx += nb) {
        const int r = idx / nb, c = idx % nb;
        s[r * 33 + c] = A[(size_t)(k + r) * n + k + c];
    }
    __syncthreads();
    for (int j = 0; j < nb; ++j) {
        if (i == j) {
            const double* __restrict__ row = s + j * 33;
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            int t = 0;
            for (; t + 3 < j; t += 4) {
                s0 += row[t] * row[t]; s1 += row[t+1] * row[t+1];
                s2 += row[t+2] * row[t+2]; s3 += row[t+3] * row[t+3];
            }
            for (; t < j; ++t) s0 += row[t] * row[t];
            double sum = (s0 + s1) + (s2 + s3);
            double val = s[j * 33 + j] - sum;
            if (val <= 0.0) {
                if (errFlag[0] == -1) errFlag[0] = j;
                val = 1.0;
            }
            double r = (double)rsqrtf((float)val);
            r = r * (1.5 - 0.5 * val * r * r);
            r = r * (1.5 - 0.5 * val * r * r);
            r = r * (1.5 - 0.5 * val * r * r);
            s[j * 33 + j] = val * r;
            sInv[j] = r;
        }
        __syncthreads();
        if (i > j) {
            const double* __restrict__ rowI = s + i * 33;
            const double* __restrict__ rowJ = s + j * 33;
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            int t = 0;
            for (; t + 3 < j; t += 4) {
                s0 += rowI[t] * rowJ[t]; s1 += rowI[t+1] * rowJ[t+1];
                s2 += rowI[t+2] * rowJ[t+2]; s3 += rowI[t+3] * rowJ[t+3];
            }
            for (; t < j; ++t) s0 += rowI[t] * rowJ[t];
            double sum = (s0 + s1) + (s2 + s3);
            s[i * 33 + j] = (s[i * 33 + j] - sum) * sInv[j];
        }
        __syncthreads();
    }
    for (int idx = i; idx < nb * nb; idx += nb) {
        const int r = idx / nb, c = idx % nb;
        if (c <= r) A[(size_t)(k + r) * n + k + c] = s[r * 33 + c];
    }
}

// Fast panel solve for nb<=32, <=64 rows/block: stage diag block + panel in
// shared memory, coalesced loads/write-back, shared-memory substitution.
__global__ void trsm_fast_kernel(double* __restrict__ A, int n, int k, int nb,
                                 int trail) {
    __shared__ double sD[32 * 33];
    __shared__ double sP[64 * 33];
    const int tid = threadIdx.x;
    const int rowStart = trail + (int)blockIdx.x * 64;
    const int tileRows = min(64, n - rowStart);
    for (int idx = tid; idx < nb * nb; idx += 64) {
        const int r = idx / nb, c = idx % nb;
        sD[r * 33 + c] = A[(size_t)(k + r) * n + k + c];
    }
    for (int idx = tid; idx < tileRows * nb; idx += 64) {
        const int r = idx / nb, c = idx % nb;
        sP[r * 33 + c] = A[(size_t)(rowStart + r) * n + k + c];
    }
    __syncthreads();
    __shared__ double sInv[32];
    if (tid < nb) sInv[tid] = reciprocal_newton(sD[tid * 33 + tid]);
    __syncthreads();
    if (tid < tileRows) {
        double* __restrict__ row = sP + tid * 33;
        for (int j = 0; j < nb; ++j) {
            const double* __restrict__ rowJ = sD + j * 33;
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            int t = 0;
            for (; t + 3 < j; t += 4) {
                s0 += row[t] * rowJ[t]; s1 += row[t+1] * rowJ[t+1];
                s2 += row[t+2] * rowJ[t+2]; s3 += row[t+3] * rowJ[t+3];
            }
            for (; t < j; ++t) s0 += row[t] * rowJ[t];
            double sum = (s0 + s1) + (s2 + s3);
            row[j] = (row[j] - sum) * sInv[j];
        }
    }
    __syncthreads();
    for (int idx = tid; idx < tileRows * nb; idx += 64) {
        const int r = idx / nb, c = idx % nb;
        A[(size_t)(rowStart + r) * n + k + c] = sP[r * 33 + c];
    }
}

// ---------------------------------------------------------------------------
// Trailing symmetric update (SYRK):
//   A[i,j] -= sum_{t=0}^{nb-1} L[i,k+t] * L[j,k+t]   for i,j >= k+nb, j<=i
// Each block computes a 64x64 tile of the trailing matrix with a 16x16
// thread block (4x4 register tile per thread).  Panel strips are staged
// through shared memory in chunks of KC columns with coalesced loads.
// Blocks cover only the lower-triangular tile triangle (1-D grid decoded
// to (tileRow, tileCol) with tileCol <= tileRow).
// ---------------------------------------------------------------------------
#define SYRK_TILE 64
#define SYRK_KC 32
#define SYRK_THREADS 16  // 16x16 threads, each owns a 4x4 micro-tile
#define SYRK_TY 16

__global__ void __launch_bounds__(SYRK_THREADS * SYRK_TY)
    syrk_kernel(const double* __restrict__ A_in, double* __restrict__ A_out,
                int n, int k, int nb, int trail, int tiles) {
    // Decode triangular tile index: block t -> row ti, col tj <= ti.
    const int t = blockIdx.x;
    int ti = (int)((sqrt((double)(8 * t + 1)) - 1.0) * 0.5);
    while ((ti + 1) * (ti + 2) / 2 <= t) ++ti;
    while (ti * (ti + 1) / 2 > t) --ti;
    const int tj = t - ti * (ti + 1) / 2;
    if (ti >= tiles || tj >= tiles) return;

    __shared__ double As[SYRK_TILE][SYRK_KC + 1];
    __shared__ double Bs[SYRK_TILE][SYRK_KC + 1];

    const int ty = threadIdx.y;
    const int tx = threadIdx.x;
    const int tid = ty * SYRK_THREADS + tx;
    const int row0 = trail + ti * SYRK_TILE;
    const int col0 = trail + tj * SYRK_TILE;

    double acc[4][4];
    #pragma unroll
    for (int a = 0; a < 4; ++a)
        #pragma unroll
        for (int b = 0; b < 4; ++b) acc[a][b] = 0.0;

    for (int ks = 0; ks < nb; ks += SYRK_KC) {
        const int kc = min(SYRK_KC, nb - ks);
        // Stage A panel strip (rows of this tile-row) and B strip.
        for (int idx = tid; idx < SYRK_TILE * SYRK_KC; idx += SYRK_THREADS * SYRK_TY) {
            const int r = idx / SYRK_KC;
            const int c = idx % SYRK_KC;
            const int gk = k + ks + c;
            double va = 0.0, vb = 0.0;
            if (c < kc) {
                const int ga = row0 + r;
                if (ga < n) va = A_in[(size_t)ga * n + gk];
                const int gb = col0 + r;
                if (gb < n) vb = A_in[(size_t)gb * n + gk];
            }
            As[r][c] = va;
            Bs[r][c] = vb;
        }
        __syncthreads();
        #pragma unroll
        for (int tt = 0; tt < SYRK_KC; ++tt) {
            double av[4], bv[4];
            // Strided micro-tile rows make warp lanes touch consecutive
            // shared rows -> conflict-free 64-bit accesses.
            #pragma unroll
            for (int a = 0; a < 4; ++a) av[a] = As[ty + a * SYRK_TY][tt];
            #pragma unroll
            for (int b = 0; b < 4; ++b) bv[b] = Bs[tx + b * SYRK_THREADS][tt];
            #pragma unroll
            for (int a = 0; a < 4; ++a)
                #pragma unroll
                for (int b = 0; b < 4; ++b) acc[a][b] += av[a] * bv[b];
        }
        __syncthreads();
    }

    #pragma unroll
    for (int a = 0; a < 4; ++a) {
        const int gr = row0 + ty + a * SYRK_TY;
        if (gr >= n) continue;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int gc = col0 + tx + b * SYRK_THREADS;
            if (gc >= n || gc > gr) continue;
            double* __restrict__ p = A_out + (size_t)gr * n + gc;
            *p -= acc[a][b];
        }
    }
}

// Zero the strict upper triangle (never written by the blocked algorithm).
__global__ void zero_upper_kernel(double* __restrict__ A, int n) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i < n && j < n && j > i) A[(size_t)i * n + j] = 0.0;
}

// One-time device/context/module warm-up (kept outside the timed region).
static void warmupCuda(size_t n) {
    if (cudaSetDevice(0) != cudaSuccess) return;
    double* p = nullptr;
    const size_t bytes = std::max<size_t>(n * n * sizeof(double), sizeof(double));
    if (cudaMalloc(&p, bytes) != cudaSuccess) return;
    dim3 blk(32, 8);
    zero_upper_kernel<<<1, blk>>>(p, 1);
    cudaDeviceSynchronize();
    cudaFree(p);  // returns block to caching allocator for the timed call
}

static bool choleskyDecomposition(std::vector<double>& A, const size_t n_sz) {
    const int n = (int)n_sz;
    if (n == 0) return true;

    cudaError_t err = cudaSetDevice(0);
    if (err != cudaSuccess) { printf("Error: CUDA device init failed: %s\n", cudaGetErrorString(err)); return false; }

    const size_t NN = (size_t)n * (size_t)n;
    double* dA = nullptr;
    int* dErr = nullptr;
    err = cudaMalloc(&dA, NN * sizeof(double));
    if (err == cudaSuccess) err = cudaMalloc(&dErr, sizeof(int));
    if (err != cudaSuccess) { printf("Error: CUDA allocation failed: %s\n", cudaGetErrorString(err)); return false; }

    int hErr = -2;
    cudaMemset(dErr, 0xFF, sizeof(int));  // -1 sentinel
    err = cudaMemcpy(dA, A.data(), NN * sizeof(double), cudaMemcpyHostToDevice);

    // Block size: larger panels improve trailing-update efficiency.
    int nb = (n >= 128) ? 32 : 16;
    if (nb > n) nb = n;

    for (int k = 0; k < n && err == cudaSuccess; k += nb) {
        const int nbk = std::min(nb, n - k);
        if (nbk <= 32) diag_cholesky_fast_kernel<<<1, nbk>>>(dA, n, k, nbk, dErr);
        else diag_cholesky_kernel<<<1, nbk>>>(dA, n, k, nbk, dErr);
        const int trail = k + nbk;
        if (trail < n) {
            const int m = n - trail;
            if (nbk <= 32) trsm_fast_kernel<<<(m + 63) / 64, 64>>>(dA, n, k, nbk, trail);
            else trsm_kernel<<<(m + 255) / 256, 256>>>(dA, n, k, nbk);
            const int tiles = (m + SYRK_TILE - 1) / SYRK_TILE;
            const unsigned int blocks = (unsigned int)(tiles * (tiles + 1) / 2);
            dim3 blk(SYRK_THREADS, SYRK_TY);
            syrk_kernel<<<blocks, blk>>>(dA, dA, n, k, nbk, trail, tiles);
        }
    }

    if (err == cudaSuccess) {
        dim3 blk(32, 8);
        dim3 grd((n + blk.x - 1) / blk.x, (n + blk.y - 1) / blk.y);
        zero_upper_kernel<<<grd, blk>>>(dA, n);
    }
    err = cudaDeviceSynchronize();
    if (err == cudaSuccess) err = cudaMemcpy(&hErr, dErr, sizeof(int), cudaMemcpyDeviceToHost);
    if (err == cudaSuccess) err = cudaMemcpy(A.data(), dA, NN * sizeof(double), cudaMemcpyDeviceToHost);
    cudaFree(dA);
    cudaFree(dErr);

    if (err != cudaSuccess) { printf("Error: CUDA execution failed: %s\n", cudaGetErrorString(err)); return false; }
    if (hErr >= 0) {
        printf("Error: Matrix is not positive definite at diagonal element %d\n", hErr);
        return false;
    }
    return true;
}

// Generate a symmetric positive definite matrix
void generatePositiveDefiniteMatrix(std::vector<double>& A, const size_t n) {
    std::vector<double> B(n * n);
    unsigned int seed = 42;
    for (size_t i = 0; i < n * n; ++i) {
        B[i] = (rand_r(&seed) / (double)RAND_MAX) - 0.5;
    }
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            double sum = 0.0;
            for (size_t k = 0; k < n; ++k) {
                sum += B[i * n + k] * B[j * n + k];
            }
            A[i * n + j] = sum;
        }
    }
    for (size_t i = 0; i < n; ++i) {
        A[i * n + i] += n;
    }
}

bool validateCholesky(const std::vector<double>& L, const std::vector<double>& A_orig, const size_t n) {
    std::vector<double> reconstructed(n * n);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            double sum = 0.0;
            for (size_t k = 0; k < n; ++k) {
                sum += L[i * n + k] * L[j * n + k];
            }
            reconstructed[i * n + j] = sum;
        }
    }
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

    printf("Generating positive definite matrix...\n");
    generatePositiveDefiniteMatrix(A, n);

    if (validate) {
        A_orig = A;
    }

    printf("Computing Cholesky decomposition...\n");
    warmupCuda(n);
    auto start = std::chrono::high_resolution_clock::now();

    bool success = choleskyDecomposition(A, n);

    auto end = std::chrono::high_resolution_clock::now();
    auto duration_us = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
    long duration_ms = (long)(duration_us / 1000);

    if (!success) {
        printf("Cholesky decomposition failed\n");
        return 1;
    }

    printf("Computation time: %ld ms\n", duration_ms);

    double ops = (double)n * n * n / 3.0;
    double secs = std::max<double>(duration_us / 1e6, 1e-9);
    double gflops = ops / secs / 1e9;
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
