#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "../common/results_output.hpp"

// Blocked right-looking Cholesky decomposition on the GPU.
// Decomposes positive definite matrix A into L * L^T where L is lower triangular.
// A is stored in row-major order on the host and factored on the device:
//
//   for each diagonal panel block of NB columns:
//     1. factor the diagonal block itself (sequential, one thread),
//     2. solve the triangular system for the block column below it (TRSM),
//     3. rank-NB symmetric update of the trailing sub-matrix (SYRK),
//        one 64x64 tile per thread block, register-blocked with
//        shared-memory staging of the operand tiles.
//
// All data movement and all three phases run unconditionally on the GPU.

namespace {

constexpr int NB = 64;    // panel size
constexpr int TILE = 64;  // SYRK tile size
constexpr int KC = 16;    // K-chunk of the SYRK kernel
constexpr int TM = 4;     // rows per thread in the SYRK kernel
constexpr int TN = 4;     // cols per thread in the SYRK kernel
constexpr int TROWS = TILE / TM;   // 16 thread rows
constexpr int TCOLS = TILE / TN;   // 16 thread cols
constexpr int THREADS = TROWS * TCOLS;  // 256

#define CUDA_CHECK(expr)                                                       \
    do {                                                                       \
        cudaError_t _e = (expr);                                               \
        if (_e != cudaSuccess) {                                               \
            printf("CUDA error: %s at %s:%d\n", cudaGetErrorString(_e),        \
                   __FILE__, __LINE__);                                        \
            return false;                                                      \
        }                                                                      \
    } while (0)

// ---------------------------------------------------------------------------
// Phase 1: factor one diagonal panel block with a rank-1 (right-looking)
// sweep inside shared memory.  One block of NB threads, one thread per row:
//   for j = 0..nb-1:
//     L[j,j] = sqrt(A[j,j]);  L[i,j] = A[i,j] / L[j,j]  for i > j
//     A[i,k] -= L[i,j] * L[k,j]                          for i >= k > j
// The panel recurrence is sequential in j (nb <= 64 steps) but every row
// step is parallel, and all accesses hit shared memory.
// *errIdx receives (j+1) on a non-positive pivot, 0 otherwise.
// ---------------------------------------------------------------------------
__global__ void diagBlockKernel(double* __restrict__ A, int n, int p, int nb,
                                int* __restrict__ errIdx) {
    __shared__ double S[NB * (NB + 1)];
    __shared__ double diagVal;
    const int tid = threadIdx.x;

    // Coalesced load of the whole panel block into shared memory.
    for (int idx = tid; idx < NB * NB; idx += (int)blockDim.x) {
        const int j = idx / NB;
        const int t = idx % NB;
        S[j * (NB + 1) + t] = (j < nb && t < nb)
            ? A[(size_t)(p + j) * n + (p + t)] : 0.0;
    }
    __syncthreads();

    for (int j = 0; j < nb; ++j) {
        if (tid == 0) {
            const double val = S[j * (NB + 1) + j];
            if (val <= 0.0) {
                *errIdx = p + j + 1;
                diagVal = 1.0;
                S[j * (NB + 1) + j] = 1.0;
            } else {
                diagVal = sqrt(val);
                S[j * (NB + 1) + j] = diagVal;
            }
        }
        __syncthreads();
        if (tid > j && tid < nb) {
            double* rowI = &S[tid * (NB + 1)];
            rowI[j] = rowI[j] / diagVal;
        }
        __syncthreads();  // column j fully scaled before it is read below
        if (tid > j && tid < nb) {
            double* rowI = &S[tid * (NB + 1)];
            const double lij = rowI[j];
            for (int k = j + 1; k <= tid; ++k) {
                rowI[k] -= lij * S[k * (NB + 1) + j];
            }
        }
        __syncthreads();
    }

    // Coalesced write-back.  Upper-triangular entries of S were never
    // modified, so writing the whole block back is safe.
    for (int idx = tid; idx < NB * NB; idx += (int)blockDim.x) {
        const int j = idx / NB;
        const int t = idx % NB;
        if (j < nb && t < nb)
            A[(size_t)(p + j) * n + (p + t)] = S[j * (NB + 1) + t];
    }
}

// ---------------------------------------------------------------------------
// Phase 2 (TRSM): for every row block below the panel,
//   A[ib, pb] <- A[ib, pb] * L_pb^{-T}
// i.e. for a row i and column j of the panel:
//   X[i,j] = (A[i,j] - sum_{t<j} X[i,t] * L[j,t]) / L[j,j]
// One thread per row; the (small) diagonal block is staged in shared memory
// and then broadcast to every row block.
// ---------------------------------------------------------------------------
__global__ void trsmKernel(const double* __restrict__ A_, int n, int p, int nb) {
    // A_ is mutable in practice; keep a non-const alias for writes.
    double* A = const_cast<double*>(A_);
    __shared__ double Lsh[NB * (NB + 1)];
    const int tid = threadIdx.x;
    // Store row j, cols p..p+nb-1 at j*(NB+1)+t (padded stride avoids
    // shared-memory bank conflicts).
    for (int idx = tid; idx < NB * NB; idx += (int)blockDim.x) {
        const int j = idx / NB;
        const int t = idx % NB;
        Lsh[j * (NB + 1) + t] = (j < nb && t < nb)
            ? A[(size_t)(p + j) * n + (p + t)] : 0.0;
    }
    __syncthreads();

    const int i = (p + nb) + (int)blockIdx.x * NB + tid;
    if (tid >= NB || i >= n) return;
    double* __restrict__ rowI = A + (size_t)i * n;
    for (int j = 0; j < nb; ++j) {
        const double* Lj = &Lsh[j * (NB + 1)];
        // Four partial sums break the FP-add dependency chain.
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        int t = 0;
        for (; t + 3 < j; t += 4) {
            s0 += rowI[p + t] * Lj[t];
            s1 += rowI[p + t + 1] * Lj[t + 1];
            s2 += rowI[p + t + 2] * Lj[t + 2];
            s3 += rowI[p + t + 3] * Lj[t + 3];
        }
        for (; t < j; ++t) s0 += rowI[p + t] * Lj[t];
        const double sum = (s0 + s1) + (s2 + s3);
        rowI[p + j] = (rowI[p + j] - sum) / Lj[j];
    }
}

// ---------------------------------------------------------------------------
// Phase 3 (SYRK trailing update): each block computes one NB x NB tile
//   A[bi,bj] -= A[bi,pb] * A[bj,pb]^T        (bi >= bj, trailing tiles only)
// with KC-wide shared-memory staging and 4x4 register blocking per thread.
// Operand tile B is staged row-major; operand tile C is staged transposed
// (Cs[kc][j]) so the inner-loop reads are bank-conflict free.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void
    syrkKernel(const double* __restrict__ A_, int n, int p, int nb,
               int tileRow0, int tileCol0, int mRows, int nCols) {
    double* A = const_cast<double*>(A_);
    __shared__ double As[TILE * (KC + 1)];
    __shared__ double Cs[KC * (TILE + 1)];

    const int tid = threadIdx.x;
    const int rg = tid / TCOLS;   // thread row group 0..15
    const int cg = tid % TCOLS;   // thread col group 0..15
    const int rbase = rg * TM;
    const int cbase = cg * TN;

    double acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0;

    for (int kk = 0; kk < nb; kk += KC) {
        const int kc = min(KC, nb - kk);
        // Stage B tile As[row][t] = A[tileRow0+row][p+kk+t], zero-padded.
        for (int idx = tid; idx < TILE * KC; idx += THREADS) {
            const int r = idx / KC;
            const int t = idx % KC;
            double v = 0.0;
            if (r < mRows && t < kc)
                v = A[(size_t)(tileRow0 + r) * n + (p + kk + t)];
            As[r * (KC + 1) + t] = v;
        }
        // Stage C tile transposed: Cs[t][row] = A[tileCol0+row][p+kk+t].
        for (int idx = tid; idx < TILE * KC; idx += THREADS) {
            const int r = idx / KC;   // row of C tile (output column)
            const int t = idx % KC;   // k index
            double v = 0.0;
            if (r < nCols && t < kc)
                v = A[(size_t)(tileCol0 + r) * n + (p + kk + t)];
            Cs[t * (TILE + 1) + r] = v;
        }
        __syncthreads();

#pragma unroll
        for (int t = 0; t < KC; ++t) {
            double a[TM], c[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) a[i] = As[(rbase + i) * (KC + 1) + t];
#pragma unroll
            for (int j = 0; j < TN; ++j) c[j] = Cs[t * (TILE + 1) + (cbase + j)];
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] += a[i] * c[j];
        }
        __syncthreads();
    }

    if (rbase < mRows && cbase < nCols) {
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            const int r = rbase + i;
            if (r >= mRows) break;
            double* __restrict__ rowPtr = A + (size_t)(tileRow0 + r) * n + tileCol0;
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                const int c = cbase + j;
                if (c >= nCols) break;
                rowPtr[c] -= acc[i][j];
            }
        }
    }
}

// Wrapper that derives the tile origin/extent from the block indices.
// gridDim.x = trailing tiles across, gridDim.y = trailing tiles down.
__global__ void __launch_bounds__(THREADS)
syrkTileKernel(const double* __restrict__ A, int n, int p, int nb) {
    const int bj = (int)blockIdx.x;
    const int bi = (int)blockIdx.y;
    if (bi < bj) return;  // upper tiles are zeroed at the end
    const int start = p + nb;
    const int tileRow0 = start + bi * TILE;
    const int tileCol0 = start + bj * TILE;
    if (tileRow0 >= n || tileCol0 >= n) return;
    const int mRows = min(TILE, n - tileRow0);
    const int nCols = min(TILE, n - tileCol0);
    syrkKernel(A, n, p, nb, tileRow0, tileCol0, mRows, nCols);
}

// Zero the strictly upper triangle of the result.
__global__ void zeroUpperKernel(double* __restrict__ A, int n) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)n * (size_t)n;
    if (idx >= total) return;
    const size_t i = idx / (size_t)n;
    const size_t j = idx % (size_t)n;
    if (j > i) A[idx] = 0.0;
}

// Small launch used before timing so module loading is not timed.
__global__ void warmupKernel(double* x) {
    if (threadIdx.x == 0) x[0] = sqrt(x[0] + 1.0);
}

void warmupCuda() {
    double* d = nullptr;
    if (cudaMalloc(&d, sizeof(double)) != cudaSuccess) return;
    cudaMemset(d, 0, sizeof(double));
    warmupKernel<<<1, 32>>>(d);
    cudaDeviceSynchronize();
    cudaFree(d);
}

}  // namespace

bool choleskyDecomposition(std::vector<double>& A, const size_t n_) {
    const int n = (int)n_;
    if (n <= 0) return true;
    const size_t bytes = (size_t)n * (size_t)n * sizeof(double);

    double* dA = nullptr;
    int* dErr = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, bytes));
    CUDA_CHECK(cudaMalloc(&dErr, sizeof(int)));
    CUDA_CHECK(cudaMemset(dErr, 0, sizeof(int)));
    CUDA_CHECK(cudaMemcpy(dA, A.data(), bytes, cudaMemcpyHostToDevice));

    for (int p = 0; p < n; p += NB) {
        const int nb = std::min(NB, n - p);

        // 1) diagonal panel block
        diagBlockKernel<<<1, NB>>>(dA, n, p, nb, dErr);

        if (p + nb < n) {
            // 2) block column below the panel
            const int rowBlocks = (n - (p + nb) + NB - 1) / NB;
            trsmKernel<<<rowBlocks, 256>>>(dA, n, p, nb);

            // 3) trailing symmetric update, lower tiles only
            const int trailTiles = (n - (p + nb) + TILE - 1) / TILE;
            dim3 grid(trailTiles, trailTiles);
            syrkTileKernel<<<grid, THREADS>>>(dA, n, p, nb);
        }
    }

    {
        const size_t total = (size_t)n * (size_t)n;
        const unsigned blocks = (unsigned)((total + 255) / 256);
        zeroUpperKernel<<<blocks, 256>>>(dA, n);
    }

    CUDA_CHECK(cudaDeviceSynchronize());

    int errIdx = 0;
    CUDA_CHECK(cudaMemcpy(&errIdx, dErr, sizeof(int), cudaMemcpyDeviceToHost));
    if (errIdx != 0) {
        printf("Error: Matrix is not positive definite at diagonal element %d\n",
               errIdx - 1);
        cudaFree(dA);
        cudaFree(dErr);
        return false;
    }

    CUDA_CHECK(cudaMemcpy(A.data(), dA, bytes, cudaMemcpyDeviceToHost));
    cudaFree(dA);
    cudaFree(dErr);
    return true;
}

// Generate a symmetric positive definite matrix
void generatePositiveDefiniteMatrix(std::vector<double>& A, const size_t n) {
    // Method: Create A = B * B^T where B is random
    // This guarantees A is positive semi-definite
    // Then add identity to make it strictly positive definite.
    // Only the lower triangle is formed and mirrored; each entry sums the
    // same products in the same order as the full computation, so the
    // resulting matrix is identical.

    std::vector<double> B(n * n);
    unsigned int seed = 42;

    // Generate random matrix B
    for (size_t i = 0; i < n * n; ++i) {
        B[i] = (rand_r(&seed) / (double)RAND_MAX) - 0.5;
    }

    // Compute A = B * B^T (lower triangle, then mirror)
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j <= i; ++j) {
            double sum = 0.0;
            const double* __restrict__ Bi = &B[i * n];
            const double* __restrict__ Bj = &B[j * n];
            for (size_t k = 0; k < n; ++k) {
                sum += Bi[k] * Bj[k];
            }
            A[i * n + j] = sum;
            A[j * n + i] = sum;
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

    // Initialize the device before starting the clock.
    if (cudaSetDevice(0) != cudaSuccess) {
        printf("CUDA error: no GPU device available\n");
        return 1;
    }
    warmupCuda();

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

    // Calculate GFLOPS (approximately n^3/3 operations for Cholesky)
    double ops = (double)n * n * n / 3.0;
    double gflops = (duration.count() > 0)
        ? ops / (duration.count() / 1000.0) / 1e9
        : 0.0;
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
