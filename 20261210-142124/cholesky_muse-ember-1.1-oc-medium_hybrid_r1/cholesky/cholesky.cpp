// Hybrid MPI + OpenMP + CUDA Cholesky decomposition (blocked, right-looking).
//
// Decomposes a symmetric positive definite matrix A into L * L^T, L lower
// triangular.  The algorithm is the blocked Cholesky algorithm:
//
//   for each block column k:
//     1. factor the diagonal block          A[k][k]  (cuSOLVER dpotrf)
//     2. solve the block column below it    A[i][k] <- A[i][k] * L[k][k]^-T
//                                            (cuBLAS dtrsm)
//     3. update the trailing submatrix      A[i][j] -= L[i][k] * L[j][k]^T
//                                            (cuBLAS dgemm)
//
// Parallelisation (hybrid, used unconditionally):
//   * MPI: 1-D block-row distribution.  Every rank owns a contiguous set of
//     block rows (whole blocks, so a diagonal block lives on exactly one
//     rank).  The factored diagonal block is MPI_Bcast to all ranks and the
//     solved panel column is MPI_Allgatherv-ed, after which every rank
//     performs its trailing update locally on its own GPU.
//   * CUDA: one GPU per MPI rank (chosen by node-local rank via
//     MPI_COMM_TYPE_SHARED).  All numerically heavy kernels -- matrix
//     generation GEMM, dpotrf, dtrsm, trailing dgemm -- run on the GPU with
//     cuBLAS / cuSOLVER.  Small packing kernels move panels between the
//     distributed column-major storage and contiguous buffers.
//   * OpenMP: host-side work that feeds / consumes the GPUs -- transposing
//     gathered row blocks (column-major device layout -> row-major host
//     layout), zeroing the upper triangle, and reductions in validation.
//
// Each rank stores its block rows on the GPU in column-major order
// (leading dimension = number of local rows), which lets cuBLAS/cuSOLVER
// operate in place on submatrices through pointer offsets + leading
// dimension without extra copies.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <mpi.h>
#include <omp.h>

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cusolverDn.h>

#include "../common/results_output.hpp"

// ---------------------------------------------------------------------------
// Error checking helpers
// ---------------------------------------------------------------------------
#define CUDA_CHECK(expr)                                                       \
    do {                                                                       \
        cudaError_t _e = (expr);                                               \
        if (_e != cudaSuccess) {                                               \
            fprintf(stderr, "[rank %d] CUDA error %s at %s:%d\n", rank_g,      \
                    cudaGetErrorString(_e), __FILE__, __LINE__);               \
            MPI_Abort(MPI_COMM_WORLD, 1);                                      \
        }                                                                      \
    } while (0)

#define CUBLAS_CHECK(expr)                                                     \
    do {                                                                       \
        cublasStatus_t _s = (expr);                                            \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                     \
            fprintf(stderr, "[rank %d] cuBLAS error %d at %s:%d\n", rank_g,     \
                    (int)_s, __FILE__, __LINE__);                              \
            MPI_Abort(MPI_COMM_WORLD, 1);                                      \
        }                                                                      \
    } while (0)

#define CUSOLVER_CHECK(expr)                                                   \
    do {                                                                       \
        cusolverStatus_t _s = (expr);                                          \
        if (_s != CUSOLVER_STATUS_SUCCESS) {                                   \
            fprintf(stderr, "[rank %d] cuSOLVER error %d at %s:%d\n", rank_g,  \
                    (int)_s, __FILE__, __LINE__);                              \
            MPI_Abort(MPI_COMM_WORLD, 1);                                      \
        }                                                                      \
    } while (0)

static int rank_g = 0;

// ---------------------------------------------------------------------------
// CUDA kernels
// ---------------------------------------------------------------------------

// Add `add` to the diagonal entries belonging to this rank's rows.
// Adev is column-major with leading dimension M (local rows).
__global__ void diagAddKernel(double* __restrict__ A, int M, int r0,
                              double add) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < M) {
        int g = r0 + i;  // global row == global column for diagonal entry
        A[(size_t)g * M + i] += add;
    }
}

// Pack the diagonal block (nbk x nbk) at global offset (K,K) from the
// column-major local matrix into a contiguous column-major nbk x nbk buffer.
__global__ void packDiagKernel(const double* __restrict__ A, double* __restrict__ out,
                               int M, int K, int nbk, int diagStartLocal) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (col < nbk && row < nbk) {
        out[(size_t)col * nbk + row] = A[(size_t)(K + col) * M + diagStartLocal + row];
    }
}

// Pack this rank's segment of the panel column (rows segStartLocal ..
// segStartLocal+segRows-1, columns K..K+nbk-1) into a contiguous row-major
// segRows x nbk buffer (ready for MPI_Allgatherv into a row-major panel).
__global__ void packPanelKernel(const double* __restrict__ A, double* __restrict__ out,
                                int M, int K, int nbk, int segStartLocal, int segRows) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (col < nbk && row < segRows) {
        out[(size_t)row * nbk + col] = A[(size_t)(K + col) * M + segStartLocal + row];
    }
}

// Per-block max absolute / relative error between reconstructed and original
// matrices (elementwise; raw storage order is irrelevant for a max).
__global__ void validationKernel(const double* __restrict__ rec,
                                 const double* __restrict__ orig,
                                 double* __restrict__ outAbs,
                                 double* __restrict__ outRel, size_t N) {
    __shared__ double sAbs[256];
    __shared__ double sRel[256];
    double myAbs = 0.0, myRel = 0.0;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < N; idx += stride) {
        double err = fabs(rec[idx] - orig[idx]);
        double rel = err / (fabs(orig[idx]) + 1e-10);
        myAbs = fmax(myAbs, err);
        myRel = fmax(myRel, rel);
    }
    int tid = threadIdx.x;
    sAbs[tid] = myAbs;
    sRel[tid] = myRel;
    __syncthreads();
    for (int step = 128; step > 0; step >>= 1) {
        if (tid < step) {
            sAbs[tid] = fmax(sAbs[tid], sAbs[tid + step]);
            sRel[tid] = fmax(sRel[tid], sRel[tid + step]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        outAbs[blockIdx.x] = sAbs[0];
        outRel[blockIdx.x] = sRel[0];
    }
}

static void launchPackDiag(const double* A, double* out, int M, int K, int nbk,
                           int diagStartLocal) {
    dim3 block(16, 16);
    dim3 grid((nbk + block.x - 1) / block.x, (nbk + block.y - 1) / block.y);
    packDiagKernel<<<grid, block>>>(A, out, M, K, nbk, diagStartLocal);
}

static void launchPackPanel(const double* A, double* out, int M, int K, int nbk,
                            int segStartLocal, int segRows) {
    dim3 block(16, 16);
    dim3 grid((nbk + block.x - 1) / block.x, (segRows + block.y - 1) / block.y);
    packPanelKernel<<<grid, block>>>(A, out, M, K, nbk, segStartLocal, segRows);
}

// ---------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------

// Generate the random matrix B exactly as the original sequential code did
// (rand_r with seed 42, in row-major index order), so the SPD matrix
// A = B*B^T + n*I built from it is identical to the original.
static std::vector<double> generateB(size_t n) {
    std::vector<double> B(n * n);
    unsigned int seed = 42;
    for (size_t i = 0; i < n * n; ++i) {
        B[i] = (rand_r(&seed) / (double)RAND_MAX) - 0.5;
    }
    return B;
}

static void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -n <num>     Matrix size (default: 512)\n");
    printf("  -v           Enable validation\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

// Block-row partition: contiguous groups of whole blocks per rank.
struct Partition {
    int nblocks;
    int nbTarget;
    std::vector<int> blockStart;  // first block row per rank
    std::vector<int> blockEnd;    // one past last block row per rank

    int rowStart(int r, int n) const {
        return std::min(blockStart[r] * nbTarget, n);
    }
    int rowEnd(int r, int n) const { return std::min(blockEnd[r] * nbTarget, n); }
    int ownerOfBlock(int kb) const {
        for (size_t r = 0; r < blockStart.size(); ++r)
            if (kb >= blockStart[r] && kb < blockEnd[r]) return (int)r;
        return -1;
    }
};

static Partition makePartition(int n, int nbTarget, int nranks) {
    Partition p;
    p.nbTarget = nbTarget;
    p.nblocks = (n + nbTarget - 1) / nbTarget;
    p.blockStart.assign(nranks, 0);
    p.blockEnd.assign(nranks, 0);
    int base = p.nblocks / nranks;
    int rem = p.nblocks % nranks;
    for (int r = 0; r < nranks; r++) {
        int start = r * base + std::min(r, rem);
        int cnt = base + (r < rem ? 1 : 0);
        p.blockStart[r] = start;
        p.blockEnd[r] = start + cnt;
    }
    return p;
}

// Copy this rank's GPU block-row matrix (column-major, M x n) to a host
// row-major segment (M x n), transposing with OpenMP.
static std::vector<double> deviceMatrixToHostRowMajor(const double* dev, int M, int n) {
    std::vector<double> seg((size_t)M * n);
    if (M <= 0 || n <= 0) return seg;
    std::vector<double> raw((size_t)M * n);
    CUDA_CHECK(cudaMemcpy(raw.data(), dev, (size_t)M * n * sizeof(double),
                          cudaMemcpyDeviceToHost));
#pragma omp parallel for schedule(static)
    for (int i = 0; i < M; ++i) {
        const double* colPtr = raw.data() + i;
        double* dst = seg.data() + (size_t)i * n;
        for (int j = 0; j < n; ++j) dst[j] = colPtr[(size_t)j * M];
    }
    return seg;
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------
int main(int argc, char** argv) {
    size_t n = 512;
    bool validate = false;
    bool printResults = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            n = (size_t)atoi(argv[++i]);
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
    if (n == 0) {
        printf("Error: matrix size must be positive\n");
        return 1;
    }
    const int N = (int)n;

    MPI_Init(&argc, &argv);
    int nranks = 1, rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);
    rank_g = rank;

    // Node-local rank -> GPU device id (one GPU per MPI rank per node).
    int localRank = rank;
    {
        MPI_Comm nodeComm;
        if (MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank,
                                MPI_INFO_NULL, &nodeComm) == MPI_SUCCESS) {
            int nodeRank = 0;
            MPI_Comm_rank(nodeComm, &nodeRank);
            localRank = nodeRank;
            MPI_Comm_free(&nodeComm);
        }
    }
    int numDevices = 0;
    CUDA_CHECK(cudaGetDeviceCount(&numDevices));
    if (numDevices <= 0) {
        fprintf(stderr, "[rank %d] Error: no CUDA devices available\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    int device = localRank % numDevices;
    CUDA_CHECK(cudaSetDevice(device));

    cublasHandle_t cublas = nullptr;
    cusolverDnHandle_t cusolver = nullptr;
    CUBLAS_CHECK(cublasCreate(&cublas));
    CUSOLVER_CHECK(cusolverDnCreate(&cusolver));

    if (rank == 0) {
        printf("Cholesky Decomposition Benchmark\n");
        printf("Matrix size: %zu x %zu\n", n, n);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("MPI ranks: %d, OpenMP threads/rank: %d, GPUs/node: %d\n", nranks,
               omp_get_max_threads(), numDevices);
        printf("Generating positive definite matrix...\n");
        fflush(stdout);
    }

    // Block size: large enough for efficient DGEMM, modest for small n.
    int nbTarget = (N >= 2048) ? 512 : (N >= 512 ? 256 : 128);
    Partition part = makePartition(N, nbTarget, nranks);
    const int r0 = part.rowStart(rank, N);
    const int r1 = part.rowEnd(rank, N);
    const int M = std::max(0, r1 - r0);

    // ---- Generate this rank's block rows of A = B*B^T + n*I on the GPU ----
    // B is generated redundantly on every rank with the original sequential
    // rand_r sequence; A_local = B_local * B^T is one cuBLAS DGEMM.
    std::vector<double> B = generateB(n);

    double* Adev = nullptr;      // M x n, column-major (ld = M)
    double* AorigDev = nullptr;  // copy of Adev, kept when validating
    double* BfullDev = nullptr;
    double* BlDev = nullptr;
    CUDA_CHECK(cudaMalloc(&Adev, (size_t)std::max(1, M) * n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&BfullDev, (size_t)n * n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&BlDev, (size_t)std::max(1, M) * n * sizeof(double)));
    CUDA_CHECK(cudaMemcpy(BfullDev, B.data(), (size_t)n * n * sizeof(double),
                          cudaMemcpyHostToDevice));
    if (M > 0) {
        // Transpose this rank's rows of B (host, OpenMP) into the
        // column-major layout cuBLAS expects for B_local (M x n, ld = M).
        std::vector<double> BlCol((size_t)M * n);
#pragma omp parallel for schedule(static)
        for (int i = 0; i < M; ++i) {
            const double* src = B.data() + (size_t)(r0 + i) * n;
            for (int k = 0; k < N; ++k) BlCol[(size_t)k * M + i] = src[k];
        }
        CUDA_CHECK(cudaMemcpy(BlDev, BlCol.data(), (size_t)M * n * sizeof(double),
                              cudaMemcpyHostToDevice));
        // The full-B buffer copied raw from row-major host memory reads as
        // B^T in column-major, so A_local = B_local * B^T with op = N, N.
        const double gemmOne = 1.0, gemmZero = 0.0;
        CUBLAS_CHECK(cublasDgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, M, N, N, &gemmOne,
                                 BlDev, M, BfullDev, N, &gemmZero, Adev, M));
        int threads = 256;
        int blocks = (M + threads - 1) / threads;
        diagAddKernel<<<blocks, threads>>>(Adev, M, r0, (double)n);
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    CUDA_CHECK(cudaFree(BfullDev));
    CUDA_CHECK(cudaFree(BlDev));
    B.clear();
    B.shrink_to_fit();

    if (validate) {
        CUDA_CHECK(cudaMalloc(&AorigDev, (size_t)std::max(1, M) * n * sizeof(double)));
        if (M > 0)
            CUDA_CHECK(cudaMemcpy(AorigDev, Adev, (size_t)M * n * sizeof(double),
                                  cudaMemcpyDeviceToDevice));
    }

    // ---- Workspace for the distributed blocked Cholesky ----
    double* LkkDev = nullptr;    // nb x nb column-major (factored diag block)
    double* panelDev = nullptr;  // panel^T: nb x R column-major, ld = nb
    double* segDev = nullptr;    // this rank's panel segment (row-major)
    CUDA_CHECK(cudaMalloc(&LkkDev, (size_t)nbTarget * nbTarget * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&panelDev, (size_t)std::max(1, N) * nbTarget * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&segDev, (size_t)std::max(1, M) * nbTarget * sizeof(double)));

    double* cusolverWork = nullptr;
    size_t cusolverWorkBytes = 0;
    int* infoDev = nullptr;
    CUDA_CHECK(cudaMalloc(&infoDev, sizeof(int)));

    // Pinned host buffers for the per-step device<->host panel transfers.
    double* lkkHost = nullptr;
    double* segHost = nullptr;
    double* panelHost = nullptr;
    CUDA_CHECK(cudaHostAlloc(&lkkHost, (size_t)nbTarget * nbTarget * sizeof(double),
                             cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&segHost,
                             (size_t)std::max(1, M) * nbTarget * sizeof(double),
                             cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&panelHost, (size_t)N * nbTarget * sizeof(double),
                             cudaHostAllocDefault));
    std::vector<int> recvCounts(nranks), recvDispls(nranks);

    if (rank == 0) printf("Computing Cholesky decomposition...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    const double one = 1.0, minusOne = -1.0;
    bool success = true;

    for (int kb = 0; kb < part.nblocks; ++kb) {
        const int K = kb * nbTarget;
        const int nbk = std::min(nbTarget, N - K);
        const int R = N - K - nbk;  // rows/cols below this panel
        const int owner = part.ownerOfBlock(kb);

        // 1) Factor the diagonal block on its owner.
        int infoHost = 0;
        if (rank == owner) {
            double* diagPtr = Adev + (size_t)K * M + (K - r0);
            int bufSize = 0;
            CUSOLVER_CHECK(cusolverDnDpotrf_bufferSize(cusolver, CUBLAS_FILL_MODE_LOWER,
                                                       nbk, diagPtr, M, &bufSize));
            // cusolverDnDpotrf_bufferSize reports the workspace in doubles.
            if ((size_t)bufSize > cusolverWorkBytes) {
                if (cusolverWork) CUDA_CHECK(cudaFree(cusolverWork));
                CUDA_CHECK(cudaMalloc(&cusolverWork,
                                      std::max(1, bufSize) * sizeof(double)));
                cusolverWorkBytes = (size_t)bufSize;
            }
            CUSOLVER_CHECK(cusolverDnDpotrf(cusolver, CUBLAS_FILL_MODE_LOWER, nbk,
                                            diagPtr, M, cusolverWork, bufSize, infoDev));
            launchPackDiag(Adev, LkkDev, M, K, nbk, K - r0);
            CUDA_CHECK(cudaMemcpy(lkkHost, LkkDev,
                                  (size_t)nbk * nbk * sizeof(double),
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&infoHost, infoDev, sizeof(int),
                                  cudaMemcpyDeviceToHost));
        }
        int infoMax = 0;
        MPI_Allreduce(&infoHost, &infoMax, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        if (infoMax != 0) {
            if (rank == 0)
                printf("Error: Matrix is not positive definite at diagonal block %d\n", kb);
            success = false;
            break;
        }

        // Broadcast the factored diagonal block to every rank.
        MPI_Bcast(lkkHost, nbk * nbk, MPI_DOUBLE, owner, MPI_COMM_WORLD);
        CUDA_CHECK(cudaMemcpy(LkkDev, lkkHost,
                              (size_t)nbk * nbk * sizeof(double),
                              cudaMemcpyHostToDevice));

        // This rank's rows in the panel column below the diagonal block.
        const int segStartGlob = std::max(r0, K + nbk);
        const int segRows = (segStartGlob < r1) ? (r1 - segStartGlob) : 0;

        // 2) Triangular-solve this rank's panel segment in place:
        //    B <- B * (L[k][k]^T)^-1   (side = right, op(A) = A^T, uplo = L)
        if (segRows > 0) {
            double* panelPtr = Adev + (size_t)K * M + (segStartGlob - r0);
            CUBLAS_CHECK(cublasDtrsm(cublas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER,
                                     CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, segRows, nbk,
                                     &one, LkkDev, nbk, panelPtr, M));
        }

        if (R <= 0) continue;

        // Distribute the solved panel column: pack local segment, allgather.
        if (segRows > 0) {
            launchPackPanel(Adev, segDev, M, K, nbk, segStartGlob - r0, segRows);
            CUDA_CHECK(cudaMemcpy(segHost, segDev,
                                  (size_t)segRows * nbk * sizeof(double),
                                  cudaMemcpyDeviceToHost));
        }
        for (int r = 0; r < nranks; ++r) {
            int rr0 = part.rowStart(r, N), rr1 = part.rowEnd(r, N);
            int s = std::max(rr0, K + nbk);
            int rows = (s < rr1) ? (rr1 - s) : 0;
            recvCounts[r] = rows * nbk;
            int glob = std::min(std::max(s - (K + nbk), 0), R);
            recvDispls[r] = glob * nbk;
        }
        MPI_Allgatherv(segHost, segRows * nbk, MPI_DOUBLE, panelHost,
                       recvCounts.data(), recvDispls.data(), MPI_DOUBLE, MPI_COMM_WORLD);
        // panelHost is row-major R x nbk; copied raw to the GPU it is the
        // column-major matrix panel^T (nbk x R, ld = nbk).
        CUDA_CHECK(cudaMemcpy(panelDev, panelHost,
                              (size_t)R * nbk * sizeof(double), cudaMemcpyHostToDevice));

        // 3) Trailing update of this rank's rows:
        //    A[seg][K+nbk:] -= L[seg][K:K+nbk] * L[K+nbk:][K:K+nbk]^T
        if (segRows > 0) {
            double* Pptr = Adev + (size_t)K * M + (segStartGlob - r0);
            double* Tptr = Adev + (size_t)(K + nbk) * M + (segStartGlob - r0);
            CUBLAS_CHECK(cublasDgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, segRows, R, nbk,
                                     &minusOne, Pptr, M, panelDev, nbk, &one, Tptr, M));
        }
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();
    double seconds = std::chrono::duration<double>(end - start).count();

    if (!success) {
        if (rank == 0) printf("Cholesky decomposition failed\n");
        MPI_Finalize();
        return 1;
    }

    if (rank == 0) {
        long ms = (long)(seconds * 1000.0);
        printf("Computation time: %ld ms\n", ms);
        double ops = (double)N * N * N / 3.0;
        double gflops = (seconds > 0.0) ? ops / seconds / 1e9 : 0.0;
        printf("Performance: %.3f GFLOPS\n", gflops);
        fflush(stdout);
    }

    // ---- Gather L (row blocks) onto rank 0 in row-major order ----
    std::vector<double> segFull = deviceMatrixToHostRowMajor(Adev, M, N);
    std::vector<double> A_orig_full;
    if (validate) {
        std::vector<double> segOrig = deviceMatrixToHostRowMajor(AorigDev, M, N);
        if (rank == 0) A_orig_full.assign((size_t)N * N, 0.0);
        std::vector<int> counts(nranks), displs(nranks);
        for (int r = 0; r < nranks; ++r) {
            int Mr = part.rowEnd(r, N) - part.rowStart(r, N);
            counts[r] = Mr * N;
            displs[r] = part.rowStart(r, N) * N;
        }
        MPI_Gatherv(segOrig.data(), M * N, MPI_DOUBLE,
                    rank == 0 ? A_orig_full.data() : nullptr, counts.data(),
                    displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
    }

    std::vector<double> A_full;
    if (rank == 0) {
        A_full.assign((size_t)N * N, 0.0);
        std::vector<int> counts(nranks), displs(nranks);
        for (int r = 0; r < nranks; ++r) {
            int Mr = part.rowEnd(r, N) - part.rowStart(r, N);
            counts[r] = Mr * N;
            displs[r] = part.rowStart(r, N) * N;
        }
        MPI_Gatherv(segFull.data(), M * N, MPI_DOUBLE, A_full.data(), counts.data(),
                    displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);

        // Zero the upper triangular part (OpenMP over rows).
#pragma omp parallel for schedule(static)
        for (int i = 0; i < N; ++i) {
            double* rowp = A_full.data() + (size_t)i * N;
            for (int j = i + 1; j < N; ++j) rowp[j] = 0.0;
        }
    } else {
        MPI_Gatherv(segFull.data(), M * N, MPI_DOUBLE, nullptr, nullptr, nullptr,
                    MPI_DOUBLE, 0, MPI_COMM_WORLD);
    }

    // ---- Cleanup device buffers no longer needed ----
    CUDA_CHECK(cudaFree(Adev));
    if (AorigDev) CUDA_CHECK(cudaFree(AorigDev));
    CUDA_CHECK(cudaFree(LkkDev));
    CUDA_CHECK(cudaFree(panelDev));
    CUDA_CHECK(cudaFree(segDev));
    if (cusolverWork) CUDA_CHECK(cudaFree(cusolverWork));
    CUDA_CHECK(cudaFree(infoDev));
    CUDA_CHECK(cudaFreeHost(lkkHost));
    CUDA_CHECK(cudaFreeHost(segHost));
    CUDA_CHECK(cudaFreeHost(panelHost));

    int validInt = 1;
    if (rank == 0) {
        if (printResults) {
            print_results(A_full, "CholeskyL");
        }
        if (validate) {
            printf("Validating result...\n");
            // Reconstructed = L * L^T on the GPU (rank 0), error via kernel.
            double* Ldev = nullptr;
            double* Odev = nullptr;
            double* Rdev = nullptr;
            CUDA_CHECK(cudaMalloc(&Ldev, (size_t)N * N * sizeof(double)));
            CUDA_CHECK(cudaMalloc(&Odev, (size_t)N * N * sizeof(double)));
            CUDA_CHECK(cudaMalloc(&Rdev, (size_t)N * N * sizeof(double)));
            CUDA_CHECK(cudaMemcpy(Ldev, A_full.data(), (size_t)N * N * sizeof(double),
                                  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(Odev, A_orig_full.data(),
                                  (size_t)N * N * sizeof(double), cudaMemcpyHostToDevice));
            // Raw row-major L read as column-major is L^T, so
            // op1 = T gives L and op2 = N gives L^T.
            const double zero = 0.0;
            CUBLAS_CHECK(cublasDgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, N, N, &one,
                                     Ldev, N, Ldev, N, &zero, Rdev, N));
            size_t NN = (size_t)N * N;
            int vblocks = (int)std::min<size_t>(4096, (NN + 255) / 256);
            if (vblocks < 1) vblocks = 1;
            double* pAbs = nullptr;
            double* pRel = nullptr;
            CUDA_CHECK(cudaMalloc(&pAbs, vblocks * sizeof(double)));
            CUDA_CHECK(cudaMalloc(&pRel, vblocks * sizeof(double)));
            validationKernel<<<vblocks, 256>>>(Rdev, Odev, pAbs, pRel, NN);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<double> hAbs(vblocks), hRel(vblocks);
            CUDA_CHECK(cudaMemcpy(hAbs.data(), pAbs, vblocks * sizeof(double),
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hRel.data(), pRel, vblocks * sizeof(double),
                                  cudaMemcpyDeviceToHost));
            double maxError = 0.0, relError = 0.0;
#pragma omp parallel for reduction(max : maxError, relError) schedule(static)
            for (int b = 0; b < vblocks; ++b) {
                maxError = std::max(maxError, hAbs[b]);
                relError = std::max(relError, hRel[b]);
            }
            printf("Max absolute error: %.10e\n", maxError);
            printf("Max relative error: %.10e\n", relError);
            CUDA_CHECK(cudaFree(Ldev));
            CUDA_CHECK(cudaFree(Odev));
            CUDA_CHECK(cudaFree(Rdev));
            CUDA_CHECK(cudaFree(pAbs));
            CUDA_CHECK(cudaFree(pRel));
            if (relError > 1e-6) {
                printf("Validation failed: relative error too large\n");
                validInt = 0;
            }
        }
    }
    MPI_Bcast(&validInt, 1, MPI_INT, 0, MPI_COMM_WORLD);

    CUBLAS_CHECK(cublasDestroy(cublas));
    CUSOLVER_CHECK(cusolverDnDestroy(cusolver));
    MPI_Finalize();

    if (validate) {
        if (rank == 0) printf("Validation: %s\n", validInt ? "PASSED" : "FAILED");
        return validInt ? 0 : 1;
    }
    return 0;
}
