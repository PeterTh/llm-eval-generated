// Hybrid MPI + OpenMP + CUDA matrix multiplication (double precision).
//
// Parallelisation strategy (used unconditionally):
//   * MPI    -- one rank per GPU (rank r -> device r % numDevices).  Rows of
//               A/C are block-distributed with MPI_Scatterv/MPI_Gatherv and
//               B is MPI_Bcast.  Each rank therefore owns a contiguous slab
//               of rows, needs all of B, and returns its slab of C: a single
//               broadcast + scatter + gather, no per-step communication.
//   * OpenMP -- host-side work on every rank: parallel matrix initialisation
//               (rank 0) and parallel validation.  Threads do not oversubscribe
//               the GPU compute path.
//   * CUDA   -- the O(N^3) multiply itself runs on the GPU with a shared-memory
//               tiled kernel (32x32 tiles, padded shared arrays to avoid bank
//               conflicts, coalesced global loads).  Host buffers are pinned
//               (cudaHostAlloc) so H2D/D2H transfers are asynchronous DMA on
//               a private stream, overlapping nothing but freeing the CPU.
//
// Semantics match the original code: same deterministic initialisation
// (getPseudoRndValue of the global indices), same row-major layout, same
// per-element k-order summation, same CLI flags and result reporting.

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

#include "../common/results_output.hpp"

// Generate pseudo-random values for matrix initialization
constexpr double getPseudoRndValue(const size_t N, const size_t i, const size_t j) noexcept {
    return (((i + 1) * (i + j + 1) * 1299709) % (N * N)) / static_cast<double>(N * N);
}

// OpenMP-parallel initialisation (deterministic: value depends only on i,j).
void initMatrix(std::vector<double>& mat, const size_t N) {
#pragma omp parallel for collapse(2) schedule(static)
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            mat[i * N + j] = getPseudoRndValue(N, i, j);
        }
    }
}

#define CUDA_CHECK(expr)                                                          \
    do {                                                                          \
        cudaError_t err_ = (expr);                                                \
        if (err_ != cudaSuccess) {                                                \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #expr, __FILE__,      \
                    __LINE__, cudaGetErrorString(err_));                         \
            MPI_Abort(MPI_COMM_WORLD, 1);                                         \
        }                                                                         \
    } while (0)

// ---------------------------------------------------------------------------
// CUDA kernel: shared-memory tiled GEMM, C = A * B (row-major, double).
// Each block computes a 32x32 tile of Clocal (this rank's row slab); the
// +1 padding on the shared arrays removes the double-precision bank
// conflicts on both the row-wise (A) and column-wise (B) accesses.
// Accumulation over k proceeds in ascending order, as in the original code.
// ---------------------------------------------------------------------------
constexpr int TILE = 32;

__global__ void matmulKernel(const double* __restrict__ A,
                             const double* __restrict__ B,
                             double* __restrict__ C,
                             const int N, const int rows) {
    __shared__ double As[TILE][TILE + 1];
    __shared__ double Bs[TILE][TILE + 1];

    const int tx  = threadIdx.x;
    const int ty  = threadIdx.y;
    const int col = blockIdx.x * TILE + tx;
    const int row = blockIdx.y * TILE + ty;

    double sum = 0.0;
    for (int kt = 0; kt < N; kt += TILE) {
        const int kcol = kt + tx;
        As[ty][tx] = (row < rows && kcol < N) ? A[row * N + kcol] : 0.0;
        Bs[ty][tx] = ((kt + ty) < N && col < N) ? B[(kt + ty) * N + col] : 0.0;
        __syncthreads();
#pragma unroll
        for (int k = 0; k < TILE; ++k) {
            sum += As[ty][k] * Bs[k][tx];
        }
        __syncthreads();
    }
    if (row < rows && col < N) {
        C[row * N + col] = sum;
    }
}

// Simple validation: compute a few elements directly and compare.
// The 25 check points are independent, so they run in parallel; the (rare)
// failure report is serialised through the critical section.
bool validateResult(const std::vector<double>& A, const std::vector<double>& B,
                    const std::vector<double>& C, const size_t N) {
    constexpr size_t checkPoints[] = {0, 1, 2, 3, 4};

    bool ok = true;
#pragma omp parallel for collapse(2) schedule(static)
    for (size_t pi = 0; pi < 5; ++pi) {
        for (size_t pj = 0; pj < 5; ++pj) {
            const size_t i = checkPoints[pi] % N;
            const size_t j = checkPoints[pj] % N;

            double expected = 0.0;
            for (size_t k = 0; k < N; ++k) {
                expected += A[i * N + k] * B[k * N + j];
            }

            const double actual    = C[i * N + j];
            const double relError  = std::abs((actual - expected) / (expected + 1e-10));

            if (relError > 1e-6) {
#pragma omp critical
                {
                    printf("Validation failed at (%zu, %zu): expected %.10f, got %.10f (error: %.10e)\n",
                           i, j, expected, actual, relError);
                    ok = false;
                }
            }
        }
    }
    return ok;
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
    // ---- MPI initialisation (unconditional) -------------------------------
    MPI_Init(&argc, &argv);
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    const bool isRoot = (rank == 0);

    size_t N            = 512;
    bool   validate     = false;
    bool   printResults = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            N = static_cast<size_t>(atoi(argv[++i]));
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            printResults = true;
        } else if (strcmp(argv[i], "-h") == 0) {
            if (isRoot) printUsage(argv[0]);
            MPI_Finalize();
            return 0;
        } else {
            if (isRoot) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 1;
        }
    }
    if (N == 0) {
        if (isRoot) printf("Matrix size must be positive\n");
        MPI_Finalize();
        return 1;
    }

    if (isRoot) {
        printf("Matrix Multiplication Benchmark\n");
        printf("Matrix size: %zu x %zu\n", N, N);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("MPI ranks: %d, OpenMP threads: %d\n", size, omp_get_max_threads());
    }

    // ---- Row-block distribution: rank r owns rows [rowStart, rowEnd) -----
    const size_t chunk    = (N + static_cast<size_t>(size) - 1) / static_cast<size_t>(size);
    const size_t rowStart = std::min(N, chunk * static_cast<size_t>(rank));
    const size_t rowEnd   = std::min(N, rowStart + chunk);
    const size_t rows     = rowEnd - rowStart;
    const size_t nNZ      = rows * N;   // elements in this rank's A/C slab
    const size_t nFull    = N * N;      // elements in a full matrix

    // Per-rank MPI_Scatterv/Gatherv bookkeeping (element counts).
    std::vector<int> sendCounts(size), recvCounts(size);
    std::vector<int> displacements(size);
    for (int r = 0; r < size; ++r) {
        const size_t rs = std::min(N, chunk * static_cast<size_t>(r));
        const size_t re = std::min(N, rs + chunk);
        recvCounts[r]     = static_cast<int>((re - rs) * N);
        displacements[r]  = static_cast<int>(rs * N);
        sendCounts[r]     = recvCounts[r];
    }

    // ---- Matrices ---------------------------------------------------------
    // Rank 0 builds the full A and B with OpenMP, then distributes them.
    // Every rank holds a pinned copy of B and its pinned slab of A.
    std::vector<double> A_full, B_full;
    if (isRoot) {
        A_full.resize(nFull);
        B_full.resize(nFull);
        printf("Initializing matrices...\n");
        initMatrix(A_full, N);
        initMatrix(B_full, N);
    }

    double* A_local = nullptr;  // pinned, rows*N
    double* B_local = nullptr;  // pinned, N*N
    double* C_local = nullptr;  // pinned, rows*N
    CUDA_CHECK(cudaHostAlloc(&A_local, std::max<size_t>(nNZ, 1) * sizeof(double),
                              cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&B_local, nFull * sizeof(double), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&C_local, std::max<size_t>(nNZ, 1) * sizeof(double),
                              cudaHostAllocDefault));

    if (isRoot) std::memcpy(B_local, B_full.data(), nFull * sizeof(double));
    MPI_Bcast(B_local, static_cast<int>(nFull), MPI_DOUBLE, 0, MPI_COMM_WORLD);

    MPI_Scatterv(isRoot ? A_full.data() : nullptr, sendCounts.data(), displacements.data(),
                 MPI_DOUBLE, A_local, recvCounts[rank], MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // ---- CUDA device selection: one device per rank, round-robin ---------
    int numDevices = 0;
    CUDA_CHECK(cudaGetDeviceCount(&numDevices));
    if (numDevices == 0) {
        fprintf(stderr, "Rank %d: no CUDA device available\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    const int device = rank % numDevices;
    CUDA_CHECK(cudaSetDevice(device));

    double* dA = nullptr;
    double* dB = nullptr;
    double* dC = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, std::max<size_t>(nNZ, 1) * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dB, nFull * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dC, std::max<size_t>(nNZ, 1) * sizeof(double)));

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    // ---- Timed compute: H2D + kernel + D2H on this rank's GPU ------------
    if (isRoot) printf("Computing matrix multiplication...\n");
    // Untimed warm-up launch of the real kernel: forces CUDA module loading /
    // context initialisation so it is not charged to the timed region.
    if (rows > 0) {
        const dim3 block(TILE, TILE);
        const int warmRows = static_cast<int>(std::min<size_t>(rows, TILE));
        matmulKernel<<<1, block, 0, stream>>>(dA, dB, dC, static_cast<int>(N), warmRows);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    MPI_Barrier(MPI_COMM_WORLD);
    const double tStart = MPI_Wtime();

    if (rows > 0) {
        CUDA_CHECK(cudaMemcpyAsync(dA, A_local, nNZ * sizeof(double),
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(dB, B_local, nFull * sizeof(double),
                                   cudaMemcpyHostToDevice, stream));

        const dim3 block(TILE, TILE);
        const dim3 grid(static_cast<unsigned>((N + TILE - 1) / TILE),
                        static_cast<unsigned>((rows + TILE - 1) / TILE));
        const int Ni    = static_cast<int>(N);
        const int rowsi = static_cast<int>(rows);
        matmulKernel<<<grid, block, 0, stream>>>(dA, dB, dC, Ni, rowsi);
        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaMemcpyAsync(C_local, dC, nNZ * sizeof(double),
                                   cudaMemcpyDeviceToHost, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const double tEnd = MPI_Wtime();

    // Global span: earliest start to latest finish across ranks.
    double globalStart = 0.0, globalEnd = 0.0;
    MPI_Reduce(&tStart, &globalStart, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(&tEnd,   &globalEnd,   1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (isRoot) {
        const double seconds = std::max(globalEnd - globalStart, 1e-12);
        printf("Computation time: %ld ms\n", static_cast<long>(seconds * 1000.0));
        double gflops = (2.0 * (double)N * (double)N * (double)N) / seconds / 1e9;
        printf("Performance: %.3f GFLOPS\n", gflops);
    }

    // ---- Gather C slabs back to rank 0 for reporting/validation ----------
    std::vector<double> C_full;
    if (isRoot) C_full.assign(nFull, 0.0);
    MPI_Gatherv(C_local, recvCounts[rank], MPI_DOUBLE,
                isRoot ? C_full.data() : nullptr, recvCounts.data(), displacements.data(),
                MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (printResults && isRoot) {
        print_results(C_full, "MatrixC");
    }

    int exitCode = 0;
    if (validate && isRoot) {
        printf("Validating result...\n");
        const bool valid = validateResult(A_full, B_full, C_full, N);
        printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
        exitCode = valid ? 0 : 1;
    }
    MPI_Bcast(&exitCode, 1, MPI_INT, 0, MPI_COMM_WORLD);

    // ---- Cleanup ----------------------------------------------------------
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));
    CUDA_CHECK(cudaFreeHost(A_local));
    CUDA_CHECK(cudaFreeHost(B_local));
    CUDA_CHECK(cudaFreeHost(C_local));

    MPI_Finalize();
    return exitCode;
}
