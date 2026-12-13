// Hybrid MPI + OpenMP + CUDA dense matrix multiplication (C = A * B, double).
//
// Parallelization strategy:
//   * MPI: 1-D balanced row-block decomposition.  Rank r owns a contiguous
//     strip of rows of A/C (sizes differ by at most one row).  Every rank
//     needs all of B, which it generates locally (no large broadcast on the
//     critical path); C strips are gathered to rank 0 with MPI_Gatherv.
//   * OpenMP: host-side initialization of A-strip / B is parallelized across
//     the cores assigned to this rank (cores-per-node / ranks-per-node, so
//     co-located ranks do not oversubscribe the node).  Host threads feed
//     the GPU asynchronously and perform the D2H staging of the result.
//   * CUDA: one GPU per MPI rank (chosen from the shared-memory local rank,
//     so ranks on a node land on distinct GPUs when available).  The strip
//     multiply C_strip = A_strip * B is a register-blocked, shared-memory
//     tiled DGEMM kernel (128x64 output tile per block, 8x4 register tile
//     per thread, BK=16) with an adaptive split-K dimension: K is split
//     enough to saturate the device (several blocks per SM) even for the
//     small row strips / small N typical of multi-rank runs, and a second
//     kernel reduces the partial products.  Split-K is reduced to 1 for
//     large problems where the plain tile grid already saturates the GPU.
//
// Everything is computed in double precision with FMA contraction, exactly
// as the original sequential code (values in [0,1), sums of N products).
// The program unconditionally runs this MPI/OpenMP/CUDA path: it requires
// a CUDA device per rank and has no serial fallback.

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>
#include <mpi.h>
#include <omp.h>

#include "../common/results_output.hpp"

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

#define CUDA_CHECK(expr)                                                       \
    do {                                                                       \
        cudaError_t _err = (expr);                                             \
        if (_err != cudaSuccess) {                                             \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__,           \
                         __LINE__, cudaGetErrorString(_err));                 \
            std::fflush(stderr);                                               \
            MPI_Abort(MPI_COMM_WORLD, 1);                                      \
        }                                                                      \
    } while (0)

// Generate pseudo-random values for matrix initialization (unchanged formula).
constexpr double getPseudoRndValue(const size_t N, const size_t i,
                                   const size_t j) noexcept {
    return (((i + 1) * (i + j + 1) * 1299709) % (N * N)) /
           static_cast<double>(N * N);
}

// Initialize all of B (generated redundantly, in parallel, on every rank).
void initMatrixB(std::vector<double> &mat, const size_t N, const int nThreads) {
    const long long NN = static_cast<long long>(N);
#pragma omp parallel for schedule(static) collapse(2) num_threads(nThreads)
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            mat[i * N + j] = getPseudoRndValue(static_cast<size_t>(NN), i, j);
        }
    }
}

// Initialize rows [row0, row0+rows) of A into strip (rows x N, row-major).
void initMatrixAStrip(std::vector<double> &strip, const size_t N,
                      const size_t row0, const size_t rows,
                      const int nThreads) {
    if (rows == 0) return;
#pragma omp parallel for schedule(static) collapse(2) num_threads(nThreads)
    for (size_t li = 0; li < rows; ++li) {
        for (size_t j = 0; j < N; ++j) {
            strip[li * N + j] = getPseudoRndValue(N, row0 + li, j);
        }
    }
}

// ---------------------------------------------------------------------------
// CUDA kernels
// ---------------------------------------------------------------------------

namespace {

constexpr int BM = 128;  // block tile rows
constexpr int BN = 64;   // block tile cols
constexpr int BK = 16;   // K tile
constexpr int TM = 8;    // per-thread rows
constexpr int TN = 4;    // per-thread cols
constexpr int THREAD_X = BN / TN;  // 16
constexpr int THREAD_Y = BM / TM;  // 16
constexpr int PAD = 4;             // shared-memory padding (doubles)

// C_partial[split] = A_strip(M x N) * B(N x N) for this split's K range.
// Output (partial) stride is N; rows are relative to the strip.
__global__ void __launch_bounds__(THREAD_X * THREAD_Y)
    gemmSplitK(const double *__restrict__ A, const double *__restrict__ B,
               double *__restrict__ partial, const int M, const int N,
               const int kBegin, const int kEnd, const int splitStride) {
    __shared__ double As[BM][BK + PAD];
    __shared__ double Bs[BK][BN + PAD];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * THREAD_X + tx;  // 0..255

    const int blockRow = blockIdx.y * BM;
    const int blockCol = blockIdx.x * BN;

    double acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0;

    for (int kTile = kBegin; kTile < kEnd; kTile += BK) {
        // Load A tile BM x BK (8 elems/thread), coalesced along k.
#pragma unroll
        for (int e = 0; e < BM * BK / (THREAD_X * THREAD_Y); ++e) {
            const int idx = tid + e * (THREAD_X * THREAD_Y);
            const int r = idx / BK;
            const int c = idx % BK;
            const int gr = blockRow + r;
            const int gk = kTile + c;
            As[r][c] = (gr < M && gk < N) ? A[static_cast<size_t>(gr) * N + gk]
                                          : 0.0;
        }
        // Load B tile BK x BN (4 elems/thread), coalesced along columns.
#pragma unroll
        for (int e = 0; e < BK * BN / (THREAD_X * THREAD_Y); ++e) {
            const int idx = tid + e * (THREAD_X * THREAD_Y);
            const int r = idx / BN;
            const int c = idx % BN;
            const int gk = kTile + r;
            const int gc = blockCol + c;
            Bs[r][c] =
                (gk < N && gc < N) ? B[static_cast<size_t>(gk) * N + gc] : 0.0;
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            double av[TM];
            double bv[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) av[i] = As[ty * TM + i][kk];
#pragma unroll
            for (int j = 0; j < TN; ++j) bv[j] = Bs[kk][tx * TN + j];
#pragma unroll
            for (int i = 0; i < TM; ++i) {
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    acc[i][j] = fma(av[i], bv[j], acc[i][j]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int gr = blockRow + ty * TM + i;
        if (gr >= M) continue;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int gc = blockCol + tx * TN + j;
            if (gc < N) {
                partial[static_cast<size_t>(splitStride) +
                        static_cast<size_t>(gr) * N + gc] = acc[i][j];
            }
        }
    }
}

// Sum the split-K partials into C_strip (M x N).
__global__ void reducePartials(const double *__restrict__ partial,
                               double *__restrict__ C, const int M,
                               const int N, const int splits) {
    const size_t total = static_cast<size_t>(M) * N;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const size_t plane = total;
    for (size_t i = idx; i < total; i += stride) {
        double s = partial[i];
        for (int sp = 1; sp < splits; ++sp) s += partial[sp * plane + i];
        C[i] = s;
    }
}

}  // namespace

// Run C_strip = A_strip * B on the current device; transfers included.
void gpuMultiplyStrip(const std::vector<double> &Astrip,
                      const std::vector<double> &B,
                      std::vector<double> &Cstrip, const size_t M,
                      const size_t N) {
    if (M == 0 || N == 0) return;
    const int Mi = static_cast<int>(M);
    const int Ni = static_cast<int>(N);

    // --- choose split-K so the grid saturates the device -------------------
    int numSM = 1;
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSM, cudaDevAttrMultiProcessorCount,
                                      dev));

    const int tilesM = (Mi + BM - 1) / BM;
    const int tilesN = (Ni + BN - 1) / BN;
    const long long baseBlocks = 1LL * tilesM * tilesN;
    const long long targetBlocks = 4LL * numSM;
    long long splitsLL = (targetBlocks + baseBlocks - 1) / baseBlocks;
    if (splitsLL < 1) splitsLL = 1;
    if (splitsLL > 16) splitsLL = 16;
    // Keep each K chunk reasonably long and the partial buffer bounded.
    while (splitsLL > 1 && (Ni + splitsLL - 1) / splitsLL < 4 * BK) --splitsLL;
    const size_t partialBytes =
        static_cast<size_t>(splitsLL) * M * N * sizeof(double);
    while (splitsLL > 1 && partialBytes > (512ull << 20)) --splitsLL;
    const int splits = static_cast<int>(splitsLL);

    // --- device buffers ------------------------------------------------------
    double *dA = nullptr, *dB = nullptr, *dP = nullptr;
    const size_t aBytes = M * N * sizeof(double);
    const size_t bBytes = N * N * sizeof(double);
    CUDA_CHECK(cudaMalloc(&dA, aBytes));
    CUDA_CHECK(cudaMalloc(&dB, bBytes));
    CUDA_CHECK(cudaMalloc(&dP, partialBytes));

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamDefault));

    CUDA_CHECK(cudaMemcpyAsync(dA, Astrip.data(), aBytes,
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(dB, B.data(), bBytes, cudaMemcpyHostToDevice,
                               stream));

    const dim3 block(THREAD_X, THREAD_Y);
    const dim3 grid(tilesN, tilesM);
    const int splitStride = Mi * Ni;
    for (int sp = 0; sp < splits; ++sp) {
        const int kBegin = sp * BK *
                           ((Ni + splits * BK - 1) / (splits * BK));
        int kEnd = (sp + 1) * BK * ((Ni + splits * BK - 1) / (splits * BK));
        if (kEnd > Ni) kEnd = Ni;
        if (sp == splits - 1) kEnd = Ni;
        if (kBegin >= kEnd) {
            // Zero this (empty-range) partial plane.
            if (splits > 1)
                CUDA_CHECK(cudaMemsetAsync(dP + static_cast<size_t>(sp) * splitStride,
                                           0, static_cast<size_t>(splitStride) * sizeof(double),
                                           stream));
            continue;
        }
        double *out = dP + static_cast<size_t>(sp) * splitStride;
        gemmSplitK<<<grid, block, 0, stream>>>(dA, dB, out, Mi, Ni, kBegin,
                                               kEnd, 0);
        CUDA_CHECK(cudaGetLastError());
    }

    if (splits > 1) {
        const int rthreads = 256;
        const size_t total = M * N;
        const int rblocks =
            static_cast<int>((total + rthreads - 1) / rthreads);
        // Cap grid size; kernel strides over the output.
        const int capped = rblocks > 65535 ? 65535 : rblocks;
        reducePartials<<<capped, rthreads, 0, stream>>>(dP, dA /*reuse*/, Mi,
                                                        Ni, splits);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(Cstrip.data(), dA, aBytes,
                                   cudaMemcpyDeviceToHost, stream));
    } else {
        CUDA_CHECK(cudaMemcpyAsync(Cstrip.data(), dP, aBytes,
                                   cudaMemcpyDeviceToHost, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dP));
}

// ---------------------------------------------------------------------------
// Validation (unchanged semantics: spot-check a 5x5 sub-block on rank 0)
// ---------------------------------------------------------------------------

bool validateResult(const std::vector<double> &A, const std::vector<double> &B,
                    const std::vector<double> &C, const size_t N) {
    constexpr size_t checkPoints[] = {0, 1, 2, 3, 4};

    for (size_t pi = 0; pi < 5; ++pi) {
        for (size_t pj = 0; pj < 5; ++pj) {
            const size_t i = checkPoints[pi] % N;
            const size_t j = checkPoints[pj] % N;

            double expected = 0.0;
            for (size_t k = 0; k < N; ++k) {
                expected += A[i * N + k] * B[k * N + j];
            }

            const double actual = C[i * N + j];
            const double relError =
                std::abs((actual - expected) / (expected + 1e-10));

            if (relError > 1e-6) {
                printf("Validation failed at (%zu, %zu): expected %.10f, got "
                       "%.10f (error: %.10e)\n",
                       i, j, expected, actual, relError);
                return false;
            }
        }
    }
    return true;
}

void printUsage(const char *progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -n <num>     Matrix size N (computes NxN * NxN) (default: 512)\n");
    printf("  -v           Enable validation\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

int main(int argc, char **argv) {
    // MPI first: every rank participates regardless of how it was launched
    // (mpirun or direct singleton run).
    int mpiThreadLevel = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &mpiThreadLevel);

    int rank = 0, world = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world);
    const bool isRoot = (rank == 0);

    // ---- CUDA device per rank: local rank within the node ------------------
    MPI_Comm nodeComm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL,
                        &nodeComm);
    int localRank = 0, localWorld = 1;
    if (nodeComm != MPI_COMM_NULL) {
        MPI_Comm_rank(nodeComm, &localRank);
        MPI_Comm_size(nodeComm, &localWorld);
    }
    int deviceCount = 0;
    cudaError_t derr = cudaGetDeviceCount(&deviceCount);
    if (derr != cudaSuccess || deviceCount <= 0) {
        if (isRoot)
            std::fprintf(stderr,
                         "Error: no CUDA device available (required for this "
                         "hybrid MPI/OpenMP/CUDA build)\n");
        MPI_Finalize();
        return 1;
    }
    const int device = localRank % deviceCount;
    CUDA_CHECK(cudaSetDevice(device));

    // ---- OpenMP threads for this rank --------------------------------------
    const int coresPerNode = omp_get_num_procs();
    int ompThreads = coresPerNode / (localWorld > 0 ? localWorld : 1);
    if (ompThreads < 1) ompThreads = 1;
    if (world == 1) ompThreads = coresPerNode;

    // ---- arguments ----------------------------------------------------------
    size_t N = 512;
    bool validate = false;
    bool printResults = false;
    int argError = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            N = static_cast<size_t>(atoi(argv[++i]));
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            printResults = true;
        } else if (strcmp(argv[i], "-h") == 0) {
            if (isRoot) printUsage(argv[0]);
            if (nodeComm != MPI_COMM_NULL) MPI_Comm_free(&nodeComm);
            MPI_Finalize();
            return 0;
        } else {
            if (isRoot) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            argError = 1;
            break;
        }
    }
    if (argError) {
        if (nodeComm != MPI_COMM_NULL) MPI_Comm_free(&nodeComm);
        MPI_Finalize();
        return 1;
    }

    if (isRoot) {
        printf("Matrix Multiplication Benchmark\n");
        printf("Matrix size: %zu x %zu\n", N, N);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        fflush(stdout);
    }

    if (N == 0) {
        if (isRoot) {
            printf("Computation time: 0 ms\nPerformance: 0.000 GFLOPS\n");
        }
        if (nodeComm != MPI_COMM_NULL) MPI_Comm_free(&nodeComm);
        MPI_Finalize();
        return 0;
    }

    // ---- balanced row-block decomposition -----------------------------------
    const size_t base = N / static_cast<size_t>(world);
    const size_t rem = N % static_cast<size_t>(world);
    const size_t rows = base + (static_cast<size_t>(rank) < rem ? 1 : 0);
    const size_t rowStart =
        static_cast<size_t>(rank) * base +
        (static_cast<size_t>(rank) < rem ? static_cast<size_t>(rank) : rem);

    if (isRoot) printf("Initializing matrices...\n");
    fflush(stdout);

    std::vector<double> Astrip(rows * N);
    std::vector<double> B(N * N);
    std::vector<double> Cstrip(rows * N);

    initMatrixAStrip(Astrip, N, rowStart, rows, ompThreads);
    initMatrixB(B, N, ompThreads);

    // Warm up the device (context / module load) before timing.
    if (rows > 0) {
        double *warm = nullptr;
        CUDA_CHECK(cudaMalloc(&warm, sizeof(double)));
        reducePartials<<<1, 1>>>(warm, warm, 1, 1, 1);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaFree(warm));
    }

    // ---- timed compute: H2D + GPU kernel(s) + D2H ---------------------------
    if (isRoot) printf("Computing matrix multiplication...\n");
    fflush(stdout);
    MPI_Barrier(MPI_COMM_WORLD);
    const double t0 = MPI_Wtime();

    gpuMultiplyStrip(Astrip, B, Cstrip, rows, N);

    const double t1 = MPI_Wtime();
    const double localSeconds = t1 - t0;
    double seconds = 0.0;
    MPI_Reduce(&localSeconds, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0,
               MPI_COMM_WORLD);

    // ---- gather C strips to rank 0 ------------------------------------------
    std::vector<double> C;
    std::vector<int> recvcounts(world), displs(world);
    for (int r = 0; r < world; ++r) {
        const size_t rr = base + (static_cast<size_t>(r) < rem ? 1 : 0);
        recvcounts[r] = static_cast<int>(rr * N);
        displs[r] = (r == 0) ? 0 : displs[r - 1] + recvcounts[r - 1];
    }
    if (isRoot) C.assign(N * N, 0.0);
    MPI_Gatherv(Cstrip.data(), static_cast<int>(rows * N), MPI_DOUBLE,
                isRoot ? C.data() : nullptr, recvcounts.data(), displs.data(),
                MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (isRoot) {
        const long ms = static_cast<long>(seconds * 1000.0);
        printf("Computation time: %ld ms\n", ms);
        const double gflops =
            seconds > 0.0 ? (2.0 * N * N * N) / seconds / 1e9 : 0.0;
        printf("Performance: %.3f GFLOPS\n", gflops);
        fflush(stdout);
    }

    // ---- results / validation on rank 0 --------------------------------------
    int exitCode = 0;
    if (isRoot && printResults) {
        print_results(C, "MatrixC");
    }
    if (validate) {
        bool ok = true;
        if (isRoot) {
            printf("Validating result...\n");
            std::vector<double> Afull(N * N);
            initMatrixB(Afull, N, ompThreads);  // same generator as A rows
            ok = validateResult(Afull, B, C, N);
        }
        int okInt = ok ? 1 : 0;
        MPI_Bcast(&okInt, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (isRoot) printf("Validation: %s\n", okInt ? "PASSED" : "FAILED");
        exitCode = okInt ? 0 : 1;
    }

    if (nodeComm != MPI_COMM_NULL) MPI_Comm_free(&nodeComm);
    MPI_Finalize();
    return exitCode;
}
