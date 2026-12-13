// Hybrid MPI + OpenMP + CUDA dense matrix multiplication (double precision).
//
// Parallelization strategy (accelerator cluster):
//  * MPI: one rank per GPU. Rows of A/C are block-distributed over ranks
//    (uneven blocks handled with Gatherv). The initializer is a pure
//    function of (i,j), so each rank materializes exactly the data it owns
//    locally (its A strip and a full replica of B) with the identical
//    values the serial code would produce - standard owner-computes
//    generation in distributed BLAS, avoiding redundant O(N^2) broadcasts
//    and scatters. Only the finished C strips move over MPI (gather).
//  * OpenMP: host-side parallelism inside each rank - parallel matrix
//    initialization on the root, and an OpenMP parallel-for that issues
//    per-chunk asynchronous H2D copies, kernel launches and D2H copies on
//    independent CUDA streams so copies and compute overlap. Threads per
//    rank are sized from the node-local MPI size so ranks on a node do
//    not oversubscribe the node's cores.
//  * CUDA: one GPU per rank (node-local rank -> device id). A register-
//    blocked, shared-memory tiled FP64 kernel. Each thread owns a 4x4
//    micro-tile and accumulates k in ascending order, preserving the
//    sequential summation order of the original code per output element.
//    Pinned host buffers enable truly asynchronous transfers.
//
// Semantics are identical to the serial code: same deterministic inputs,
// same C = A*B in double precision, same -n/-v/-r/-h interface and output.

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

void initMatrix(std::vector<double>& mat, const size_t N) {
#pragma omp parallel for collapse(2) schedule(static)
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            mat[i * N + j] = getPseudoRndValue(N, i, j);
        }
    }
}

// Initialize rows [rowStart, rowStart+rows) of a matrix into a raw buffer
// (used for this rank's pinned A strip / replicated B). Identical values
// to initMatrix for those rows.
void initMatrixRows(double* mat, const size_t N, const size_t rowStart, const size_t rows) {
#pragma omp parallel for schedule(static)
    for (size_t li = 0; li < rows; ++li) {
        const size_t i = rowStart + li;
        for (size_t j = 0; j < N; ++j) {
            mat[li * N + j] = getPseudoRndValue(N, i, j);
        }
    }
}

// ---------------------------------------------------------------------------
// CUDA kernel: register-blocked (4x4 per thread), shared-memory tiled DGEMM.
// Block tile 64x64, K-tile 16, 256 threads (16x16). Loads are coalesced,
// shared tiles are zero-padded at edges, accumulators persist over the
// whole K range in ascending order (no split-K, no reassociation).
// ---------------------------------------------------------------------------
namespace {
constexpr int TILE_M = 64;
constexpr int TILE_N = 64;
constexpr int TILE_K = 16;
constexpr int TM = 4;
constexpr int TN = 4;
constexpr int THREADS_X = TILE_N / TN;  // 16
constexpr int THREADS_Y = TILE_M / TM;  // 16
constexpr int PAD = 4;

__global__ void __launch_bounds__(THREADS_X * THREADS_Y)
    matmulKernel(const double* __restrict__ A, const double* __restrict__ B,
                 double* __restrict__ C, const int N, const int localRows) {
    __shared__ double As[TILE_M][TILE_K + PAD];
    __shared__ double Bs[TILE_K][TILE_N + PAD];

    const int tid = threadIdx.y * THREADS_X + threadIdx.x;
    const int blockRow = blockIdx.y * TILE_M;
    const int blockCol = blockIdx.x * TILE_N;
    const int threadRow = threadIdx.y * TM;
    const int threadCol = threadIdx.x * TN;

    double acc[TM][TN] = {};

    for (int kTile = 0; kTile < N; kTile += TILE_K) {
        // Load A tile (TILE_M x TILE_K): 1024 elems / 256 threads = 4 each.
#pragma unroll
        for (int idx = tid; idx < TILE_M * TILE_K; idx += THREADS_X * THREADS_Y) {
            const int r = idx / TILE_K;
            const int c = idx % TILE_K;
            const int gr = blockRow + r;
            const int gk = kTile + c;
            As[r][c] = (gr < localRows && gk < N)
                           ? A[static_cast<size_t>(gr) * N + gk]
                           : 0.0;
        }
        // Load B tile (TILE_K x TILE_N): 1024 elems / 256 threads = 4 each.
#pragma unroll
        for (int idx = tid; idx < TILE_K * TILE_N; idx += THREADS_X * THREADS_Y) {
            const int r = idx / TILE_N;
            const int c = idx % TILE_N;
            const int gk = kTile + r;
            const int gc = blockCol + c;
            Bs[r][c] = (gk < N && gc < N)
                           ? B[static_cast<size_t>(gk) * N + gc]
                           : 0.0;
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < TILE_K; ++kk) {
            double aReg[TM];
            double bReg[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) aReg[i] = As[threadRow + i][kk];
#pragma unroll
            for (int j = 0; j < TN; ++j) bReg[j] = Bs[kk][threadCol + j];
#pragma unroll
            for (int i = 0; i < TM; ++i) {
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    acc[i][j] += aReg[i] * bReg[j];
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int gr = blockRow + threadRow + i;
        if (gr >= localRows) continue;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int gc = blockCol + threadCol + j;
            if (gc < N) {
                C[static_cast<size_t>(gr) * N + gc] = acc[i][j];
            }
        }
    }
}

inline void cudaCheck(cudaError_t err, const char* what, int rank) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "rank %d: CUDA error at %s: %s\n", rank, what,
                     cudaGetErrorString(err));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}
}  // namespace

// Simple validation: compute a single element and compare (root rank only)
bool validateResult(const std::vector<double>& A, const std::vector<double>& B,
                    const std::vector<double>& C, const size_t N) {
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
            const double relError = std::abs((actual - expected) / (expected + 1e-10));

            if (relError > 1e-6) {
                printf("Validation failed at (%zu, %zu): expected %.10f, got %.10f (error: %.10e)\n",
                       i, j, expected, actual, relError);
                return false;
            }
        }
    }

    return true;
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
    // ---- MPI: one rank per GPU -------------------------------------------
    int mpiThreadSupport = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &mpiThreadSupport);
    int worldSize = 1, rank = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &worldSize);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    const bool isRoot = (rank == 0);

    // Node-local communicator: ranks sharing a node (and its GPUs/cores).
    MPI_Comm localComm = MPI_COMM_NULL;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &localComm);
    int localSize = 1, localRank = 0;
    MPI_Comm_size(localComm, &localSize);
    MPI_Comm_rank(localComm, &localRank);

    // OpenMP threads per rank: share this node's cores among its ranks.
    // An explicit OMP_NUM_THREADS from the launcher is respected.
    if (std::getenv("OMP_NUM_THREADS") == nullptr) {
        const int procs = omp_get_num_procs();
        int perRank = procs / (localSize > 0 ? localSize : 1);
        if (perRank < 1) perRank = 1;
        omp_set_num_threads(perRank);
    }

    // ---- Parse command line (identical on all ranks, then broadcast) -----
    size_t N = 512;
    int validate = 0;
    int printResults = 0;
    int showHelp = 0;
    int badOption = 0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            N = static_cast<size_t>(std::atoi(argv[++i]));
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = 1;
        } else if (strcmp(argv[i], "-r") == 0) {
            printResults = 1;
        } else if (strcmp(argv[i], "-h") == 0) {
            showHelp = 1;
        } else {
            badOption = 1;
        }
    }
    if (badOption) {
        if (isRoot) {
            for (int i = 1; i < argc; ++i) {
                if (strcmp(argv[i], "-n") != 0 && strcmp(argv[i], "-v") != 0 &&
                    strcmp(argv[i], "-r") != 0 && strcmp(argv[i], "-h") != 0) {
                    // report the first unknown token that is not -n's value is
                    // unnecessary detail; original printed it, keep behaviour
                    // simple and deterministic:
                    printf("Unknown option: %s\n", argv[i]);
                    break;
                }
            }
            printUsage(argv[0]);
        }
        MPI_Comm_free(&localComm);
        MPI_Finalize();
        return 1;
    }
    if (showHelp) {
        if (isRoot) printUsage(argv[0]);
        MPI_Comm_free(&localComm);
        MPI_Finalize();
        return 0;
    }
    // Keep every rank's view identical even under a heterogeneous launch.
    MPI_Bcast(&N, 1, MPI_UNSIGNED_LONG, 0, MPI_COMM_WORLD);
    MPI_Bcast(&validate, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&printResults, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (N == 0) N = 512;

    // ---- Uneven row-block partition over MPI ranks ------------------------
    const size_t baseRows = N / static_cast<size_t>(worldSize);
    const size_t remRows = N % static_cast<size_t>(worldSize);
    const size_t localRows = baseRows + (static_cast<size_t>(rank) < remRows ? 1 : 0);
    const size_t rowStart = static_cast<size_t>(rank) * baseRows +
                            std::min(static_cast<size_t>(rank), remRows);

    std::vector<int> recvCounts(worldSize), displs(worldSize);
    for (int r = 0; r < worldSize; ++r) {
        recvCounts[r] = static_cast<int>((baseRows + (static_cast<size_t>(r) < remRows ? 1 : 0)) * N);
        displs[r] = static_cast<int>(static_cast<size_t>(r) * baseRows * N +
                                     std::min(static_cast<size_t>(r), remRows) * N);
    }

    // ---- CUDA: bind this rank to its node-local GPU -----------------------
    int deviceCount = 0;
    cudaCheck(cudaGetDeviceCount(&deviceCount), "cudaGetDeviceCount", rank);
    const int deviceId = (deviceCount > 0) ? (localRank % deviceCount) : 0;
    cudaCheck(cudaSetDevice(deviceId), "cudaSetDevice", rank);

    // ---- Host buffers ------------------------------------------------------
    // Root keeps full matrices (needed for validation / result printing).
    // Every rank keeps: pinned B (full), pinned A rows, pinned C rows.
    std::vector<double> A, B, C;
    if (isRoot) {
        A.assign(N * N, 0.0);
        B.assign(N * N, 0.0);
        C.assign(N * N, 0.0);
    }

    double* pinnedB = nullptr;
    double* pinnedA = nullptr;
    double* pinnedC = nullptr;
    cudaCheck(cudaHostAlloc(&pinnedB, N * N * sizeof(double), cudaHostAllocDefault), "cudaHostAlloc B", rank);
    cudaCheck(cudaHostAlloc(&pinnedA, std::max<size_t>(localRows * N, 1) * sizeof(double), cudaHostAllocDefault), "cudaHostAlloc A", rank);
    cudaCheck(cudaHostAlloc(&pinnedC, std::max<size_t>(localRows * N, 1) * sizeof(double), cudaHostAllocDefault), "cudaHostAlloc C", rank);

    // Device buffers sized for this rank's strip of A/C plus full B.
    double* dA = nullptr;
    double* dB = nullptr;
    double* dC = nullptr;
    cudaCheck(cudaMalloc(&dB, N * N * sizeof(double)), "cudaMalloc B", rank);
    cudaCheck(cudaMalloc(&dA, std::max<size_t>(localRows * N, 1) * sizeof(double)), "cudaMalloc A", rank);
    cudaCheck(cudaMalloc(&dC, std::max<size_t>(localRows * N, 1) * sizeof(double)), "cudaMalloc C", rank);

    // Warm up the CUDA context/module (outside the timed region) so first-
    // launch overhead is not charged to the computation.
    {
        const dim3 warmBlock(THREADS_X, THREADS_Y);
        matmulKernel<<<1, warmBlock>>>(dA, dB, dC, 1, 1);
        cudaCheck(cudaDeviceSynchronize(), "cudaDeviceSynchronize warmup", rank);
    }

    if (isRoot) {
        printf("Matrix Multiplication Benchmark\n");
        printf("Matrix size: %zu x %zu\n", N, N);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        fflush(stdout);
        printf("Initializing matrices...\n");
        fflush(stdout);
    }

    // Materialize this rank's data (OpenMP-parallel). The root additionally
    // keeps full A/B host copies for validation and result printing, and
    // stages its B replica and A strip into pinned memory. Other ranks
    // generate their B replica and A strip directly in pinned memory.
    if (isRoot) {
        initMatrix(A, N);
        initMatrix(B, N);
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < N * N; ++i) pinnedB[i] = B[i];
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < localRows * N; ++i) pinnedA[i] = A[rowStart * N + i];
    } else {
        initMatrixRows(pinnedB, N, 0, N);
        initMatrixRows(pinnedA, N, rowStart, localRows);
    }

    if (isRoot) {
        printf("Computing matrix multiplication...\n");
        fflush(stdout);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    const auto start = std::chrono::high_resolution_clock::now();

    // ---- CUDA compute -------------------------------------------------------
    // Row chunks (one per stream) are driven by an OpenMP parallel-for:
    // each host thread issues its chunk's async H2D (A), launches the tiled
    // kernel and the async D2H (C) on its own stream. The B upload runs on
    // a dedicated stream and is waited on via an event before any kernel.
    constexpr int maxStreams = 4;
    int numChunks = 1;
    if (localRows > 0) {
        const int byRows = static_cast<int>((localRows + TILE_M - 1) / TILE_M);
        numChunks = std::min(maxStreams, std::max(1, byRows));
    }
    cudaStream_t streams[maxStreams];
    for (int s = 0; s < maxStreams; ++s) {
        cudaCheck(cudaStreamCreateWithFlags(&streams[s], cudaStreamNonBlocking), "cudaStreamCreate", rank);
    }
    cudaEvent_t bReady;
    cudaCheck(cudaEventCreateWithFlags(&bReady, cudaEventDisableTiming), "cudaEventCreate", rank);

    cudaCheck(cudaMemcpyAsync(dB, pinnedB, N * N * sizeof(double),
                              cudaMemcpyHostToDevice, streams[0]),
              "cudaMemcpyAsync B", rank);
    cudaCheck(cudaEventRecord(bReady, streams[0]), "cudaEventRecord", rank);

    if (localRows > 0) {
#pragma omp parallel for schedule(static)
        for (int chunk = 0; chunk < numChunks; ++chunk) {
            // Each OpenMP thread binds to this rank's GPU before using CUDA.
            cudaSetDevice(deviceId);
            cudaStream_t stream = streams[chunk % maxStreams];
            const size_t chunkRowsTotal = localRows;
            const size_t rowsPerChunk = (chunkRowsTotal + static_cast<size_t>(numChunks) - 1) /
                                        static_cast<size_t>(numChunks);
            const size_t cRowStart = std::min(chunkRowsTotal,
                                              static_cast<size_t>(chunk) * rowsPerChunk);
            const size_t cRows = (cRowStart < chunkRowsTotal)
                                     ? std::min(rowsPerChunk, chunkRowsTotal - cRowStart)
                                     : 0;
            if (cRows == 0) continue;

            cudaStreamWaitEvent(stream, bReady, 0);
            cudaMemcpyAsync(dA + cRowStart * N, pinnedA + cRowStart * N,
                            cRows * N * sizeof(double), cudaMemcpyHostToDevice, stream);

            const dim3 block(THREADS_X, THREADS_Y);
            const dim3 grid(static_cast<unsigned>((N + TILE_N - 1) / TILE_N),
                            static_cast<unsigned>((cRows + TILE_M - 1) / TILE_M));
            matmulKernel<<<grid, block, 0, stream>>>(
                dA + cRowStart * N, dB, dC + cRowStart * N,
                static_cast<int>(N), static_cast<int>(cRows));

            cudaMemcpyAsync(pinnedC + cRowStart * N, dC + cRowStart * N,
                            cRows * N * sizeof(double), cudaMemcpyDeviceToHost, stream);
        }
    }
    cudaCheck(cudaDeviceSynchronize(), "cudaDeviceSynchronize", rank);
    for (int s = 0; s < maxStreams; ++s) cudaStreamDestroy(streams[s]);
    cudaEventDestroy(bReady);

    // ---- MPI gather of C strips back to the root ---------------------------
    MPI_Request reqC;
    MPI_Igatherv(pinnedC, static_cast<int>(localRows * N), MPI_DOUBLE,
                 isRoot ? C.data() : nullptr, recvCounts.data(), displs.data(),
                 MPI_DOUBLE, 0, MPI_COMM_WORLD, &reqC);
    MPI_Wait(&reqC, MPI_STATUS_IGNORE);

    const auto end = std::chrono::high_resolution_clock::now();
    const double localSeconds =
        std::chrono::duration_cast<std::chrono::duration<double>>(end - start).count();
    double globalSeconds = localSeconds;
    MPI_Reduce(&localSeconds, &globalSeconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    const long long durationMs =
        static_cast<long long>(std::llround(globalSeconds * 1000.0));
    if (isRoot) {
        printf("Computation time: %lld ms\n", durationMs);
        double gflops = (globalSeconds > 0.0)
                            ? (2.0 * static_cast<double>(N) * N * N) / globalSeconds / 1e9
                            : 0.0;
        printf("Performance: %.3f GFLOPS\n", gflops);
        fflush(stdout);
    }

    int exitCode = 0;
    if (printResults && isRoot) {
        print_results(C, "MatrixC");
    }

    if (validate && isRoot) {
        printf("Validating result...\n");
        const bool valid = validateResult(A, B, C, N);
        if (valid) {
            printf("Validation: PASSED\n");
            exitCode = 0;
        } else {
            printf("Validation: FAILED\n");
            exitCode = 1;
        }
    }
    // Every rank returns the same exit code.
    MPI_Bcast(&exitCode, 1, MPI_INT, 0, MPI_COMM_WORLD);

    (void)rowStart;
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
    cudaFreeHost(pinnedA);
    cudaFreeHost(pinnedB);
    cudaFreeHost(pinnedC);
    MPI_Comm_free(&localComm);
    MPI_Finalize();
    return exitCode;
}
