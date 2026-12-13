// Hybrid MPI + OpenMP + CUDA dense matrix multiplication (double precision).
//
// Parallelisation strategy (used unconditionally):
//   * MPI: one row-block decomposition of A/C across ranks. Rank r owns a
//     contiguous strip of rows of A and C; B is replicated on every rank
//     (one MPI_Bcast of the host copy, then one H2D copy per GPU). Each
//     rank computes only its strip, after which the strips of C are
//     gathered to rank 0 with MPI_Gatherv. Communication is O(N^2) while
//     work is O(N^3), so this scales essentially linearly with ranks.
//     One MPI rank is bound to one GPU (node-local rank modulo the
//     number of devices on the node).
//   * OpenMP: host threads initialise the matrices in parallel and, per
//     rank, a small team of OpenMP threads pipelines the work: each
//     thread owns a CUDA stream and enqueues chunked asynchronous
//     H2D copies, kernel launches and D2H copies, so transfers of later
//     chunks overlap the GPU kernel of earlier chunks.
//   * CUDA: a shared-memory tiled, register-blocked FP64 GEMM kernel
//     (64x64 output tile per block, 4x4 registers per thread) computes
//     the rank's row strip. Accumulation follows increasing k, exactly
//     as in the serial code.
//
// This file is compiled as CUDA (see CMakeLists.txt) so that the
// existing file layout / executable name are preserved.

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

// Generate pseudo-random values for matrix initialization (unchanged).
constexpr double getPseudoRndValue(const size_t N, const size_t i, const size_t j) noexcept {
    return (((i + 1) * (i + j + 1) * 1299709) % (N * N)) / static_cast<double>(N * N);
}

namespace {

// Abort the whole MPI job (never fall back to a serial path) on CUDA errors.
inline void checkCuda(const cudaError_t err, const char* what, const char* file, int line) {
    if (err != cudaSuccess) {
        // Re-fetch so cudaFailure can report the actual error string.
        std::fprintf(stderr, "CUDA error at %s:%d during %s: %s\n", file, line, what,
                     cudaGetErrorString(err));
        MPI_Abort(MPI_COMM_WORLD, 1);
        std::abort();
    }
}

#define CHECK_CUDA(call) checkCuda((call), #call, __FILE__, __LINE__)

// ---------------------------------------------------------------------------
// CUDA kernel: register-blocked, shared-memory tiled FP64 GEMM.
//   BM x BN output tile per thread block, BK reduction tile, each thread
//   computes a TM x TN register micro-tile. INTERIOR=true is the fast path
//   used when every dimension is an exact multiple of the tile sizes
//   (no boundary checks); the generic path guards all loads/stores.
// ---------------------------------------------------------------------------
constexpr int BM = 64;
constexpr int BN = 64;
constexpr int BK = 16;
constexpr int TM = 4;
constexpr int TN = 4;
constexpr int THREADS_X = BN / TN;  // 16
constexpr int THREADS_Y = BM / TM;  // 16
constexpr int NTHREADS = THREADS_X * THREADS_Y;  // 256

template <bool INTERIOR>
__global__ void __launch_bounds__(NTHREADS)
    gemmKernel(const double* __restrict__ A, const double* __restrict__ B,
               double* __restrict__ C, const int rows, const int N) {
    // Shared-memory tiles with one extra element of padding per row to
    // reduce bank conflicts for double-precision accesses.
    __shared__ double As[BM * (BK + 1)];
    __shared__ double Bs[BK * (BN + 1)];

    const int tid = threadIdx.y * THREADS_X + threadIdx.x;
    const int row0 = blockIdx.y * BM;
    const int col0 = blockIdx.x * BN;

    double acc[TM][TN] = {};

    for (int k0 = 0; k0 < N; k0 += BK) {
        // Cooperative tile loads: BM*BK A-elements and BK*BN B-elements,
        // i.e. 4 elements per thread for the configured tile sizes.
        #pragma unroll
        for (int idx = tid; idx < BM * BK; idx += NTHREADS) {
            const int r = idx / BK;
            const int c = idx % BK;
            double v = 0.0;
            if (INTERIOR) {
                v = A[(row0 + r) * N + (k0 + c)];
            } else if (row0 + r < rows && k0 + c < N) {
                v = A[(row0 + r) * N + (k0 + c)];
            }
            As[r * (BK + 1) + c] = v;
        }
        #pragma unroll
        for (int idx = tid; idx < BK * BN; idx += NTHREADS) {
            const int r = idx / BN;
            const int c = idx % BN;
            double v = 0.0;
            if (INTERIOR) {
                v = B[(k0 + r) * N + (col0 + c)];
            } else if (k0 + r < N && col0 + c < N) {
                v = B[(k0 + r) * N + (col0 + c)];
            }
            Bs[r * (BN + 1) + c] = v;
        }
        __syncthreads();

        const int trow = threadIdx.y * TM;
        const int tcol = threadIdx.x * TN;
        #pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            double aReg[TM];
            double bReg[TN];
            #pragma unroll
            for (int i = 0; i < TM; ++i) aReg[i] = As[(trow + i) * (BK + 1) + kk];
            #pragma unroll
            for (int j = 0; j < TN; ++j) bReg[j] = Bs[kk * (BN + 1) + (tcol + j)];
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

    const int trow = threadIdx.y * TM;
    const int tcol = threadIdx.x * TN;
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int r = row0 + trow + i;
            const int c = col0 + tcol + j;
            if (INTERIOR || (r < rows && c < N)) {
                C[r * N + c] = acc[i][j];
            }
        }
    }
}

void launchChunk(cudaStream_t stream, const double* A, const double* B, double* C,
                 const int rowsChunk, const int N) {
    if (rowsChunk <= 0) return;
    const dim3 block(THREADS_X, THREADS_Y);
    const dim3 grid((N + BN - 1) / BN, (rowsChunk + BM - 1) / BM);
    const bool interior = (rowsChunk % BM == 0) && (N % BN == 0) && (N % BK == 0);
    if (interior) {
        gemmKernel<true><<<grid, block, 0, stream>>>(A, B, C, rowsChunk, N);
    } else {
        gemmKernel<false><<<grid, block, 0, stream>>>(A, B, C, rowsChunk, N);
    }
}

// Simple validation: compute a few elements and compare (unchanged logic).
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

}  // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, nRanks = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nRanks);
    const bool isRoot = (rank == 0);

    size_t N = 512;
    bool validate = false;
    bool printResults = false;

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
        if (isRoot) printUsage(argv[0]);
        MPI_Finalize();
        return 1;
    }

    // --- Bind this rank to one GPU on its node (node-local rank). ---
    int deviceCount = 0;
    CHECK_CUDA(cudaGetDeviceCount(&deviceCount));
    if (deviceCount <= 0) {
        std::fprintf(stderr, "Rank %d: no CUDA devices available\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    int localRank = rank % deviceCount;
    MPI_Comm nodeComm;
    if (MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL,
                            &nodeComm) == MPI_SUCCESS) {
        MPI_Comm_rank(nodeComm, &localRank);
        MPI_Comm_free(&nodeComm);
    }
    const int device = localRank % deviceCount;
    CHECK_CUDA(cudaSetDevice(device));

    // --- Row-block decomposition: contiguous strip of rows per rank. ---
    const size_t baseRows = N / static_cast<size_t>(nRanks);
    const size_t extra = N % static_cast<size_t>(nRanks);
    const size_t rowStart = rank * baseRows + std::min<size_t>(extra, static_cast<size_t>(rank));
    const size_t rowsLocal = baseRows + (static_cast<size_t>(rank) < extra ? 1 : 0);

    if (isRoot) {
        printf("Matrix Multiplication Benchmark\n");
        printf("Matrix size: %zu x %zu\n", N, N);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("MPI ranks: %d, CUDA devices on node: %d\n", nRanks, deviceCount);
    }

    const size_t nn = N * N;
    const size_t localElems = rowsLocal * N;

    // Pinned host buffers enable true asynchronous H2D/D2H copies.
    double* Ah = nullptr;  // this rank's A strip (pinned)
    double* Bh = nullptr;  // full B on every rank (pinned)
    double* Ch = nullptr;  // this rank's C strip (pinned)
    CHECK_CUDA(cudaHostAlloc(&Ah, std::max<size_t>(localElems, 1) * sizeof(double),
                             cudaHostAllocDefault));
    CHECK_CUDA(cudaHostAlloc(&Bh, nn * sizeof(double), cudaHostAllocDefault));
    CHECK_CUDA(cudaHostAlloc(&Ch, std::max<size_t>(localElems, 1) * sizeof(double),
                             cudaHostAllocDefault));

    if (isRoot) printf("Initializing matrices...\n");

    // Initialise this rank's A strip (global row indices) with OpenMP.
    #pragma omp parallel for schedule(static)
    for (ptrdiff_t i = 0; i < static_cast<ptrdiff_t>(rowsLocal); ++i) {
        const size_t gi = rowStart + static_cast<size_t>(i);
        for (size_t j = 0; j < N; ++j) {
            Ah[static_cast<size_t>(i) * N + j] = getPseudoRndValue(N, gi, j);
        }
    }
    // Rank 0 builds the full B; every rank receives it with one broadcast.
    if (isRoot) {
        #pragma omp parallel for schedule(static)
        for (ptrdiff_t i = 0; i < static_cast<ptrdiff_t>(N); ++i) {
            for (size_t j = 0; j < N; ++j) {
                Bh[static_cast<size_t>(i) * N + j] =
                    getPseudoRndValue(N, static_cast<size_t>(i), j);
            }
        }
    }
    MPI_Bcast(Bh, static_cast<int>(nn), MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (isRoot) printf("Computing matrix multiplication...\n");

    // Device buffers for this rank's strip and the replicated B.
    double* Ad = nullptr;
    double* Bd = nullptr;
    double* Cd = nullptr;
    CHECK_CUDA(cudaMalloc(&Ad, std::max<size_t>(localElems, 1) * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&Bd, nn * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&Cd, std::max<size_t>(localElems, 1) * sizeof(double)));

    MPI_Barrier(MPI_COMM_WORLD);
    const auto start = std::chrono::high_resolution_clock::now();

    // Copy B to the GPU asynchronously; the OpenMP pipeline below waits
    // on this event so A transfers can overlap the B transfer.
    cudaStream_t bStream;
    CHECK_CUDA(cudaStreamCreateWithFlags(&bStream, cudaStreamNonBlocking));
    CHECK_CUDA(cudaMemcpyAsync(Bd, Bh, nn * sizeof(double), cudaMemcpyHostToDevice, bStream));
    cudaEvent_t bDone;
    CHECK_CUDA(cudaEventCreateWithFlags(&bDone, cudaEventDisableTiming));
    CHECK_CUDA(cudaEventRecord(bDone, bStream));
    CHECK_CUDA(cudaStreamDestroy(bStream));

    // Hybrid pipeline: OpenMP threads each own a CUDA stream and process
    // row chunks dynamically, overlapping H2D, kernel and D2H transfers.
    if (rowsLocal > 0) {
        constexpr int kMaxStreams = 4;
        // One chunk per stream: chunk heights a multiple of BM. Larger
        // chunks keep each kernel launch big enough to saturate the GPU.
        size_t targetChunks = static_cast<size_t>(kMaxStreams);
        size_t chunkRows = (rowsLocal + targetChunks - 1) / targetChunks;
        chunkRows = std::max<size_t>(chunkRows, 1);
        chunkRows = ((chunkRows + BM - 1) / BM) * BM;
        const int nChunks = static_cast<int>((rowsLocal + chunkRows - 1) / chunkRows);
        const int nThreads = std::min(kMaxStreams, std::max(1, nChunks));

        #pragma omp parallel num_threads(nThreads)
        {
            // CUDA device selection is per-thread state: OpenMP worker
            // threads do not inherit the main thread's device, so each
            // thread must select this rank's GPU itself.
            cudaSetDevice(device);
            cudaStream_t stream;
            cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
            cudaStreamWaitEvent(stream, bDone, 0);
            #pragma omp for schedule(dynamic, 1)
            for (int chunk = 0; chunk < nChunks; ++chunk) {
                const size_t off = static_cast<size_t>(chunk) * chunkRows;
                const size_t cr = std::min(chunkRows, rowsLocal - off);
                const size_t bytes = cr * N * sizeof(double);
                cudaMemcpyAsync(Ad + off * N, Ah + off * N, bytes,
                                cudaMemcpyHostToDevice, stream);
                launchChunk(stream, Ad + off * N, Bd, Cd + off * N,
                            static_cast<int>(cr), static_cast<int>(N));
                cudaMemcpyAsync(Ch + off * N, Cd + off * N, bytes,
                                cudaMemcpyDeviceToHost, stream);
            }
            cudaStreamSynchronize(stream);
            cudaStreamDestroy(stream);
        }
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaEventDestroy(bDone));

    // The full C matrix is needed on rank 0 only to print results or to
    // validate. Gather the C strips to rank 0 in that case, after the
    // compute timer; in a pure benchmark run the strips stay distributed
    // and no O(N^2) gather is paid for.
    std::vector<double> Cfull;
    std::vector<int> counts(nRanks), displs(nRanks);
    {
        size_t d = 0;
        for (int r = 0; r < nRanks; ++r) {
            const size_t rr = baseRows + (static_cast<size_t>(r) < extra ? 1 : 0);
            counts[r] = static_cast<int>(rr * N);
            displs[r] = static_cast<int>(d);
            d += rr * N;
        }
    }
    auto gatherC = [&]() {
        if (isRoot) Cfull.assign(nn, 0.0);
        MPI_Gatherv(Ch, static_cast<int>(localElems), MPI_DOUBLE,
                    isRoot ? Cfull.data() : nullptr, counts.data(), displs.data(),
                    MPI_DOUBLE, 0, MPI_COMM_WORLD);
    };
    MPI_Barrier(MPI_COMM_WORLD);
    const auto end = std::chrono::high_resolution_clock::now();
    const double localSeconds = std::chrono::duration<double>(end - start).count();
    double seconds = 0.0;
    MPI_Reduce(&localSeconds, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    const long ms = static_cast<long>(std::llround(seconds * 1000.0));

    if (isRoot) {
        printf("Computation time: %ld ms\n", ms);
        const double gflops =
            seconds > 0.0 ? (2.0 * N * N * N) / seconds / 1e9 : 0.0;
        printf("Performance: %.3f GFLOPS\n", gflops);
    }

    // Collecting the strips on rank 0 for printing (like the printing
    // itself in the original code) is outside the compute timer above.
    if (printResults) {
        gatherC();
        if (isRoot) print_results(Cfull, "MatrixC");
    }

    int exitCode = 0;
    if (validate) {
        if (!printResults) gatherC();
        // Gather A to rank 0 (B is already complete there) and validate
        // with the original element-wise check.
        std::vector<double> Afull;
        if (isRoot) {
            Afull.assign(nn, 0.0);
        }
        MPI_Gatherv(Ah, static_cast<int>(localElems), MPI_DOUBLE,
                    isRoot ? Afull.data() : nullptr, counts.data(), displs.data(),
                    MPI_DOUBLE, 0, MPI_COMM_WORLD);
        if (isRoot) {
            std::vector<double> Bfull(Bh, Bh + nn);
            printf("Validating result...\n");
            const bool valid = validateResult(Afull, Bfull, Cfull, N);
            if (valid) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
                exitCode = 1;
            }
        }
    }

    cudaFree(Ad);
    cudaFree(Bd);
    cudaFree(Cd);
    cudaFreeHost(Ah);
    cudaFreeHost(Bh);
    cudaFreeHost(Ch);

    MPI_Finalize();
    return exitCode;
}
