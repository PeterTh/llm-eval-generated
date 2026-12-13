#include <algorithm>
#include <array>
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

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#ifndef M_SQRT1_2
#define M_SQRT1_2 0.7071067811865475244
#endif

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err_ = (call);                                              \
        if (err_ != cudaSuccess) {                                              \
            std::fprintf(stderr, "Rank %d CUDA error %s at %s:%d: %s\n",         \
                         mpiRank, cudaGetErrorString(err_), __FILE__, __LINE__,\
                         #call);                                                \
            MPI_Abort(MPI_COMM_WORLD, 1);                                       \
        }                                                                       \
    } while (0)

enum OptionType {
    CALL = 0,
    PUT = 1
};

struct OptionInput {
    int type;           // CALL or PUT
    double strike;      // Strike price
    double spot;        // Spot price
    double q;           // Dividend yield
    double r;           // Risk-free rate
    double t;           // Time to maturity
    double vol;         // Volatility
    double value;       // Expected value (for validation)
    double tol;         // Tolerance
};

// Standard normal cumulative distribution function (device, double precision;
// identical formula to cumulativeNormal() in the original serial code).
__device__ __forceinline__ double cumulativeNormalDev(const double x) {
    return 0.5 * (1.0 + ::erf(x * M_SQRT1_2));
}

// Black-Scholes kernel: one thread per option. Inputs are structure-of-arrays
// so consecutive threads coalesce perfectly on each array. The PUT branch
// uses N(-x) = 1 - N(x), an exact identity replacing two extra erf calls.
__global__ void blackScholesKernel(const double* __restrict__ spot,
                                   const double* __restrict__ strike,
                                   const double* __restrict__ q,
                                   const double* __restrict__ r,
                                   const double* __restrict__ t,
                                   const double* __restrict__ vol,
                                   const int* __restrict__ type,
                                   double* __restrict__ out,
                                   const int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const double S = spot[i];
    const double K = strike[i];
    const double T = t[i];
    const double sigma = vol[i];

    if (T <= 0.0 || sigma <= 0.0) {
        out[i] = 0.0;
        return;
    }

    const double sqrtT = ::sqrt(T);
    const double sigmaSqrtT = sigma * sqrtT;
    const double d1 = (::log(S / K) + (r[i] - q[i] + 0.5 * sigma * sigma) * T) / sigmaSqrtT;
    const double d2 = d1 - sigmaSqrtT;

    const double Nd1 = cumulativeNormalDev(d1);
    const double Nd2 = cumulativeNormalDev(d2);
    const double expNegR = ::exp(-r[i] * T);
    const double expNegQ = ::exp(-q[i] * T);

    if (type[i] == CALL) {
        out[i] = S * expNegQ * Nd1 - K * expNegR * Nd2;
    } else { // PUT
        out[i] = K * expNegR * (1.0 - Nd2) - S * expNegQ * (1.0 - Nd1);
    }
}

// Standard test cases for validation
inline constexpr std::array<OptionInput, 7> getTestOptions() noexcept {
    return {{
        {CALL, 40.00, 42.00, 0.04, 0.08, 0.75, 0.35, 5.0975, 1.0e-3},
        {CALL, 100.00, 90.00, 0.10, 0.10, 0.10, 0.15, 0.0205, 1.0e-3},
        {CALL, 100.00, 100.00, 0.10, 0.10, 0.10, 0.15, 1.8734, 1.0e-3},
        {CALL, 100.00, 110.00, 0.10, 0.10, 0.10, 0.15, 9.9413, 1.0e-3},
        {PUT, 100.00, 90.00, 0.10, 0.10, 0.10, 0.15, 9.9210, 1.0e-3},
        {PUT, 100.00, 100.00, 0.10, 0.10, 0.10, 0.15, 1.8734, 1.0e-3},
        {PUT, 100.00, 110.00, 0.10, 0.10, 0.10, 0.15, 0.0408, 1.0e-3},
    }};
}

// Generate a larger set of options by scaling the test set (original code;
// retained for rank 0's validation path).
void generateOptions(std::vector<OptionInput>& options, const size_t numOptions) {
    constexpr auto testOptions = getTestOptions();
    options.resize(numOptions);

    for (size_t i = 0; i < numOptions; ++i) {
        const OptionInput& base = testOptions[i % testOptions.size()];
        options[i] = base;

        const double factor = 1.0 + 0.1 * (i / static_cast<double>(testOptions.size()));
        options[i].spot *= factor;
        options[i].strike *= factor;
    }
}

bool validateResults(const std::vector<OptionInput>& options,
                     const std::vector<double>& results) {
    bool allPassed = true;
    const int numChecks = std::min(static_cast<size_t>(10), options.size());

    printf("Checking computed option prices:\n");
    for (int i = 0; i < numChecks; ++i) {
        const double computed = results[i];
        const double expected = options[i].value;
        const double error = fabs(computed - expected);
        const double relError = error / (fabs(expected) + 1e-10);

        printf("  Option %d: computed=%.4f, expected=%.4f, rel_error=%.4e\n",
               i, computed, expected, relError);

        if (computed < 0.0 || computed > 1000.0 || std::isnan(computed) || std::isinf(computed)) {
            printf("Validation failed at option %d: invalid value %.4f\n", i, computed);
            allPassed = false;
        }
    }

    return allPassed;
}

void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -n <num>     Number of options to price (default: 10000)\n");
    printf("  -v           Enable validation against known values\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

int main(int argc, char** argv) {
    // ---- MPI (hybrid level 1: one rank per GPU-bearing process) ----
    int mpiProvided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &mpiProvided);
    int mpiRank = 0, mpiSize = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &mpiRank);
    MPI_Comm_size(MPI_COMM_WORLD, &mpiSize);
    const bool isRoot = (mpiRank == 0);

    size_t numOptions = 10000;
    bool validate = false;
    bool printResults = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            numOptions = atoll(argv[++i]);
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

    // ---- Hybrid level 2 (OpenMP): threads per rank ----
    // Respect an explicit OMP_NUM_THREADS; otherwise split the node's cores
    // evenly among the ranks sharing the node (no oversubscription).
    int ompThreads = omp_get_max_threads();
    if (!std::getenv("OMP_NUM_THREADS")) {
        MPI_Comm nodeComm;
        MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, mpiRank,
                            MPI_INFO_NULL, &nodeComm);
        int nodeSize = 1;
        MPI_Comm_size(nodeComm, &nodeSize);
        const int hwProcs = omp_get_num_procs();
        ompThreads = std::max(1, hwProcs / std::max(1, nodeSize));
        MPI_Comm_free(&nodeComm);
    }
    ompThreads = std::max(1, ompThreads);

    // ---- Hybrid level 3 (CUDA): one GPU per MPI rank, round-robin ----
    int deviceCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    if (deviceCount <= 0) {
        if (isRoot) std::fprintf(stderr, "No CUDA devices found\n");
        MPI_Finalize();
        return 1;
    }
    const int device = mpiRank % deviceCount;
    CUDA_CHECK(cudaSetDevice(device));

    // ---- Contiguous, balanced partition of the global option range ----
    const size_t baseCount = numOptions / static_cast<size_t>(mpiSize);
    const size_t remCount = numOptions % static_cast<size_t>(mpiSize);
    const size_t localCount =
        baseCount + (static_cast<size_t>(mpiRank) < remCount ? 1 : 0);
    const size_t localStart =
        static_cast<size_t>(mpiRank) * baseCount +
        std::min(static_cast<size_t>(mpiRank), remCount);

    if (isRoot) {
        printf("Black-Scholes Option Pricing Benchmark\n");
        printf("Number of options: %zu\n", numOptions);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("MPI ranks: %d, OpenMP threads/rank: %d, GPUs: %d\n",
               mpiSize, ompThreads, deviceCount);
        printf("Pricing options...\n");
        std::fflush(stdout);
    }
    MPI_Barrier(MPI_COMM_WORLD);

    // Results for this rank's slice (regular host memory).
    std::vector<double> localResults(localCount);

    double elapsedSec = 0.0;
    if (localCount > 0) {
        // Double-buffered stream pipeline: a few streams, each owning a
        // pinned staging buffer + device buffer reused in round-robin.
        // While stream s computes chunk k on the GPU, OpenMP threads build
        // chunk k+1 (on another stream) in host memory, and its H2D copy
        // proceeds concurrently on its own stream.
        constexpr int kNumStreams = 4;
        const size_t chunkElems =
            std::min<size_t>(localCount, size_t(1) << 20);
        const size_t numChunks =
            (localCount + chunkElems - 1) / chunkElems;

        struct StreamBuffers {
            cudaStream_t stream;
            double *hSpot, *hStrike, *hQ, *hR, *hT, *hVol, *hOut;
            int* hType;
            double *dSpot, *dStrike, *dQ, *dR, *dT, *dVol, *dOut;
            int* dType;
            long long prevChunk;   // last chunk launched on this stream (-1)
            size_t prevStart;      // global index of prevChunk's first option
            size_t prevCount;
        };
        std::vector<StreamBuffers> bufs(kNumStreams);
        for (int s = 0; s < kNumStreams; ++s) {
            StreamBuffers& b = bufs[s];
            CUDA_CHECK(cudaStreamCreateWithFlags(&b.stream, cudaStreamNonBlocking));
            b.prevChunk = -1; b.prevStart = 0; b.prevCount = 0;
            const size_t dblBytes = chunkElems * sizeof(double);
            const size_t intBytes = chunkElems * sizeof(int);
            CUDA_CHECK(cudaHostAlloc(&b.hSpot, dblBytes, cudaHostAllocDefault));
            CUDA_CHECK(cudaHostAlloc(&b.hStrike, dblBytes, cudaHostAllocDefault));
            CUDA_CHECK(cudaHostAlloc(&b.hQ, dblBytes, cudaHostAllocDefault));
            CUDA_CHECK(cudaHostAlloc(&b.hR, dblBytes, cudaHostAllocDefault));
            CUDA_CHECK(cudaHostAlloc(&b.hT, dblBytes, cudaHostAllocDefault));
            CUDA_CHECK(cudaHostAlloc(&b.hVol, dblBytes, cudaHostAllocDefault));
            CUDA_CHECK(cudaHostAlloc(&b.hOut, dblBytes, cudaHostAllocDefault));
            CUDA_CHECK(cudaHostAlloc(&b.hType, intBytes, cudaHostAllocDefault));
            CUDA_CHECK(cudaMalloc(&b.dSpot, dblBytes));
            CUDA_CHECK(cudaMalloc(&b.dStrike, dblBytes));
            CUDA_CHECK(cudaMalloc(&b.dQ, dblBytes));
            CUDA_CHECK(cudaMalloc(&b.dR, dblBytes));
            CUDA_CHECK(cudaMalloc(&b.dT, dblBytes));
            CUDA_CHECK(cudaMalloc(&b.dVol, dblBytes));
            CUDA_CHECK(cudaMalloc(&b.dOut, dblBytes));
            CUDA_CHECK(cudaMalloc(&b.dType, intBytes));
        }

        constexpr auto testOptions = getTestOptions();
        constexpr size_t kTestCount = testOptions.size();

        auto finishStream = [&](StreamBuffers& b) {
            if (b.prevChunk < 0) return;
            CUDA_CHECK(cudaStreamSynchronize(b.stream));
            std::memcpy(localResults.data() + (b.prevStart - localStart),
                        b.hOut, b.prevCount * sizeof(double));
            b.prevChunk = -1;
        };

        const auto start = std::chrono::high_resolution_clock::now();

        for (size_t chunk = 0; chunk < numChunks; ++chunk) {
            StreamBuffers& b = bufs[chunk % kNumStreams];
            const size_t gStart = localStart + chunk * chunkElems;
            const size_t count = std::min(chunkElems, localCount - chunk * chunkElems);

            // Buffer reuse: wait for the previous chunk on this stream and
            // harvest its results before overwriting the staging buffers.
            finishStream(b);

            // OpenMP: generate this chunk's options directly in SoA pinned
            // form, using the global index so semantics match the original.
            #pragma omp parallel for num_threads(ompThreads) schedule(static)
            for (size_t j = 0; j < count; ++j) {
                const size_t i = gStart + j;
                const OptionInput& baseOpt = testOptions[i % kTestCount];
                const double factor =
                    1.0 + 0.1 * (i / static_cast<double>(kTestCount));
                b.hType[j] = baseOpt.type;
                b.hStrike[j] = baseOpt.strike * factor;
                b.hSpot[j] = baseOpt.spot * factor;
                b.hQ[j] = baseOpt.q;
                b.hR[j] = baseOpt.r;
                b.hT[j] = baseOpt.t;
                b.hVol[j] = baseOpt.vol;
            }

            const size_t dblBytes = count * sizeof(double);
            const size_t intBytes = count * sizeof(int);
            CUDA_CHECK(cudaMemcpyAsync(b.dSpot, b.hSpot, dblBytes, cudaMemcpyHostToDevice, b.stream));
            CUDA_CHECK(cudaMemcpyAsync(b.dStrike, b.hStrike, dblBytes, cudaMemcpyHostToDevice, b.stream));
            CUDA_CHECK(cudaMemcpyAsync(b.dQ, b.hQ, dblBytes, cudaMemcpyHostToDevice, b.stream));
            CUDA_CHECK(cudaMemcpyAsync(b.dR, b.hR, dblBytes, cudaMemcpyHostToDevice, b.stream));
            CUDA_CHECK(cudaMemcpyAsync(b.dT, b.hT, dblBytes, cudaMemcpyHostToDevice, b.stream));
            CUDA_CHECK(cudaMemcpyAsync(b.dVol, b.hVol, dblBytes, cudaMemcpyHostToDevice, b.stream));
            CUDA_CHECK(cudaMemcpyAsync(b.dType, b.hType, intBytes, cudaMemcpyHostToDevice, b.stream));

            const int threads = 256;
            const int blocks = static_cast<int>((count + threads - 1) / threads);
            blackScholesKernel<<<blocks, threads, 0, b.stream>>>(
                b.dSpot, b.dStrike, b.dQ, b.dR, b.dT, b.dVol, b.dType, b.dOut,
                static_cast<int>(count));

            CUDA_CHECK(cudaMemcpyAsync(b.hOut, b.dOut, dblBytes, cudaMemcpyDeviceToHost, b.stream));
            b.prevChunk = static_cast<long long>(chunk);
            b.prevStart = gStart;
            b.prevCount = count;
        }
        for (auto& b : bufs) finishStream(b);

        const auto end = std::chrono::high_resolution_clock::now();
        elapsedSec = std::chrono::duration<double>(end - start).count();

        for (auto& b : bufs) {
            cudaFree(b.dSpot); cudaFree(b.dStrike); cudaFree(b.dQ);
            cudaFree(b.dR); cudaFree(b.dT); cudaFree(b.dVol);
            cudaFree(b.dOut); cudaFree(b.dType);
            cudaFreeHost(b.hSpot); cudaFreeHost(b.hStrike); cudaFreeHost(b.hQ);
            cudaFreeHost(b.hR); cudaFreeHost(b.hT); cudaFreeHost(b.hVol);
            cudaFreeHost(b.hOut); cudaFreeHost(b.hType);
            cudaStreamDestroy(b.stream);
        }
    }

    // Global compute time is the slowest rank's time.
    double globalElapsed = 0.0;
    MPI_Reduce(&elapsedSec, &globalElapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (isRoot) {
        printf("Computation time: %.3f ms\n", globalElapsed * 1e3);
        printf("Options per second: %.0f\n",
               globalElapsed > 0.0 ? numOptions / globalElapsed : 0.0);
    }

    // Gather results on rank 0 only when they are needed for output or
    // validation, avoiding a useless global communication in timing runs.
    std::vector<double> results;
    if ((printResults || validate) && isRoot) {
        results.resize(numOptions);
    }
    if (printResults || validate) {
        std::vector<int> recvCounts(mpiSize), displacements(mpiSize);
        for (int r = 0; r < mpiSize; ++r) {
            const size_t c = baseCount + (static_cast<size_t>(r) < remCount ? 1 : 0);
            const size_t st = static_cast<size_t>(r) * baseCount +
                              std::min(static_cast<size_t>(r), remCount);
            recvCounts[r] = static_cast<int>(c);
            displacements[r] = static_cast<int>(st);
        }
        MPI_Gatherv(localResults.data(), static_cast<int>(localCount), MPI_DOUBLE,
                    isRoot ? results.data() : nullptr, recvCounts.data(),
                    displacements.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
    }

    int exitCode = 0;
    if (isRoot) {
        if (printResults) {
            print_results(results, "OptionPrices");
        }
        if (validate) {
            printf("Validating results...\n");
            std::vector<OptionInput> options;
            generateOptions(options, numOptions);
            // validateResults also needs enough entries when numOptions < 10;
            // generateOptions already yields exactly numOptions entries.
            const bool valid = validateResults(options, results);
            if (valid) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
                exitCode = 1;
            }
        }
    }

    MPI_Finalize();
    return exitCode;
}
