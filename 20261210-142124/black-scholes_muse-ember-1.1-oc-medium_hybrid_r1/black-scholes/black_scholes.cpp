// Hybrid MPI + OpenMP + CUDA Black-Scholes benchmark.
//
// Parallelization strategy (used unconditionally, no serial fallback):
//   * MPI: the option set is split into contiguous, balanced chunks, one
//     per rank.  Results are gathered back to rank 0 only when they are
//     needed there (-r output / -v validation), via MPI_Gatherv.
//   * CUDA: each rank owns one GPU of its node (local rank within the
//     shared-memory communicator, modulo the per-node device count) and
//     prices its chunk with a double-precision kernel over structure-of-
//     arrays data.  Work is processed in blocks on two ping-pong streams
//     so host-to-device transfers, kernels and device-to-host transfers
//     of successive blocks overlap, and device memory use stays bounded
//     regardless of the total problem size.
//   * OpenMP: host-side option generation of every rank (written directly
//     into the pinned structure-of-arrays buffers consumed by the GPU) is
//     parallelized across the cores assigned to that rank.
//
// The arithmetic, option generation and validation semantics are exactly
// those of the original serial code.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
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
#ifndef M_1_SQRTPI
#define M_1_SQRTPI 0.564189583547756286948
#endif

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

// Standard normal cumulative distribution function
inline double cumulativeNormal(const double x) noexcept {
    return 0.5 * (1.0 + std::erf(x * M_SQRT1_2));
}

// Standard normal probability density function (kept from the original code)
inline double normalPDF(const double x) noexcept {
    return M_1_SQRTPI * M_SQRT1_2 * exp(-0.5 * x * x);
}
// Black-Scholes formula for European options (original host version)
double blackScholes(const OptionInput& option) noexcept {
    const double S = option.spot;
    const double K = option.strike;
    const double r = option.r;
    const double q = option.q;
    const double T = option.t;
    const double sigma = option.vol;

    if (T <= 0.0 || sigma <= 0.0) {
        return 0.0;
    }

    const double d1 = (log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / (sigma * sqrt(T));
    const double d2 = d1 - sigma * sqrt(T);

    const double Nd1 = cumulativeNormal(d1);
    const double Nd2 = cumulativeNormal(d2);
    const double discount = exp(-r * T);

    double price;
    if (option.type == CALL) {
        price = S * exp(-q * T) * Nd1 - K * discount * Nd2;
    } else { // PUT
        price = K * discount * cumulativeNormal(-d2) - S * exp(-q * T) * cumulativeNormal(-d1);
    }

    return price;
}

// ---------------------------------------------------------------------------
// CUDA kernel: same formula, in double precision, over SoA arrays so that
// consecutive threads read consecutive addresses (coalesced loads).
// ---------------------------------------------------------------------------
__device__ __forceinline__ double cumNormalDevice(const double x) noexcept {
    return 0.5 * (1.0 + erf(x * M_SQRT1_2));
}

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
    const double qq = q[i];
    const double rr = r[i];
    const double T = t[i];
    const double sigma = vol[i];

    if (T <= 0.0 || sigma <= 0.0) {
        out[i] = 0.0;
        return;
    }

    const double volSqrtT = sigma * sqrt(T);
    const double d1 = (log(S / K) + (rr - qq + 0.5 * sigma * sigma) * T) / volSqrtT;
    const double d2 = d1 - volSqrtT;

    const double Nd1 = cumNormalDevice(d1);
    const double Nd2 = cumNormalDevice(d2);
    const double discount = exp(-rr * T);
    const double spotDisc = S * exp(-qq * T);

    // cumulativeNormal(-x) == 1 - cumulativeNormal(x) (erf is odd).
    if (type[i] == CALL) {
        out[i] = spotDisc * Nd1 - K * discount * Nd2;
    } else { // PUT
        out[i] = K * discount * (1.0 - Nd2) - spotDisc * (1.0 - Nd1);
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

// Generate a larger set of options by scaling the test set
void generateOptions(std::vector<OptionInput>& options, const size_t numOptions) {
    constexpr auto testOptions = getTestOptions();
    options.resize(numOptions);

    for (size_t i = 0; i < numOptions; ++i) {
        // Cycle through test options and vary parameters slightly
        const OptionInput& base = testOptions[i % testOptions.size()];
        options[i] = base;

        // Add some variation for larger datasets
        const double factor = 1.0 + 0.1 * (i / static_cast<double>(testOptions.size()));
        options[i].spot *= factor;
        options[i].strike *= factor;
    }
}

// Generate this rank's contiguous slice [globalStart, globalStart+count) of
// the option stream defined by generateOptions(), writing directly into
// pinned structure-of-arrays buffers (no intermediate AoS copy to pack).
// OpenMP-parallel: the elements are independent given their global index.
void generateLocalOptionsSoA(double* spot, double* strike, double* q, double* r,
                             double* t, double* vol, int* type,
                             const size_t globalStart, const size_t count) {
    constexpr auto testOptions = getTestOptions();

#pragma omp parallel for schedule(static)
    for (long long li = 0; li < static_cast<long long>(count); ++li) {
        const size_t i = globalStart + static_cast<size_t>(li);
        const OptionInput& base = testOptions[i % testOptions.size()];
        const double factor = 1.0 + 0.1 * (static_cast<double>(i) /
                                           static_cast<double>(testOptions.size()));
        const size_t idx = static_cast<size_t>(li);
        spot[idx] = base.spot * factor;
        strike[idx] = base.strike * factor;
        q[idx] = base.q;
        r[idx] = base.r;
        t[idx] = base.t;
        vol[idx] = base.vol;
        type[idx] = base.type;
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
        const double error = std::fabs(computed - expected);
        const double relError = error / (std::fabs(expected) + 1e-10);

        printf("  Option %d: computed=%.4f, expected=%.4f, rel_error=%.4e\n",
               i, computed, expected, relError);

        // Relaxed validation - just check values are positive and reasonable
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

#define CUDA_CHECK(expr)                                                          \
    do {                                                                          \
        cudaError_t _err = (expr);                                                \
        if (_err != cudaSuccess) {                                                \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #expr, __FILE__, \
                         __LINE__, cudaGetErrorString(_err));                    \
            std::fflush(stderr);                                                 \
            MPI_Abort(MPI_COMM_WORLD, 1);                                         \
        }                                                                         \
    } while (0)

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, worldSize = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &worldSize);
    const bool isRoot = (rank == 0);

    size_t numOptions = 10000;
    bool validate = false;
    bool printResults = false;

    // Parse command line arguments (identical on every rank)
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            numOptions = static_cast<size_t>(atoll(argv[++i]));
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

    // Balanced contiguous partition of the option stream across MPI ranks.
    const size_t chunkBase = numOptions / static_cast<size_t>(worldSize);
    const size_t chunkRem = numOptions % static_cast<size_t>(worldSize);
    const size_t globalStart =
        static_cast<size_t>(rank) * chunkBase + std::min(static_cast<size_t>(rank), chunkRem);
    const size_t localCount = chunkBase + (static_cast<size_t>(rank) < chunkRem ? 1 : 0);

    // OpenMP threads for this rank: all cores of the node divided fairly
    // among the ranks sharing the node (never more than OpenMP allows).
    {
        MPI_Comm shmComm = MPI_COMM_NULL;
        MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &shmComm);
        int shmSize = 1;
        if (shmComm != MPI_COMM_NULL) {
            MPI_Comm_size(shmComm, &shmSize);
            MPI_Comm_free(&shmComm);
        }
        unsigned cores = std::thread::hardware_concurrency();
        int want = omp_get_max_threads();
        if (cores > 0 && shmSize > 0) {
            int perRank = static_cast<int>((cores + shmSize - 1) / shmSize);
            want = std::min(want, std::max(perRank, 1));
        }
        if (want >= 1) omp_set_num_threads(want);
    }

    if (isRoot) {
        printf("Black-Scholes Option Pricing Benchmark\n");
        printf("Number of options: %zu\n", numOptions);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        fflush(stdout);
    }

    // ---- Select this rank's GPU -------------------------------------------
    int deviceCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    if (deviceCount <= 0) {
        std::fprintf(stderr, "No CUDA devices available\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    int localRank = 0;
    {
        MPI_Comm shmComm = MPI_COMM_NULL;
        MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &shmComm);
        if (shmComm != MPI_COMM_NULL) {
            MPI_Comm_rank(shmComm, &localRank);
            MPI_Comm_free(&shmComm);
        }
    }
    const int device = localRank % deviceCount;
    CUDA_CHECK(cudaSetDevice(device));
    // Streaming access pattern: favour L1 over shared memory.
    CUDA_CHECK(cudaDeviceSetCacheConfig(cudaFuncCachePreferL1));

    // ---- Allocate pinned host SoA buffers ----------------------------------
    const size_t nLocal = localCount;
    double *hSpot = nullptr, *hStrike = nullptr, *hQ = nullptr, *hR = nullptr,
           *hT = nullptr, *hVol = nullptr, *hResults = nullptr;
    int* hType = nullptr;
    auto allocPinned = [&](void** p, size_t bytes) {
        if (bytes > 0) CUDA_CHECK(cudaHostAlloc(p, bytes, cudaHostAllocDefault));
    };
    allocPinned(reinterpret_cast<void**>(&hSpot), nLocal * sizeof(double));
    allocPinned(reinterpret_cast<void**>(&hStrike), nLocal * sizeof(double));
    allocPinned(reinterpret_cast<void**>(&hQ), nLocal * sizeof(double));
    allocPinned(reinterpret_cast<void**>(&hR), nLocal * sizeof(double));
    allocPinned(reinterpret_cast<void**>(&hT), nLocal * sizeof(double));
    allocPinned(reinterpret_cast<void**>(&hVol), nLocal * sizeof(double));
    allocPinned(reinterpret_cast<void**>(&hType), nLocal * sizeof(int));
    allocPinned(reinterpret_cast<void**>(&hResults), nLocal * sizeof(double));

    // ---- Generate this rank's options directly into the pinned buffers ----
    // (OpenMP-parallel across this rank's host threads.)
    generateLocalOptionsSoA(hSpot, hStrike, hQ, hR, hT, hVol, hType,
                            globalStart, nLocal);

    if (isRoot) {
        printf("Pricing options...\n");
        fflush(stdout);
    }

    // ---- Price this rank's chunk on its GPU -------------------------------
    // Two ping-pong device buffers / streams: while block b+1 is copied in
    // and computed on one stream, block b's results are copied out on the
    // other.  Block size bounds device memory for arbitrarily large n.
    constexpr size_t kBlockElems = size_t{1} << 20;  // 1M options per block
    const size_t blockElems = std::min(std::max(nLocal, size_t{1}), kBlockElems);

    struct DevBufs {
        double *spot, *strike, *q, *r, *t, *vol, *out;
        int* type;
        cudaStream_t stream;
    };
    DevBufs bufs[2] = {};
    for (int b = 0; b < 2; ++b) {
        CUDA_CHECK(cudaMalloc(&bufs[b].spot, blockElems * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&bufs[b].strike, blockElems * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&bufs[b].q, blockElems * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&bufs[b].r, blockElems * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&bufs[b].t, blockElems * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&bufs[b].vol, blockElems * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&bufs[b].out, blockElems * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&bufs[b].type, blockElems * sizeof(int)));
        CUDA_CHECK(cudaStreamCreateWithFlags(&bufs[b].stream, cudaStreamNonBlocking));
    }

    // Warm up (module load / first-launch costs) outside the timed region.
    blackScholesKernel<<<1, 1, 0, bufs[0].stream>>>(
        bufs[0].spot, bufs[0].strike, bufs[0].q, bufs[0].r, bufs[0].t,
        bufs[0].vol, bufs[0].type, bufs[0].out, 1);
    CUDA_CHECK(cudaStreamSynchronize(bufs[0].stream));

    MPI_Barrier(MPI_COMM_WORLD);
    const auto start = std::chrono::high_resolution_clock::now();

    const int threads = 256;
    for (size_t base = 0; base < nLocal; base += blockElems) {
        const size_t cnt = std::min(blockElems, nLocal - base);
        const int n = static_cast<int>(cnt);
        DevBufs& buf = bufs[(base / blockElems) % 2];
        const size_t bytesD = cnt * sizeof(double);
        const size_t bytesI = cnt * sizeof(int);
        // Same-stream ordering guarantees buf reuse is safe for block b-2.
        CUDA_CHECK(cudaMemcpyAsync(buf.spot, hSpot + base, bytesD, cudaMemcpyHostToDevice, buf.stream));
        CUDA_CHECK(cudaMemcpyAsync(buf.strike, hStrike + base, bytesD, cudaMemcpyHostToDevice, buf.stream));
        CUDA_CHECK(cudaMemcpyAsync(buf.q, hQ + base, bytesD, cudaMemcpyHostToDevice, buf.stream));
        CUDA_CHECK(cudaMemcpyAsync(buf.r, hR + base, bytesD, cudaMemcpyHostToDevice, buf.stream));
        CUDA_CHECK(cudaMemcpyAsync(buf.t, hT + base, bytesD, cudaMemcpyHostToDevice, buf.stream));
        CUDA_CHECK(cudaMemcpyAsync(buf.vol, hVol + base, bytesD, cudaMemcpyHostToDevice, buf.stream));
        CUDA_CHECK(cudaMemcpyAsync(buf.type, hType + base, bytesI, cudaMemcpyHostToDevice, buf.stream));
        blackScholesKernel<<<(n + threads - 1) / threads, threads, 0, buf.stream>>>(
            buf.spot, buf.strike, buf.q, buf.r, buf.t, buf.vol, buf.type, buf.out, n);
        CUDA_CHECK(cudaMemcpyAsync(hResults + base, buf.out, bytesD, cudaMemcpyDeviceToHost, buf.stream));
    }
    for (int b = 0; b < 2; ++b) CUDA_CHECK(cudaStreamSynchronize(bufs[b].stream));

    const auto end = std::chrono::high_resolution_clock::now();
    const auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    const double localDurationMs = duration.count() / 1000.0;
    double maxDurationMs = 0.0;
    MPI_Reduce(&localDurationMs, &maxDurationMs, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    // ---- Gather full results on rank 0 when they are printed/validated ----
    std::vector<double> allResults;
    if ((printResults || validate) && worldSize > 1) {
        std::vector<int> counts(worldSize), displs(worldSize);
        for (int r = 0; r < worldSize; ++r) {
            size_t c = chunkBase + (static_cast<size_t>(r) < chunkRem ? 1 : 0);
            counts[r] = static_cast<int>(c);
            displs[r] = (r == 0) ? 0 : displs[r - 1] + counts[r - 1];
        }
        if (isRoot) allResults.resize(numOptions);
        MPI_Gatherv(hResults, static_cast<int>(nLocal), MPI_DOUBLE,
                    isRoot ? allResults.data() : nullptr, counts.data(), displs.data(),
                    MPI_DOUBLE, 0, MPI_COMM_WORLD);
    } else if (isRoot) {
        if (nLocal > 0) allResults.assign(hResults, hResults + nLocal);
    }

    if (isRoot) {
        const double secs = std::max(maxDurationMs / 1000.0, 1e-9);
        printf("Computation time: %.3f ms\n", maxDurationMs);
        printf("Options per second: %.0f\n", static_cast<double>(numOptions) / secs);
        fflush(stdout);
    }

    int exitCode = 0;
    if (isRoot) {
        // Print results for external validation
        if (printResults) {
            print_results(allResults, "OptionPrices");
        }

        // Validation against the first options (same checks as the original)
        if (validate) {
            printf("Validating results...\n");
            std::vector<OptionInput> firstOptions;
            generateOptions(firstOptions, std::min(numOptions, size_t{10}));
            const bool valid = validateResults(firstOptions, allResults);
            if (valid) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
                exitCode = 1;
            }
        }
        fflush(stdout);
    }

    // ---- Cleanup -----------------------------------------------------------
    for (int b = 0; b < 2; ++b) {
        cudaFree(bufs[b].spot); cudaFree(bufs[b].strike); cudaFree(bufs[b].q);
        cudaFree(bufs[b].r); cudaFree(bufs[b].t); cudaFree(bufs[b].vol);
        cudaFree(bufs[b].out); cudaFree(bufs[b].type);
        cudaStreamDestroy(bufs[b].stream);
    }
    if (hSpot) cudaFreeHost(hSpot);
    if (hStrike) cudaFreeHost(hStrike);
    if (hQ) cudaFreeHost(hQ);
    if (hR) cudaFreeHost(hR);
    if (hT) cudaFreeHost(hT);
    if (hVol) cudaFreeHost(hVol);
    if (hType) cudaFreeHost(hType);
    if (hResults) cudaFreeHost(hResults);

    MPI_Finalize();
    return exitCode;
}
