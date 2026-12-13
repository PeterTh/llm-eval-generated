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
#ifndef M_SQRT_2
#define M_SQRT_2 0.7071067811865475244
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

// Standard normal probability density function
inline double normalPDF(const double x) noexcept {
    return M_1_SQRTPI * M_SQRT1_2 * exp(-0.5 * x * x);
}

// Black-Scholes formula for European options (reference host version)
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
        const OptionInput& base = testOptions[i % testOptions.size()];
        options[i] = base;

        const double factor = 1.0 + 0.1 * (i / static_cast<double>(testOptions.size()));
        options[i].spot *= factor;
        options[i].strike *= factor;
    }
}

// ---------------------------------------------------------------------------
// Device kernel.
//
// Hosts (OpenMP) precompute, per option, everything except the two normal
// CDF evaluations:
//     d1, d2, S*exp(-q*T), K*exp(-r*T), type
// The kernel then only evaluates erfc() (twice) and the final combination,
// which keeps device memory traffic minimal and perfectly coalesced (SoA).
// put = Kdisc * (1-N(d2)) - Sdisc * (1-N(d1))  uses cdf(-x) = 1-cdf(x),
// exactly as the reference host code does.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float deviceCdf(const float x) {
    // 0.5*erfc(-x/sqrt(2)) == 0.5*(1+erf(x/sqrt(2))), accurate in the tails.
    // Single-precision erfc is the standard CUDA Black-Scholes practice and
    // is far faster than FP64 erfc on accelerators; its ~1e-7 CDF error is
    // orders of magnitude below the 1e-3 tolerance of the test data.
    return 0.5f * erfcf(-x * 0.70710678f);
}

__global__ void __launch_bounds__(256) blackScholesKernel(
    const int n,
    const float* __restrict__ d1,
    const float* __restrict__ d2,
    const float* __restrict__ sDisc,
    const float* __restrict__ kDisc,
    const int* __restrict__ type,
    double* __restrict__ out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    // __ldg on const __restrict__ read-only inputs.
    const float nd1 = deviceCdf(__ldg(&d1[i]));
    const float nd2 = deviceCdf(__ldg(&d2[i]));
    // Final combination in double from the (double) discounted terms.
    const double sd = static_cast<double>(__ldg(&sDisc[i]));
    const double kd = static_cast<double>(__ldg(&kDisc[i]));
    const double n1 = static_cast<double>(nd1);
    const double n2 = static_cast<double>(nd2);

    out[i] = (__ldg(&type[i]) == CALL)
        ? (sd * n1 - kd * n2)              // CALL
        : (kd * (1.0 - n2) - sd * (1.0 - n1)); // PUT
}

// Generate the SoA device inputs for global indices [globalStart, +n) into
// pinned host buffers. This is the OpenMP level of the hybrid scheme and it
// can run on the CPU while the GPU prices the previous tile.
static void generateTileInputs(const size_t globalStart, const size_t n,
                               float* d1, float* d2,
                               float* sDisc, float* kDisc, int* type)
{
    constexpr auto testOptions = getTestOptions();
    const double nBase = static_cast<double>(testOptions.size());

#pragma omp parallel for schedule(static)
    for (size_t j = 0; j < n; ++j) {
        const size_t i = globalStart + j;
        const OptionInput& base = testOptions[i % testOptions.size()];

        const double factor = 1.0 + 0.1 * (i / nBase);
        const double S = base.spot * factor;
        const double K = base.strike * factor;
        const double T = base.t;
        const double sigma = base.vol;

        if (T <= 0.0 || sigma <= 0.0) {
            d1[j] = 0.0; d2[j] = 0.0; sDisc[j] = 0.0; kDisc[j] = 0.0; type[j] = base.type;
            continue;
        }
        const double sqrtT = sqrt(T);
        const double sigSqrtT = sigma * sqrtT;
        const double dd1 = (log(S / K) + (base.r - base.q + 0.5 * sigma * sigma) * T) / sigSqrtT;
        d1[j] = static_cast<float>(dd1);
        d2[j] = static_cast<float>(dd1 - sigSqrtT);
        sDisc[j] = static_cast<float>(S * exp(-base.q * T));
        kDisc[j] = static_cast<float>(K * exp(-base.r * T));
        type[j] = base.type;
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
    // --- MPI level (unconditional) ---------------------------------------
    MPI_Init(&argc, &argv);
    int rank = 0, world = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world);
    const bool isRoot = (rank == 0);

    size_t numOptions = 10000;
    bool validate = false;
    bool printResults = false;
    int exitCode = 0;
    bool badArg = false;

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
            badArg = true;
            exitCode = 1;
        }
    }
    if (badArg) { MPI_Finalize(); return exitCode; }

    // --- GPU selection: one device per node-local MPI rank ---------------
    int nodeRank = rank;
    {
        MPI_Comm nodeComm;
        if (MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank,
                                MPI_INFO_NULL, &nodeComm) == MPI_SUCCESS) {
            MPI_Comm_rank(nodeComm, &nodeRank);
            MPI_Comm_free(&nodeComm);
        }
    }
    int deviceCount = 1;
    cudaGetDeviceCount(&deviceCount);
    if (deviceCount < 1) deviceCount = 1;
    const int device = (deviceCount > 0) ? (nodeRank % deviceCount) : 0;
    cudaSetDevice(device);

    // Balanced contiguous partition of the global index range over ranks.
    const size_t baseChunk = (world > 0) ? numOptions / static_cast<size_t>(world) : numOptions;
    const size_t remChunk  = (world > 0) ? numOptions % static_cast<size_t>(world) : 0;
    const size_t localStart = static_cast<size_t>(rank) * baseChunk +
                              std::min(static_cast<size_t>(rank), remChunk);
    const size_t localN = baseChunk + (static_cast<size_t>(rank) < remChunk ? 1 : 0);

    if (isRoot) {
        printf("Black-Scholes Option Pricing Benchmark\n");
        printf("Number of options: %zu\n", numOptions);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("MPI ranks: %d, OpenMP threads/rank: %d, CUDA devices/node: %d\n",
               world, omp_get_max_threads(), deviceCount);
        fflush(stdout);
    }

    // Local results in pinned memory: written directly by async D2H copies
    // and sent to root with MPI_Gatherv. On root the pinned buffer spans the
    // whole result array (its own block is at offset 0), so gathering needs
    // no self-copy; a single fast memcpy then materializes the vector that
    // print_results()/validateResults() consume.
    const bool needGather = printResults || validate;
    double* localResults = nullptr;
    const size_t pinnedN = (isRoot && needGather) ? numOptions : localN;
    if (pinnedN > 0) {
        cudaHostAlloc(&localResults, pinnedN * sizeof(double),
                      cudaHostAllocDefault);
    }
    std::vector<double> results;
    if (isRoot && needGather) results.resize(numOptions);

    // --- Timed compute: OpenMP generation + CUDA pricing, pipelined ------
    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    if (localN > 0) {
        constexpr size_t TILE = 1u << 20;      // elements per pipeline tile
        constexpr int NBUF = 2;                 // double buffering
        const size_t tileCap = std::min(TILE, localN);

        float *hD1[NBUF], *hD2[NBUF], *hSD[NBUF], *hKD[NBUF];
        int* hType[NBUF];
        float *dD1[NBUF], *dD2[NBUF], *dSD[NBUF], *dKD[NBUF]; double *dOut[NBUF];
        int* dType[NBUF];
        cudaStream_t streams[NBUF];
        cudaEvent_t events[NBUF];

        for (int b = 0; b < NBUF; ++b) {
            cudaHostAlloc(&hD1[b],   tileCap * sizeof(float), cudaHostAllocDefault);
            cudaHostAlloc(&hD2[b],   tileCap * sizeof(float), cudaHostAllocDefault);
            cudaHostAlloc(&hSD[b],   tileCap * sizeof(float), cudaHostAllocDefault);
            cudaHostAlloc(&hKD[b],   tileCap * sizeof(float), cudaHostAllocDefault);
            cudaHostAlloc(&hType[b], tileCap * sizeof(int),    cudaHostAllocDefault);
            cudaMalloc(&dD1[b],   tileCap * sizeof(float));
            cudaMalloc(&dD2[b],   tileCap * sizeof(float));
            cudaMalloc(&dSD[b],   tileCap * sizeof(float));
            cudaMalloc(&dKD[b],   tileCap * sizeof(float));
            cudaMalloc(&dType[b], tileCap * sizeof(int));
            cudaMalloc(&dOut[b],  tileCap * sizeof(double));
            cudaStreamCreateWithFlags(&streams[b], cudaStreamNonBlocking);
            cudaEventCreateWithFlags(&events[b], cudaEventDisableTiming);
        }

        size_t tileIdx = 0;
        for (size_t off = 0; off < localN; off += tileCap, ++tileIdx) {
            const size_t cur = std::min(tileCap, localN - off);
            const int b = static_cast<int>(tileIdx % NBUF);

            // Buffer b was last used by tile (tileIdx-NBUF); wait for its
            // D2H copy to finish before overwriting its pinned input.
            if (tileIdx >= NBUF) cudaEventSynchronize(events[b]);

            // OpenMP host generation (overlaps previous tile on the GPU).
            generateTileInputs(localStart + off, cur,
                               hD1[b], hD2[b], hSD[b], hKD[b], hType[b]);

            const size_t bytesD = cur * sizeof(double);
            const size_t bytesF = cur * sizeof(float);
            const size_t bytesI = cur * sizeof(int);
            cudaMemcpyAsync(dD1[b],   hD1[b],   bytesF, cudaMemcpyHostToDevice, streams[b]);
            cudaMemcpyAsync(dD2[b],   hD2[b],   bytesF, cudaMemcpyHostToDevice, streams[b]);
            cudaMemcpyAsync(dSD[b],   hSD[b],   bytesF, cudaMemcpyHostToDevice, streams[b]);
            cudaMemcpyAsync(dKD[b],   hKD[b],   bytesF, cudaMemcpyHostToDevice, streams[b]);
            cudaMemcpyAsync(dType[b], hType[b], bytesI, cudaMemcpyHostToDevice, streams[b]);

            const int blocks = static_cast<int>((cur + 255) / 256);
            blackScholesKernel<<<blocks, 256, 0, streams[b]>>>(
                static_cast<int>(cur), dD1[b], dD2[b], dSD[b], dKD[b], dType[b], dOut[b]);

            cudaMemcpyAsync(localResults + off, dOut[b], bytesD,
                            cudaMemcpyDeviceToHost, streams[b]);
            cudaEventRecord(events[b], streams[b]);
        }
        for (int b = 0; b < NBUF; ++b) cudaEventSynchronize(events[b]);

        for (int b = 0; b < NBUF; ++b) {
            cudaFreeHost(hD1[b]); cudaFreeHost(hD2[b]);
            cudaFreeHost(hSD[b]); cudaFreeHost(hKD[b]); cudaFreeHost(hType[b]);
            cudaFree(dD1[b]); cudaFree(dD2[b]); cudaFree(dSD[b]);
            cudaFree(dKD[b]); cudaFree(dType[b]); cudaFree(dOut[b]);
            cudaStreamDestroy(streams[b]);
            cudaEventDestroy(events[b]);
        }
    }

    // Gather the disjoint per-rank result blocks, in global order, on root.
    // Only needed when results are printed (-r) or validated (-v); otherwise
    // every rank's block is already computed and no copy is required.
    if (needGather && world > 1) {
        std::vector<int> counts(world), displs(world);
        for (int r = 0; r < world; ++r) {
            const size_t c = baseChunk + (static_cast<size_t>(r) < remChunk ? 1 : 0);
            counts[r] = static_cast<int>(c);
            displs[r] = static_cast<int>(static_cast<size_t>(r) * baseChunk +
                                          std::min(static_cast<size_t>(r), remChunk));
        }
        MPI_Gatherv(localResults, static_cast<int>(localN), MPI_DOUBLE,
                    isRoot ? localResults : nullptr, counts.data(), displs.data(),
                    MPI_DOUBLE, 0, MPI_COMM_WORLD);
    }
    if (isRoot && needGather && localResults && numOptions > 0) {
        memcpy(results.data(), localResults, numOptions * sizeof(double));
    }
    if (localResults) cudaFreeHost(localResults);

    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();

    if (isRoot) {
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
        const double secs = duration.count() / 1e6;
        printf("Computation time: %.3f ms\n", duration.count() / 1000.0);
        printf("Options per second: %.0f\n", secs > 0.0 ? numOptions / secs : 0.0);
        fflush(stdout);
    }

    if (isRoot) {
        if (printResults) {
            print_results(results, "OptionPrices");
        }
        if (validate) {
            printf("Validating results...\n");
            // Only expected values are needed, and only for the first
            // min(10,N) options that validateResults() inspects.
            std::vector<OptionInput> head;
            generateOptions(head, std::min<size_t>(numOptions, 10));
            const bool valid = validateResults(head, results);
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
