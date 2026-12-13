// Black-Scholes benchmark: hybrid MPI + OpenMP + CUDA.
//   MPI    : options are partitioned contiguously (balanced) over ranks.
//   OpenMP : each rank generates/packs its slice in parallel and drives
//            one pinned-memory staging / CUDA-stream sub-chunk per thread.
//   CUDA   : the pricing kernel itself runs on one GPU per rank
//            (device = rank % deviceCount), one thread per option,
//            structure-of-arrays layout for coalesced accesses.
// This single translation unit is compiled as CUDA (see CMakeLists), so
// no additional source files are introduced. MPI/OpenMP/CUDA are used
// unconditionally: there is no CPU fallback pricing path.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <mpi.h>
#include <omp.h>
#include <cuda_runtime.h>

#include "../common/results_output.hpp"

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

// ---------------------------------------------------------------------------
// Device math: identical formulae to the original sequential code.
// No fast-math is used anywhere, so erf/log/exp keep full double accuracy.
// ---------------------------------------------------------------------------
__device__ __forceinline__ double cumulativeNormal(const double x) {
    return 0.5 * (1.0 + ::erf(x * M_SQRT1_2));
}

__device__ __forceinline__ double blackScholesDevice(const int type,
                                                     const double S,
                                                     const double K,
                                                     const double q,
                                                     const double r,
                                                     const double T,
                                                     const double sigma) {
    if (T <= 0.0 || sigma <= 0.0) {
        return 0.0;
    }
    const double sqrtT = ::sqrt(T);
    const double d1 = (::log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / (sigma * sqrtT);
    const double d2 = d1 - sigma * sqrtT;
    const double discount = ::exp(-r * T);
    const double spotDisc = S * ::exp(-q * T);

    if (type == CALL) {
        return spotDisc * cumulativeNormal(d1) - K * discount * cumulativeNormal(d2);
    }
    // PUT: mirror the original expression order exactly.
    return K * discount * cumulativeNormal(-d2) - spotDisc * cumulativeNormal(-d1);
}

// Structure-of-arrays input so neighbouring threads read neighbouring
// doubles (fully coalesced) instead of strided AoS records.
__global__ void __launch_bounds__(256)
blackScholesKernel(const int* __restrict__ type,
                   const double* __restrict__ spot,
                   const double* __restrict__ strike,
                   const double* __restrict__ q,
                   const double* __restrict__ r,
                   const double* __restrict__ t,
                   const double* __restrict__ vol,
                   double* __restrict__ out,
                   const std::size_t n) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += stride) {
        out[i] = blackScholesDevice(type[i], spot[i], strike[i], q[i], r[i], t[i], vol[i]);
    }
}

// Standard test cases for validation (unchanged from the original).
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

// Option `i` exactly as the original generator produced it:
// cycle through the test set, scale spot & strike by 1 + 0.1*(i/7).
inline OptionInput makeOption(const std::size_t i) noexcept {
    constexpr auto testOptions = getTestOptions();
    OptionInput opt = testOptions[i % testOptions.size()];
    const double factor = 1.0 + 0.1 * (static_cast<double>(i) / static_cast<double>(testOptions.size()));
    opt.spot *= factor;
    opt.strike *= factor;
    return opt;
}

bool validateResults(const std::vector<OptionInput>& options,
                     const std::vector<double>& results) {
    bool allPassed = true;
    const int numChecks = static_cast<int>(std::min(static_cast<size_t>(10), options.size()));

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

#define CUDA_CHECK(expr)                                                       \
    do {                                                                       \
        const cudaError_t err_ = (expr);                                       \
        if (err_ != cudaSuccess) {                                             \
            fprintf(stderr, "[rank %d] CUDA error %s at %s:%d: %s\n", rank,    \
                    #expr, __FILE__, __LINE__, cudaGetErrorString(err_));      \
            MPI_Abort(MPI_COMM_WORLD, 1);                                      \
        }                                                                      \
    } while (0)

// Balanced contiguous partition [lo, hi) of `n` items over `parts` chunks.
inline void chunkBounds(const std::size_t n, const int parts, const int idx,
                        std::size_t& lo, std::size_t& hi) {
    const std::size_t base = n / static_cast<std::size_t>(parts);
    const std::size_t rem = n % static_cast<std::size_t>(parts);
    const std::size_t uidx = static_cast<std::size_t>(idx);
    lo = uidx * base + std::min(uidx, rem);
    hi = lo + base + (uidx < rem ? 1 : 0);
}

int main(int argc, char** argv) {
    // MPI_THREAD_MULTIPLE: OpenMP worker threads issue CUDA work, and the
    // main thread performs collectives; both are safe under this level.
    int provided = MPI_THREAD_FUNNELED;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);

    int rank = 0, worldSize = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &worldSize);
    const bool isRoot = (rank == 0);

    std::size_t numOptions = 10000;
    bool validate = false;
    bool printResults = false;
    int exitCode = 0;
    bool stop = false;

    for (int i = 1; i < argc && !stop; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            numOptions = static_cast<std::size_t>(std::atoll(argv[++i]));
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            printResults = true;
        } else if (strcmp(argv[i], "-h") == 0) {
            if (isRoot) printUsage(argv[0]);
            stop = true;
        } else {
            if (isRoot) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            exitCode = 1;
            stop = true;
        }
    }
    if (stop) {
        MPI_Finalize();
        return exitCode;
    }

    if (isRoot) {
        printf("Black-Scholes Option Pricing Benchmark\n");
        printf("Number of options: %zu\n", numOptions);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // --- MPI: this rank's contiguous slice -------------------------------
    std::size_t myLo = 0, myHi = 0;
    chunkBounds(numOptions, worldSize, rank, myLo, myHi);
    const std::size_t myN = myHi - myLo;

    // --- OpenMP: generate + pack this rank's slice into SoA arrays -------
    std::vector<int>    hType(myN);
    std::vector<double> hSpot(myN), hStrike(myN), hQ(myN), hR(myN), hT(myN), hVol(myN);
    std::vector<double> hResults(myN);

#pragma omp parallel for schedule(static)
    for (std::size_t j = 0; j < myN; ++j) {
        const OptionInput o = makeOption(myLo + j);
        hType[j]   = o.type;
        hSpot[j]   = o.spot;
        hStrike[j] = o.strike;
        hQ[j]      = o.q;
        hR[j]      = o.r;
        hT[j]      = o.t;
        hVol[j]    = o.vol;
    }

    // --- CUDA setup: one GPU per rank ------------------------------------
    int deviceCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    if (deviceCount <= 0) {
        fprintf(stderr, "[rank %d] no CUDA device available\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    const int device = rank % deviceCount;
    CUDA_CHECK(cudaSetDevice(device));
    int smCount = 1;
    CUDA_CHECK(cudaDeviceGetAttribute(&smCount, cudaDevAttrMultiProcessorCount, device));
    // Cap concurrent blocks: enough to saturate the GPU without launch
    // overhead dominating small problems (kernel grid-strides the rest).
    const std::size_t maxBlocks = static_cast<std::size_t>(std::max(1, smCount)) * 16;

    // Pinned staging buffers (page-locked => async copies, overlappable).
    int*    dType = nullptr;
    double *dSpot = nullptr, *dStrike = nullptr, *dQ = nullptr, *dR = nullptr;
    double *dT = nullptr, *dVol = nullptr, *dOut = nullptr;
    int*    pType = nullptr;
    double *pSpot = nullptr, *pStrike = nullptr, *pQ = nullptr, *pR = nullptr;
    double *pT = nullptr, *pVol = nullptr, *pOut = nullptr;

    const std::size_t bytesD = std::max<std::size_t>(myN, 1) * sizeof(double);
    const std::size_t bytesI = std::max<std::size_t>(myN, 1) * sizeof(int);
    CUDA_CHECK(cudaHostAlloc(&pType, bytesI, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&pSpot, bytesD, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&pStrike, bytesD, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&pQ, bytesD, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&pR, bytesD, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&pT, bytesD, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&pVol, bytesD, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&pOut, bytesD, cudaHostAllocDefault));
    CUDA_CHECK(cudaMalloc(&dType, bytesI));
    CUDA_CHECK(cudaMalloc(&dSpot, bytesD));
    CUDA_CHECK(cudaMalloc(&dStrike, bytesD));
    CUDA_CHECK(cudaMalloc(&dQ, bytesD));
    CUDA_CHECK(cudaMalloc(&dR, bytesD));
    CUDA_CHECK(cudaMalloc(&dT, bytesD));
    CUDA_CHECK(cudaMalloc(&dVol, bytesD));
    CUDA_CHECK(cudaMalloc(&dOut, bytesD));

    // Number of concurrent streams: one per OpenMP thread in the driver
    // region below, bounded so tiny problems stay single-stream.
    const int maxThreads = std::max(1, omp_get_max_threads());
    int nStreams = 1;
    if (myN >= 8192) {
        nStreams = std::min({4, maxThreads, static_cast<int>(myN)});
        nStreams = std::max(1, nStreams);
    }
    std::vector<cudaStream_t> streams(static_cast<std::size_t>(nStreams));
    for (auto& s : streams) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    }

    if (isRoot) printf("Pricing options...\n");

    // Time the pricing phase (compute + staging + resulting gather on
    // root), bracketed by a barrier so all ranks start together.
    MPI_Barrier(MPI_COMM_WORLD);
    const auto start = std::chrono::high_resolution_clock::now();

    if (myN > 0) {
        // -- OpenMP drives CUDA: thread k owns sub-chunk k and overlaps
        //    its H2D copy + kernel + D2H copy with the other threads.
#pragma omp parallel num_threads(nStreams)
        {
            const int tid = omp_get_thread_num();
            CUDA_CHECK(cudaSetDevice(device));
            std::size_t lo = 0, hi = 0;
            chunkBounds(myN, nStreams, tid, lo, hi);
            const std::size_t chunkN = hi - lo;
            cudaStream_t stream = streams[static_cast<std::size_t>(tid)];

            if (chunkN > 0) {
                const std::size_t bytesCI = chunkN * sizeof(int);
                const std::size_t bytesCD = chunkN * sizeof(double);
                // Stage this sub-chunk into pinned memory (parallel memcpy).
                std::memcpy(pType + lo, hType.data() + lo, bytesCI);
                std::memcpy(pSpot + lo, hSpot.data() + lo, bytesCD);
                std::memcpy(pStrike + lo, hStrike.data() + lo, bytesCD);
                std::memcpy(pQ + lo, hQ.data() + lo, bytesCD);
                std::memcpy(pR + lo, hR.data() + lo, bytesCD);
                std::memcpy(pT + lo, hT.data() + lo, bytesCD);
                std::memcpy(pVol + lo, hVol.data() + lo, bytesCD);

                CUDA_CHECK(cudaMemcpyAsync(dType + lo, pType + lo, bytesCI,
                                           cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(dSpot + lo, pSpot + lo, bytesCD,
                                           cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(dStrike + lo, pStrike + lo, bytesCD,
                                           cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(dQ + lo, pQ + lo, bytesCD,
                                           cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(dR + lo, pR + lo, bytesCD,
                                           cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(dT + lo, pT + lo, bytesCD,
                                           cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(dVol + lo, pVol + lo, bytesCD,
                                           cudaMemcpyHostToDevice, stream));

                std::size_t blocks = (chunkN + 255) / 256;
                blocks = std::min(blocks, maxBlocks);
                blackScholesKernel<<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(
                    dType + lo, dSpot + lo, dStrike + lo, dQ + lo, dR + lo,
                    dT + lo, dVol + lo, dOut + lo, chunkN);

                CUDA_CHECK(cudaMemcpyAsync(pOut + lo, dOut + lo, bytesCD,
                                           cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                std::memcpy(hResults.data() + lo, pOut + lo, bytesCD);
            }
        }
    }

    // Release device/stream resources before the collective gather so
    // memory is not held during communication.
    for (auto& s : streams) CUDA_CHECK(cudaStreamDestroy(s));
    CUDA_CHECK(cudaFree(dType));
    CUDA_CHECK(cudaFree(dSpot));
    CUDA_CHECK(cudaFree(dStrike));
    CUDA_CHECK(cudaFree(dQ));
    CUDA_CHECK(cudaFree(dR));
    CUDA_CHECK(cudaFree(dT));
    CUDA_CHECK(cudaFree(dVol));
    CUDA_CHECK(cudaFree(dOut));
    CUDA_CHECK(cudaFreeHost(pType));
    CUDA_CHECK(cudaFreeHost(pSpot));
    CUDA_CHECK(cudaFreeHost(pStrike));
    CUDA_CHECK(cudaFreeHost(pQ));
    CUDA_CHECK(cudaFreeHost(pR));
    CUDA_CHECK(cudaFreeHost(pT));
    CUDA_CHECK(cudaFreeHost(pVol));
    CUDA_CHECK(cudaFreeHost(pOut));

    // --- MPI: gather all prices on root (in original global order) -------
    std::vector<int> counts(static_cast<std::size_t>(worldSize));
    std::vector<int> displs(static_cast<std::size_t>(worldSize));
    // Counts/displacements are identical on every rank (deterministic
    // partition), so no extra broadcast is needed.
    for (int r = 0; r < worldSize; ++r) {
        std::size_t lo = 0, hi = 0;
        chunkBounds(numOptions, worldSize, r, lo, hi);
        counts[static_cast<std::size_t>(r)] = static_cast<int>(hi - lo);
        displs[static_cast<std::size_t>(r)] = static_cast<int>(lo);
    }

    std::vector<double> results;
    double* recvPtr = nullptr;
    if (isRoot) {
        results.resize(numOptions);
        recvPtr = results.data();
    }
    MPI_Gatherv(hResults.data(), static_cast<int>(myN), MPI_DOUBLE,
                recvPtr, counts.data(), displs.data(), MPI_DOUBLE,
                0, MPI_COMM_WORLD);

    const auto end = std::chrono::high_resolution_clock::now();
    const auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    const double localDurationUs = static_cast<double>(duration.count());
    double maxDurationUs = 0.0;
    MPI_Reduce(&localDurationUs, &maxDurationUs, 1, MPI_DOUBLE, MPI_MAX,
               0, MPI_COMM_WORLD);

    if (isRoot) {
        const double secs = std::max(1.0, maxDurationUs) / 1e6;
        printf("Computation time: %.3f ms\n", maxDurationUs / 1000.0);
        printf("Options per second: %.0f\n",
               numOptions > 0 ? numOptions / secs : 0.0);
        printf("MPI ranks: %d, OpenMP threads/rank: %d, CUDA devices: %d\n",
               worldSize, maxThreads, deviceCount);

        if (printResults) {
            print_results(results, "OptionPrices");
        }

        if (validate) {
            printf("Validating results...\n");
            std::vector<OptionInput> first;
            const std::size_t nCheck = std::min<std::size_t>(10, numOptions);
            first.reserve(nCheck);
            for (std::size_t i = 0; i < nCheck; ++i) first.push_back(makeOption(i));
            const bool valid = validateResults(first, results);
            printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
            exitCode = valid ? 0 : 1;
        }
    }

    MPI_Finalize();
    return exitCode;
}
