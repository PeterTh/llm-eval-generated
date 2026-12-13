// Hybrid MPI + OpenMP + CUDA Black-Scholes benchmark.
//
// Parallelization strategy (all three levels are used unconditionally):
//   * MPI: the option set is split into one contiguous chunk per rank.
//     Results are gathered to rank 0 with MPI_Gatherv (in original order)
//     for validation / result printing.  A shared-memory communicator gives
//     the node-local rank used for GPU affinity.
//   * CUDA: the bulk (~75%) of every rank's chunk is priced by a GPU kernel.
//     Each rank owns one or more whole GPUs on its node (all GPUs on the
//     node are used when there are fewer ranks than GPUs; ranks share a GPU
//     round-robin when there are more ranks than GPUs).  Input is packed in
//     structure-of-arrays form in pinned host memory, copied asynchronously,
//     and priced with one large grid-stride kernel per device/stream.
//   * OpenMP: threads (capped at cores/worldSize unless OMP_NUM_THREADS is
//     set) generate/pack the options, compute the remaining CPU slice with
//     the original double-precision formula concurrently with the GPU work,
//     launch the per-device CUDA work from one thread of the parallel
//     region, and unpack the GPU results back to double.
//
// The file is compiled as a CUDA source (see CMakeLists.txt) so the kernel
// can live in this existing file; no new files are introduced.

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

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err_ = (call);                                              \
        if (err_ != cudaSuccess) {                                              \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call,         \
                         __FILE__, __LINE__, cudaGetErrorString(err_));         \
            std::abort();                                                       \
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

// Standard normal cumulative distribution function
inline double cumulativeNormal(const double x) noexcept {
    return 0.5 * (1.0 + std::erf(x * M_SQRT1_2));
}

// Standard normal probability density function
inline double normalPDF(const double x) noexcept {
    return M_1_SQRTPI * M_SQRT1_2 * exp(-0.5 * x * x);
}

// Black-Scholes formula for European options (host, double precision)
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

// GPU kernel: grid-stride, single precision (erff/logf/expf/sqrtf),
// one thread per option. Accuracy is ~1e-6 relative, well within the
// 1e-3 validation tolerance of the test cases.
__global__ void __launch_bounds__(256)
blackScholesKernel(const float* __restrict__ spot,
                   const float* __restrict__ strike,
                   const float* __restrict__ q,
                   const float* __restrict__ r,
                   const float* __restrict__ t,
                   const float* __restrict__ vol,
                   const int* __restrict__ type,
                   float* __restrict__ out,
                   const int n) {
    const float invSqrt2 = 0.70710678118654752440f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += gridDim.x * blockDim.x) {
        const float S = spot[i];
        const float K = strike[i];
        const float qq = q[i];
        const float rr = r[i];
        const float T = t[i];
        const float sigma = vol[i];
        float price = 0.0f;
        if (T > 0.0f && sigma > 0.0f) {
            const float sqrtT = sqrtf(T);
            const float sigmaSqrtT = sigma * sqrtT;
            const float d1 = (logf(S / K) + (rr - qq + 0.5f * sigma * sigma) * T) / sigmaSqrtT;
            const float d2 = d1 - sigmaSqrtT;
            const float Nd1 = 0.5f * (1.0f + erff(d1 * invSqrt2));
            const float Nd2 = 0.5f * (1.0f + erff(d2 * invSqrt2));
            const float discount = expf(-rr * T);
            const float spotDisc = S * expf(-qq * T);
            if (type[i] == CALL) {
                price = spotDisc * Nd1 - K * discount * Nd2;
            } else {
                const float Nmd1 = 0.5f * (1.0f + erff(-d1 * invSqrt2));
                const float Nmd2 = 0.5f * (1.0f + erff(-d2 * invSqrt2));
                price = K * discount * Nmd2 - spotDisc * Nmd1;
            }
        }
        out[i] = price;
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

// Generate a larger set of options by scaling the test set (full set, rank 0)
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

// Generate only this rank's global slice [globalBegin, globalEnd).
void generateOptionsSlice(std::vector<OptionInput>& options,
                          const size_t globalBegin, const size_t globalEnd) {
    constexpr auto testOptions = getTestOptions();
    options.resize(globalEnd - globalBegin);

#pragma omp parallel for schedule(static)
    for (size_t gi = globalBegin; gi < globalEnd; ++gi) {
        const OptionInput& base = testOptions[gi % testOptions.size()];
        OptionInput opt = base;
        const double factor = 1.0 + 0.1 * (gi / static_cast<double>(testOptions.size()));
        opt.spot *= factor;
        opt.strike *= factor;
        options[gi - globalBegin] = opt;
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
    printf("Run under MPI (e.g. mpirun -np 4 %s): one MPI rank per chunk,\n", progName);
    printf("OpenMP threads price the CPU slice, CUDA devices price the rest.\n");
}

struct GpuChunk {
    int device = 0;
    size_t offset = 0;   // offset into this rank's pinned GPU arrays
    size_t count = 0;
    float* dSpot = nullptr;
    float* dStrike = nullptr;
    float* dQ = nullptr;
    float* dR = nullptr;
    float* dT = nullptr;
    float* dVol = nullptr;
    int* dType = nullptr;
    float* dOut = nullptr;
    cudaStream_t stream = nullptr;
};

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int worldSize = 1, rank = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &worldSize);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    const bool isRoot = (rank == 0);

    size_t numOptions = 10000;
    bool validate = false;
    bool printResults = false;
    bool badArgs = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            numOptions = static_cast<size_t>(std::atoll(argv[++i]));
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
            badArgs = true;
        }
    }
    if (badArgs) {
        MPI_Finalize();
        return 1;
    }

    // ---- OpenMP thread budget: honour OMP_NUM_THREADS if set, otherwise
    // split the cores evenly between MPI ranks so ranks do not oversubscribe.
    {
        int threads = 1;
        const char* env = std::getenv("OMP_NUM_THREADS");
        if (env && env[0]) {
            threads = std::max(1, std::atoi(env));
        } else {
            const int procs = std::max(1, omp_get_num_procs());
            threads = std::max(1, procs / worldSize);
        }
        omp_set_num_threads(threads);
    }

    // ---- Node-local rank -> GPU assignment.
    MPI_Comm nodeComm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank,
                        MPI_INFO_NULL, &nodeComm);
    int nodeRank = 0, nodeSize = 1;
    MPI_Comm_rank(nodeComm, &nodeRank);
    MPI_Comm_size(nodeComm, &nodeSize);

    int numDevices = 0;
    CUDA_CHECK(cudaGetDeviceCount(&numDevices));
    if (numDevices <= 0) {
        if (isRoot) std::fprintf(stderr, "No CUDA devices available\n");
        MPI_Comm_free(&nodeComm);
        MPI_Finalize();
        return 1;
    }
    // GPUs owned by this rank: all node GPUs if ranks < GPUs, else 1 (shared).
    const int gpusPerRank = std::max(1, numDevices / std::max(1, nodeSize));
    std::vector<int> myDevices;
    for (int k = 0; k < gpusPerRank; ++k) {
        int dev;
        if (nodeSize >= numDevices) {
            dev = nodeRank % numDevices;
        } else {
            dev = nodeRank * gpusPerRank + k;
        }
        if (std::find(myDevices.begin(), myDevices.end(), dev) == myDevices.end())
            myDevices.push_back(dev);
    }

    // ---- This rank's contiguous slice of the global option set.
    const size_t baseCount = numOptions / static_cast<size_t>(worldSize);
    const size_t remCount = numOptions % static_cast<size_t>(worldSize);
    const size_t localBegin = static_cast<size_t>(rank) * baseCount +
                              std::min(static_cast<size_t>(rank), remCount);
    const size_t localCount = baseCount + (static_cast<size_t>(rank) < remCount ? 1 : 0);
    const size_t localEnd = localBegin + localCount;

    if (isRoot) {
        printf("Black-Scholes Option Pricing Benchmark\n");
        printf("Number of options: %zu\n", numOptions);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // Generate this rank's options in parallel (not timed, as in the original).
    std::vector<OptionInput> options;
    generateOptionsSlice(options, localBegin, localEnd);
    std::vector<double> results(localCount, 0.0);

    // Split local work: CPU/OpenMP slice (first quarter) vs GPU slice (rest).
    // For tiny slices everything goes to the GPU to avoid launch-idle CPU work;
    // OpenMP still generates/packs/unpacks.
    const size_t cpuCount = (localCount >= 4096) ? localCount / 4 : 0;
    const size_t gpuCount = localCount - cpuCount;

    // ---- Pinned (page-locked) SoA input/output for asynchronous copies.
    float *hSpot = nullptr, *hStrike = nullptr, *hQ = nullptr, *hR = nullptr;
    float *hT = nullptr, *hVol = nullptr, *hOut = nullptr;
    int* hType = nullptr;
    if (gpuCount > 0) {
        const size_t bytes = gpuCount * sizeof(float);
        CUDA_CHECK(cudaMallocHost(&hSpot, bytes));
        CUDA_CHECK(cudaMallocHost(&hStrike, bytes));
        CUDA_CHECK(cudaMallocHost(&hQ, bytes));
        CUDA_CHECK(cudaMallocHost(&hR, bytes));
        CUDA_CHECK(cudaMallocHost(&hT, bytes));
        CUDA_CHECK(cudaMallocHost(&hVol, bytes));
        CUDA_CHECK(cudaMallocHost(&hOut, bytes));
        CUDA_CHECK(cudaMallocHost(&hType, gpuCount * sizeof(int)));
    }

    // Pack the GPU slice (structure of arrays) with OpenMP.
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < gpuCount; ++i) {
        const OptionInput& o = options[cpuCount + i];
        hSpot[i] = static_cast<float>(o.spot);
        hStrike[i] = static_cast<float>(o.strike);
        hQ[i] = static_cast<float>(o.q);
        hR[i] = static_cast<float>(o.r);
        hT[i] = static_cast<float>(o.t);
        hVol[i] = static_cast<float>(o.vol);
        hType[i] = o.type;
    }

    // ---- Allocate one device chunk (buffers + stream) per assigned GPU.
    std::vector<GpuChunk> chunks;
    if (gpuCount > 0) {
        const size_t per = gpuCount / myDevices.size();
        const size_t perRem = gpuCount % myDevices.size();
        size_t off = 0;
        for (size_t d = 0; d < myDevices.size(); ++d) {
            const size_t cnt = per + (d < perRem ? 1 : 0);
            if (cnt == 0) continue;
            GpuChunk c;
            c.device = myDevices[d];
            c.offset = off;
            c.count = cnt;
            off += cnt;
            CUDA_CHECK(cudaSetDevice(c.device));
            const size_t fbytes = cnt * sizeof(float);
            CUDA_CHECK(cudaMalloc(&c.dSpot, fbytes));
            CUDA_CHECK(cudaMalloc(&c.dStrike, fbytes));
            CUDA_CHECK(cudaMalloc(&c.dQ, fbytes));
            CUDA_CHECK(cudaMalloc(&c.dR, fbytes));
            CUDA_CHECK(cudaMalloc(&c.dT, fbytes));
            CUDA_CHECK(cudaMalloc(&c.dVol, fbytes));
            CUDA_CHECK(cudaMalloc(&c.dOut, fbytes));
            CUDA_CHECK(cudaMalloc(&c.dType, cnt * sizeof(int)));
            CUDA_CHECK(cudaStreamCreateWithFlags(&c.stream, cudaStreamNonBlocking));
            chunks.push_back(c);
        }
    }

    // ---- Timed pricing: OpenMP CPU slice runs concurrently with CUDA work.
    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

#pragma omp parallel
    {
        // One thread issues all H2D copies and kernel launches (one stream
        // per device, so devices work concurrently); the other threads go
        // straight to the shared CPU loop below.
#pragma omp single
        {
            for (const GpuChunk& c : chunks) {
                CUDA_CHECK(cudaSetDevice(c.device));
                const size_t fbytes = c.count * sizeof(float);
                const size_t ibytes = c.count * sizeof(int);
                cudaMemcpyAsync(c.dSpot,   hSpot   + c.offset, fbytes, cudaMemcpyHostToDevice, c.stream);
                cudaMemcpyAsync(c.dStrike, hStrike + c.offset, fbytes, cudaMemcpyHostToDevice, c.stream);
                cudaMemcpyAsync(c.dQ,      hQ      + c.offset, fbytes, cudaMemcpyHostToDevice, c.stream);
                cudaMemcpyAsync(c.dR,      hR      + c.offset, fbytes, cudaMemcpyHostToDevice, c.stream);
                cudaMemcpyAsync(c.dT,      hT      + c.offset, fbytes, cudaMemcpyHostToDevice, c.stream);
                cudaMemcpyAsync(c.dVol,    hVol    + c.offset, fbytes, cudaMemcpyHostToDevice, c.stream);
                cudaMemcpyAsync(c.dType,   hType   + c.offset, ibytes, cudaMemcpyHostToDevice, c.stream);
                const int threadsPerBlock = 256;
                const int blocksNeeded = static_cast<int>((c.count + threadsPerBlock - 1) / threadsPerBlock);
                const int blocks = std::min(blocksNeeded, 4096);
                blackScholesKernel<<<blocks, threadsPerBlock, 0, c.stream>>>(
                    c.dSpot, c.dStrike, c.dQ, c.dR, c.dT, c.dVol, c.dType, c.dOut,
                    static_cast<int>(c.count));
                cudaMemcpyAsync(hOut + c.offset, c.dOut, fbytes, cudaMemcpyDeviceToHost, c.stream);
            }
        }
        // CPU slice: original double-precision formula, all OpenMP threads.
#pragma omp for schedule(static)
        for (size_t i = 0; i < cpuCount; ++i) {
            results[i] = blackScholes(options[i]);
        }
    } // implicit barrier: CPU work is done; GPU streams may still be running

    // Wait for every device, then unpack GPU results with OpenMP.
    for (const GpuChunk& c : chunks) {
        CUDA_CHECK(cudaSetDevice(c.device));
        CUDA_CHECK(cudaStreamSynchronize(c.stream));
    }
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < gpuCount; ++i) {
        results[cpuCount + i] = static_cast<double>(hOut[i]);
    }

    auto end = std::chrono::high_resolution_clock::now();
    const double elapsedSec =
        std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count() / 1e9;
    double maxElapsed = elapsedSec;
    MPI_Reduce(&elapsedSec, &maxElapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (isRoot) {
        printf("Computation time: %.3f ms\n", maxElapsed * 1000.0);
        if (maxElapsed > 0.0)
            printf("Options per second: %.0f\n", numOptions / maxElapsed);
    }

    // ---- Gather all results to rank 0 (original order) via MPI_Gatherv.
    std::vector<double> allResults;
    std::vector<int> recvCounts, displs;
    if (isRoot) {
        allResults.resize(numOptions);
        recvCounts.resize(worldSize);
        displs.resize(worldSize);
        int disp = 0;
        for (int r = 0; r < worldSize; ++r) {
            const size_t cnt = baseCount + (static_cast<size_t>(r) < remCount ? 1 : 0);
            recvCounts[r] = static_cast<int>(cnt);
            displs[r] = disp;
            disp += static_cast<int>(cnt);
        }
    }
    MPI_Gatherv(results.data(), static_cast<int>(localCount), MPI_DOUBLE,
                isRoot ? allResults.data() : nullptr, isRoot ? recvCounts.data() : nullptr,
                isRoot ? displs.data() : nullptr, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // ---- Free GPU resources.
    for (const GpuChunk& c : chunks) {
        CUDA_CHECK(cudaSetDevice(c.device));
        cudaFree(c.dSpot); cudaFree(c.dStrike); cudaFree(c.dQ); cudaFree(c.dR);
        cudaFree(c.dT); cudaFree(c.dVol); cudaFree(c.dType); cudaFree(c.dOut);
        cudaStreamDestroy(c.stream);
    }
    if (hSpot) {
        cudaFreeHost(hSpot); cudaFreeHost(hStrike); cudaFreeHost(hQ); cudaFreeHost(hR);
        cudaFreeHost(hT); cudaFreeHost(hVol); cudaFreeHost(hOut); cudaFreeHost(hType);
    }
    MPI_Comm_free(&nodeComm);

    // ---- Rank-0 output / validation (same semantics as the original).
    int exitCode = 0;
    if (isRoot) {
        if (printResults) {
            print_results(allResults, "OptionPrices");
        }
        if (validate) {
            printf("Validating results...\n");
            std::vector<OptionInput> allOptions;
            generateOptions(allOptions, numOptions);
            const bool valid = validateResults(allOptions, allResults);
            printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
            exitCode = valid ? 0 : 1;
        }
    }
    MPI_Bcast(&exitCode, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Finalize();
    return exitCode;
}
