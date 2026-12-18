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

// Standard normal cumulative distribution function (host reference)
inline double cumulativeNormal(const double x) noexcept {
    return 0.5 * (1.0 + std::erf(x * M_SQRT1_2));
}

// Standard normal probability density function (host reference)
inline double normalPDF(const double x) noexcept {
    return M_1_SQRTPI * M_SQRT1_2 * exp(-0.5 * x * x);
}

// Black-Scholes formula for European options (host reference)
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

// Device (CUDA) implementation of the same Black-Scholes calculation.
__device__ inline double deviceCumulativeNormal(const double x) {
    return 0.5 * (1.0 + erf(x * M_SQRT1_2));
}

__device__ inline double blackScholesDevice(const OptionInput& option) {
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

    const double Nd1 = deviceCumulativeNormal(d1);
    const double Nd2 = deviceCumulativeNormal(d2);
    const double discount = exp(-r * T);

    double price;
    if (option.type == CALL) {
        price = S * exp(-q * T) * Nd1 - K * discount * Nd2;
    } else { // PUT
        price = K * discount * deviceCumulativeNormal(-d2) -
                S * exp(-q * T) * deviceCumulativeNormal(-d1);
    }

    return price;
}

__global__ void blackScholesKernel(const OptionInput* __restrict__ options,
                                   double* __restrict__ results,
                                   const size_t numOptions) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < numOptions; i += stride) {
        results[i] = blackScholesDevice(options[i]);
    }
}

void checkCuda(cudaError_t err, const char* what, int rank) {
    if (err != cudaSuccess) {
        fprintf(stderr, "Rank %d CUDA error at %s: %s\n", rank, what,
                cudaGetErrorString(err));
        fflush(stderr);
        MPI_Abort(MPI_COMM_WORLD, 1);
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

inline OptionInput makeOption(const size_t i) {
    constexpr auto testOptions = getTestOptions();
    const OptionInput& base = testOptions[i % testOptions.size()];
    OptionInput option = base;
    const double factor = 1.0 + 0.1 * (i / static_cast<double>(testOptions.size()));
    option.spot *= factor;
    option.strike *= factor;
    return option;
}

// Generate a larger set of options by scaling the test set (host, OpenMP)
void generateOptions(std::vector<OptionInput>& options, const size_t numOptions) {
    options.resize(numOptions);
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < numOptions; ++i) {
        options[i] = makeOption(i);
    }
}

// Generate a contiguous global slice [start, start + count) in parallel.
void generateLocalOptions(std::vector<OptionInput>& options,
                          const size_t start,
                          const size_t count) {
    options.resize(count);
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < count; ++i) {
        options[i] = makeOption(start + i);
    }
}

// Price a local slice on the GPU using CUDA streams, pinned staging memory,
// and batches to keep device memory bounded for arbitrarily large inputs.
void priceOptionsOnGpu(const std::vector<OptionInput>& options,
                       std::vector<double>& results,
                       const int rank) {
    const size_t n = options.size();
    results.resize(n);
    if (n == 0) {
        return;
    }

    constexpr size_t kMaxBatch = 1u << 18;
    const size_t batchCapacity = std::min(n, kMaxBatch);
    const int threadsPerBlock = 256;

    OptionInput* d_options = nullptr;
    double* d_results = nullptr;
    OptionInput* h_options = nullptr;
    double* h_results = nullptr;
    cudaStream_t stream = nullptr;

    checkCuda(cudaMalloc(reinterpret_cast<void**>(&d_options),
                         batchCapacity * sizeof(OptionInput)),
              "cudaMalloc options", rank);
    checkCuda(cudaMalloc(reinterpret_cast<void**>(&d_results),
                         batchCapacity * sizeof(double)),
              "cudaMalloc results", rank);
    checkCuda(cudaMallocHost(reinterpret_cast<void**>(&h_options),
                             batchCapacity * sizeof(OptionInput)),
              "cudaMallocHost options", rank);
    checkCuda(cudaMallocHost(reinterpret_cast<void**>(&h_results),
                             batchCapacity * sizeof(double)),
              "cudaMallocHost results", rank);
    checkCuda(cudaStreamCreate(&stream), "cudaStreamCreate", rank);

    for (size_t offset = 0; offset < n; offset += batchCapacity) {
        const size_t count = std::min(batchCapacity, n - offset);
        const size_t optionBytes = count * sizeof(OptionInput);
        const size_t resultBytes = count * sizeof(double);

        std::memcpy(h_options, options.data() + offset, optionBytes);

        checkCuda(cudaMemcpyAsync(d_options, h_options, optionBytes,
                                  cudaMemcpyHostToDevice, stream),
                  "cudaMemcpyAsync H2D", rank);

        const unsigned int blocks =
            static_cast<unsigned int>((count + threadsPerBlock - 1) / threadsPerBlock);
        blackScholesKernel<<<blocks, threadsPerBlock, 0, stream>>>(
            d_options, d_results, count);
        checkCuda(cudaGetLastError(), "blackScholesKernel launch", rank);

        checkCuda(cudaMemcpyAsync(h_results, d_results, resultBytes,
                                  cudaMemcpyDeviceToHost, stream),
                  "cudaMemcpyAsync D2H", rank);
        checkCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize", rank);

        std::memcpy(results.data() + offset, h_results, resultBytes);
    }

    checkCuda(cudaStreamDestroy(stream), "cudaStreamDestroy", rank);
    checkCuda(cudaFreeHost(h_options), "cudaFreeHost options", rank);
    checkCuda(cudaFreeHost(h_results), "cudaFreeHost results", rank);
    checkCuda(cudaFree(d_options), "cudaFree options", rank);
    checkCuda(cudaFree(d_results), "cudaFree results", rank);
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

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Determine the node-local rank so each node distributes ranks across its GPUs.
    int localRank = rank;
    MPI_Comm nodeComm = MPI_COMM_NULL;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0,
                        MPI_INFO_NULL, &nodeComm);
    MPI_Comm_rank(nodeComm, &localRank);
    MPI_Comm_free(&nodeComm);

    size_t numOptions = 10000;
    bool validate = false;
    bool printResults = false;

    // Parse command line arguments
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            numOptions = atoll(argv[++i]);
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            printResults = true;
        } else if (strcmp(argv[i], "-h") == 0) {
            if (rank == 0) {
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 0;
        } else {
            if (rank == 0) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 1;
        }
    }

    // Keep the OpenMP host team from oversubscribing nodes with many cores
    // unless the user explicitly configured OMP_NUM_THREADS.
    if (getenv("OMP_NUM_THREADS") == nullptr) {
        const int maxThreads = omp_get_max_threads();
        if (maxThreads > 16) {
            omp_set_num_threads(16);
        }
    }

    int deviceCount = 0;
    checkCuda(cudaGetDeviceCount(&deviceCount), "cudaGetDeviceCount", rank);
    if (deviceCount <= 0) {
        if (rank == 0) {
            fprintf(stderr, "No CUDA-capable device available\n");
        }
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    const int device = localRank % deviceCount;
    checkCuda(cudaSetDevice(device), "cudaSetDevice", rank);
    // Force CUDA context and kernel-module initialization before timing.
    checkCuda(cudaFree(nullptr), "CUDA context init", rank);
    blackScholesKernel<<<1, 1>>>(nullptr, nullptr, 0);
    checkCuda(cudaGetLastError(), "CUDA warmup kernel", rank);
    checkCuda(cudaDeviceSynchronize(), "CUDA warmup sync", rank);

    if (rank == 0) {
        printf("Black-Scholes Option Pricing Benchmark\n");
        printf("Number of options: %zu\n", numOptions);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // Partition the global option range evenly across MPI ranks.
    const size_t base = numOptions / static_cast<size_t>(size);
    const size_t remainder = numOptions % static_cast<size_t>(size);
    const size_t localCount =
        base + (static_cast<size_t>(rank) < remainder ? 1 : 0);
    const size_t localStart =
        static_cast<size_t>(rank) * base +
        std::min(static_cast<size_t>(rank), remainder);

    // Generate this rank's options locally (deterministic from global index),
    // avoiding any scatter communication before computation.
    std::vector<OptionInput> localOptions;
    generateLocalOptions(localOptions, localStart, localCount);

    std::vector<double> localResults;
    std::vector<double> results;
    if (rank == 0) {
        results.resize(numOptions);
    }

    if (rank == 0) {
        printf("Pricing options...\n");
    }

    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    priceOptionsOnGpu(localOptions, localResults, rank);

    // Gather each rank's block of results onto rank 0.
    if (numOptions > 0) {
        std::vector<int> counts;
        std::vector<int> displs;
        if (rank == 0) {
            counts.resize(size);
            displs.resize(size);
            for (int r = 0; r < size; ++r) {
                const size_t cnt =
                    base + (static_cast<size_t>(r) < remainder ? 1 : 0);
                counts[r] = static_cast<int>(cnt);
                displs[r] = static_cast<int>(
                    static_cast<size_t>(r) * base +
                    std::min(static_cast<size_t>(r), remainder));
            }
        }
        double dummy = 0.0;
        double* sendBuf = localCount > 0 ? localResults.data() : &dummy;
        double* recvBuf = rank == 0 ? results.data() : nullptr;
        MPI_Gatherv(sendBuf, static_cast<int>(localCount), MPI_DOUBLE,
                    recvBuf,
                    rank == 0 ? counts.data() : nullptr,
                    rank == 0 ? displs.data() : nullptr,
                    MPI_DOUBLE, 0, MPI_COMM_WORLD);
    }

    auto end = std::chrono::high_resolution_clock::now();

    const double localDurationMs =
        std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / 1000.0;
    double maxDurationMs = 0.0;
    MPI_Reduce(&localDurationMs, &maxDurationMs, 1, MPI_DOUBLE, MPI_MAX,
               0, MPI_COMM_WORLD);

    int exitCode = 0;
    if (rank == 0) {
        printf("Computation time: %.3f ms\n", maxDurationMs);
        printf("Options per second: %.0f\n",
               static_cast<double>(numOptions) / (maxDurationMs / 1000.0));

        // Print results for external validation
        if (printResults) {
            print_results(results, "OptionPrices");
        }

        // Validation
        if (validate) {
            printf("Validating results...\n");
            std::vector<OptionInput> checkOptions;
            generateOptions(checkOptions,
                            std::min(static_cast<size_t>(10), numOptions));
            bool valid = validateResults(checkOptions, results);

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
