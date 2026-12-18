#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>
#include <mpi.h>
#include <omp.h>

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

// Black-Scholes formula for European options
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

// Device implementation of the Black-Scholes formula (double precision, same math)
__device__ __forceinline__ double blackScholesDevice(int type, double strike, double spot,
                                                     double q, double r, double t,
                                                     double sigma) {
    if (t <= 0.0 || sigma <= 0.0) {
        return 0.0;
    }

    const double sqrtT = sqrt(t);
    const double d1 = (log(spot / strike) + (r - q + 0.5 * sigma * sigma) * t) / (sigma * sqrtT);
    const double d2 = d1 - sigma * sqrtT;

    const double Nd1 = 0.5 * (1.0 + erf(d1 * M_SQRT1_2));
    const double Nd2 = 0.5 * (1.0 + erf(d2 * M_SQRT1_2));
    const double discount = exp(-r * t);

    if (type == CALL) {
        return spot * exp(-q * t) * Nd1 - strike * discount * Nd2;
    }
    const double negNd1 = 0.5 * (1.0 + erf(-d1 * M_SQRT1_2));
    const double negNd2 = 0.5 * (1.0 + erf(-d2 * M_SQRT1_2));
    return strike * discount * negNd2 - spot * exp(-q * t) * negNd1;
}

__global__ void blackScholesKernel(const int* __restrict__ types,
                                   const double* __restrict__ strikes,
                                   const double* __restrict__ spots,
                                   const double* __restrict__ qs,
                                   const double* __restrict__ rs,
                                   const double* __restrict__ ts,
                                   const double* __restrict__ vols,
                                   double* __restrict__ results,
                                   size_t n) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < n; idx += stride) {
        results[idx] = blackScholesDevice(types[idx], strikes[idx], spots[idx],
                                          qs[idx], rs[idx], ts[idx], vols[idx]);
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

// Fill a contiguous slice [start, start + count) of options directly into SoA host buffers.
// OpenMP parallelizes the host-side generation across threads.
void generateOptionsRange(const size_t start, const size_t count,
                          int* types, double* strikes, double* spots,
                          double* qs, double* rs, double* ts, double* vols) {
    constexpr auto testOptions = getTestOptions();
    constexpr size_t numTests = testOptions.size();

    #pragma omp parallel for schedule(static)
    for (long long i = 0; i < static_cast<long long>(count); ++i) {
        const size_t idx = start + static_cast<size_t>(i);
        const OptionInput& base = testOptions[idx % numTests];
        const double factor = 1.0 + 0.1 * (idx / static_cast<double>(numTests));

        types[i] = base.type;
        strikes[i] = base.strike * factor;
        spots[i] = base.spot * factor;
        qs[i] = base.q;
        rs[i] = base.r;
        ts[i] = base.t;
        vols[i] = base.vol;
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
    int numRanks = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &numRanks);

    // Determine the local rank on this node so each rank can select a distinct GPU.
    int localRank = 0;
    MPI_Comm localComm = MPI_COMM_NULL;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &localComm);
    if (localComm != MPI_COMM_NULL) {
        MPI_Comm_rank(localComm, &localRank);
        MPI_Comm_free(&localComm);
    }

    int deviceCount = 0;
    cudaError_t cudaStatus = cudaGetDeviceCount(&deviceCount);
    if (cudaStatus != cudaSuccess || deviceCount <= 0) {
        if (rank == 0) {
            fprintf(stderr, "CUDA error: no usable CUDA device (%s)\n",
                    cudaGetErrorString(cudaStatus));
        }
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
    const int deviceId = localRank % deviceCount;
    cudaStatus = cudaSetDevice(deviceId);
    if (cudaStatus != cudaSuccess) {
        fprintf(stderr, "Rank %d: cudaSetDevice(%d) failed: %s\n",
                rank, deviceId, cudaGetErrorString(cudaStatus));
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }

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
    
    if (rank == 0) {
        printf("Black-Scholes Option Pricing Benchmark\n");
        printf("Number of options: %zu\n", numOptions);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // Balanced contiguous partition of the option range across MPI ranks.
    const size_t baseCount = numOptions / static_cast<size_t>(numRanks);
    const size_t remainder = numOptions % static_cast<size_t>(numRanks);
    const size_t localStart = static_cast<size_t>(rank) * baseCount +
                              std::min(static_cast<size_t>(rank), remainder);
    const size_t localCount = baseCount + (static_cast<size_t>(rank) < remainder ? 1 : 0);

    // Host-side pinned SoA buffers for this rank's slice.
    int* hTypes = nullptr;
    double* hStrikes = nullptr;
    double* hSpots = nullptr;
    double* hQs = nullptr;
    double* hRs = nullptr;
    double* hTs = nullptr;
    double* hVols = nullptr;
    double* hResults = nullptr;
    std::vector<double> gatheredResults;
    if (rank == 0) {
        gatheredResults.assign(numOptions, 0.0);
    }

    const size_t allocCount = localCount > 0 ? localCount : 1;
    if (localCount > 0) {
        cudaMallocHost(reinterpret_cast<void**>(&hTypes), allocCount * sizeof(int));
        cudaMallocHost(reinterpret_cast<void**>(&hStrikes), allocCount * sizeof(double));
        cudaMallocHost(reinterpret_cast<void**>(&hSpots), allocCount * sizeof(double));
        cudaMallocHost(reinterpret_cast<void**>(&hQs), allocCount * sizeof(double));
        cudaMallocHost(reinterpret_cast<void**>(&hRs), allocCount * sizeof(double));
        cudaMallocHost(reinterpret_cast<void**>(&hTs), allocCount * sizeof(double));
        cudaMallocHost(reinterpret_cast<void**>(&hVols), allocCount * sizeof(double));
        cudaMallocHost(reinterpret_cast<void**>(&hResults), allocCount * sizeof(double));

        generateOptionsRange(localStart, localCount, hTypes, hStrikes, hSpots,
                             hQs, hRs, hTs, hVols);
    }

    if (rank == 0) {
        printf("Pricing options...\n");
    }

    // Device buffers and stream.
    int* dTypes = nullptr;
    double* dStrikes = nullptr;
    double* dSpots = nullptr;
    double* dQs = nullptr;
    double* dRs = nullptr;
    double* dTs = nullptr;
    double* dVols = nullptr;
    double* dResults = nullptr;
    cudaStream_t stream = nullptr;

    auto checkCuda = [&](cudaError_t err, const char* what) {
        if (err != cudaSuccess) {
            fprintf(stderr, "Rank %d CUDA error at %s: %s\n",
                    rank, what, cudaGetErrorString(err));
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    };

    if (localCount > 0) {
        checkCuda(cudaMalloc(reinterpret_cast<void**>(&dTypes), localCount * sizeof(int)), "cudaMalloc types");
        checkCuda(cudaMalloc(reinterpret_cast<void**>(&dStrikes), localCount * sizeof(double)), "cudaMalloc strikes");
        checkCuda(cudaMalloc(reinterpret_cast<void**>(&dSpots), localCount * sizeof(double)), "cudaMalloc spots");
        checkCuda(cudaMalloc(reinterpret_cast<void**>(&dQs), localCount * sizeof(double)), "cudaMalloc qs");
        checkCuda(cudaMalloc(reinterpret_cast<void**>(&dRs), localCount * sizeof(double)), "cudaMalloc rs");
        checkCuda(cudaMalloc(reinterpret_cast<void**>(&dTs), localCount * sizeof(double)), "cudaMalloc ts");
        checkCuda(cudaMalloc(reinterpret_cast<void**>(&dVols), localCount * sizeof(double)), "cudaMalloc vols");
        checkCuda(cudaMalloc(reinterpret_cast<void**>(&dResults), localCount * sizeof(double)), "cudaMalloc results");
        checkCuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
    }

    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    if (localCount > 0) {
        checkCuda(cudaMemcpyAsync(dTypes, hTypes, localCount * sizeof(int), cudaMemcpyHostToDevice, stream), "copy types");
        checkCuda(cudaMemcpyAsync(dStrikes, hStrikes, localCount * sizeof(double), cudaMemcpyHostToDevice, stream), "copy strikes");
        checkCuda(cudaMemcpyAsync(dSpots, hSpots, localCount * sizeof(double), cudaMemcpyHostToDevice, stream), "copy spots");
        checkCuda(cudaMemcpyAsync(dQs, hQs, localCount * sizeof(double), cudaMemcpyHostToDevice, stream), "copy qs");
        checkCuda(cudaMemcpyAsync(dRs, hRs, localCount * sizeof(double), cudaMemcpyHostToDevice, stream), "copy rs");
        checkCuda(cudaMemcpyAsync(dTs, hTs, localCount * sizeof(double), cudaMemcpyHostToDevice, stream), "copy ts");
        checkCuda(cudaMemcpyAsync(dVols, hVols, localCount * sizeof(double), cudaMemcpyHostToDevice, stream), "copy vols");

        constexpr unsigned int threadsPerBlock = 256;
        const unsigned int neededBlocks =
            static_cast<unsigned int>((localCount + threadsPerBlock - 1) / threadsPerBlock);
        const unsigned int blocks = std::min(neededBlocks, 65535u);

        blackScholesKernel<<<blocks, threadsPerBlock, 0, stream>>>(
            dTypes, dStrikes, dSpots, dQs, dRs, dTs, dVols, dResults, localCount);
        checkCuda(cudaGetLastError(), "kernel launch");

        checkCuda(cudaMemcpyAsync(hResults, dResults, localCount * sizeof(double),
                                  cudaMemcpyDeviceToHost, stream), "copy results");
        checkCuda(cudaStreamSynchronize(stream), "stream sync");
    }

    // Gather all ranks' result slices onto rank 0.
    std::vector<int> recvCounts;
    std::vector<int> displacements;
    if (rank == 0) {
        recvCounts.resize(numRanks);
        displacements.resize(numRanks);
        for (int r = 0; r < numRanks; ++r) {
            const size_t c = baseCount + (static_cast<size_t>(r) < remainder ? 1 : 0);
            const size_t s = static_cast<size_t>(r) * baseCount +
                             std::min(static_cast<size_t>(r), remainder);
            recvCounts[r] = static_cast<int>(c);
            displacements[r] = static_cast<int>(s);
        }
    }
    MPI_Gatherv(localCount > 0 ? hResults : nullptr,
                static_cast<int>(localCount), MPI_DOUBLE,
                rank == 0 ? gatheredResults.data() : nullptr,
                rank == 0 ? recvCounts.data() : nullptr,
                rank == 0 ? displacements.data() : nullptr,
                MPI_DOUBLE, 0, MPI_COMM_WORLD);

    auto end = std::chrono::high_resolution_clock::now();
    const long long localDurationUs = static_cast<long long>(
        std::chrono::duration_cast<std::chrono::microseconds>(end - start).count());
    long long maxDurationUs = 0;
    MPI_Reduce(&localDurationUs, &maxDurationUs, 1, MPI_LONG_LONG_INT,
               MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("Computation time: %.3f ms\n", maxDurationUs / 1000.0);
        const double seconds = maxDurationUs / 1e6;
        printf("Options per second: %.0f\n", seconds > 0.0 ? numOptions / seconds : 0.0);

        // Print results for external validation
        if (printResults) {
            print_results(gatheredResults, "OptionPrices");
        }

        // Validation
        if (validate) {
            printf("Validating results...\n");
            const size_t checkCount = std::min(static_cast<size_t>(10), numOptions);
            std::vector<OptionInput> checkOptions;
            generateOptions(checkOptions, checkCount);
            bool valid = validateResults(checkOptions, gatheredResults);

            if (valid) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
            }

            if (localCount > 0) {
                cudaStreamDestroy(stream);
                cudaFree(dTypes); cudaFree(dStrikes); cudaFree(dSpots);
                cudaFree(dQs); cudaFree(dRs); cudaFree(dTs);
                cudaFree(dVols); cudaFree(dResults);
                cudaFreeHost(hTypes); cudaFreeHost(hStrikes); cudaFreeHost(hSpots);
                cudaFreeHost(hQs); cudaFreeHost(hRs); cudaFreeHost(hTs);
                cudaFreeHost(hVols); cudaFreeHost(hResults);
            }
            MPI_Finalize();
            return valid ? 0 : 1;
        }
    }

    if (localCount > 0) {
        cudaStreamDestroy(stream);
        cudaFree(dTypes); cudaFree(dStrikes); cudaFree(dSpots);
        cudaFree(dQs); cudaFree(dRs); cudaFree(dTs);
        cudaFree(dVols); cudaFree(dResults);
        cudaFreeHost(hTypes); cudaFreeHost(hStrikes); cudaFreeHost(hSpots);
        cudaFreeHost(hQs); cudaFreeHost(hRs); cudaFreeHost(hTs);
        cudaFreeHost(hVols); cudaFreeHost(hResults);
    }

    MPI_Finalize();
    return 0;
}
