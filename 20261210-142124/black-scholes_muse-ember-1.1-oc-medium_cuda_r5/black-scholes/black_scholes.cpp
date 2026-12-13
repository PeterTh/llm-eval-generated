#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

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

// Standard normal cumulative distribution function (host)
inline double cumulativeNormal(const double x) noexcept {
    return 0.5 * (1.0 + std::erf(x * M_SQRT1_2));
}

// Standard normal probability density function (host)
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

// ---------------------------------------------------------------------------
// CUDA kernel
// ---------------------------------------------------------------------------
// One thread prices one option; all arithmetic is double precision,
// mirroring the host formula above (same d1/d2, same erf-based CDF,
// same discounts).  Inputs are stored in SoA layout on the device
// (spot[], strike[], q[], r[], t[], vol[], type[]) so that warps load
// coalesced, contiguous data instead of strided AoS records.
// ---------------------------------------------------------------------------

__device__ __forceinline__ double cumulativeNormalDev(const double x) noexcept {
    return 0.5 * (1.0 + ::erf(x * M_SQRT1_2));
}

__global__ void __launch_bounds__(256)
blackScholesKernel(const double* __restrict__ spot,
                   const double* __restrict__ strike,
                   const double* __restrict__ q,
                   const double* __restrict__ r,
                   const double* __restrict__ t,
                   const double* __restrict__ vol,
                   const int* __restrict__ type,
                   double* __restrict__ out,
                   const size_t n) {
    const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (i >= n) return;

    const double S = spot[i];
    const double K = strike[i];
    const double rr = r[i];
    const double qq = q[i];
    const double T = t[i];
    const double sigma = vol[i];

    if (T <= 0.0 || sigma <= 0.0) {
        out[i] = 0.0;
        return;
    }

    const double sqrtT = ::sqrt(T);
    const double sigmaSqrtT = sigma * sqrtT;
    const double d1 = (::log(S / K) + (rr - qq + 0.5 * sigma * sigma) * T) / sigmaSqrtT;
    const double d2 = d1 - sigmaSqrtT;

    const double Nd1 = cumulativeNormalDev(d1);
    const double Nd2 = cumulativeNormalDev(d2);
    const double discount = ::exp(-rr * T);
    const double discQ = ::exp(-qq * T);

    double price;
    if (type[i] == CALL) {
        price = S * discQ * Nd1 - K * discount * Nd2;
    } else { // PUT
        price = K * discount * cumulativeNormalDev(-d2) - S * discQ * cumulativeNormalDev(-d1);
    }
    out[i] = price;
}

#define CUDA_CHECK(expr)                                                       \
    do {                                                                       \
        cudaError_t err_ = (expr);                                             \
        if (err_ != cudaSuccess) {                                             \
            printf("CUDA error at %s:%d: %s\n", __FILE__, __LINE__,            \
                   cudaGetErrorString(err_));                                  \
        }                                                                      \
    } while (0)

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
            printUsage(argv[0]);
            return 0;
        } else {
            printf("Unknown option: %s\n", argv[i]);
            printUsage(argv[0]);
            return 1;
        }
    }

    printf("Black-Scholes Option Pricing Benchmark\n");
    printf("Number of options: %zu\n", numOptions);
    printf("Validation: %s\n", validate ? "enabled" : "disabled");

    // Generate options
    std::vector<OptionInput> options;
    generateOptions(options, numOptions);

    // Allocate results
    std::vector<double> results(numOptions);

    long long durationUs = 0;

    if (numOptions > 0) {
        const size_t n = numOptions;
        constexpr unsigned block = 256;
        const size_t grid = (n + block - 1) / block;

        // --- Device setup (outside the timed region) ---
        CUDA_CHECK(cudaSetDevice(0));

        // Single pinned host buffer for all SoA inputs and a single
        // pinned buffer for the results: enables truly asynchronous
        // DMA transfers.  Layout: 6 double arrays of length n followed
        // by one int array of length n (naturally 8-byte aligned total).
        const size_t inDoubles = 6 * n;
        const size_t inBytes = inDoubles * sizeof(double) + n * sizeof(int);
        const size_t outBytes = n * sizeof(double);

        double* hIn = nullptr;
        double* hOut = nullptr;
        double* dIn = nullptr;
        double* dOut = nullptr;
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&hIn), inBytes, cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&hOut), outBytes, cudaHostAllocDefault));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dIn), inBytes));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dOut), outBytes));

        // Split into SoA fields and fill from the AoS options
        // (value/tol are not needed by the kernel).
        double* hSpot   = hIn;
        double* hStrike = hIn + n;
        double* hQ      = hIn + 2 * n;
        double* hR      = hIn + 3 * n;
        double* hT      = hIn + 4 * n;
        double* hVol    = hIn + 5 * n;
        int*    hType   = reinterpret_cast<int*>(hIn + inDoubles);

        for (size_t i = 0; i < n; ++i) {
            hSpot[i]   = options[i].spot;
            hStrike[i] = options[i].strike;
            hQ[i]      = options[i].q;
            hR[i]      = options[i].r;
            hT[i]      = options[i].t;
            hVol[i]    = options[i].vol;
            hType[i]   = options[i].type;
        }

        double* dSpot   = dIn;
        double* dStrike = dIn + n;
        double* dQ      = dIn + 2 * n;
        double* dR      = dIn + 3 * n;
        double* dT      = dIn + 4 * n;
        double* dVol    = dIn + 5 * n;
        int*    dType   = reinterpret_cast<int*>(dIn + inDoubles);

        cudaStream_t stream;
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

        // Warm-up: load the kernel / initialise the CUDA context so the
        // first timed launch does not pay JIT/module-load cost.
        blackScholesKernel<<<1, block, 0, stream>>>(dSpot, dStrike, dQ, dR, dT, dVol, dType, dOut, std::min<size_t>(n, block));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        // --- Timed region: H2D + kernel + D2H on one stream ---
        printf("Pricing options...\n");
        auto start = std::chrono::high_resolution_clock::now();

        CUDA_CHECK(cudaMemcpyAsync(dIn, hIn, inBytes, cudaMemcpyHostToDevice, stream));
        blackScholesKernel<<<static_cast<unsigned>(grid), block, 0, stream>>>(
            dSpot, dStrike, dQ, dR, dT, dVol, dType, dOut, n);
        CUDA_CHECK(cudaMemcpyAsync(hOut, dOut, outBytes, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        auto end = std::chrono::high_resolution_clock::now();
        durationUs = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();

        // Pinned results -> ordinary host vector for printing/validation
        std::memcpy(results.data(), hOut, outBytes);

        CUDA_CHECK(cudaStreamDestroy(stream));
        CUDA_CHECK(cudaFree(dIn));
        CUDA_CHECK(cudaFree(dOut));
        CUDA_CHECK(cudaFreeHost(hIn));
        CUDA_CHECK(cudaFreeHost(hOut));
    } else {
        printf("Pricing options...\n");
        durationUs = 0;
    }

    printf("Computation time: %.3f ms\n", durationUs / 1000.0);
    if (durationUs > 0) {
        printf("Options per second: %.0f\n", numOptions / (durationUs / 1e6));
    } else {
        printf("Options per second: 0\n");
    }

    if (printResults) {
        print_results(results, "OptionPrices");
    }

    if (validate) {
        printf("Validating results...\n");
        bool valid = validateResults(options, results);

        if (valid) {
            printf("Validation: PASSED\n");
            return 0;
        } else {
            printf("Validation: FAILED\n");
            return 1;
        }
    }

    return 0;
}
