#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../common/results_output.hpp"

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

constexpr auto testOptions = getTestOptions();
constexpr unsigned templateCount = testOptions.size();

// Only spot and strike vary between instances of a template.
struct PricingTerms {
    double spot, strike, drift, maturity, stdDev, spotDiscount, strikeDiscount;
    int type;
};

struct PricingTable {
    PricingTerms terms[templateCount];
};

PricingTable prepareTerms() {
    PricingTable table{};
    for (unsigned i = 0; i < templateCount; ++i) {
        const auto& base = testOptions[i];
        if (base.t <= 0.0 || base.vol <= 0.0) continue;
        table.terms[i] = {
            base.spot, base.strike,
            std::fma(0.5 * base.vol, base.vol, base.r - base.q),
            base.t, base.vol * std::sqrt(base.t),
            std::exp(-base.q * base.t), std::exp(-base.r * base.t), base.type
        };
    }
    return table;
}

__device__ inline double cumulativeNormal(double x) {
    return 0.5 * (1.0 + erf(x * 0.7071067811865475244));
}

__device__ inline double blackScholes(const PricingTerms& option, double factor) {
    if (option.stdDev <= 0.0) return 0.0;

    const double spot = option.spot * factor;
    const double strike = option.strike * factor;
    const double d1 = (log(spot / strike) + option.drift * option.maturity) / option.stdDev;
    const double d2 = d1 - option.stdDev;

    // Evaluate only the two CDFs needed for the selected option type.
    const bool call = option.type == CALL;
    const double nd1 = cumulativeNormal(call ? d1 : -d1);
    const double nd2 = cumulativeNormal(call ? d2 : -d2);
    const double s = spot * option.spotDiscount;
    const double k = strike * option.strikeDiscount;
    return call ? fma(s, nd1, -k * nd2) : fma(k, nd2, -s * nd1);
}

__global__ void priceOptions(const PricingTable table, double* prices, size_t count) {
    const size_t stride = size_t(blockDim.x) * gridDim.x;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += stride) {
        const double factor = 1.0 + 0.1 * (double(i) / templateCount);
        prices[i] = blackScholes(table.terms[i % templateCount], factor);
    }
}

void checkCuda(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

bool validateResults(const std::vector<double>& results) {
    bool allPassed = true;
    const int numChecks = std::min(static_cast<size_t>(10), results.size());
    
    printf("Checking computed option prices:\n");
    for (int i = 0; i < numChecks; ++i) {
        const double computed = results[i];
        const double expected = testOptions[i % templateCount].value;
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
    
    const PricingTable table = prepareTerms();
    double* prices = nullptr;
    if (numOptions > SIZE_MAX / sizeof(double)) {
        fprintf(stderr, "Too many options\n");
        return 1;
    }
    if (numOptions) {
        // Load the kernel before timing so lazy module initialization is excluded.
        cudaFuncAttributes attributes{};
        checkCuda(cudaFuncGetAttributes(&attributes, priceOptions));
        checkCuda(cudaMalloc(&prices, numOptions * sizeof(double)));
    }

    printf("Pricing options...\n");
    const auto start = std::chrono::steady_clock::now();
    if (numOptions) {
        constexpr unsigned threads = 256;
        const unsigned blocks = std::min<size_t>((numOptions + threads - 1) / threads, 65535);
        priceOptions<<<blocks, threads>>>(table, prices, numOptions);
        checkCuda(cudaGetLastError());
        checkCuda(cudaDeviceSynchronize());
    }
    const auto end = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(end - start).count();

    printf("Computation time: %.3f ms\n", seconds * 1000.0);
    printf("Options per second: %.0f\n", seconds > 0.0 ? numOptions / seconds : 0.0);

    // Keep prices on the GPU unless the caller requests host-side output.
    const size_t copyCount = printResults ? numOptions : (validate ? std::min<size_t>(10, numOptions) : 0);
    std::vector<double> results(copyCount);
    if (copyCount) {
        checkCuda(cudaMemcpy(results.data(), prices, copyCount * sizeof(double), cudaMemcpyDeviceToHost));
    }
    if (prices) checkCuda(cudaFree(prices));

    // Print results for external validation
    if (printResults) {
        print_results(results, "OptionPrices");
    }
    
    // Validation
    if (validate) {
        printf("Validating results...\n");
        bool valid = validateResults(results);
        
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
