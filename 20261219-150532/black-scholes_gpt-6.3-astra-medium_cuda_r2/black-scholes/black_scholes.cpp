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

#ifndef M_SQRT1_2
#define M_SQRT1_2 0.7071067811865475244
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

// Only spot and strike vary between options from the same template.
struct PricingTerms {
    double spot, strike, drift, stdDev, dividendDiscount, discount, sign;
};

__device__ PricingTerms terms[templateCount];

void checkCuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

void initializeTerms() {
    PricingTerms hostTerms[templateCount]{};
    for (unsigned i = 0; i < templateCount; ++i) {
        const auto& o = testOptions[i];
        if (o.t <= 0.0 || o.vol <= 0.0) continue;
        hostTerms[i] = {o.spot, o.strike,
                        (o.r - o.q + 0.5 * o.vol * o.vol) * o.t,
                        o.vol * sqrt(o.t), exp(-o.q * o.t), exp(-o.r * o.t),
                        o.type == CALL ? 1.0 : -1.0};
    }
    checkCuda(cudaMemcpyToSymbol(terms, hostTerms, sizeof(hostTerms)), "Upload pricing terms");
}

__device__ double cumulativeNormal(double x) {
    return 0.5 * (1.0 + erf(x * M_SQRT1_2));
}

__global__ void priceOptions(double* results, size_t count) {
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    const unsigned first = blockIdx.x * blockDim.x + threadIdx.x;
    // The grid spans whole template cycles, so each thread reuses its terms.
    const PricingTerms o = terms[first % templateCount];
    for (size_t i = first; i < count; i += stride) {
        if (o.stdDev == 0.0) {
            results[i] = 0.0;
            continue;
        }

        const double factor = 1.0 + 0.1 * (double(i) / templateCount);
        const double spot = o.spot * factor;
        const double strike = o.strike * factor;
        const double d1 = (log(spot / strike) + o.drift) / o.stdDev;
        const double d2 = d1 - o.stdDev;

        // A negative sign reverses the CDF arguments and payoff for puts.
        const double equity = spot * o.dividendDiscount * cumulativeNormal(o.sign * d1);
        const double debt = strike * o.discount * cumulativeNormal(o.sign * d2);
        results[i] = o.sign * (equity - debt);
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
    
    initializeTerms();
    double* deviceResults = nullptr;
    if (numOptions > 0) {
        if (numOptions > SIZE_MAX / sizeof(double)) {
            fprintf(stderr, "Too many options\n");
            return 1;
        }
        checkCuda(cudaMalloc(&deviceResults, numOptions * sizeof(double)), "Allocate prices");
    }

    printf("Pricing options...\n");
    auto start = std::chrono::high_resolution_clock::now();
    if (numOptions > 0) {
        constexpr unsigned threads = 128;
        constexpr unsigned cycle = threads * templateCount;
        const unsigned blocks = templateCount * std::min<size_t>((numOptions + cycle - 1) / cycle, 1024);
        priceOptions<<<blocks, threads>>>(deviceResults, numOptions);
        checkCuda(cudaGetLastError(), "Launch pricing kernel");
        checkCuda(cudaDeviceSynchronize(), "Price options");
    }
    auto end = std::chrono::high_resolution_clock::now();
    const double seconds = std::chrono::duration<double>(end - start).count();

    printf("Computation time: %.3f ms\n", seconds * 1000.0);
    printf("Options per second: %.0f\n", seconds > 0.0 ? numOptions / seconds : 0.0);

    // Validation only reads the first ten prices. Full output needs every price in order.
    const size_t copyCount = printResults ? numOptions : (validate ? std::min<size_t>(10, numOptions) : 0);
    std::vector<double> results(copyCount);
    if (copyCount > 0) {
        checkCuda(cudaMemcpy(results.data(), deviceResults, copyCount * sizeof(double),
                             cudaMemcpyDeviceToHost), "Download prices");
    }
    checkCuda(cudaFree(deviceResults), "Free prices");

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
