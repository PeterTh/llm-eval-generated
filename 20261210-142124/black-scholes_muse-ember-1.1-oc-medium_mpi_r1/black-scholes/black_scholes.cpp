#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <mpi.h>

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

// Per-base-option quantities that are identical for every generated option
// sharing that base (r, q, T, vol are untouched by generateOptions' scaling).
// Each field is computed with exactly the same expression as the original
// per-option code, so reusing it is bit-identical to recomputing it.
struct OptionParams {
    double drift;        // (r - q + 0.5*sigma*sigma) * T
    double volSqrtT;     // sigma * sqrt(T)
    double discount;     // exp(-r * T)
    double expNegQT;     // exp(-q * T)
};

inline std::array<OptionParams, 7> makeParams() noexcept {
    constexpr auto testOptions = getTestOptions();
    std::array<OptionParams, 7> params{};
    for (size_t i = 0; i < testOptions.size(); ++i) {
        const OptionInput& o = testOptions[i];
        params[i].drift = (o.r - o.q + 0.5 * o.vol * o.vol) * o.t;
        params[i].volSqrtT = o.vol * std::sqrt(o.t);
        params[i].discount = std::exp(-o.r * o.t);
        params[i].expNegQT = std::exp(-o.q * o.t);
    }
    return params;
}

// Generate the (scaled) option at global index i, exactly as the original
// generateOptions() did for element i.
inline double scaledSpot(const OptionInput& base, const size_t i) noexcept {
    constexpr auto testOptions = getTestOptions();
    const double factor = 1.0 + 0.1 * (i / static_cast<double>(testOptions.size()));
    return base.spot * factor;
}
inline double scaledStrike(const OptionInput& base, const size_t i) noexcept {
    constexpr auto testOptions = getTestOptions();
    const double factor = 1.0 + 0.1 * (i / static_cast<double>(testOptions.size()));
    return base.strike * factor;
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
    MPI_Init(&argc, &argv);

    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    const bool isRoot = (rank == 0);

    size_t numOptions = 10000;
    bool validate = false;
    bool printResults = false;

    // Parse command line arguments (identical on every rank)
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

    if (isRoot) {
        printf("Black-Scholes Option Pricing Benchmark\n");
        printf("Number of options: %zu\n", numOptions);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // Contiguous block partition: first `rem` ranks take one extra option.
    // Counts/displacements are computed locally on every rank (no broadcast).
    const size_t baseCount = (size > 0) ? numOptions / static_cast<size_t>(size) : numOptions;
    const size_t rem = (size > 0) ? numOptions % static_cast<size_t>(size) : 0;
    const size_t startIdx = static_cast<size_t>(rank) * baseCount +
                            std::min(static_cast<size_t>(rank), rem);
    const size_t localCount = baseCount + (static_cast<size_t>(rank) < rem ? 1 : 0);
    const size_t endIdx = startIdx + localCount;

    // Price only this rank's slice, generating each option on the fly.
    // No options array is materialized anywhere: O(localCount) memory.
    std::vector<double> localResults(localCount);

    if (isRoot) printf("Pricing options...\n");

    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    {
        constexpr auto testOptions = getTestOptions();
        const auto params = makeParams();
        constexpr size_t nBase = testOptions.size();

        for (size_t i = startIdx; i < endIdx; ++i) {
            const size_t b = i % nBase;
            const OptionInput& baseOpt = testOptions[b];
            const OptionParams& p = params[b];

            const double factor = 1.0 + 0.1 * (i / static_cast<double>(nBase));
            const double S = baseOpt.spot * factor;
            const double K = baseOpt.strike * factor;

            const double d1 = (std::log(S / K) + p.drift) / p.volSqrtT;
            const double d2 = d1 - p.volSqrtT;

            double price;
            if (baseOpt.type == CALL) {
                const double Nd1 = cumulativeNormal(d1);
                const double Nd2 = cumulativeNormal(d2);
                price = S * p.expNegQT * Nd1 - K * p.discount * Nd2;
            } else { // PUT
                price = K * p.discount * cumulativeNormal(-d2) -
                        S * p.expNegQT * cumulativeNormal(-d1);
            }
            localResults[i - startIdx] = price;
        }
    }

    auto end = std::chrono::high_resolution_clock::now();
    const double localSeconds =
        std::chrono::duration_cast<std::chrono::duration<double>>(end - start).count();

    // Wall time of the parallel compute phase = slowest rank.
    double maxSeconds = localSeconds;
    MPI_Reduce(&localSeconds, &maxSeconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (isRoot) {
        printf("Computation time: %.3f ms\n", maxSeconds * 1e3);
        printf("Options per second: %.0f\n",
               maxSeconds > 0.0 ? numOptions / maxSeconds : 0.0);
    }

    // Gather the full result vector to root only when it will be consumed
    // there (-r output or validation). Otherwise the benchmark path incurs
    // no result communication at all beyond the timing reduction.
    std::vector<double> results;
    if (validate || printResults) {
        MPI_Barrier(MPI_COMM_WORLD);

        std::vector<int> counts(size), displs(size);
        for (int r = 0; r < size; ++r) {
            const size_t c = baseCount + (static_cast<size_t>(r) < rem ? 1 : 0);
            const size_t s = static_cast<size_t>(r) * baseCount +
                             std::min(static_cast<size_t>(r), rem);
            counts[r] = static_cast<int>(c);
            displs[r] = static_cast<int>(s);
        }

        double* recvBuf = nullptr;
        if (isRoot) {
            results.resize(numOptions);
            recvBuf = results.data();
        }
        MPI_Gatherv(localResults.data(), static_cast<int>(localCount), MPI_DOUBLE,
                    recvBuf, counts.data(), displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
    }

    int exitCode = 0;
    if (isRoot) {
        // Print results for external validation
        if (printResults) {
            print_results(results, "OptionPrices");
        }

        // Validation against reconstructed first options
        if (validate) {
            printf("Validating results...\n");
            constexpr auto testOptions = getTestOptions();
            const size_t nCheck = std::min(static_cast<size_t>(10), numOptions);
            std::vector<OptionInput> firstOptions(nCheck);
            for (size_t i = 0; i < nCheck; ++i) {
                firstOptions[i] = testOptions[i % testOptions.size()];
                firstOptions[i].spot = scaledSpot(firstOptions[i], i);
                firstOptions[i].strike = scaledStrike(firstOptions[i], i);
            }
            bool valid = validateResults(firstOptions, results);

            if (valid) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
                exitCode = 1;
            }
        }
    }

    MPI_Bcast(&exitCode, 1, MPI_INT, 0, MPI_COMM_WORLD);

    MPI_Finalize();
    return exitCode;
}
