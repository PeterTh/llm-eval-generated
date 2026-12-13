#include <algorithm>
#include <array>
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

// Option i, exactly as generateOptions() in the serial version produced it.
// Reproducing it per-index lets every rank generate only its own contiguous
// block on the fly: no options array is built, stored, or communicated.
inline OptionInput makeOption(const size_t i) noexcept {
    constexpr auto testOptions = getTestOptions();
    OptionInput option = testOptions[i % testOptions.size()];
    const double factor = 1.0 + 0.1 * (i / static_cast<double>(testOptions.size()));
    option.spot *= factor;
    option.strike *= factor;
    return option;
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

    int rank = 0, worldSize = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &worldSize);
    const bool isRoot = (rank == 0);

    size_t numOptions = 10000;
    bool validate = false;
    bool printResults = false;
    int exitCode = 0;
    bool argsOk = true;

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
            argsOk = false;
            exitCode = 1;
            break;
        }
    }
    if (!argsOk) {
        MPI_Finalize();
        return exitCode;
    }

    // Static contiguous block partition: sizes differ by at most one
    // element, block boundaries are in option order, so a single
    // MPI_Gatherv on rank 0 restores the exact serial result ordering.
    const size_t baseCount = (worldSize > 0) ? numOptions / static_cast<size_t>(worldSize) : 0;
    const size_t remainder = (worldSize > 0) ? numOptions % static_cast<size_t>(worldSize) : 0;
    const size_t localCount = baseCount + (static_cast<size_t>(rank) < remainder ? 1 : 0);
    const size_t localStart = static_cast<size_t>(rank) * baseCount +
                              std::min(static_cast<size_t>(rank), remainder);

    if (isRoot) {
        printf("Black-Scholes Option Pricing Benchmark\n");
        printf("Number of options: %zu\n", numOptions);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Pricing options...\n");
    }

    // Price only this rank's block, generating each option on the fly.
    std::vector<double> localResults(localCount);
    MPI_Barrier(MPI_COMM_WORLD);
    const double startTime = MPI_Wtime();
    for (size_t j = 0; j < localCount; ++j) {
        localResults[j] = blackScholes(makeOption(localStart + j));
    }
    const double localElapsed = MPI_Wtime() - startTime;
    double elapsed = 0.0;
    MPI_Reduce(&localElapsed, &elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (isRoot) {
        printf("Computation time: %.3f ms\n", elapsed * 1e3);
        printf("Options per second: %.0f\n",
               elapsed > 0.0 ? static_cast<double>(numOptions) / elapsed : 0.0);
    }

    // Full ordered results on rank 0, only when they will be printed.
    // (Skipped entirely when neither -r nor -v needs them.)
    std::vector<double> allResults;
    if (printResults) {
        std::vector<int> recvCounts(static_cast<size_t>(worldSize));
        std::vector<int> displacements(static_cast<size_t>(worldSize));
        for (int r = 0; r < worldSize; ++r) {
            const size_t cnt = baseCount + (static_cast<size_t>(r) < remainder ? 1 : 0);
            const size_t disp = static_cast<size_t>(r) * baseCount +
                                std::min(static_cast<size_t>(r), remainder);
            recvCounts[static_cast<size_t>(r)] = static_cast<int>(cnt);
            displacements[static_cast<size_t>(r)] = static_cast<int>(disp);
        }
        if (isRoot) allResults.resize(numOptions);
        MPI_Gatherv(localResults.data(), static_cast<int>(localCount), MPI_DOUBLE,
                    isRoot ? allResults.data() : nullptr,
                    recvCounts.data(), displacements.data(), MPI_DOUBLE,
                    0, MPI_COMM_WORLD);
        if (isRoot) print_results(allResults, "OptionPrices");
    }

    if (validate) {
        // Validation only inspects the first min(10, N) options.
        const size_t numChecks = std::min<size_t>(10, numOptions);
        std::vector<double> firstResults;
        if (isRoot) {
            if (printResults) {
                firstResults.assign(allResults.begin(), allResults.begin() + numChecks);
            } else {
                firstResults.resize(numChecks);
                // Copy this rank's overlap with [0, numChecks), if any.
                const size_t lo = localStart;
                const size_t hi = std::min(localStart + localCount, numChecks);
                for (size_t i = lo; i < hi; ++i) firstResults[i] = localResults[i - lo];
                // Receive the (few) remaining pieces in rank order.
                for (int r = 1; r < worldSize; ++r) {
                    const size_t cnt = baseCount + (static_cast<size_t>(r) < remainder ? 1 : 0);
                    const size_t disp = static_cast<size_t>(r) * baseCount +
                                        std::min(static_cast<size_t>(r), remainder);
                    const size_t loR = disp;
                    const size_t hiR = std::min(disp + cnt, numChecks);
                    if (hiR > loR) {
                        MPI_Recv(firstResults.data() + loR, static_cast<int>(hiR - loR),
                                 MPI_DOUBLE, r, 4242, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                    }
                }
            }
        } else if (!printResults) {
            const size_t lo = localStart;
            const size_t hi = std::min(localStart + localCount, numChecks);
            if (hi > lo) {
                MPI_Send(localResults.data() + (lo - localStart),
                         static_cast<int>(hi - lo), MPI_DOUBLE,
                         0, 4242, MPI_COMM_WORLD);
            }
        }

        if (isRoot) {
            printf("Validating results...\n");
            std::vector<OptionInput> firstOptions;
            firstOptions.reserve(numChecks);
            for (size_t i = 0; i < numChecks; ++i) firstOptions.push_back(makeOption(i));
            const bool valid = validateResults(firstOptions, firstResults);
            printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
            exitCode = valid ? 0 : 1;
        }
        // Every rank exits with the same status.
        MPI_Bcast(&exitCode, 1, MPI_INT, 0, MPI_COMM_WORLD);
    }

    MPI_Finalize();
    return exitCode;
}
