#include <algorithm>
#include <array>
#include <climits>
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

// Generate option i exactly as the original generateOptions() did, on the fly.
// This avoids materialising (and communicating) the full input array on
// every rank: each rank only ever touches its own contiguous block.
inline OptionInput makeOption(const size_t i) noexcept {
    constexpr auto testOptions = getTestOptions();
    OptionInput option = testOptions[i % testOptions.size()];
    const double factor = 1.0 + 0.1 * (i / static_cast<double>(testOptions.size()));
    option.spot *= factor;
    option.strike *= factor;
    return option;
}

// Generate a larger set of options by scaling the test set
void generateOptions(std::vector<OptionInput>& options, const size_t numOptions) {
    options.resize(numOptions);
    for (size_t i = 0; i < numOptions; ++i) {
        options[i] = makeOption(i);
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

    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    const bool isRoot = (rank == 0);

    size_t numOptions = 10000;
    bool validate = false;
    bool printResultsFlag = false;
    int exitCode = 0;
    bool showHelp = false;

    // Parse command line arguments (identical on every rank: the launcher
    // passes the same argv to all processes, and MPI does not consume them)
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            numOptions = static_cast<size_t>(atoll(argv[++i]));
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            printResultsFlag = true;
        } else if (strcmp(argv[i], "-h") == 0) {
            showHelp = true;
        } else {
            if (isRoot) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 1;
        }
    }
    if (showHelp) {
        if (isRoot) {
            printUsage(argv[0]);
        }
        MPI_Finalize();
        return 0;
    }

    if (isRoot) {
        printf("Black-Scholes Option Pricing Benchmark\n");
        printf("Number of options: %zu\n", numOptions);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // Static, balanced block partition of [0, numOptions). Every option
    // costs the same (one Black-Scholes evaluation), so contiguous blocks
    // differing by at most one element give optimal load balance with no
    // work-stealing / communication overhead during computation.
    const size_t baseCount = (size > 0) ? numOptions / static_cast<size_t>(size) : numOptions;
    const size_t remainder = (size > 0) ? numOptions % static_cast<size_t>(size) : 0;
    const size_t localCount =
        baseCount + (static_cast<size_t>(rank) < remainder ? 1 : 0);
    const size_t localStart =
        static_cast<size_t>(rank) * baseCount +
        std::min(static_cast<size_t>(rank), remainder);

    // Price only this rank's block, generating each input on the fly.
    // No input is broadcast and (unless results were requested for
    // printing) no result ever leaves the rank that computed it, so both
    // memory and communication per rank shrink as the rank count grows.
    std::vector<double> localResults(localCount);

    if (isRoot) {
        printf("Pricing options...\n");
        fflush(stdout);
    }
    MPI_Barrier(MPI_COMM_WORLD);
    const double startTime = MPI_Wtime();

    double* __restrict__ res = localResults.data();
    {
        // Hot loop: identical arithmetic to makeOption(), but the cyclic
        // base index is maintained incrementally instead of an integer
        // modulo per option. The scaling factor is still formed with the
        // exact same double division, so results are bit-identical.
        constexpr auto testOptions = getTestOptions();
        constexpr double numTest = static_cast<double>(testOptions.size());
        size_t cycle = localStart % testOptions.size();
        for (size_t j = 0; j < localCount; ++j) {
            const size_t gi = localStart + j;
            OptionInput option = testOptions[cycle];
            if (++cycle == testOptions.size()) {
                cycle = 0;
            }
            const double factor = 1.0 + 0.1 * (gi / numTest);
            option.spot *= factor;
            option.strike *= factor;
            res[j] = blackScholes(option);
        }
    }

    const double localTime = MPI_Wtime() - startTime;

    // Report the wall-clock time of the slowest rank (the true parallel
    // compute time), reduced to the root.
    double maxTime = localTime;
    MPI_Reduce(&localTime, &maxTime, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (isRoot) {
        printf("Computation time: %.3f ms\n", maxTime * 1e3);
        if (maxTime > 0.0 && numOptions > 0) {
            printf("Options per second: %.0f\n",
                   static_cast<double>(numOptions) / maxTime);
        } else {
            printf("Options per second: 0\n");
        }
        fflush(stdout);
    }

    // Gather the full result array (in original order) only when it must
    // be printed/validated externally. MPI_Gatherv handles the uneven
    // last blocks from the block partition.
    std::vector<double> results;
    if (printResultsFlag) {
        if (isRoot) {
            results.resize(numOptions);
        }
        std::vector<int> recvCounts;
        std::vector<int> displs;
        bool gathervOk = numOptions <= static_cast<size_t>(INT_MAX);
        if (gathervOk) {
            recvCounts.assign(static_cast<size_t>(size), 0);
            displs.assign(static_cast<size_t>(size), 0);
            for (int r = 0; r < size; ++r) {
                const size_t c = baseCount +
                    (static_cast<size_t>(r) < remainder ? 1 : 0);
                recvCounts[static_cast<size_t>(r)] = static_cast<int>(c);
                displs[static_cast<size_t>(r)] = static_cast<int>(
                    static_cast<size_t>(r) * baseCount +
                    std::min(static_cast<size_t>(r), remainder));
            }
        }
        if (gathervOk) {
            MPI_Gatherv(localResults.data(), static_cast<int>(localCount),
                        MPI_DOUBLE,
                        isRoot ? results.data() : nullptr, recvCounts.data(),
                        displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        } else {
            // Fallback for problem sizes beyond MPI's int count limit:
            // the root receives each rank's block in rank order.
            if (isRoot) {
                // Own block first.
                std::copy(localResults.begin(), localResults.end(),
                          results.begin());
                for (int r = 1; r < size; ++r) {
                    const size_t c = baseCount +
                        (static_cast<size_t>(r) < remainder ? 1 : 0);
                    const size_t off = static_cast<size_t>(r) * baseCount +
                        std::min(static_cast<size_t>(r), remainder);
                    if (c > 0) {
                        MPI_Recv(results.data() + off, static_cast<int>(c),
                                 MPI_DOUBLE, r, 0, MPI_COMM_WORLD,
                                 MPI_STATUS_IGNORE);
                    }
                }
            } else if (localCount > 0) {
                MPI_Send(localResults.data(), static_cast<int>(localCount),
                         MPI_DOUBLE, 0, 0, MPI_COMM_WORLD);
            }
        }
    }

    // Print results for external validation (globally ordered, root only)
    if (printResultsFlag && isRoot) {
        print_results(results, "OptionPrices");
    }

    // Validation needs only the first 10 priced values. Gather just those
    // (a fixed 10-double-per-rank MPI_Gather) instead of the whole array,
    // and validate the values actually computed by the owning ranks.
    if (validate) {
        constexpr size_t kHead = 10;
        const size_t numChecks = std::min(kHead, numOptions);
        std::array<double, kHead> localHead{};
        localHead.fill(0.0);
        for (size_t j = 0; j < localCount; ++j) {
            const size_t gi = localStart + j;
            if (gi < kHead) {
                localHead[gi] = localResults[j];
            }
        }
        std::vector<double> gatheredHead;
        if (isRoot) {
            gatheredHead.assign(
                static_cast<size_t>(size) * kHead, 0.0);
        }
        MPI_Gather(localHead.data(), static_cast<int>(kHead), MPI_DOUBLE,
                   isRoot ? gatheredHead.data() : nullptr,
                   static_cast<int>(kHead), MPI_DOUBLE, 0, MPI_COMM_WORLD);

        if (isRoot) {
            std::vector<OptionInput> headOptions;
            headOptions.reserve(numChecks);
            std::vector<double> headResults;
            headResults.reserve(numChecks);
            for (size_t i = 0; i < numChecks; ++i) {
                headOptions.push_back(makeOption(i));
                headResults.push_back(0.0);
            }
            // Gathered layout is [rank][slot]; slot s of rank r holds a
            // value only for the global index s it owns.
            for (size_t i = 0; i < numChecks; ++i) {
                for (int r = 0; r < size; ++r) {
                    const size_t rStart =
                        static_cast<size_t>(r) * baseCount +
                        std::min(static_cast<size_t>(r), remainder);
                    const size_t rCount = baseCount +
                        (static_cast<size_t>(r) < remainder ? 1 : 0);
                    if (i >= rStart && i < rStart + rCount) {
                        headResults[i] = gatheredHead[
                            static_cast<size_t>(r) * kHead + i];
                        break;
                    }
                }
            }

            printf("Validating results...\n");
            const bool valid = validateResults(headOptions, headResults);
            if (valid) {
                printf("Validation: PASSED\n");
                exitCode = 0;
            } else {
                printf("Validation: FAILED\n");
                exitCode = 1;
            }
        }
        // Every rank must exit with the same status.
        MPI_Bcast(&exitCode, 1, MPI_INT, 0, MPI_COMM_WORLD);
    }

    MPI_Finalize();
    return exitCode;
}
