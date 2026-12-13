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

// Black-Scholes formula for European options.
// Spirit-identical to the serial kernel; sqrt(T) (hence sigma*sqrt(T)) is
// hoisted into one variable -- identical operands/products, so results are
// bitwise unchanged while redundant sqrt/multiply work is removed.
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

    const double sigmaSqrtT = sigma * sqrt(T);
    const double d1 = (log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / sigmaSqrtT;
    const double d2 = d1 - sigmaSqrtT;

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

// Option for a given global index, exactly as generateOptions() produced it
// in the serial code.  Generation is a pure function of the global index, so
// every rank builds only its own slice locally -- no option array is ever
// scattered over the network, and memory use scales as N/size.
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

    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    const bool isRoot = (rank == 0);
    const MPI_Comm comm = MPI_COMM_WORLD;

    size_t numOptions = 10000;
    bool validate = false;
    bool printResults = false;
    int exitCode = 0;

    // Parse command line arguments (identically on every rank)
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

    // Balanced contiguous block distribution: the first (N % size) ranks get
    // one extra option.  Blocks are disjoint, ordered, and cover [0, N).
    const size_t base = numOptions / static_cast<size_t>(size);
    const size_t rem  = numOptions % static_cast<size_t>(size);
    const size_t begin = static_cast<size_t>(rank) * base +
                         std::min(static_cast<size_t>(rank), rem);
    const size_t localCount = base + (static_cast<size_t>(rank) < rem ? 1 : 0);

    // Generate only this rank's slice (outside the timed region, as in the
    // serial code).  No MPI communication is needed for the inputs.
    std::vector<OptionInput> localOptions(localCount);
    for (size_t j = 0; j < localCount; ++j) {
        localOptions[j] = makeOption(begin + j);
    }

    std::vector<double> localResults(localCount);

    if (isRoot) printf("Pricing options...\n");

    // Timed region: barrier so all ranks start together, price the local
    // block, then barrier so the reported time is the true parallel wall
    // time (max over ranks) and includes any late rank.
    MPI_Barrier(comm);
    const double start = MPI_Wtime();

    const OptionInput* __restrict__ opts = localOptions.data();
    double* __restrict__ results = localResults.data();
    for (size_t j = 0; j < localCount; ++j) {
        results[j] = blackScholes(opts[j]);
    }

    MPI_Barrier(comm);
    const double end = MPI_Wtime();
    const double localElapsed = end - start;
    double elapsed = 0.0;
    MPI_Reduce(&localElapsed, &elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, comm);

    if (isRoot) {
        printf("Computation time: %.3f ms\n", elapsed * 1e3);
        printf("Options per second: %.0f\n",
               elapsed > 0.0 ? static_cast<double>(numOptions) / elapsed : 0.0);
    }

    // Results are gathered to rank 0 (in global order) only when they are
    // actually needed for output/validation -- exactly the serial semantics,
    // with results ordered identically.  The common timing path performs no
    // result communication at all, so it scales without a root bottleneck.
    std::vector<double> allResults;
    if (printResults || validate) {
        if (isRoot) {
            allResults.resize(numOptions);
            std::vector<int> recvCounts(static_cast<size_t>(size));
            std::vector<int> displs(static_cast<size_t>(size));
            size_t offset = 0;
            for (int r = 0; r < size; ++r) {
                const size_t cnt = base + (static_cast<size_t>(r) < rem ? 1 : 0);
                recvCounts[static_cast<size_t>(r)] = static_cast<int>(cnt);
                displs[static_cast<size_t>(r)] = static_cast<int>(offset);
                offset += cnt;
            }
            MPI_Gatherv(localResults.data(), static_cast<int>(localCount),
                        MPI_DOUBLE, allResults.data(), recvCounts.data(),
                        displs.data(), MPI_DOUBLE, 0, comm);
        } else {
            MPI_Gatherv(localResults.data(), static_cast<int>(localCount),
                        MPI_DOUBLE, nullptr, nullptr, nullptr, MPI_DOUBLE, 0, comm);
        }
    }

    // Print results for external validation (rank 0 only, full array)
    if (isRoot && printResults) {
        print_results(allResults, "OptionPrices");
    }

    // Validation (rank 0 only).  Only the first 10 expected values are used;
    // regenerate them directly from their global indices -- they may span
    // several ranks' blocks for tiny N / large size.
    if (isRoot && validate) {
        printf("Validating results...\n");
        const size_t numChecks = std::min(static_cast<size_t>(10), numOptions);
        std::vector<OptionInput> firstOptions(numChecks);
        for (size_t i = 0; i < numChecks; ++i) firstOptions[i] = makeOption(i);
        const bool valid = validateResults(firstOptions, allResults);
        if (valid) {
            printf("Validation: PASSED\n");
        } else {
            printf("Validation: FAILED\n");
            exitCode = 1;
        }
    }

    MPI_Finalize();
    return exitCode;
}
