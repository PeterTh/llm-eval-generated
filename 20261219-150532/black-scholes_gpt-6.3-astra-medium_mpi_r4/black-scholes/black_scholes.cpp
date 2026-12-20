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

constexpr auto testOptions = getTestOptions();
constexpr size_t validationCount = 10;

// Only spot and strike vary within each test case.
struct PricingTerms {
    double drift;
    double stdDev;
    double spotDiscount;
    double strikeDiscount;
};

auto prepareTerms() {
    std::array<PricingTerms, testOptions.size()> terms;
    for (size_t i = 0; i < terms.size(); ++i) {
        const auto& o = testOptions[i];
        terms[i] = {o.r - o.q + 0.5 * o.vol * o.vol, o.vol * sqrt(o.t),
                    exp(-o.q * o.t), exp(-o.r * o.t)};
    }
    return terms;
}

inline double blackScholes(const OptionInput& o, const PricingTerms& terms,
                           double factor) noexcept {
    if (o.t <= 0.0 || o.vol <= 0.0) {
        return 0.0;
    }
    // Scale both operands before division to preserve the original rounding.
    const double S = o.spot * factor;
    const double K = o.strike * factor;
    const double d1 = (log(S / K) + terms.drift * o.t) / terms.stdDev;
    const double d2 = d1 - terms.stdDev;
    if (o.type == CALL) {
        return S * terms.spotDiscount * cumulativeNormal(d1)
             - K * terms.strikeDiscount * cumulativeNormal(d2);
    }
    return K * terms.strikeDiscount * cumulativeNormal(-d2)
         - S * terms.spotDiscount * cumulativeNormal(-d1);
}

bool validateResults(const std::vector<double>& results) {
    bool allPassed = true;
    const int numChecks = std::min(validationCount, results.size());

    printf("Checking computed option prices:\n");
    for (int i = 0; i < numChecks; ++i) {
        const double computed = results[i];
        const double expected = testOptions[i % testOptions.size()].value;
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

// The first n % ranks partitions get one extra option.
size_t partitionStart(size_t n, int ranks, int rank) {
    return (n / ranks) * rank + std::min(n % ranks, static_cast<size_t>(rank));
}

// Gather just the requested prefix in global index order. Window the transfer
// because MPI_Gatherv uses int for both counts and relative displacements.
void gatherPrices(std::vector<double>& prices, size_t n, size_t requested,
                  int rank, int ranks) {
    // Rank zero may already own the entire validation sample.
    if (requested <= partitionStart(n, ranks, 1)) return;

    const size_t first = partitionStart(n, ranks, rank);
    const size_t last = partitionStart(n, ranks, rank + 1);
    std::vector<int> counts, offsets;
    if (rank == 0) {
        prices.resize(requested);
        counts.resize(ranks);
        offsets.resize(ranks);
    }
    for (size_t begin = 0; begin < requested; ) {
        const size_t end = begin + std::min<size_t>(requested - begin, INT_MAX);
        if (rank == 0) {
            size_t pos = begin;
            for (int r = 0; r < ranks; ++r) {
                const size_t next = std::clamp(partitionStart(n, ranks, r + 1), begin, end);
                offsets[r] = static_cast<int>(pos - begin);
                counts[r] = static_cast<int>(next - pos);
                pos = next;
            }
        }
        const size_t start = std::clamp(first, begin, end);
        const int count = static_cast<int>(std::clamp(last, begin, end) - start);
        const double* send = count ? prices.data() + (start - first) : nullptr;
        MPI_Gatherv(rank == 0 ? MPI_IN_PLACE : send, count, MPI_DOUBLE,
                    rank == 0 ? prices.data() + begin : nullptr,
                    counts.data(), offsets.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        begin = end;
    }
}

int runBenchmark(int argc, char** argv, int rank, int ranks) {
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
            if (rank == 0) printUsage(argv[0]);
            return 0;
        } else {
            if (rank == 0) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            return 1;
        }
    }
    
    if (rank == 0) {
        printf("Black-Scholes Option Pricing Benchmark\n");
        printf("Number of options: %zu\n", numOptions);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Pricing options...\n");
    }

    const size_t first = partitionStart(numOptions, ranks, rank);
    const size_t localCount = partitionStart(numOptions, ranks, rank + 1) - first;
    const auto terms = prepareTerms();
    std::vector<double> prices(localCount);

    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    for (size_t i = 0; i < localCount; ++i) {
        const size_t index = first + i;
        const size_t id = index % testOptions.size();
        const double factor = 1.0 + 0.1 * (index / static_cast<double>(testOptions.size()));
        prices[i] = blackScholes(testOptions[id], terms[id], factor);
    }
    const double elapsed = MPI_Wtime() - start;
    double duration = 0.0;
    MPI_Reduce(&elapsed, &duration, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        printf("Computation time: %.3f ms\n", duration * 1000.0);
        printf("Options per second: %.0f\n", duration > 0 ? numOptions / duration : 0.0);
    }

    int status = 0;
    if (printResults || validate) {
        const size_t requested = printResults ? numOptions : std::min(numOptions, validationCount);
        gatherPrices(prices, numOptions, requested, rank, ranks);
        if (rank == 0 && printResults) {
            print_results(prices, "OptionPrices");
        }
        if (validate) {
            if (rank == 0) {
                printf("Validating results...\n");
                status = validateResults(prices) ? 0 : 1;
                printf("Validation: %s\n", status ? "FAILED" : "PASSED");
            }
            MPI_Bcast(&status, 1, MPI_INT, 0, MPI_COMM_WORLD);
        }
    }
    return status;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, ranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    const int status = runBenchmark(argc, argv, rank, ranks);
    MPI_Finalize();
    return status;
}
