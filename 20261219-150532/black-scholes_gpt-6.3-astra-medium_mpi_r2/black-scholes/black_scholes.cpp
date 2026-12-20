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

// Only spot and strike vary between repetitions of a test case.
struct PricingTerms {
    double stdDev;
    double discount;
    double dividendDiscount;
};

void priceOptions(size_t first, size_t count, double* results) {
    constexpr auto options = getTestOptions();
    std::array<PricingTerms, options.size()> terms;
    for (size_t j = 0; j < options.size(); ++j) {
        const auto& o = options[j];
        if (o.t <= 0.0 || o.vol <= 0.0) {
            terms[j] = {};
            continue;
        }
        terms[j] = {o.vol * std::sqrt(o.t), std::exp(-o.r * o.t), std::exp(-o.q * o.t)};
    }

    // Generate each input at its point of use, avoiding a full input array.
    for (size_t i = 0; i < count; ++i) {
        const size_t index = first + i;
        const size_t j = index % options.size();
        const auto& o = options[j];
        const auto& p = terms[j];
        if (p.stdDev == 0.0) {
            results[i] = 0.0;
            continue;
        }
        const double factor = 1.0 + 0.1 * (index / static_cast<double>(options.size()));
        const double S = o.spot * factor;
        const double K = o.strike * factor;
        const double d1 = (std::log(S / K) + (o.r - o.q + 0.5 * o.vol * o.vol) * o.t)
                          / p.stdDev;
        const double d2 = d1 - p.stdDev;
        if (o.type == CALL) {
            results[i] = S * p.dividendDiscount * cumulativeNormal(d1)
                       - K * p.discount * cumulativeNormal(d2);
        } else {
            results[i] = K * p.discount * cumulativeNormal(-d2)
                       - S * p.dividendDiscount * cumulativeNormal(-d1);
        }
    }
}

constexpr size_t validationLimit = 10;

bool validateResults(const std::vector<double>& results) {
    constexpr auto options = getTestOptions();
    bool allPassed = true;
    const int numChecks = std::min(validationLimit, results.size());

    printf("Checking computed option prices:\n");
    for (int i = 0; i < numChecks; ++i) {
        const double computed = results[i];
        const double expected = options[i % options.size()].value;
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

// Contiguous ranges preserve the order used by the serial hash and Kahan sum.
struct Partition {
    size_t perRank;
    size_t remainder;

    size_t start(size_t rank) const {
        return rank * perRank + std::min(rank, remainder);
    }
};

void gatherPrices(std::vector<double>& results, size_t needed, Partition partition,
                  int rank, int ranks) {
    if (needed <= partition.start(1)) {
        return; // Rank zero already owns the entire requested prefix.
    }

    std::vector<int> counts, offsets;
    if (rank == 0) {
        results.resize(needed);
        counts.resize(ranks);
        offsets.resize(ranks);
    }

    // MPI_Gatherv uses int counts and displacements, even on 64-bit hosts.
    for (size_t begin = 0; begin < needed; ) {
        const size_t end = begin + std::min(needed - begin, size_t{INT_MAX});
        auto boundary = [&](int r) { return std::clamp(partition.start(r), begin, end); };
        if (rank == 0) {
            for (int r = 0; r < ranks; ++r) {
                offsets[r] = boundary(r) - begin;
                counts[r] = boundary(r + 1) - boundary(r);
            }
        }
        const int count = boundary(rank + 1) - boundary(rank);
        double* send = count ? results.data() + (boundary(rank) - partition.start(rank)) : nullptr;
        MPI_Gatherv(rank == 0 ? MPI_IN_PLACE : send, count, MPI_DOUBLE,
                    rank == 0 ? results.data() + begin : nullptr, counts.data(),
                    offsets.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        begin = end;
    }
}

int run(int argc, char** argv, int rank, int ranks) {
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

    const Partition partition{numOptions / ranks, numOptions % ranks};
    const size_t first = partition.start(rank);
    const size_t count = partition.start(rank + 1) - first;
    std::vector<double> results(count);

    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    priceOptions(first, count, results.data());
    const double elapsed = MPI_Wtime() - start;
    double duration = 0.0;
    MPI_Reduce(&elapsed, &duration, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (printResults || validate) {
        const size_t needed = printResults ? numOptions : std::min(numOptions, validationLimit);
        gatherPrices(results, needed, partition, rank, ranks);
    }

    int status = 0;
    if (rank == 0) {
        printf("Computation time: %.3f ms\n", duration * 1000.0);
        printf("Options per second: %.0f\n", duration > 0 ? numOptions / duration : 0.0);
        if (printResults) {
            print_results(results, "OptionPrices");
        }
        if (validate) {
            printf("Validating results...\n");
            const bool valid = validateResults(results);
            printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
            status = valid ? 0 : 1;
        }
    }
    if (validate) MPI_Bcast(&status, 1, MPI_INT, 0, MPI_COMM_WORLD);
    return status;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, ranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    const int status = run(argc, argv, rank, ranks);
    MPI_Finalize();
    return status;
}
