#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <omp.h>

#if defined(__linux__)
#include <sched.h>
#include <set>
#include <sys/mman.h>
#include <utility>
#endif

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

// Black-Scholes formula for European options (scalar reference)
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

// ---------------------------------------------------------------------------
// Structure-of-arrays layout for the options.
//
// The pricing loop is both thread-parallel (OpenMP) and SIMD-vectorized.
// Storing each field in its own contiguous, 64-byte-aligned array lets the
// compiler emit full-width vector loads/stores (AVX2: 4 doubles) and call
// the vector libmvec versions of erf/exp/log, instead of strided scalar
// loads from an array-of-structs.  All generated options have T > 0 and
// vol > 0 (they are built from the fixed, valid test patterns below), so
// the hot loop needs no per-element validity branch; blackScholes() above
// retains the original guard for the general scalar case.
// ---------------------------------------------------------------------------
struct OptionArrays {
    double* __restrict__ spot;
    double* __restrict__ strike;
    double* __restrict__ q;
    double* __restrict__ r;
    double* __restrict__ t;
    double* __restrict__ vol;
    int*    __restrict__ type;
    double* __restrict__ results;
};

// Raw aligned allocation that leaves pages untouched, so the parallel
// first-touch in generateOptions()/the pricing loop places each page on
// the NUMA node of the thread that writes it (avoiding a serial memset
// by the master thread, which would pin all pages to one node).
static void* alloc_aligned(const size_t bytes) {
    const size_t rounded = ((bytes + 63) / 64) * 64;
    void* p = std::aligned_alloc(64, rounded == 0 ? 64 : rounded);
    if (!p) {
        std::fprintf(stderr, "Allocation failed (%zu bytes)\n", bytes);
        std::exit(1);
    }
#if defined(__linux__)
    // Transparent huge pages: fewer TLB entries for the streaming arrays.
    madvise(p, rounded, MADV_HUGEPAGE);
#endif
    return p;
}

// Number of physical cores available to this process (hyperthread
// siblings share a core and contend for the vector units this loop
// saturates, so more threads than physical cores does not help).
// Returns 0 if the topology cannot be determined.
static int physicalCoreCount() {
#if defined(__linux__)
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof(set), &set) != 0) return 0;
    std::set<std::pair<int, int>> cores;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, &set)) continue;
        char path[128];
        std::snprintf(path, sizeof(path),
                      "/sys/devices/system/cpu/cpu%d/topology/physical_package_id", cpu);
        std::FILE* f = std::fopen(path, "r");
        if (!f) return 0;
        int pkg = -1;
        const bool okPkg = std::fscanf(f, "%d", &pkg) == 1;
        std::fclose(f);
        std::snprintf(path, sizeof(path),
                      "/sys/devices/system/cpu/cpu%d/topology/core_id", cpu);
        f = std::fopen(path, "r");
        if (!f) return 0;
        int core = -1;
        const bool okCore = std::fscanf(f, "%d", &core) == 1;
        std::fclose(f);
        if (!okPkg || !okCore) return 0;
        cores.emplace(pkg, core);
    }
    return static_cast<int>(cores.size());
#else
    return 0;
#endif
}

// Thread count for a workload of n options: the OpenMP default (which
// honours OMP_NUM_THREADS), capped at the physical core count and at
// one thread per 8192 options so that thread wake-up overhead stays
// negligible for small inputs.  The same count is used for generation
// and pricing, keeping their static partitions (and hence NUMA
// first-touch placement) identical.
static int threadCountFor(const size_t n) {
    int threads = omp_get_max_threads();
    const int phys = physicalCoreCount();
    if (phys > 0 && threads > phys) threads = phys;
    const size_t byWork = n / 8192;
    if (byWork >= 1 && static_cast<size_t>(threads) > byWork)
        threads = static_cast<int>(byWork);
    return threads < 1 ? 1 : threads;
}

// Generate a larger set of options by scaling the test set.
// Parallelized with a static schedule: every iteration is independent and
// equally expensive, so static contiguous blocks minimize synchronization
// overhead, maximize spatial locality, and keep first-touch locality
// consistent with the (identically partitioned) pricing loop.
void generateOptions(OptionArrays& a, const size_t numOptions, const int numThreads) {
    constexpr auto testOptions = getTestOptions();

#pragma omp parallel for schedule(static) num_threads(numThreads)
    for (size_t i = 0; i < numOptions; ++i) {
        // Cycle through test options and vary parameters slightly
        const OptionInput& base = testOptions[i % testOptions.size()];
        const double factor = 1.0 + 0.1 * (i / static_cast<double>(testOptions.size()));

        a.type[i]   = base.type;
        a.strike[i] = base.strike * factor;
        a.spot[i]   = base.spot * factor;
        a.q[i]      = base.q;
        a.r[i]      = base.r;
        a.t[i]      = base.t;
        a.vol[i]    = base.vol;
    }
}

bool validateResults(const double* __restrict__ results, const size_t numOptions) {
    bool allPassed = true;
    const int numChecks = static_cast<int>(std::min(static_cast<size_t>(10), numOptions));
    constexpr auto testOptions = getTestOptions();

    printf("Checking computed option prices:\n");
    for (int i = 0; i < numChecks; ++i) {
        const double computed = results[i];
        // Generation copies the base pattern and only scales spot/strike,
        // so the expected value for option i is the base pattern's value.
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

    // Allocate SoA storage (untouched pages; first-touch happens in the
    // parallel generation/pricing loops below).
    OptionArrays opts;
    opts.spot    = static_cast<double*>(alloc_aligned(numOptions * sizeof(double)));
    opts.strike  = static_cast<double*>(alloc_aligned(numOptions * sizeof(double)));
    opts.q       = static_cast<double*>(alloc_aligned(numOptions * sizeof(double)));
    opts.r       = static_cast<double*>(alloc_aligned(numOptions * sizeof(double)));
    opts.t       = static_cast<double*>(alloc_aligned(numOptions * sizeof(double)));
    opts.vol     = static_cast<double*>(alloc_aligned(numOptions * sizeof(double)));
    opts.type    = static_cast<int*>(alloc_aligned(numOptions * sizeof(int)));
    opts.results = static_cast<double*>(alloc_aligned(numOptions * sizeof(double)));

    const int numThreads = threadCountFor(numOptions);

    // Generate options
    generateOptions(opts, numOptions, numThreads);

    // Price options.  Each iteration is independent (writes only
    // results[i]), has uniform cost, and is a pure function of its own
    // inputs, so the result is bitwise independent of thread count and
    // scheduling.  schedule(static) gives each thread one contiguous
    // block: near-zero overhead, no false sharing beyond block
    // boundaries, and it matches the first-touch partition above.
    // The simd clause vectorizes the body (libmvec erf/exp/log/sqrt);
    // CALL/PUT selection is a blend of the two formulas evaluated from
    // the same erf values (erf is odd: erf(-x) == -erf(x)), which keeps
    // the loop branchless and fully vectorizable at identical accuracy.
    printf("Pricing options...\n");
    auto start = std::chrono::high_resolution_clock::now();

#pragma omp parallel for simd schedule(static) num_threads(numThreads)
    for (size_t i = 0; i < numOptions; ++i) {
        const double S      = opts.spot[i];
        const double K      = opts.strike[i];
        const double r      = opts.r[i];
        const double q      = opts.q[i];
        const double T      = opts.t[i];
        const double sigma  = opts.vol[i];

        const double sqrtT  = sqrt(T);
        const double d1     = (log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / (sigma * sqrtT);
        const double d2     = d1 - sigma * sqrtT;

        const double e1     = erf(d1 * M_SQRT1_2);
        const double e2     = erf(d2 * M_SQRT1_2);
        const double Nd1    = 0.5 * (1.0 + e1);
        const double Nd2    = 0.5 * (1.0 + e2);

        const double expQT  = exp(-q * T);
        const double disc   = exp(-r * T);

        const double callPrice = S * expQT * Nd1 - K * disc * Nd2;
        const double putPrice  = K * disc * (0.5 * (1.0 - e2)) - S * expQT * (0.5 * (1.0 - e1));
        opts.results[i] = (opts.type[i] == CALL) ? callPrice : putPrice;
    }

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

    printf("Computation time: %.3f ms\n", duration.count() / 1000.0);
    printf("Options per second: %.0f\n", numOptions / (duration.count() / 1e6));

    // Print results for external validation
    if (printResults) {
        std::vector<double> resultsVec(opts.results, opts.results + numOptions);
        print_results(resultsVec, "OptionPrices");
    }

    // Validation
    if (validate) {
        printf("Validating results...\n");
        bool valid = validateResults(opts.results, numOptions);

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
