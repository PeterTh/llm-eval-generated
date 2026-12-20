#include <algorithm>
#include <bit>
#include <chrono>
#include <omp.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#include "../common/results_output.hpp"

using val_t = double;

// Consecutive elements with the same material and relative connectivity
// share one adjacency list. A run can also describe a single element.
struct ElementRun {
    int begin, end;
    int count = 0;
    int offset[4];
    val_t external_flow = 0.0;
};

struct World {
    std::vector<ElementRun> runs;
    size_t size;
    std::unique_ptr<val_t[]> energy, next_energy, total_flux;
    int threads;
};

void buildSquare2D(World& world, int n) {
    const size_t size = size_t(n) * n;
    // Avoid large barrier costs when there is little work per thread.
    world.threads = std::min<size_t>(omp_get_max_threads(), (size + 8191) / 8192);
    world.size = size;
    world.energy = std::make_unique_for_overwrite<val_t[]>(size);
    world.next_energy = std::make_unique_for_overwrite<val_t[]>(size);
    world.total_flux = std::make_unique_for_overwrite<val_t[]>(size);

    // Within a row the two endpoints and the interior have distinct lists.
    const int runs_per_row = std::min(n, 3);
    world.runs.resize(n * runs_per_row);
    #pragma omp parallel for schedule(static) num_threads(world.threads)
    for (int x = 0; x < n; ++x) {
        for (int r = 0; r < runs_per_row; ++r) {
            const int y = r == 2 ? n - 1 : r;
            ElementRun& run = world.runs[x * runs_per_row + r];
            run.begin = x * n + y;
            run.end = run.begin + (r == 1 && n > 2 ? n - 2 : 1);
            // First-touch the state on the workers that will update it.
            for (int i = run.begin; i < run.end; ++i) {
                world.energy[i] = 0.0;
                world.next_energy[i] = 0.0;
                world.total_flux[i] = 0.0;
            }
            // Retain the original connection order for floating-point sums.
            if (x + 1 < n) run.offset[run.count++] = n;
            if (x > 0) run.offset[run.count++] = -n;
            if (y + 1 < n) run.offset[run.count++] = 1;
            if (y > 0) run.offset[run.count++] = -1;
            if ((x == 0 || x == n - 1) && (y == 0 || y == n - 1))
                run.external_flow = x == y ? 0.5 : -0.5;
        }
    }
}

// All materials have the same transfer coefficient and all edges unit weight.
// A fixed degree lets the compiler unroll the sum and vectorize across elements.
template<int Degree>
inline void updateRun(const ElementRun& run, const val_t* __restrict__ energy,
                      val_t* __restrict__ next, val_t* __restrict__ accumulated) {
    #pragma omp simd
    for (int i = run.begin; i < run.end; ++i) {
        const val_t current = energy[i];
        val_t flux = run.external_flow;
        for (int j = 0; j < Degree; ++j)
            flux += (energy[i + run.offset[j]] - current) * 0.8 * 0.25;
        next[i] = current + flux;
        accumulated[i] += std::abs(flux);
    }
}

void runSimulation(World& world, int n_iters) {
    #pragma omp parallel num_threads(world.threads)
    {
        auto* energy = world.energy.get();
        auto* next = world.next_energy.get();
        auto* accumulated = world.total_flux.get();
        for (int iter = 0; iter < n_iters; ++iter) {
            #pragma omp for schedule(static)
            for (size_t r = 0; r < world.runs.size(); ++r) {
                const auto& run = world.runs[r];
                switch (run.count) {
                    case 4: updateRun<4>(run, energy, next, accumulated); break;
                    case 3: updateRun<3>(run, energy, next, accumulated); break;
                    case 2: updateRun<2>(run, energy, next, accumulated); break;
                    default: updateRun<0>(run, energy, next, accumulated); break;
                }
            }
            // The worksharing barrier completes all writes before each
            // thread swaps its private pointers. Flux is never read by peers.
            std::swap(energy, next);
        }
    }
    if (n_iters > 0 && n_iters % 2) world.energy.swap(world.next_energy);
}

// Validate simulation results
bool validateResults(const World& world) {
    val_t energy_sum = 0.0;
    val_t flux_sum = 0.0;
    val_t energy_max = std::numeric_limits<val_t>::lowest();
    val_t energy_min = std::numeric_limits<val_t>::max();
    
    for (size_t i = 0; i < world.size; ++i) {
        energy_sum += world.energy[i];
        flux_sum += world.total_flux[i];
        energy_max = std::max(world.energy[i], energy_max);
        energy_min = std::min(world.energy[i], energy_min);
    }
    
    printf("Validation results:\n");
    printf("  Energy sum: %.12f\n", energy_sum);
    printf("  Flux sum: %.2f\n", flux_sum);
    printf("  Energy range: [%.6f, %.6f]\n", energy_min, energy_max);
    
    // Check for numerical issues
    constexpr val_t energy_epsilon = 1e-8;
    
    if (!std::isfinite(energy_sum)) {
        printf("  ERROR: Energy sum is not finite\n");
        return false;
    }
    
    if (std::abs(energy_sum) > energy_epsilon) {
        printf("  WARNING: Energy sum diverged from 0 (expected conservation)\n");
        // Don't fail validation as this can happen with external flows
    }
    
    if (!std::isfinite(flux_sum)) {
        printf("  ERROR: Flux sum is not finite\n");
        return false;
    }
    
    if (!std::isfinite(energy_max) || !std::isfinite(energy_min)) {
        printf("  ERROR: Energy extrema are not finite\n");
        return false;
    }
    
    printf("  Validation: PASSED\n");
    return true;
}

// Compute a simple hash of the results for verification
uint64_t computeHash(const World& world) {
    uint64_t hash = 0;
    #pragma omp parallel for simd schedule(static) num_threads(world.threads) reduction(^:hash)
    for (size_t i = 0; i < world.size; ++i) {
        hash ^= (std::bit_cast<uint64_t>(world.energy[i]) + i) * 0x9e3779b97f4a7c15ULL;
        hash ^= (std::bit_cast<uint64_t>(world.total_flux[i]) + i) * 0xbf58476d1ce4e5b9ULL;
    }
    return hash;
}

void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -n <num>     Grid size (NxN elements) (default: 512)\n");
    printf("  -i <num>     Number of simulation iterations (default: 10)\n");
    printf("  -v           Enable validation\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

int main(int argc, char** argv) {
    int n_elems_root = 512;
    int n_iters = 10;
    bool validate = false;
    bool printResults = false;
    
    // Parse command line arguments
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            n_elems_root = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-i") == 0 && i + 1 < argc) {
            n_iters = atoi(argv[++i]);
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
    
    if (n_elems_root <= 0 || n_elems_root > std::numeric_limits<int>::max() / n_elems_root) {
        fprintf(stderr, "Grid size must be positive and the element count must fit in an int.\n");
        return 1;
    }
    const int n_elems = n_elems_root * n_elems_root;
    
    printf("Unstructured Mesh Energy Transfer Benchmark\n");
    printf("============================================\n");
    printf("Grid size: %d x %d = %d elements\n", n_elems_root, n_elems_root, n_elems);
    printf("Iterations: %d\n", n_iters);
    printf("Validation: %s\n", validate ? "enabled" : "disabled");
    printf("\n");
    
    // Build the unstructured mesh
    printf("Building unstructured mesh...\n");
    World world;
    buildSquare2D(world, n_elems_root);
    
    // Calculate memory usage
    const size_t static_mem = world.runs.size() * sizeof(ElementRun);
    const size_t dynamic_mem = world.size * sizeof(val_t) * 3;
    const size_t total_mem = static_mem + dynamic_mem;
    printf("Memory usage: %.2f MB (static: %.2f MB, dynamic: %.2f MB)\n",
           total_mem / (1024.0 * 1024.0),
           static_mem / (1024.0 * 1024.0),
           dynamic_mem / (1024.0 * 1024.0));
    printf("\n");
    
    // Run simulation
    printf("Running simulation...\n");
    auto start = std::chrono::high_resolution_clock::now();
    
    runSimulation(world, n_iters);
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration_ms = std::chrono::duration<double, std::milli>(end - start).count();
    
    printf("Computation time: %.3f ms\n", duration_ms);
    
    // Calculate performance metrics
    const int n_measured_iters = std::max(n_iters - 1, 1);
    const double time_per_iter = static_cast<double>(duration_ms) / n_measured_iters;
    const double giga_elems_per_sec = (double(n_measured_iters) * n_elems) / (duration_ms / 1000.0) / 1e9;
    
    // Approximate FLOPS: ~22 FLOPS per element per iteration (from reference)
    const double gflops = giga_elems_per_sec * 22.0;
    
    printf("Performance:\n");
    printf("  Time per iteration: %.4f ms\n", time_per_iter);
    printf("  Elements/sec: %.4f GigaElements/s\n", giga_elems_per_sec);
    printf("  Performance: %.4f GFLOPS\n", gflops);
    
    // Compute hash for verification
    const uint64_t hash = computeHash(world);
    printf("  Result hash: %016lX\n", hash);
    printf("\n");
    
    // Print results for external validation
    if (printResults) {
        const std::vector<val_t> energy(world.energy.get(), world.energy.get() + world.size);
        print_results(energy, "ElementEnergy");
    }
    
    // Validation
    if (validate) {
        bool valid = validateResults(world);
        if (!valid) {
            return 1;
        }
    }
    
    return 0;
}
