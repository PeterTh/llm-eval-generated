#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>
#include <omp.h>

#include "../common/results_output.hpp"

using val_t = double;

struct Material {
    val_t transfer_coeff;
    val_t external_flow;
};

constexpr Material default_material{0.8, 0.0};
constexpr Material inflow{0.8, 0.5};
constexpr Material outflow{0.8, -0.5};

// Consecutive elements with the same material and relative connectivity
// share one adjacency list. Neighbor j of element first+k is neighbor[j]+k.
// All connection weights in this mesh are 1.
struct ElementRun {
    size_t first;
    size_t length;
    Material material;
    int count;
    size_t neighbor[4];
};

struct MeshRow {
    ElementRun runs[3];  // left edge, interior, right edge
    int count;
};

struct World {
    std::vector<MeshRow> rows;
    size_t size;
    std::unique_ptr<val_t[]> energy, next_energy, total_flux;
    int threads;
};

void buildSquare2D(World& world, const int width) {
    world.size = static_cast<size_t>(width) * width;
    world.rows.resize(width);
    world.energy = std::make_unique_for_overwrite<val_t[]>(world.size);
    world.next_energy = std::make_unique_for_overwrite<val_t[]>(world.size);
    world.total_flux = std::make_unique_for_overwrite<val_t[]>(world.size);

    // Keep enough work per thread to amortize the barrier at each step.
    constexpr size_t elements_per_thread = 16384;
    const int chunks = static_cast<int>((world.size + elements_per_thread - 1) / elements_per_thread);
    world.threads = std::min({omp_get_max_threads(), width, chunks});
    // Very large unbound teams are prone to scheduling delays at barriers.
    if (omp_get_proc_bind() == omp_proc_bind_false)
        world.threads = std::min(world.threads, 128);

    #pragma omp parallel for schedule(static) num_threads(world.threads)
    for (int x = 0; x < width; ++x) {
        const size_t base = static_cast<size_t>(x) * width;
        MeshRow& row = world.rows[x];
        row.count = 0;
        auto addRun = [&](int y, int length, Material material) {
            ElementRun& run = row.runs[row.count++];
            const size_t i = base + y;
            run.first = i;
            run.length = length;
            run.material = material;
            run.count = 0;
            // Keep the original accumulation order, including at the edges.
            if (x + 1 < width) run.neighbor[run.count++] = i + width;
            if (x > 0)         run.neighbor[run.count++] = i - width;
            if (y + 1 < width) run.neighbor[run.count++] = i + 1;
            if (y > 0)         run.neighbor[run.count++] = i - 1;
        };
        addRun(0, 1, x == 0 ? inflow : x == width - 1 ? outflow : default_material);
        if (width > 2) addRun(1, width - 2, default_material);
        if (width > 1)
            addRun(width - 1, 1, x == 0 ? outflow : x == width - 1 ? inflow : default_material);

        // First-touch the state on the same workers that will update it.
        std::fill_n(world.energy.get() + base, width, 0.0);
        std::fill_n(world.next_energy.get() + base, width, 0.0);
        std::fill_n(world.total_flux.get() + base, width, 0.0);
    }
}

template<int Connections>
inline void updateRun(const ElementRun& run, const val_t* current,
                      val_t* next, val_t* accumulated) {
    const size_t first = run.first;
    const auto material = run.material;
    const val_t* neighbors[4];
    for (int j = 0; j < Connections; ++j)
        neighbors[j] = current + run.neighbor[j];

    #pragma omp simd
    for (size_t k = 0; k < run.length; ++k) {
        const size_t i = first + k;
        const val_t energy = current[i];
        val_t flux = material.external_flow;
        for (int j = 0; j < Connections; ++j) {
            const val_t delta = neighbors[j][k] - energy;
            flux += delta * material.transfer_coeff * 0.25;
        }
        next[i] = energy + flux;
        accumulated[i] += std::abs(flux);
    }
}

void runSimulation(World& world, const int n_iters) {
    #pragma omp parallel num_threads(world.threads)
    {
        const auto* rows = world.rows.data();
        auto* current = world.energy.get();
        auto* next = world.next_energy.get();
        auto* accumulated = world.total_flux.get();
        for (int iter = 0; iter < n_iters; ++iter) {
            #pragma omp for schedule(static)
            for (size_t x = 0; x < world.rows.size(); ++x) {
                for (int r = 0; r < rows[x].count; ++r) {
                    const auto& run = rows[x].runs[r];
                    switch (run.count) {
                        case 4: updateRun<4>(run, current, next, accumulated); break;
                        case 3: updateRun<3>(run, current, next, accumulated); break;
                        case 2: updateRun<2>(run, current, next, accumulated); break;
                        case 0: updateRun<0>(run, current, next, accumulated); break;
                    }
                }
            }
            // The loop barrier publishes the new energies. Each thread swaps
            // its own pointers, so no second barrier is needed.
            std::swap(current, next);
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
        fprintf(stderr, "Grid size must be positive and its square must fit in an int.\n");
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
    const size_t static_mem = world.rows.size() * sizeof(MeshRow);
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
    const double duration_ms = std::chrono::duration<double, std::milli>(end - start).count();
    
    printf("Computation time: %.4f ms\n", duration_ms);
    
    // Calculate performance metrics
    const int n_measured_iters = std::max(n_iters - 1, 1);
    const double time_per_iter = static_cast<double>(duration_ms) / n_measured_iters;
    const double giga_elems_per_sec = (static_cast<double>(n_measured_iters) * n_elems) / (duration_ms / 1000.0) / 1e9;
    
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
        std::vector<double> energyData(world.energy.get(), world.energy.get() + world.size);
        print_results(energyData, "ElementEnergy");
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
