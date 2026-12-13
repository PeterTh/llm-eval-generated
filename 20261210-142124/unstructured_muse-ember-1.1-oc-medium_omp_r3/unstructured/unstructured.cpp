#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <set>
#include <vector>
#if defined(__linux__)
#include <fstream>
#include <sched.h>
#endif

#include <omp.h>

#include "../common/results_output.hpp"

// Types to represent unstructured mesh elements
using idx_t = uint64_t;
using val_t = double;
using conn_t = uint32_t;  // element indices fit in 32 bits for any feasible mesh

// Material properties for energy transfer
struct Material {
    val_t transfer_coeff;  // Energy transfer coefficient
    val_t external_flow;   // External energy source/sink
};

// World state.
//
// Static connectivity is stored in CSR form and dynamic state in
// structure-of-arrays form.  Compared with an array of large AoS element
// objects this streams far fewer bytes per iteration (only the connections
// that actually exist, and only the energy field of neighbours), which is
// what bounds performance and multicore scalability for this kernel.
// Allocations are deliberately left uninitialized (`new T[n]` for scalars)
// so that the parallel initialization in buildSquare2D performs the
// first touch of every page on the NUMA node of the thread that will use
// it in the simulation (the static schedule below gives every parallel
// region the same partitioning).
struct World {
    std::vector<Material> materials;

    // CSR static connectivity (read-only during the simulation).
    std::unique_ptr<conn_t[]> mat_idx;       // [n_elems] material per element
    std::unique_ptr<size_t[]> offsets;       // [n_elems + 1] CSR row pointers
    std::unique_ptr<conn_t[]> conn_idx;      // [n_conns] neighbour indices
    std::unique_ptr<val_t[]> conn_flux;      // [n_conns] flux coefficients
    size_t n_elems = 0;
    size_t n_conns = 0;

    // Dynamic state, SoA with double buffers.  In each iteration every
    // element reads the current buffers and writes its own slot of the
    // next buffers: no data races and no locks/atomics are needed.
    std::unique_ptr<val_t[]> energy;         // [n_elems]
    std::unique_ptr<val_t[]> flux;           // [n_elems]
    std::unique_ptr<val_t[]> energy_swap;    // [n_elems]
    std::unique_ptr<val_t[]> flux_swap;      // [n_elems]
};

// Material type IDs
constexpr idx_t DEFAULT_MAT_ID = 0;
constexpr idx_t INFLOW_MAT_ID = 1;
constexpr idx_t OUTFLOW_MAT_ID = 2;

// Neighbour offsets (up, down, left, right), in the original order so the
// per-element floating-point summation order is unchanged.
constexpr int kNeighborOffsets[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};

// Build a 2D square grid as an unstructured mesh
// This represents computation on arbitrarily-shaped geometries
void buildSquare2D(World& world, const int n_elems_root) {
    const size_t n = static_cast<size_t>(n_elems_root) * static_cast<size_t>(n_elems_root);
    world.n_elems = n;

    // Initialize materials
    world.materials.emplace_back(Material{0.8, 0.0});    // Default material
    world.materials.emplace_back(Material{0.8, 0.5});    // Inflow material
    world.materials.emplace_back(Material{0.8, -0.5});   // Outflow material

    // Allocate (uninitialized) storage; parallel loops below first-touch it.
    world.mat_idx = std::unique_ptr<conn_t[]>(new conn_t[n]);
    world.offsets = std::unique_ptr<size_t[]>(new size_t[n + 1]);
    world.energy = std::unique_ptr<val_t[]>(new val_t[n]);
    world.flux = std::unique_ptr<val_t[]>(new val_t[n]);
    world.energy_swap = std::unique_ptr<val_t[]>(new val_t[n]);
    world.flux_swap = std::unique_ptr<val_t[]>(new val_t[n]);

    const conn_t* mat_idx = world.mat_idx.get();
    size_t* offsets = world.offsets.get();
    val_t* energy = world.energy.get();
    val_t* flux = world.flux.get();
    val_t* energy_swap = world.energy_swap.get();
    val_t* flux_swap = world.flux_swap.get();
    const int root = n_elems_root;

    // Phase 1 (parallel, first touch): default material, zeroed dynamic
    // state, and per-element connection counts stored in offsets[i+1].
    // schedule(static) gives each thread one contiguous chunk, the same
    // chunk it will own in the simulation loop, so pages land locally.
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        const int x = static_cast<int>(i / static_cast<size_t>(root));
        const int y = static_cast<int>(i % static_cast<size_t>(root));
        size_t degree = 0;
        for (const auto& off : kNeighborOffsets) {
            const int nx = x + off[0];
            const int ny = y + off[1];
            if (nx >= 0 && nx < root && ny >= 0 && ny < root) ++degree;
        }
        const_cast<conn_t*>(mat_idx)[i] = static_cast<conn_t>(DEFAULT_MAT_ID);
        offsets[i + 1] = degree;
        energy[i] = 0.0;
        flux[i] = 0.0;
        energy_swap[i] = 0.0;
        flux_swap[i] = 0.0;
    }

    // Exclusive scan of the connection counts (O(n), once, untimed).
    offsets[0] = 0;
    for (size_t i = 0; i < n; ++i) offsets[i + 1] += offsets[i];
    world.n_conns = offsets[n];

    world.conn_idx = std::unique_ptr<conn_t[]>(new conn_t[world.n_conns]);
    world.conn_flux = std::unique_ptr<val_t[]>(new val_t[world.n_conns]);
    conn_t* conn_idx = world.conn_idx.get();
    val_t* conn_flux = world.conn_flux.get();

    // Phase 2 (parallel, first touch of the CSR arrays): fill connectivity
    // in the original neighbour order.
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        const int x = static_cast<int>(i / static_cast<size_t>(root));
        const int y = static_cast<int>(i % static_cast<size_t>(root));
        size_t k = offsets[i];
        for (const auto& off : kNeighborOffsets) {
            const int nx = x + off[0];
            const int ny = y + off[1];
            if (nx >= 0 && nx < root && ny >= 0 && ny < root) {
                conn_idx[k] = static_cast<conn_t>(nx * root + ny);
                conn_flux[k] = 1.0;
                ++k;
            }
        }
    }

    // Set corner elements as inflow/outflow to create interesting dynamics
    const int last = n_elems_root - 1;
    if (n > 0) {
        const_cast<conn_t*>(mat_idx)[0 * n_elems_root + 0] = static_cast<conn_t>(INFLOW_MAT_ID);
        const_cast<conn_t*>(mat_idx)[0 * n_elems_root + last] = static_cast<conn_t>(OUTFLOW_MAT_ID);
        const_cast<conn_t*>(mat_idx)[last * n_elems_root + 0] = static_cast<conn_t>(OUTFLOW_MAT_ID);
        const_cast<conn_t*>(mat_idx)[last * n_elems_root + last] = static_cast<conn_t>(INFLOW_MAT_ID);
    }
}

// Compute energy flux between two elements
inline val_t computeFlux(const Material& mat, val_t this_energy,
                         val_t connection_flux, val_t other_energy) {
    return (other_energy - this_energy) *
           mat.transfer_coeff * connection_flux * 0.25;
}

// Run simulation for n_iters iterations.
//
// One persistent OpenMP team spans all iterations (no fork/join per
// iteration).  Each iteration is a Jacobi-style sweep: reads come from the
// current buffers, writes go to the disjoint own slot of the swap buffers,
// so the only synchronization needed is a barrier before the buffers are
// swapped.  schedule(static) assigns each thread one contiguous chunk per
// iteration: balanced (work per element is essentially uniform), stable
// across iterations (NUMA/first-touch locality and neighbour rows stay in
// cache), and with false sharing confined to chunk boundaries.  The
// per-element arithmetic, including summation order, is identical to the
// serial code, so results are bitwise identical for any thread count.
void runSimulation(World& world, const int n_iters) {
    const size_t n_elems = world.n_elems;
    const Material* materials = world.materials.data();
    const conn_t* mat_idx = world.mat_idx.get();
    const size_t* offsets = world.offsets.get();
    const conn_t* conn_idx = world.conn_idx.get();
    const val_t* conn_flux = world.conn_flux.get();

#pragma omp parallel
    {
        for (int iter = 0; iter < n_iters; ++iter) {
            // Refresh buffer pointers (the single thread below swaps the
            // unique_ptrs; the barrier at the end of `single` makes both
            // the new values and the previous iteration's writes visible).
            const val_t* cur_energy = world.energy.get();
            const val_t* cur_flux = world.flux.get();
            val_t* nxt_energy = world.energy_swap.get();
            val_t* nxt_flux = world.flux_swap.get();

#pragma omp for schedule(static)
            for (size_t i = 0; i < n_elems; ++i) {
                const Material& mat = materials[mat_idx[i]];
                const val_t cur = cur_energy[i];

                // Start with external flow
                val_t total_flux = mat.external_flow;

                // Add flux from all connected elements
                const size_t begin = offsets[i];
                const size_t end = offsets[i + 1];
                for (size_t j = begin; j < end; ++j) {
                    total_flux += computeFlux(mat, cur, conn_flux[j],
                                              cur_energy[conn_idx[j]]);
                }

                // Update element state (own slot only: race-free).
                nxt_energy[i] = cur + total_flux;
                nxt_flux[i] = cur_flux[i] + std::abs(total_flux);
            }

            // Swap buffers.  The implicit barrier at the end of the `for`
            // above guarantees every thread has finished reading the
            // current buffers and refreshed its local pointers before any
            // thread reaches the swap; the implicit barrier at the end of
            // `single` then publishes the new pointers to all threads.
#pragma omp single
            {
                std::swap(world.energy, world.energy_swap);
                std::swap(world.flux, world.flux_swap);
            }
        }
    }
}

// Validate simulation results
bool validateResults(const World& world) {
    val_t energy_sum = 0.0;
    val_t flux_sum = 0.0;
    val_t energy_max = std::numeric_limits<val_t>::lowest();
    val_t energy_min = std::numeric_limits<val_t>::max();

    for (size_t i = 0; i < world.n_elems; ++i) {
        const val_t e = world.energy[i];
        energy_sum += e;
        flux_sum += world.flux[i];
        energy_max = std::max(e, energy_max);
        energy_min = std::min(e, energy_min);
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

// Compute a simple hash of the results for verification.
// XOR is associative and commutative, so the parallel reduction produces
// exactly the serial result regardless of partitioning.
uint64_t computeHash(const World& world) {
    const val_t* energy = world.energy.get();
    const val_t* flux = world.flux.get();
    uint64_t hash = 0;
#pragma omp parallel for reduction(^ : hash) schedule(static)
    for (size_t i = 0; i < world.n_elems; ++i) {
        const uint64_t* e_ptr = reinterpret_cast<const uint64_t*>(&energy[i]);
        const uint64_t* f_ptr = reinterpret_cast<const uint64_t*>(&flux[i]);
        hash ^= (*e_ptr + i) * 0x9e3779b97f4a7c15ULL;
        hash ^= (*f_ptr + i) * 0xbf58476d1ce4e5b9ULL;
    }
    return hash;
}

// Number of physical cores available to this process.  omp_get_num_procs()
// reports logical CPUs (including SMT siblings); running more threads than
// physical cores makes barrier spinning on SMT siblings disastrous for this
// barrier-per-iteration kernel, so cap the team at the physical core count
// within the affinity mask.  Returns 0 if it cannot be determined.
int physicalCoreCount() {
#if defined(__linux__)
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof(set), &set) != 0) return 0;
    const int logical = CPU_COUNT(&set);
    if (logical <= 0) return 0;
    std::set<std::pair<std::string, std::string>> cores;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, &set)) continue;
        const std::string base =
            "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/";
        std::string pkg, core;
        {
            std::ifstream pkg_file(base + "physical_package_id");
            if (!std::getline(pkg_file, pkg)) {
                pkg_file.open(base + "package_id");
                if (!std::getline(pkg_file, pkg)) return 0;
            }
        }
        {
            // core_cpus_list identifies the SMT siblings of this core, so
            // logical CPUs sharing a physical core map to the same group.
            std::ifstream core_file(base + "core_cpus_list");
            if (!std::getline(core_file, core)) {
                core_file.open(base + "core_id");
                if (!std::getline(core_file, core)) return 0;
            }
        }
        cores.emplace(pkg, core);
    }
    return cores.empty() ? 0 : static_cast<int>(cores.size());
#else
    return 0;
#endif
}

// Choose the OpenMP team size before the first parallel region.
// An explicitly set OMP_NUM_THREADS is always honoured.  Otherwise cap the
// team at the physical core count (see above) and at roughly one thread per
// 4096 elements, so tiny problems do not pay for a huge team.
void chooseNumThreads(size_t n_elems) {
    if (std::getenv("OMP_NUM_THREADS") != nullptr) return;
    int threads = omp_get_max_threads();
    const int physical = physicalCoreCount();
    if (physical > 0) threads = std::min(threads, physical);
    const int by_work = static_cast<int>(std::max<size_t>(1, n_elems / 4096));
    threads = std::min(threads, by_work);
    omp_set_num_threads(std::max(threads, 1));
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

    const int n_elems = n_elems_root * n_elems_root;
    chooseNumThreads(static_cast<size_t>(std::max(n_elems, 0)));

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
    const size_t static_mem = (world.n_elems + 1) * sizeof(size_t) +
                              world.n_elems * sizeof(conn_t) +
                              world.n_conns * (sizeof(conn_t) + sizeof(val_t));
    const size_t dynamic_mem = world.n_elems * sizeof(val_t) * 4;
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
    auto duration_ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();

    printf("Computation time: %ld ms\n", duration_ms);

    // Calculate performance metrics
    const int n_measured_iters = std::max(n_iters - 1, 1);
    const double time_per_iter = static_cast<double>(duration_ms) / n_measured_iters;
    const double giga_elems_per_sec = (n_measured_iters * n_elems) / (duration_ms / 1000.0) / 1e9;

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
        std::vector<double> energyData(world.energy.get(),
                                       world.energy.get() + world.n_elems);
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
