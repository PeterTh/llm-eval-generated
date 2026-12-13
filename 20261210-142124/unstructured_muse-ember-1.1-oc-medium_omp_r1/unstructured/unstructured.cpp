#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <set>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

#include <omp.h>

#include "../common/results_output.hpp"

// Types to represent unstructured mesh elements
using idx_t = uint64_t;
using val_t = double;

// Maximum number of connections per element (for a 2D grid: 4 neighbors)
constexpr int MAX_CONNECTIONS = 8;
// The grid builder below connects each element to at most 4 neighbors
// (up/down/left/right), so the hot connectivity arrays use a stride of 4.
constexpr int HOT_STRIDE = 4;
static_assert(HOT_STRIDE <= MAX_CONNECTIONS, "hot stride exceeds max connections");

// Material properties for energy transfer
struct Material {
    val_t transfer_coeff;  // Energy transfer coefficient
    val_t external_flow;   // External energy source/sink
};

// Static connectivity information for each element (kept for reference;
// the simulation hot loop uses the compact SoA arrays in World below).
struct ElementStatic {
    idx_t material_idx;
    idx_t num_connections;
    idx_t connected_idx[MAX_CONNECTIONS];     // Indices of connected elements
    val_t connected_flux[MAX_CONNECTIONS];    // Flux coefficients for each connection
};

// Dynamic state for each element
struct ElementDynamic {
    val_t current_energy;
    val_t total_flux;
};

// World state. The per-element static data used by the hot loop is stored
// in compact structure-of-arrays form (neighbor indices narrowed to
// uint32_t, per-element material properties folded in) so that each
// iteration streams ~65 bytes/element instead of the 144-byte AoS record.
// Big buffers are held in unique_ptr arrays allocated with new[] (no
// value-initialization), so their pages are first-touched -- and thus
// NUMA-placed -- by the parallel mesh build below.
struct World {
    std::vector<Material> materials;
    size_t n_elems = 0;
    // Hot (read-only during simulation) SoA static data, [n_elems] or
    // [n_elems * HOT_STRIDE].
    std::unique_ptr<val_t[]> elem_transfer;   // material transfer coefficient
    std::unique_ptr<val_t[]> elem_ext_flow;   // material external flow
    std::unique_ptr<uint8_t[]> elem_nconn;    // number of connections
    std::unique_ptr<uint32_t[]> conn_idx;     // neighbor element indices
    std::unique_ptr<val_t[]> conn_flux;       // per-connection flux coefficient
    // Double-buffered dynamic state.
    std::unique_ptr<ElementDynamic[]> elements_dynamic;
    std::unique_ptr<ElementDynamic[]> elements_dynamic_swap;
};

// Number of physical cores on the machine, deduplicated by
// (package, core) via sysfs topology so SMT siblings are counted once.
// Deliberately not based on sched_getaffinity(): with OMP_PROC_BIND set,
// libgomp binds the master thread to a single CPU before main() runs, so
// the affinity mask would report 1. Any actual CPU restriction (taskset,
// OMP_NUM_THREADS) is still honored because callers cap the result by
// omp_get_max_threads(). Returns 0 if detection fails (callers then fall
// back to the OpenMP logical-thread limit). Cached after first call.
int physicalCoreCount() {
    static const int cached = []() -> int {
        const long online = sysconf(_SC_NPROCESSORS_ONLN);
        if (online <= 0) {
            return 0;
        }
        auto read_first_line = [](const char* path) -> std::string {
            std::ifstream in(path);
            std::string line;
            return std::getline(in, line) ? line : std::string();
        };
        std::set<std::pair<std::string, std::string>> cores;
        for (long cpu = 0; cpu < online; ++cpu) {
            const std::string base =
                "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/";
            const std::string pkg =
                read_first_line((base + "physical_package_id").c_str());
            const std::string core = read_first_line((base + "core_id").c_str());
            if (pkg.empty() || core.empty()) {
                return 0;
            }
            cores.emplace(pkg, core);
        }
        return cores.empty() ? 0 : static_cast<int>(cores.size());
    }();
    return cached;
}

// Team size for a parallel region over n_elems elements: the OpenMP limit
// (OMP_NUM_THREADS / available logical CPUs), capped at the physical core
// count (extra SMT siblings only contend for execution resources and
// barrier spinning on this memory-bound loop), and capped so each thread
// keeps at least ~1024 elements per iteration (below that, barrier cost
// dominates the per-iteration work). The same size is used for the mesh
// build and the simulation so first-touch NUMA placement matches the
// chunks each thread later computes on.
int teamSizeFor(const size_t n_elems) {
    int team = omp_get_max_threads();
    const int phys = physicalCoreCount();
    if (phys > 0 && phys < team) {
        team = phys;
    }
    const size_t by_work = (n_elems + 1023) / 1024;
    if (by_work >= 1 && by_work < static_cast<size_t>(team)) {
        team = static_cast<int>(by_work);
    }
    return team < 1 ? 1 : team;
}

// Material type IDs
constexpr idx_t DEFAULT_MAT_ID = 0;
constexpr idx_t INFLOW_MAT_ID = 1;
constexpr idx_t OUTFLOW_MAT_ID = 2;

// Build a 2D square grid as an unstructured mesh
// This represents computation on arbitrarily-shaped geometries
void buildSquare2D(World& world, const int n_elems_root) {
    const size_t root = n_elems_root > 0 ? static_cast<size_t>(n_elems_root) : 0;
    const size_t n_elems = root * root;
    world.n_elems = n_elems;

    // Initialize materials
    world.materials.emplace_back(Material{0.8, 0.0});    // Default material
    world.materials.emplace_back(Material{0.8, 0.5});    // Inflow material
    world.materials.emplace_back(Material{0.8, -0.5});   // Outflow material

    if (n_elems == 0) {
        return;
    }

    // Allocate elements (uninitialized: first touch happens in parallel below)
    world.elem_transfer.reset(new val_t[n_elems]);
    world.elem_ext_flow.reset(new val_t[n_elems]);
    world.elem_nconn.reset(new uint8_t[n_elems]);
    world.conn_idx.reset(new uint32_t[n_elems * HOT_STRIDE]);
    world.conn_flux.reset(new val_t[n_elems * HOT_STRIDE]);
    world.elements_dynamic.reset(new ElementDynamic[n_elems]);
    world.elements_dynamic_swap.reset(new ElementDynamic[n_elems]);

    const Material& def_mat = world.materials[DEFAULT_MAT_ID];
    val_t* transfer = world.elem_transfer.get();
    val_t* ext_flow = world.elem_ext_flow.get();
    uint8_t* nconn = world.elem_nconn.get();
    uint32_t* cidx = world.conn_idx.get();
    val_t* cflux = world.conn_flux.get();
    ElementDynamic* dyn = world.elements_dynamic.get();
    ElementDynamic* dyn_swap = world.elements_dynamic_swap.get();

    // Parallel first-touch initialization and connectivity build. A single
    // parallel region with static scheduling gives every thread the same
    // contiguous chunk in both phases (and, with the same element count,
    // in the simulation loop), so pages end up on the NUMA node of the
    // thread that later computes on them.
#pragma omp parallel num_threads(teamSizeFor(n_elems))
    {
        // Initialize all elements with default material and zero energy.
        // Writing every hot array here also performs the parallel
        // first-touch of all pages.
#pragma omp for schedule(static)
        for (size_t i = 0; i < n_elems; ++i) {
            transfer[i] = def_mat.transfer_coeff;
            ext_flow[i] = def_mat.external_flow;
            nconn[i] = 0;
            dyn[i].current_energy = 0.0;
            dyn[i].total_flux = 0.0;
            dyn_swap[i].current_energy = 0.0;
            dyn_swap[i].total_flux = 0.0;
            uint32_t* ci = cidx + i * HOT_STRIDE;
            val_t* cf = cflux + i * HOT_STRIDE;
            for (int j = 0; j < HOT_STRIDE; ++j) {
                ci[j] = 0;
                cf[j] = 0.0;
            }
        }

        // Build connectivity: each element connects to its neighbors in 2D grid
#pragma omp for schedule(static)
        for (size_t idx = 0; idx < n_elems; ++idx) {
            const size_t x = idx / root;
            const size_t y = idx - x * root;

            // Connect to neighbors (up, down, left, right)
            const int64_t offsets_x[HOT_STRIDE] = {1, -1, 0, 0};
            const int64_t offsets_y[HOT_STRIDE] = {0, 0, 1, -1};

            uint8_t nc = 0;
            uint32_t* ci = cidx + idx * HOT_STRIDE;
            val_t* cf = cflux + idx * HOT_STRIDE;
            for (int n = 0; n < HOT_STRIDE; ++n) {
                const int64_t nx = static_cast<int64_t>(x) + offsets_x[n];
                const int64_t ny = static_cast<int64_t>(y) + offsets_y[n];

                // Check if neighbor is within bounds
                if (nx >= 0 && nx < static_cast<int64_t>(root) &&
                    ny >= 0 && ny < static_cast<int64_t>(root)) {
                    ci[nc] = static_cast<uint32_t>(static_cast<size_t>(nx) * root +
                                                   static_cast<size_t>(ny));
                    cf[nc] = 1.0;
                    ++nc;
                }
            }
            nconn[idx] = nc;
        }
    }  // end parallel region (implicit barrier at the end of each omp for)

    // Set corner elements as inflow/outflow to create interesting dynamics.
    // All materials share the transfer coefficient, so only the external
    // flow changes for these elements.
    const size_t last = root - 1;
    const size_t corners[4] = {0, last, (root - 1) * root, (root - 1) * root + last};
    const idx_t corner_mats[4] = {INFLOW_MAT_ID, OUTFLOW_MAT_ID,
                                  OUTFLOW_MAT_ID, INFLOW_MAT_ID};
    for (int c = 0; c < 4; ++c) {
        const Material& mat = world.materials[corner_mats[c]];
        transfer[corners[c]] = mat.transfer_coeff;
        ext_flow[corners[c]] = mat.external_flow;
    }
}

// Run simulation for n_iters iterations.
//
// Each iteration reads only from the current dynamic buffer and writes
// each element of the swap buffer exactly once (index i writes slot i),
// so there are no cross-iteration or intra-iteration dependences beyond
// the buffer swap. The whole time-stepping loop therefore runs inside a
// single persistent OpenMP parallel region: one implicit barrier per
// iteration at the end of the omp for, and no repeated fork/join. The
// two buffers are selected by iteration parity instead of swapping
// pointers/vectors under synchronization. Threads keep identical
// contiguous static chunks every iteration, which maximizes cache and
// NUMA locality (including for the neighbor rows just outside a chunk).
void runSimulation(World& world, const int n_iters) {
    const size_t n_elems = world.n_elems;
    if (n_elems == 0 || n_iters <= 0) {
        return;
    }

    const val_t* __restrict__ transfer = world.elem_transfer.get();
    const val_t* __restrict__ ext_flow = world.elem_ext_flow.get();
    const uint8_t* __restrict__ nconn = world.elem_nconn.get();
    const uint32_t* __restrict__ cidx = world.conn_idx.get();
    const val_t* __restrict__ cflux = world.conn_flux.get();
    ElementDynamic* bufs[2] = {world.elements_dynamic.get(),
                               world.elements_dynamic_swap.get()};

#pragma omp parallel num_threads(teamSizeFor(n_elems)) shared(n_elems, n_iters, transfer, ext_flow, nconn, cidx, cflux, bufs)
    {
        for (int iter = 0; iter < n_iters; ++iter) {
            const ElementDynamic* __restrict__ src = bufs[iter & 1];
            ElementDynamic* __restrict__ dst = bufs[(iter & 1) ^ 1];

#pragma omp for schedule(static)
            for (size_t i = 0; i < n_elems; ++i) {
                // Start with external flow
                val_t total_flux = ext_flow[i];
                const val_t tc = transfer[i];
                const val_t cur_energy = src[i].current_energy;

                // Add flux from all connected elements. The arithmetic
                // order matches computeFlux() in the original code:
                // ((neighbor - this) * transfer * connection_flux) * 0.25
                const uint32_t* __restrict__ ci = cidx + i * HOT_STRIDE;
                const val_t* __restrict__ cf = cflux + i * HOT_STRIDE;
                const uint8_t nc = nconn[i];
                val_t acc = total_flux;
                for (uint8_t j = 0; j < nc; ++j) {
                    const val_t neighbor_energy = src[ci[j]].current_energy;
                    acc += (neighbor_energy - cur_energy) * tc * cf[j] * 0.25;
                }
                total_flux = acc;

                // Update element state
                ElementDynamic& elem_write = dst[i];
                elem_write.current_energy = cur_energy + total_flux;
                elem_write.total_flux = src[i].total_flux + std::abs(total_flux);
            }
            // Implicit barrier: all writes to dst are visible before any
            // thread starts the next iteration reading from it as src.
        }
    }

    // Restore the invariant that elements_dynamic holds the latest state
    // (it does after an even number of iterations; after an odd number the
    // latest state is in the swap buffer, exactly as with the original
    // per-iteration std::swap of the two vectors).
    if (n_iters & 1) {
        std::swap(world.elements_dynamic, world.elements_dynamic_swap);
    }
}

// Validate simulation results
bool validateResults(const World& world) {
    val_t energy_sum = 0.0;
    val_t flux_sum = 0.0;
    val_t energy_max = std::numeric_limits<val_t>::lowest();
    val_t energy_min = std::numeric_limits<val_t>::max();

#pragma omp parallel for num_threads(teamSizeFor(world.n_elems)) schedule(static) reduction(+ : energy_sum, flux_sum) \
    reduction(max : energy_max) reduction(min : energy_min)
    for (size_t i = 0; i < world.n_elems; ++i) {
        const ElementDynamic& elem = world.elements_dynamic[i];
        energy_sum += elem.current_energy;
        flux_sum += elem.total_flux;
        energy_max = std::max(elem.current_energy, energy_max);
        energy_min = std::min(elem.current_energy, energy_min);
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
// Each term depends only on element i, and XOR is associative and
// commutative, so the parallel reduction(+xor) result is bit-identical
// to the serial accumulation regardless of chunk assignment.
uint64_t computeHash(const ElementDynamic* elements, const size_t n_elems) {
    uint64_t hash = 0;
#pragma omp parallel for num_threads(teamSizeFor(n_elems)) schedule(static) reduction(^ : hash)
    for (size_t i = 0; i < n_elems; ++i) {
        // Simple hash combining energy and flux values
        const uint64_t* e_ptr = reinterpret_cast<const uint64_t*>(&elements[i].current_energy);
        const uint64_t* f_ptr = reinterpret_cast<const uint64_t*>(&elements[i].total_flux);
        hash ^= (*e_ptr + i) * 0x9e3779b97f4a7c15ULL;
        hash ^= (*f_ptr + i) * 0xbf58476d1ce4e5b9ULL;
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

    const size_t n_elems = n_elems_root > 0
        ? static_cast<size_t>(n_elems_root) * static_cast<size_t>(n_elems_root)
        : 0;

    printf("Unstructured Mesh Energy Transfer Benchmark\n");
    printf("============================================\n");
    printf("Grid size: %d x %d = %zu elements\n", n_elems_root, n_elems_root, n_elems);
    printf("Iterations: %d\n", n_iters);
    printf("Validation: %s\n", validate ? "enabled" : "disabled");
    printf("\n");

    // Build the unstructured mesh
    printf("Building unstructured mesh...\n");
    World world;
    buildSquare2D(world, n_elems_root);

    // Calculate memory usage
    const size_t static_mem =
        n_elems * (sizeof(val_t) * 2 + sizeof(uint8_t) +
                   HOT_STRIDE * (sizeof(uint32_t) + sizeof(val_t)));
    const size_t dynamic_mem = n_elems * sizeof(ElementDynamic) * 2;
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
    const double giga_elems_per_sec = (n_measured_iters * static_cast<double>(n_elems)) / (duration_ms / 1000.0) / 1e9;

    // Approximate FLOPS: ~22 FLOPS per element per iteration (from reference)
    const double gflops = giga_elems_per_sec * 22.0;

    printf("Performance:\n");
    printf("  Time per iteration: %.4f ms\n", time_per_iter);
    printf("  Elements/sec: %.4f GigaElements/s\n", giga_elems_per_sec);
    printf("  Performance: %.4f GFLOPS\n", gflops);

    // Compute hash for verification
    const uint64_t hash = computeHash(world.elements_dynamic.get(), world.n_elems);
    printf("  Result hash: %016lX\n", hash);
    printf("\n");

    // Print results for external validation
    if (printResults) {
        std::vector<double> energyData(world.n_elems);
#pragma omp parallel for num_threads(teamSizeFor(world.n_elems)) schedule(static)
        for (size_t i = 0; i < world.n_elems; ++i) {
            energyData[i] = world.elements_dynamic[i].current_energy;
        }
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
