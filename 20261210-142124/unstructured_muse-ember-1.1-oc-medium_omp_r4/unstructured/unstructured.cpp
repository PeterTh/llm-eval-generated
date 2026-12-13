#define _GNU_SOURCE 1
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <omp.h>
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

#include "../common/results_output.hpp"

// Pin the calling OpenMP thread to one CPU of the inherited affinity mask:
// thread t -> t-th CPU in an ordering that spreads small teams across
// packages and L3 domains first, using primary cores before SMT siblings.
// Without pinning, threads migrate between NUMA nodes while their statically
// scheduled chunks and first-touched pages do not, which severely hurts
// locality and scaling on multicore NUMA machines. libgomp reads OMP_PLACES
// before main() runs, so placement cannot be requested through the
// environment from inside the program.
inline void pinThreadToCpu() {
#if defined(__linux__)
    static const std::vector<int> cpus = [] {
        std::vector<int> allowed;
        cpu_set_t set;
        CPU_ZERO(&set);
        if (sched_getaffinity(0, sizeof(set), &set) != 0) {
            return allowed;
        }
        for (int c = 0; c < CPU_SETSIZE; ++c) {
            if (CPU_ISSET(c, &set)) {
                allowed.push_back(c);
            }
        }

        // Best-effort topology ordering from sysfs; falls back to plain
        // affinity order if anything is unavailable.
        auto readFile = [](const std::string& path) {
            std::ifstream in(path);
            std::ostringstream ss;
            ss << in.rdbuf();
            std::string s = ss.str();
            while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) {
                s.pop_back();
            }
            return s;
        };
        auto expandList = [](const std::string& list) {
            std::vector<int> v;
            std::stringstream ss(list);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                const size_t dash = tok.find('-');
                try {
                    if (dash == std::string::npos) {
                        v.push_back(std::stoi(tok));
                    } else {
                        const int lo = std::stoi(tok.substr(0, dash));
                        const int hi = std::stoi(tok.substr(dash + 1));
                        for (int i = lo; i <= hi; ++i) {
                            v.push_back(i);
                        }
                    }
                } catch (...) {
                }
            }
            return v;
        };

        struct CpuInfo {
            int cpu;
            std::string domain;  // L3 shared_cpu_list, else package id
            int smt_rank;        // position in thread_siblings_list
            int core_id;
        };
        std::vector<CpuInfo> infos;
        for (int c : allowed) {
            const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(c);
            CpuInfo info{c, "", 0, c};
            info.domain = readFile(base + "/cache/index3/shared_cpu_list");
            if (info.domain.empty()) {
                info.domain = "pkg" + readFile(base + "/topology/physical_package_id");
            }
            const std::vector<int> sibs =
                expandList(readFile(base + "/topology/thread_siblings_list"));
            for (size_t k = 0; k < sibs.size(); ++k) {
                if (sibs[k] == c) {
                    info.smt_rank = static_cast<int>(k);
                }
            }
            try {
                info.core_id = std::stoi(readFile(base + "/topology/core_id"));
            } catch (...) {
            }
            infos.push_back(info);
        }

        // Group by domain (in first-appearance order); within a domain sort
        // primary threads before SMT siblings, then round-robin domains so
        // a small team spans all sockets/cache domains before packing cores.
        std::vector<std::vector<CpuInfo>> domains;
        std::map<std::string, size_t> domainIndex;
        for (const CpuInfo& info : infos) {
            auto it = domainIndex.find(info.domain);
            if (it == domainIndex.end()) {
                domainIndex[info.domain] = domains.size();
                domains.emplace_back();
                it = domainIndex.find(info.domain);
            }
            domains[it->second].push_back(info);
        }
        std::vector<int> ordered;
        if (!domains.empty() && domains.size() < infos.size()) {
            for (auto& d : domains) {
                std::sort(d.begin(), d.end(), [](const CpuInfo& a, const CpuInfo& b) {
                    if (a.smt_rank != b.smt_rank) return a.smt_rank < b.smt_rank;
                    if (a.core_id != b.core_id) return a.core_id < b.core_id;
                    return a.cpu < b.cpu;
                });
            }
            std::vector<size_t> next(domains.size(), 0);
            bool remaining = true;
            while (remaining) {
                remaining = false;
                for (size_t d = 0; d < domains.size(); ++d) {
                    if (next[d] < domains[d].size()) {
                        ordered.push_back(domains[d][next[d]++].cpu);
                        remaining = true;
                    }
                }
            }
        } else {
            ordered = allowed;
        }
        return ordered;
    }();
    if (!cpus.empty()) {
        const int cpu = cpus[static_cast<size_t>(omp_get_thread_num()) % cpus.size()];
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cpu, &set);
        pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    }
#endif
}

// Types to represent unstructured mesh elements
using idx_t = uint64_t;
using val_t = double;

// Maximum number of connections per element (for a 2D grid: 4 neighbors)
constexpr int MAX_CONNECTIONS = 8;

// Material properties for energy transfer
struct Material {
    val_t transfer_coeff;  // Energy transfer coefficient
    val_t external_flow;   // External energy source/sink
};

// Static connectivity information for each element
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

// World state. Mesh arrays use uninitialized allocation (new T[n] for these
// trivial types does not touch the pages), so the parallel build loops below
// perform the first touch on the thread that will later own each chunk
// (static scheduling is consistent between build and simulation), giving
// NUMA-local placement instead of serial zero-fill by the main thread.
struct World {
    std::vector<Material> materials;
    std::unique_ptr<ElementStatic[]> elements_static;
    std::unique_ptr<ElementDynamic[]> elements_dynamic;
    std::unique_ptr<ElementDynamic[]> elements_dynamic_swap;
    size_t n_elements = 0;
};

// Material type IDs
constexpr idx_t DEFAULT_MAT_ID = 0;
constexpr idx_t INFLOW_MAT_ID = 1;
constexpr idx_t OUTFLOW_MAT_ID = 2;

// Build a 2D square grid as an unstructured mesh
// This represents computation on arbitrarily-shaped geometries
void buildSquare2D(World& world, const int n_elems_root) {
    const int n_elems = n_elems_root * n_elems_root;
    
    // Initialize materials
    world.materials.emplace_back(Material{0.8, 0.0});    // Default material
    world.materials.emplace_back(Material{0.8, 0.5});    // Inflow material
    world.materials.emplace_back(Material{0.8, -0.5});   // Outflow material
    
    // Allocate elements (uninitialized storage; first-touched in parallel below)
    world.elements_static.reset(new ElementStatic[n_elems]);
    world.elements_dynamic.reset(new ElementDynamic[n_elems]);
    world.elements_dynamic_swap.reset(new ElementDynamic[n_elems]);
    world.n_elements = static_cast<size_t>(n_elems);

    ElementStatic* __restrict__ elem_static = world.elements_static.get();
    ElementDynamic* __restrict__ elem_dyn = world.elements_dynamic.get();

    // Initialize all elements with default material and zero energy.
    // Each iteration writes a distinct element: no synchronization needed.
    // schedule(static) gives every thread a contiguous chunk, and the same
    // partitioning is used in runSimulation, so pages are first-touched on
    // the NUMA node of the thread that will compute on them.
#pragma omp parallel
    {
        pinThreadToCpu();
#pragma omp for schedule(static)
        for (int i = 0; i < n_elems; ++i) {
            elem_static[i].material_idx = DEFAULT_MAT_ID;
            elem_static[i].num_connections = 0;
            elem_dyn[i].current_energy = 0.0;
            elem_dyn[i].total_flux = 0.0;
        }
    }

    // Build connectivity: each element connects to its neighbors in 2D grid.
    // Each iteration writes only its own element's entry: no synchronization.
#pragma omp parallel
    {
        pinThreadToCpu();
#pragma omp for schedule(static) collapse(2)
        for (int x = 0; x < n_elems_root; ++x) {
            for (int y = 0; y < n_elems_root; ++y) {
                const int idx = x * n_elems_root + y;
                ElementStatic& elem = elem_static[idx];

                // Connect to neighbors (up, down, left, right)
                const int offsets[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};

                for (int n = 0; n < 4; ++n) {
                    const int nx = x + offsets[n][0];
                    const int ny = y + offsets[n][1];

                    // Check if neighbor is within bounds
                    if (nx >= 0 && nx < n_elems_root && ny >= 0 && ny < n_elems_root) {
                        const int neighbor_idx = nx * n_elems_root + ny;
                        elem.connected_idx[elem.num_connections] = neighbor_idx;
                        elem.connected_flux[elem.num_connections] = 1.0;
                        elem.num_connections++;
                    }
                }
            }
        }
    }
    
    // Set corner elements as inflow/outflow to create interesting dynamics
    const int last = n_elems_root - 1;
    world.elements_static[0 * n_elems_root + 0].material_idx = INFLOW_MAT_ID;
    world.elements_static[0 * n_elems_root + last].material_idx = OUTFLOW_MAT_ID;
    world.elements_static[last * n_elems_root + 0].material_idx = OUTFLOW_MAT_ID;
    world.elements_static[last * n_elems_root + last].material_idx = INFLOW_MAT_ID;
}

// Compute energy flux between two elements
inline val_t computeFlux(const Material& mat, const ElementDynamic& this_elem,
                        val_t connection_flux, const ElementDynamic& other_elem) {
    return (other_elem.current_energy - this_elem.current_energy) * 
           mat.transfer_coeff * connection_flux * 0.25;
}

// Run simulation for n_iters iterations
// Each element update reads only the current buffer (its own state and its
// neighbours') and writes only its own slot of the swap buffer, so iterations
// over elements are independent. A single persistent parallel region spans
// all time steps: threads fork once, and the implicit barrier at the end of
// each omp for (plus the barrier of the omp single pointer swap) separates
// successive steps while the raw buffer pointers are exchanged, exactly as
// the original vector swap did. Per-element arithmetic is unchanged and in
// the original order, so results are bit-identical for any thread count.
void runSimulation(World& world, const int n_iters) {
    const size_t n_elems = world.n_elements;

    const ElementStatic* __restrict__ elem_static = world.elements_static.get();
    const Material* __restrict__ materials = world.materials.data();
    ElementDynamic* __restrict__ dyn_cur = world.elements_dynamic.get();
    ElementDynamic* __restrict__ dyn_next = world.elements_dynamic_swap.get();

#pragma omp parallel shared(dyn_cur, dyn_next)
    {
        pinThreadToCpu();
        for (int iter = 0; iter < n_iters; ++iter) {
            // Update all elements. schedule(static): contiguous chunks,
            // matching the build partitioning (NUMA locality, minimal false
            // sharing) and no dynamic-scheduling/atomic overhead.
#pragma omp for schedule(static)
            for (size_t i = 0; i < n_elems; ++i) {
                const ElementStatic& es = elem_static[i];
                const ElementDynamic& ed = dyn_cur[i];
                const Material& mat = materials[es.material_idx];

                // Start with external flow
                val_t total_flux = mat.external_flow;

                // Add flux from all connected elements
                for (idx_t j = 0; j < es.num_connections; ++j) {
                    const idx_t neighbor_idx = es.connected_idx[j];
                    const ElementDynamic& neighbor_dyn = dyn_cur[neighbor_idx];
                    total_flux += computeFlux(mat, ed, es.connected_flux[j], neighbor_dyn);
                }

                // Update element state (own slot only: no race)
                ElementDynamic& elem_write = dyn_next[i];
                elem_write.current_energy = ed.current_energy + total_flux;
                elem_write.total_flux = ed.total_flux + std::abs(total_flux);
            }
            // Implicit barrier at end of omp for ensures dyn_next is complete
            // before it becomes the read buffer; omp single then swaps the
            // buffer pointers and its implicit barrier makes the swap visible
            // to all threads before the next step.
#pragma omp single
            {
                std::swap(dyn_cur, dyn_next);
            }
        }
    }

    // Reflect the (possibly swapped) buffers back into the World object.
    if (dyn_cur != world.elements_dynamic.get()) {
        std::swap(world.elements_dynamic, world.elements_dynamic_swap);
    }
}

// Validate simulation results
bool validateResults(const World& world) {
    val_t energy_sum = 0.0;
    val_t flux_sum = 0.0;
    val_t energy_max = std::numeric_limits<val_t>::lowest();
    val_t energy_min = std::numeric_limits<val_t>::max();
    
    // Sequential on purpose: executed once, and the floating-point sums must
    // keep their original order/bitwise values.
    for (size_t i = 0; i < world.n_elements; ++i) {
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
// XOR reduction is associative and commutative over integers, so the
// parallel result is bit-identical to the sequential one for any thread count.
uint64_t computeHash(const ElementDynamic* __restrict__ elements, const size_t n_elements) {
    uint64_t hash = 0;
#pragma omp parallel reduction(^ : hash)
    {
        pinThreadToCpu();
#pragma omp for schedule(static)
        for (size_t i = 0; i < n_elements; ++i) {
            // Simple hash combining energy and flux values
            const uint64_t* e_ptr = reinterpret_cast<const uint64_t*>(&elements[i].current_energy);
            const uint64_t* f_ptr = reinterpret_cast<const uint64_t*>(&elements[i].total_flux);
            hash ^= (*e_ptr + i) * 0x9e3779b97f4a7c15ULL;
            hash ^= (*f_ptr + i) * 0xbf58476d1ce4e5b9ULL;
        }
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
    const size_t static_mem = world.n_elements * sizeof(ElementStatic);
    const size_t dynamic_mem = world.n_elements * sizeof(ElementDynamic) * 2;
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
    const uint64_t hash = computeHash(world.elements_dynamic.get(), world.n_elements);
    printf("  Result hash: %016lX\n", hash);
    printf("\n");
    
    // Print results for external validation
    if (printResults) {
        std::vector<double> energyData(world.n_elements);
#pragma omp parallel
        {
            pinThreadToCpu();
#pragma omp for schedule(static)
            for (size_t i = 0; i < world.n_elements; ++i) {
                energyData[i] = world.elements_dynamic[i].current_energy;
            }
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
