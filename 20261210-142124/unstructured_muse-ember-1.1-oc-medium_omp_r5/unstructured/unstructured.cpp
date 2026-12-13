#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include <omp.h>

#include "../common/results_output.hpp"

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

// Cache-line aligned, uninitialized storage.
//
// Deliberately NOT zero-initialized (unlike vector::resize): pages are
// first touched by whichever thread writes them first.  The build phase
// writes every element in parallel with the same static partitioning the
// simulation loop later uses, so on NUMA machines each thread's pages end
// up on its local node instead of all landing on the allocating thread's
// node during a serial memset.
template <typename T>
struct AlignedBuffer {
    T* ptr = nullptr;
    size_t n = 0;

    AlignedBuffer() = default;
    explicit AlignedBuffer(size_t count) { allocate(count); }
    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;
    AlignedBuffer(AlignedBuffer&& other) noexcept : ptr(other.ptr), n(other.n) {
        other.ptr = nullptr;
        other.n = 0;
    }
    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
        if (this != &other) {
            std::free(ptr);
            ptr = other.ptr;
            n = other.n;
            other.ptr = nullptr;
            other.n = 0;
        }
        return *this;
    }
    ~AlignedBuffer() { std::free(ptr); }

    void allocate(size_t count) {
        std::free(ptr);
        n = count;
        const size_t want = std::max<size_t>(count, 1) * sizeof(T);
        const size_t bytes = (want + 63) & ~size_t(63);
        ptr = static_cast<T*>(std::aligned_alloc(64, bytes));
        if (!ptr) {
            std::fprintf(stderr, "allocation failed (%zu bytes)\n", bytes);
            std::abort();
        }
    }
    void swap(AlignedBuffer& other) noexcept {
        std::swap(ptr, other.ptr);
        std::swap(n, other.n);
    }
    T* get() { return ptr; }
    const T* get() const { return ptr; }
    T& operator[](size_t i) { return ptr[i]; }
    const T& operator[](size_t i) const { return ptr[i]; }
    size_t size() const { return n; }
    size_t bytes() const { return n * sizeof(T); }
};

// World state.
//
// The mesh is stored in CSR form (offsets / connected_idx / connected_flux)
// plus per-element material properties and a structure-of-arrays dynamic
// state.  This is the canonical layout for an unstructured mesh and, unlike
// a fixed-size per-element struct padded to MAX_CONNECTIONS entries, streams
// only the bytes actually used each iteration -- the simulation is memory
// bandwidth bound, so this cuts traffic roughly in half.  Neighbor order in
// the CSR arrays is identical to the original connectivity order, and the
// per-element arithmetic is unchanged, so results are bit-identical.
struct World {
    std::vector<Material> materials;
    size_t n_elems = 0;

    // CSR connectivity (read-only during the simulation)
    AlignedBuffer<idx_t>    offsets;      // n_elems + 1 entries
    AlignedBuffer<uint32_t> connected_idx;   // directed edges
    AlignedBuffer<val_t>    connected_flux;  // directed edges

    // Per-element material properties (copied from materials[] at build)
    AlignedBuffer<val_t> coeff;      // transfer coefficient
    AlignedBuffer<val_t> ext_flow;   // external flow

    // Dynamic state, structure of arrays (double-buffered)
    AlignedBuffer<val_t> energy;
    AlignedBuffer<val_t> flux;
    AlignedBuffer<val_t> energy_swap;
    AlignedBuffer<val_t> flux_swap;
};

// Size of the OpenMP team for a problem of n elements: enough threads to
// saturate the machine, but no more than the work can feed (at least ~8192
// elements per thread) and never more than 128 threads, beyond which the
// per-iteration barrier cost across sockets outweighs the extra workers
// for this bandwidth-bound kernel.  Always honors a smaller team requested
// through the standard OpenMP environment (omp_get_max_threads).
inline int teamSizeFor(size_t n) {
    const int max_threads = omp_get_max_threads();
    const size_t by_work = std::max<size_t>(1, (n + 8191) / 8192);
    long t = std::min<long>(max_threads,
                            std::min<long>(static_cast<long>(by_work), 128));
    return static_cast<int>(std::max<long>(t, 1));
}

// Material type IDs
constexpr idx_t DEFAULT_MAT_ID = 0;
constexpr idx_t INFLOW_MAT_ID = 1;
constexpr idx_t OUTFLOW_MAT_ID = 2;

// Build a 2D square grid as an unstructured mesh
// This represents computation on arbitrarily-shaped geometries
void buildSquare2D(World& world, const int n_elems_root) {
    const size_t root = static_cast<size_t>(n_elems_root);
    const size_t n_elems = root * root;
    world.n_elems = n_elems;

    // Initialize materials
    world.materials.emplace_back(Material{0.8, 0.0});    // Default material
    world.materials.emplace_back(Material{0.8, 0.5});    // Inflow material
    world.materials.emplace_back(Material{0.8, -0.5});   // Outflow material

    // Directed edge count for a root x root grid: 4 * root * (root - 1)
    const size_t n_edges = (root > 0) ? 4 * root * (root - 1) : 0;

    world.offsets.allocate(n_elems + 1);
    world.connected_idx.allocate(n_edges);
    world.connected_flux.allocate(n_edges);
    world.coeff.allocate(n_elems);
    world.ext_flow.allocate(n_elems);
    world.energy.allocate(n_elems);
    world.flux.allocate(n_elems);
    world.energy_swap.allocate(n_elems);
    world.flux_swap.allocate(n_elems);

    const int max_threads = omp_get_max_threads();
    AlignedBuffer<uint32_t> counts;
    counts.allocate(n_elems);
    AlignedBuffer<idx_t> chunk_sums;
    chunk_sums.allocate(static_cast<size_t>(max_threads));
    AlignedBuffer<idx_t> chunk_starts;
    chunk_starts.allocate(static_cast<size_t>(max_threads));

    const val_t def_coeff = world.materials[DEFAULT_MAT_ID].transfer_coeff;
    const val_t def_ext = world.materials[DEFAULT_MAT_ID].external_flow;
    const size_t root_i = root;

    // Pass 1 (parallel): per-element material properties, zeroed dynamic
    // state, and connection counts.  Writing every element here performs
    // the NUMA first-touch with the simulation's partitioning.
    const int build_threads = teamSizeFor(n_elems);
    #pragma omp parallel for collapse(2) schedule(static) num_threads(build_threads)
    for (size_t x = 0; x < root_i; ++x) {
        for (size_t y = 0; y < root_i; ++y) {
            const size_t idx = x * root_i + y;
            world.coeff[idx] = def_coeff;
            world.ext_flow[idx] = def_ext;
            world.energy[idx] = 0.0;
            world.flux[idx] = 0.0;
            counts[idx] = static_cast<uint32_t>(
                (x > 0) + (x + 1 < root_i) + (y > 0) + (y + 1 < root_i));
        }
    }

    // Pass 2 (parallel): exclusive prefix sum of the connection counts,
    // giving the CSR row offsets.
    #pragma omp parallel num_threads(build_threads)
    {
        const int tid = omp_get_thread_num();
        const int nt = omp_get_num_threads();
        const size_t chunk = (n_elems + static_cast<size_t>(nt) - 1) /
                             static_cast<size_t>(nt);
        const size_t begin = std::min(n_elems, static_cast<size_t>(tid) * chunk);
        const size_t end = std::min(n_elems, begin + chunk);

        idx_t local = 0;
        const uint32_t* __restrict__ cptr = counts.get();
        for (size_t i = begin; i < end; ++i) local += cptr[i];
        chunk_sums[static_cast<size_t>(tid)] = local;

        #pragma omp barrier
        #pragma omp single
        {
            idx_t running = 0;
            for (int t = 0; t < nt; ++t) {
                chunk_starts[static_cast<size_t>(t)] = running;
                running += chunk_sums[static_cast<size_t>(t)];
            }
            world.offsets[n_elems] = running;
        }
        // implicit barrier at the end of `single` makes chunk_starts visible

        idx_t* __restrict__ optr = world.offsets.get();
        idx_t run = chunk_starts[static_cast<size_t>(tid)];
        for (size_t i = begin; i < end; ++i) {
            optr[i] = run;
            run += cptr[i];
        }
    }

    // Pass 3 (parallel): fill connectivity.  Neighbors are emitted in the
    // same order as the original code: (+1,0), (-1,0), (0,+1), (0,-1).
    #pragma omp parallel for collapse(2) schedule(static) num_threads(build_threads)
    for (size_t x = 0; x < root_i; ++x) {
        for (size_t y = 0; y < root_i; ++y) {
            const size_t idx = x * root_i + y;
            idx_t cursor = world.offsets[idx];
            const int offsets_xy[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
            for (int nn = 0; nn < 4; ++nn) {
                const long nx = static_cast<long>(x) + offsets_xy[nn][0];
                const long ny = static_cast<long>(y) + offsets_xy[nn][1];
                if (nx >= 0 && nx < static_cast<long>(root_i) &&
                    ny >= 0 && ny < static_cast<long>(root_i)) {
                    world.connected_idx[cursor] =
                        static_cast<uint32_t>(static_cast<size_t>(nx) * root_i +
                                              static_cast<size_t>(ny));
                    world.connected_flux[cursor] = 1.0;
                    ++cursor;
                }
            }
        }
    }

    // Set corner elements as inflow/outflow to create interesting dynamics.
    // Done serially, in the original assignment order, so that degenerate
    // grids (root == 1, where all four corners coincide) match exactly.
    if (n_elems > 0) {
        const size_t last = root - 1;
        const size_t corners[4] = {0,
                                   0 * root + last,
                                   last * root + 0,
                                   last * root + last};
        const idx_t corner_mats[4] = {INFLOW_MAT_ID, OUTFLOW_MAT_ID,
                                      OUTFLOW_MAT_ID, INFLOW_MAT_ID};
        for (int c = 0; c < 4; ++c) {
            const Material& m = world.materials[corner_mats[c]];
            world.coeff[corners[c]] = m.transfer_coeff;
            world.ext_flow[corners[c]] = m.external_flow;
        }
    }
}

// Run simulation for n_iters iterations.
//
// One persistent parallel team spans all iterations: each iteration's work
// is distributed with a static schedule (contiguous ranges, matching the
// build phase's first-touch and keeping each thread on its NUMA-local
// pages), and a single thread swaps the double buffers between iterations.
// The `single` construct's implicit barrier guarantees the swap is visible
// to every thread before the next iteration reads the new buffer, and the
// implicit barrier at the end of each `omp for` guarantees all writes to
// the destination buffer complete before any thread reads it back.
void runSimulation(World& world, const int n_iters) {
    const size_t n_elems = world.n_elems;
    const idx_t* __restrict__ offsets = world.offsets.get();
    const uint32_t* __restrict__ connected_idx = world.connected_idx.get();
    const val_t* __restrict__ connected_flux = world.connected_flux.get();
    const val_t* __restrict__ coeff = world.coeff.get();
    const val_t* __restrict__ ext_flow = world.ext_flow.get();

    const int sim_threads = teamSizeFor(n_elems);
    #pragma omp parallel num_threads(sim_threads)
    {
        for (int iter = 0; iter < n_iters; ++iter) {
            const val_t* __restrict__ src_energy = world.energy.get();
            const val_t* __restrict__ src_flux = world.flux.get();
            val_t* __restrict__ dst_energy = world.energy_swap.get();
            val_t* __restrict__ dst_flux = world.flux_swap.get();

            #pragma omp for schedule(static)
            for (size_t i = 0; i < n_elems; ++i) {
                const val_t c = coeff[i];
                const val_t cur = src_energy[i];
                val_t total_flux = ext_flow[i];

                const idx_t j_begin = offsets[i];
                const idx_t j_end = offsets[i + 1];
                for (idx_t j = j_begin; j < j_end; ++j) {
                    const val_t other = src_energy[connected_idx[j]];
                    total_flux += (other - cur) * c * connected_flux[j] * 0.25;
                }

                dst_energy[i] = cur + total_flux;
                dst_flux[i] = src_flux[i] + std::abs(total_flux);
            }
            // implicit barrier: all dst writes complete before the swap

            #pragma omp single
            {
                world.energy.swap(world.energy_swap);
                world.flux.swap(world.flux_swap);
            }
            // implicit barrier: everyone sees the swapped buffers
        }
    }
}

// Validate simulation results
bool validateResults(const World& world) {
    val_t energy_sum = 0.0;
    val_t flux_sum = 0.0;
    val_t energy_max = std::numeric_limits<val_t>::lowest();
    val_t energy_min = std::numeric_limits<val_t>::max();

    const val_t* __restrict__ energy = world.energy.get();
    const val_t* __restrict__ flux = world.flux.get();
    const size_t n = world.n_elems;

    // Parallel reduction, plus the (exact) min/max reductions.  The sums
    // are accumulated per thread and combined by OpenMP; this only affects
    // last-ulp rounding of the printed diagnostic, never the state.
    #pragma omp parallel for schedule(static) num_threads(teamSizeFor(n)) reduction(+ : energy_sum, flux_sum) \
        reduction(max : energy_max) reduction(min : energy_min)
    for (size_t i = 0; i < n; ++i) {
        energy_sum += energy[i];
        flux_sum += flux[i];
        energy_max = std::max(energy[i], energy_max);
        energy_min = std::min(energy[i], energy_min);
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
// XOR combination is associative and commutative, so the parallel
// reduction produces exactly the sequential result.
uint64_t computeHash(const World& world) {
    uint64_t hash = 0;
    const val_t* __restrict__ energy = world.energy.get();
    const val_t* __restrict__ flux = world.flux.get();
    const size_t n = world.n_elems;

    #pragma omp parallel for schedule(static) num_threads(teamSizeFor(n)) reduction(^ : hash)
    for (size_t i = 0; i < n; ++i) {
        // Simple hash combining energy and flux values
        const uint64_t* e_ptr = reinterpret_cast<const uint64_t*>(&energy[i]);
        const uint64_t* f_ptr = reinterpret_cast<const uint64_t*>(&flux[i]);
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
    const size_t static_mem = world.offsets.bytes() + world.connected_idx.bytes() +
                              world.connected_flux.bytes() + world.coeff.bytes() +
                              world.ext_flow.bytes();
    const size_t dynamic_mem = world.energy.bytes() + world.flux.bytes() +
                               world.energy_swap.bytes() + world.flux_swap.bytes();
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
    const double giga_elems_per_sec = (n_measured_iters * (double)n_elems) / (duration_ms / 1000.0) / 1e9;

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
        std::vector<double> energyData(world.n_elems);
        double* __restrict__ out = energyData.data();
        const double* __restrict__ energy = world.energy.get();
        const size_t n = world.n_elems;
        #pragma omp parallel for schedule(static) num_threads(teamSizeFor(n))
        for (size_t i = 0; i < n; ++i) {
            out[i] = energy[i];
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
