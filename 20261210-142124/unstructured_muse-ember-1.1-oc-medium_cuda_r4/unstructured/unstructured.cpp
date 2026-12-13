#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include <cuda_runtime.h>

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

// World state
struct World {
    std::vector<Material> materials;
    std::vector<ElementStatic> elements_static;
    std::vector<ElementDynamic> elements_dynamic;
    std::vector<ElementDynamic> elements_dynamic_swap;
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

    // Allocate elements
    world.elements_static.resize(n_elems);
    world.elements_dynamic.resize(n_elems);
    world.elements_dynamic_swap.resize(n_elems);

    // Initialize all elements with default material and zero energy
    for (int i = 0; i < n_elems; ++i) {
        world.elements_static[i].material_idx = DEFAULT_MAT_ID;
        world.elements_static[i].num_connections = 0;
        world.elements_dynamic[i].current_energy = 0.0;
        world.elements_dynamic[i].total_flux = 0.0;
    }

    // Build connectivity: each element connects to its neighbors in 2D grid
    for (int x = 0; x < n_elems_root; ++x) {
        for (int y = 0; y < n_elems_root; ++y) {
            const int idx = x * n_elems_root + y;
            ElementStatic& elem = world.elements_static[idx];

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

    // Set corner elements as inflow/outflow to create interesting dynamics
    const int last = n_elems_root - 1;
    world.elements_static[0 * n_elems_root + 0].material_idx = INFLOW_MAT_ID;
    world.elements_static[0 * n_elems_root + last].material_idx = OUTFLOW_MAT_ID;
    world.elements_static[last * n_elems_root + 0].material_idx = OUTFLOW_MAT_ID;
    world.elements_static[last * n_elems_root + last].material_idx = INFLOW_MAT_ID;
}

// ---------------------------------------------------------------------------
// CUDA implementation
//
// One thread per element (fully parallel across the unstructured mesh).
// The gather over neighbours is the only coupling; elements write only to
// their own slot of the "swap" buffers, so no atomics / synchronisation are
// needed inside an iteration -- exactly the original double-buffer semantics.
//
// Device layout is structure-of-arrays and slot-major for coalescing:
//   meta[i]     : material_idx | (num_connections << 16)   (uint32, 1 load)
//   conn[j*n+i] : j-th neighbour index of element i        (uint32)
//   flux[j*n+i] : j-th flux coefficient (double) -- only allocated/loaded
//                 when some coefficient != 1.0.  In that (here unused) case
//                 the generic kernel reproduces the original arithmetic
//                 ((other-this)*coeff*flux)*0.25 bit-for-bit modulo FMA
//                 contraction.  When every flux is exactly 1.0 (as built by
//                 buildSquare2D) the "*1.0" is an exact no-op, so the
//                 specialised kernel omits those loads/multiplies safely.
//   energy/flux are separate SoA double arrays (the original AoS pair's
//   total_flux is never read for a neighbour, so splitting halves gather
//   traffic).  Neighbour energies are fetched with __ldg (read-only cache);
//   neighbours of consecutive threads overlap heavily in L1/L2.
// Ping-pong device pointers replace the per-iteration host vector swap:
// zero copies between iterations.
// ---------------------------------------------------------------------------

#define CUDA_CHECK(x)                                                        \
    do {                                                                     \
        cudaError_t err_ = (x);                                              \
        if (err_ != cudaSuccess) {                                           \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__,    \
                    __LINE__, cudaGetErrorString(err_));                    \
            exit(1);                                                         \
        }                                                                    \
    } while (0)

struct GpuWorld {
    uint32_t n = 0;
    uint32_t slots = 1;       // max num_connections (>=1)
    bool unit_flux = true;
    uint32_t* meta = nullptr;          // n
    uint32_t* conn = nullptr;          // slots * n, slot-major
    double* flux = nullptr;            // slots * n, or nullptr if unit_flux
    double* mat_coeff = nullptr;       // materials.size()
    double* mat_ext = nullptr;         // materials.size()
    double* energy[2] = {nullptr, nullptr};
    double* total_flux[2] = {nullptr, nullptr};
    int cur = 0;                       // index of current energy/flux buffers
};

template <bool UNIT_FLUX>
__global__ void __launch_bounds__(256) stepKernel(
        const uint32_t* __restrict__ meta,
        const uint32_t* __restrict__ conn,
        const double* __restrict__ flux,
        const double* __restrict__ mat_coeff,
        const double* __restrict__ mat_ext,
        const double* __restrict__ src_energy,
        const double* __restrict__ src_flux,
        double* __restrict__ dst_energy,
        double* __restrict__ dst_flux,
        const uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const uint32_t m = __ldg(meta + i);
    const double coeff = __ldg(mat_coeff + (m & 0xFFFFu));
    const uint32_t num = m >> 16;

    const double cur_energy = __ldg(src_energy + i);
    double total_flux = __ldg(mat_ext + (m & 0xFFFFu));

    // Connections are accumulated in the original order, preserving the
    // original floating-point summation order for every element.
    #pragma unroll 8
    for (uint32_t j = 0; j < num; ++j) {
        const uint32_t nb = __ldg(conn + (size_t)j * n + i);
        const double other = __ldg(src_energy + nb);
        double term = (other - cur_energy) * coeff;
        if (!UNIT_FLUX) term *= __ldg(flux + (size_t)j * n + i);
        term *= 0.25;
        total_flux += term;
    }

    dst_energy[i] = cur_energy + total_flux;
    dst_flux[i] = __ldg(src_flux + i) + fabs(total_flux);
}

// Pack the host AoS world into compact device SoA buffers and upload.
// Runs once, outside the timed simulation loop.
void initGpuWorld(GpuWorld& gw, const World& world) {
    const size_t n = world.elements_static.size();
    gw.n = (uint32_t)n;
    if (n == 0) return;

    uint32_t max_conn = 1;
    bool unit = true;
    for (const auto& e : world.elements_static) {
        max_conn = std::max(max_conn, (uint32_t)e.num_connections);
        for (idx_t j = 0; j < e.num_connections; ++j)
            if (e.connected_flux[j] != 1.0) unit = false;
    }
    gw.slots = std::min<uint32_t>(max_conn, MAX_CONNECTIONS);
    gw.unit_flux = unit;

    std::vector<uint32_t> meta(n);
    std::vector<uint32_t> conn((size_t)gw.slots * n);
    std::vector<double> flux(unit ? 0 : (size_t)gw.slots * n);
    std::vector<double> energy(n), tflux(n);

    for (size_t i = 0; i < n; ++i) {
        const ElementStatic& e = world.elements_static[i];
        meta[i] = (uint32_t)e.material_idx | ((uint32_t)e.num_connections << 16);
        for (idx_t j = 0; j < e.num_connections && j < gw.slots; ++j) {
            conn[(size_t)j * n + i] = (uint32_t)e.connected_idx[j];
            if (!unit) flux[(size_t)j * n + i] = e.connected_flux[j];
        }
        energy[i] = world.elements_dynamic[i].current_energy;
        tflux[i] = world.elements_dynamic[i].total_flux;
    }

    const size_t nm = world.materials.size();
    std::vector<double> coeff(nm), ext(nm);
    for (size_t i = 0; i < nm; ++i) {
        coeff[i] = world.materials[i].transfer_coeff;
        ext[i] = world.materials[i].external_flow;
    }

    CUDA_CHECK(cudaMalloc(&gw.meta, n * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&gw.conn, (size_t)gw.slots * n * sizeof(uint32_t)));
    if (!unit)
        CUDA_CHECK(cudaMalloc(&gw.flux, (size_t)gw.slots * n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&gw.mat_coeff, nm * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&gw.mat_ext, nm * sizeof(double)));
    for (int b = 0; b < 2; ++b) {
        CUDA_CHECK(cudaMalloc(&gw.energy[b], n * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&gw.total_flux[b], n * sizeof(double)));
    }

    CUDA_CHECK(cudaMemcpy(gw.meta, meta.data(), n * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(gw.conn, conn.data(), (size_t)gw.slots * n * sizeof(uint32_t), cudaMemcpyHostToDevice));
    if (!unit)
        CUDA_CHECK(cudaMemcpy(gw.flux, flux.data(), (size_t)gw.slots * n * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(gw.mat_coeff, coeff.data(), nm * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(gw.mat_ext, ext.data(), nm * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(gw.energy[0], energy.data(), n * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(gw.total_flux[0], tflux.data(), n * sizeof(double), cudaMemcpyHostToDevice));
    gw.cur = 0;
}

// Timed part: n_iters kernel launches with pointer ping-pong (no copies,
// no host synchronisation between iterations).
void runSimulation(GpuWorld& gw, const int n_iters) {
    if (gw.n == 0 || n_iters <= 0) return;
    const uint32_t blocks = (gw.n + 255) / 256;

    for (int iter = 0; iter < n_iters; ++iter) {
        const int nxt = gw.cur ^ 1;
        if (gw.unit_flux) {
            stepKernel<true><<<blocks, 256>>>(
                gw.meta, gw.conn, nullptr, gw.mat_coeff, gw.mat_ext,
                gw.energy[gw.cur], gw.total_flux[gw.cur],
                gw.energy[nxt], gw.total_flux[nxt], gw.n);
        } else {
            stepKernel<false><<<blocks, 256>>>(
                gw.meta, gw.conn, gw.flux, gw.mat_coeff, gw.mat_ext,
                gw.energy[gw.cur], gw.total_flux[gw.cur],
                gw.energy[nxt], gw.total_flux[nxt], gw.n);
        }
        gw.cur = nxt;
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}

// Copy final state back into the host world (for hash/validate/print).
void copyBackGpu(GpuWorld& gw, World& world) {
    if (gw.n == 0) return;
    std::vector<double> energy(gw.n), tflux(gw.n);
    CUDA_CHECK(cudaMemcpy(energy.data(), gw.energy[gw.cur], gw.n * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(tflux.data(), gw.total_flux[gw.cur], gw.n * sizeof(double), cudaMemcpyDeviceToHost));
    for (uint32_t i = 0; i < gw.n; ++i) {
        world.elements_dynamic[i].current_energy = energy[i];
        world.elements_dynamic[i].total_flux = tflux[i];
    }
}

void freeGpuWorld(GpuWorld& gw) {
    cudaFree(gw.meta);
    cudaFree(gw.conn);
    cudaFree(gw.flux);
    cudaFree(gw.mat_coeff);
    cudaFree(gw.mat_ext);
    for (int b = 0; b < 2; ++b) {
        cudaFree(gw.energy[b]);
        cudaFree(gw.total_flux[b]);
    }
}

// Validate simulation results
bool validateResults(const World& world) {
    val_t energy_sum = 0.0;
    val_t flux_sum = 0.0;
    val_t energy_max = std::numeric_limits<val_t>::lowest();
    val_t energy_min = std::numeric_limits<val_t>::max();

    for (const auto& elem : world.elements_dynamic) {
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

// Compute a simple hash of the results for verification
uint64_t computeHash(const std::vector<ElementDynamic>& elements) {
    uint64_t hash = 0;
    for (size_t i = 0; i < elements.size(); ++i) {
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
    // This program uses a single GPU; avoid multi-GPU enumeration cost on
    // startup (respect an externally set CUDA_VISIBLE_DEVICES if present).
    setenv("CUDA_VISIBLE_DEVICES", "0", 0);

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
    const size_t static_mem = world.elements_static.size() * sizeof(ElementStatic);
    const size_t dynamic_mem = world.elements_dynamic.size() * sizeof(ElementDynamic) * 2;
    const size_t total_mem = static_mem + dynamic_mem;
    printf("Memory usage: %.2f MB (static: %.2f MB, dynamic: %.2f MB)\n",
           total_mem / (1024.0 * 1024.0),
           static_mem / (1024.0 * 1024.0),
           dynamic_mem / (1024.0 * 1024.0));
    printf("\n");

    // Upload compact SoA layout to the GPU (setup, outside the timed loop)
    GpuWorld gw;
    initGpuWorld(gw, world);

    // Run simulation
    printf("Running simulation...\n");
    auto start = std::chrono::high_resolution_clock::now();

    runSimulation(gw, n_iters);

    auto end = std::chrono::high_resolution_clock::now();
    auto duration_ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();

    copyBackGpu(gw, world);
    freeGpuWorld(gw);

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
    const uint64_t hash = computeHash(world.elements_dynamic);
    printf("  Result hash: %016lX\n", hash);
    printf("\n");

    // Print results for external validation
    if (printResults) {
        std::vector<double> energyData;
        energyData.reserve(world.elements_dynamic.size());
        for (const auto& elem : world.elements_dynamic) {
            energyData.push_back(elem.current_energy);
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
