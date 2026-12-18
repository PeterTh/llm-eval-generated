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

    // Device-side (struct-of-arrays) simulation state
    uint32_t* d_nconn = nullptr;
    uint32_t* d_conn_idx = nullptr;
    val_t* d_conn_flux = nullptr;
    val_t* d_coeff = nullptr;
    val_t* d_ext = nullptr;
    val_t* d_energy0 = nullptr;
    val_t* d_energy1 = nullptr;
    val_t* d_flux0 = nullptr;
    val_t* d_flux1 = nullptr;
    size_t d_n_elems = 0;

    World() = default;
    World(const World&) = delete;
    World& operator=(const World&) = delete;

    ~World() {
        if (d_nconn) cudaFree(d_nconn);
        if (d_conn_idx) cudaFree(d_conn_idx);
        if (d_conn_flux) cudaFree(d_conn_flux);
        if (d_coeff) cudaFree(d_coeff);
        if (d_ext) cudaFree(d_ext);
        if (d_energy0) cudaFree(d_energy0);
        if (d_energy1) cudaFree(d_energy1);
        if (d_flux0) cudaFree(d_flux0);
        if (d_flux1) cudaFree(d_flux1);
    }
};

// Material type IDs
constexpr idx_t DEFAULT_MAT_ID = 0;
constexpr idx_t INFLOW_MAT_ID = 1;
constexpr idx_t OUTFLOW_MAT_ID = 2;

static inline void checkCuda(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error (%s): %s\n", msg, cudaGetErrorString(err));
        std::exit(1);
    }
}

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

    // Upload the mesh into coalesced struct-of-arrays device buffers
    const size_t n = static_cast<size_t>(n_elems);
    world.d_n_elems = n;
    if (n == 0) return;

    std::vector<uint32_t> h_nconn(n);
    std::vector<uint32_t> h_idx(n * MAX_CONNECTIONS, 0);
    std::vector<val_t> h_conn_flux(n * MAX_CONNECTIONS, 0.0);
    std::vector<val_t> h_coeff(n);
    std::vector<val_t> h_ext(n);
    std::vector<val_t> h_energy(n);
    std::vector<val_t> h_flux(n);

    for (size_t i = 0; i < n; ++i) {
        const ElementStatic& es = world.elements_static[i];
        const Material& mat = world.materials[es.material_idx];
        h_nconn[i] = static_cast<uint32_t>(es.num_connections);
        h_coeff[i] = mat.transfer_coeff;
        h_ext[i] = mat.external_flow;
        for (idx_t j = 0; j < es.num_connections; ++j) {
            h_idx[static_cast<size_t>(j) * n + i] = static_cast<uint32_t>(es.connected_idx[j]);
            h_conn_flux[static_cast<size_t>(j) * n + i] = es.connected_flux[j];
        }
        h_energy[i] = world.elements_dynamic[i].current_energy;
        h_flux[i] = world.elements_dynamic[i].total_flux;
    }

    checkCuda(cudaMalloc(&world.d_nconn, n * sizeof(uint32_t)), "malloc nconn");
    checkCuda(cudaMalloc(&world.d_conn_idx, n * MAX_CONNECTIONS * sizeof(uint32_t)), "malloc conn_idx");
    checkCuda(cudaMalloc(&world.d_conn_flux, n * MAX_CONNECTIONS * sizeof(val_t)), "malloc conn_flux");
    checkCuda(cudaMalloc(&world.d_coeff, n * sizeof(val_t)), "malloc coeff");
    checkCuda(cudaMalloc(&world.d_ext, n * sizeof(val_t)), "malloc ext");
    checkCuda(cudaMalloc(&world.d_energy0, n * sizeof(val_t)), "malloc energy0");
    checkCuda(cudaMalloc(&world.d_energy1, n * sizeof(val_t)), "malloc energy1");
    checkCuda(cudaMalloc(&world.d_flux0, n * sizeof(val_t)), "malloc flux0");
    checkCuda(cudaMalloc(&world.d_flux1, n * sizeof(val_t)), "malloc flux1");

    checkCuda(cudaMemcpy(world.d_nconn, h_nconn.data(), n * sizeof(uint32_t), cudaMemcpyHostToDevice), "copy nconn");
    checkCuda(cudaMemcpy(world.d_conn_idx, h_idx.data(), n * MAX_CONNECTIONS * sizeof(uint32_t), cudaMemcpyHostToDevice), "copy conn_idx");
    checkCuda(cudaMemcpy(world.d_conn_flux, h_conn_flux.data(), n * MAX_CONNECTIONS * sizeof(val_t), cudaMemcpyHostToDevice), "copy conn_flux");
    checkCuda(cudaMemcpy(world.d_coeff, h_coeff.data(), n * sizeof(val_t), cudaMemcpyHostToDevice), "copy coeff");
    checkCuda(cudaMemcpy(world.d_ext, h_ext.data(), n * sizeof(val_t), cudaMemcpyHostToDevice), "copy ext");
    checkCuda(cudaMemcpy(world.d_energy0, h_energy.data(), n * sizeof(val_t), cudaMemcpyHostToDevice), "copy energy0");
    checkCuda(cudaMemcpy(world.d_flux0, h_flux.data(), n * sizeof(val_t), cudaMemcpyHostToDevice), "copy flux0");
}

// GPU kernel: each thread advances one unstructured mesh element
__global__ void simulateKernel(
    const size_t n,
    const uint32_t* __restrict__ nconn,
    const uint32_t* __restrict__ conn_idx,
    const val_t* __restrict__ conn_flux,
    const val_t* __restrict__ coeff,
    const val_t* __restrict__ ext,
    const val_t* __restrict__ energy_in,
    const val_t* __restrict__ flux_in,
    val_t* __restrict__ energy_out,
    val_t* __restrict__ flux_out) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const val_t this_energy = energy_in[i];
    const val_t c = coeff[i];
    const uint32_t nc = nconn[i];
    val_t total_flux = ext[i];

    for (uint32_t j = 0; j < nc; ++j) {
        const size_t off = static_cast<size_t>(j) * n + i;
        const uint32_t neighbor_idx = conn_idx[off];
        const val_t neighbor_energy = __ldg(energy_in + neighbor_idx);
        const val_t cf = conn_flux[off];
        total_flux += (neighbor_energy - this_energy) * c * cf * 0.25;
    }

    energy_out[i] = this_energy + total_flux;
    flux_out[i] = flux_in[i] + fabs(total_flux);
}

// Run simulation for n_iters iterations
void runSimulation(World& world, const int n_iters) {
    const size_t n_elems = world.elements_static.size();
    if (n_elems == 0 || n_iters <= 0) return;

    val_t* energy_in = world.d_energy0;
    val_t* energy_out = world.d_energy1;
    val_t* flux_in = world.d_flux0;
    val_t* flux_out = world.d_flux1;

    const int threads = 256;
    const unsigned int blocks = static_cast<unsigned int>((n_elems + threads - 1) / threads);

    for (int iter = 0; iter < n_iters; ++iter) {
        simulateKernel<<<blocks, threads>>>(
            n_elems,
            world.d_nconn,
            world.d_conn_idx,
            world.d_conn_flux,
            world.d_coeff,
            world.d_ext,
            energy_in,
            flux_in,
            energy_out,
            flux_out);
        checkCuda(cudaGetLastError(), "kernel launch");

        std::swap(energy_in, energy_out);
        std::swap(flux_in, flux_out);
    }

    checkCuda(cudaDeviceSynchronize(), "kernel synchronize");

    // Publish the final device state back into the host world structure
    std::vector<val_t> h_energy(n_elems);
    std::vector<val_t> h_flux(n_elems);
    checkCuda(cudaMemcpy(h_energy.data(), energy_in, n_elems * sizeof(val_t), cudaMemcpyDeviceToHost), "copy energy out");
    checkCuda(cudaMemcpy(h_flux.data(), flux_in, n_elems * sizeof(val_t), cudaMemcpyDeviceToHost), "copy flux out");
    for (size_t i = 0; i < n_elems; ++i) {
        world.elements_dynamic[i].current_energy = h_energy[i];
        world.elements_dynamic[i].total_flux = h_flux[i];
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
