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

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,   \
                    cudaGetErrorString(err__));                                \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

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

    // Device state (structure-of-arrays layout for coalesced access)
    uint8_t* d_material_idx = nullptr;
    uint8_t* d_num_connections = nullptr;
    uint32_t* d_connected_idx = nullptr;
    val_t* d_connected_flux = nullptr;
    Material* d_materials = nullptr;
    val_t* d_energy[2] = {nullptr, nullptr};
    val_t* d_flux[2] = {nullptr, nullptr};
    int current_state = 0;
    bool device_initialized = false;

    // Pinned host result buffers (avoid page faults and extra copies)
    val_t* h_energy = nullptr;
    val_t* h_flux = nullptr;

    void freeDevice() {
        if (d_material_idx) { cudaFree(d_material_idx); d_material_idx = nullptr; }
        if (d_num_connections) { cudaFree(d_num_connections); d_num_connections = nullptr; }
        if (d_connected_idx) { cudaFree(d_connected_idx); d_connected_idx = nullptr; }
        if (d_connected_flux) { cudaFree(d_connected_flux); d_connected_flux = nullptr; }
        if (d_materials) { cudaFree(d_materials); d_materials = nullptr; }
        for (int s = 0; s < 2; ++s) {
            if (d_energy[s]) { cudaFree(d_energy[s]); d_energy[s] = nullptr; }
            if (d_flux[s]) { cudaFree(d_flux[s]); d_flux[s] = nullptr; }
        }
        if (h_energy) { cudaFreeHost(h_energy); h_energy = nullptr; }
        if (h_flux) { cudaFreeHost(h_flux); h_flux = nullptr; }
        device_initialized = false;
    }

    ~World() { freeDevice(); }

    World() = default;
    World(const World&) = delete;
    World& operator=(const World&) = delete;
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
    
    // Initialize all elements with default material
    for (int i = 0; i < n_elems; ++i) {
        world.elements_static[i].material_idx = DEFAULT_MAT_ID;
        world.elements_static[i].num_connections = 0;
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

    // Prepare the device-side data once the mesh is built
    world.freeDevice();
    world.current_state = 0;

    if (n_elems <= 0) {
        world.device_initialized = true;
        return;
    }

    const size_t num_elems = static_cast<size_t>(n_elems);
    const size_t total_connections = num_elems * static_cast<size_t>(MAX_CONNECTIONS);

    std::vector<uint8_t> h_material_idx(num_elems);
    std::vector<uint8_t> h_num_connections(num_elems);
    std::vector<uint32_t> h_connected_idx(total_connections, 0);
    std::vector<val_t> h_connected_flux(total_connections, 0.0);

    for (size_t i = 0; i < num_elems; ++i) {
        const ElementStatic& elem = world.elements_static[i];
        h_material_idx[i] = static_cast<uint8_t>(elem.material_idx);
        h_num_connections[i] = static_cast<uint8_t>(elem.num_connections);
        for (idx_t j = 0; j < elem.num_connections; ++j) {
            const size_t k = static_cast<size_t>(j) * num_elems + i;
            h_connected_idx[k] = static_cast<uint32_t>(elem.connected_idx[j]);
            h_connected_flux[k] = elem.connected_flux[j];
        }
    }

    CUDA_CHECK(cudaMalloc(&world.d_material_idx, num_elems * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&world.d_num_connections, num_elems * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&world.d_connected_idx, total_connections * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&world.d_connected_flux, total_connections * sizeof(val_t)));
    CUDA_CHECK(cudaMalloc(&world.d_materials, world.materials.size() * sizeof(Material)));
    CUDA_CHECK(cudaMalloc(&world.d_energy[0], num_elems * sizeof(val_t)));
    CUDA_CHECK(cudaMalloc(&world.d_energy[1], num_elems * sizeof(val_t)));
    CUDA_CHECK(cudaMalloc(&world.d_flux[0], num_elems * sizeof(val_t)));
    CUDA_CHECK(cudaMalloc(&world.d_flux[1], num_elems * sizeof(val_t)));
    CUDA_CHECK(cudaHostAlloc(&world.h_energy, num_elems * sizeof(val_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&world.h_flux, num_elems * sizeof(val_t), cudaHostAllocDefault));

    CUDA_CHECK(cudaMemcpy(world.d_material_idx, h_material_idx.data(),
                           num_elems * sizeof(uint8_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(world.d_num_connections, h_num_connections.data(),
                           num_elems * sizeof(uint8_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(world.d_connected_idx, h_connected_idx.data(),
                           total_connections * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(world.d_connected_flux, h_connected_flux.data(),
                           total_connections * sizeof(val_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(world.d_materials, world.materials.data(),
                           world.materials.size() * sizeof(Material), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemset(world.d_energy[0], 0, num_elems * sizeof(val_t)));
    CUDA_CHECK(cudaMemset(world.d_energy[1], 0, num_elems * sizeof(val_t)));
    CUDA_CHECK(cudaMemset(world.d_flux[0], 0, num_elems * sizeof(val_t)));
    CUDA_CHECK(cudaMemset(world.d_flux[1], 0, num_elems * sizeof(val_t)));

    world.device_initialized = true;
}

// Compute energy flux between two elements
inline val_t computeFlux(const Material& mat, const ElementDynamic& this_elem,
                        val_t connection_flux, const ElementDynamic& other_elem) {
    return (other_elem.current_energy - this_elem.current_energy) * 
           mat.transfer_coeff * connection_flux * 0.25;
}

__global__ __launch_bounds__(256)
void energyTransferKernel(const uint8_t* __restrict__ material_idx,
                          const uint8_t* __restrict__ num_connections,
                          const uint32_t* __restrict__ connected_idx,
                          const val_t* __restrict__ connected_flux,
                          const Material* __restrict__ materials,
                          const val_t* __restrict__ energy_in,
                          const val_t* __restrict__ flux_in,
                          val_t* __restrict__ energy_out,
                          val_t* __restrict__ flux_out,
                          const size_t n_elems) {
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n_elems; i += stride) {
        const Material mat = materials[material_idx[i]];
        const val_t energy = energy_in[i];

        // Start with external flow
        val_t total_flux = mat.external_flow;

        // Add flux from all connected elements
        const unsigned int nc = num_connections[i];
        for (unsigned int j = 0; j < nc; ++j) {
            const size_t k = static_cast<size_t>(j) * n_elems + i;
            const uint32_t neighbor_idx = connected_idx[k];
            const val_t neighbor_energy = energy_in[neighbor_idx];
            total_flux += (neighbor_energy - energy) * mat.transfer_coeff *
                          connected_flux[k] * 0.25;
        }

        // Update element state
        energy_out[i] = energy + total_flux;
        flux_out[i] = flux_in[i] + fabs(total_flux);
    }
}

// Run simulation for n_iters iterations
void runSimulation(World& world, const int n_iters) {
    const size_t n_elems = world.elements_static.size();

    int cur = world.current_state;
    int nxt = cur ^ 1;

    if (n_elems > 0 && n_iters > 0) {
        const int block_size = 256;
        size_t blocks_needed = (n_elems + block_size - 1) / block_size;
        unsigned int grid_size = static_cast<unsigned int>(
            std::min<size_t>(blocks_needed, 2147483647ULL));

        for (int iter = 0; iter < n_iters; ++iter) {
            energyTransferKernel<<<grid_size, block_size>>>(
                world.d_material_idx,
                world.d_num_connections,
                world.d_connected_idx,
                world.d_connected_flux,
                world.d_materials,
                world.d_energy[cur],
                world.d_flux[cur],
                world.d_energy[nxt],
                world.d_flux[nxt],
                n_elems);
            cur ^= 1;
            nxt ^= 1;
        }
        CUDA_CHECK(cudaGetLastError());
    }

    world.current_state = cur;

    if (world.device_initialized && n_elems > 0) {
        // Copy final state back to host
        CUDA_CHECK(cudaMemcpyAsync(world.h_energy, world.d_energy[cur],
                                    n_elems * sizeof(val_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpyAsync(world.h_flux, world.d_flux[cur],
                                    n_elems * sizeof(val_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaStreamSynchronize(0));
    }
}

// Validate simulation results
bool validateResults(const World& world) {
    val_t energy_sum = 0.0;
    val_t flux_sum = 0.0;
    val_t energy_max = std::numeric_limits<val_t>::lowest();
    val_t energy_min = std::numeric_limits<val_t>::max();
    const size_t n_elems = world.elements_static.size();
    
    for (size_t i = 0; i < n_elems; ++i) {
        const val_t energy = world.h_energy[i];
        const val_t flux = world.h_flux[i];
        energy_sum += energy;
        flux_sum += flux;
        energy_max = std::max(energy, energy_max);
        energy_min = std::min(energy, energy_min);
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
    const size_t n_elems = world.elements_static.size();
    for (size_t i = 0; i < n_elems; ++i) {
        // Simple hash combining energy and flux values
        const uint64_t* e_ptr = reinterpret_cast<const uint64_t*>(&world.h_energy[i]);
        const uint64_t* f_ptr = reinterpret_cast<const uint64_t*>(&world.h_flux[i]);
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
    const size_t n_elems_host = world.elements_static.size();
    const size_t dynamic_mem = n_elems_host * sizeof(ElementDynamic) * 2;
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
        const size_t n_elems_host = world.elements_static.size();
        std::vector<double> energyData(world.h_energy, world.h_energy + n_elems_host);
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
