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

static void checkCuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(err));
        exit(1);
    }
}

// Device-side mesh and state, stored in structure-of-arrays / ELLPACK layout
// for coalesced GPU memory access.
struct DeviceMesh {
    val_t* mat_transfer = nullptr;
    val_t* mat_external = nullptr;
    uint32_t* material_idx = nullptr;
    uint32_t* num_connections = nullptr;
    uint32_t* neighbors = nullptr;          // [k * n_elems + i]
    val_t* conn_flux = nullptr;             // [k * n_elems + i]
    val_t* energy[2] = {nullptr, nullptr};
    val_t* flux[2] = {nullptr, nullptr};
    size_t n_elems = 0;
    size_t n_materials = 0;
    std::vector<val_t> host_energy;
    std::vector<val_t> host_flux;

    ~DeviceMesh() {
        cudaFree(mat_transfer);
        cudaFree(mat_external);
        cudaFree(material_idx);
        cudaFree(num_connections);
        cudaFree(neighbors);
        cudaFree(conn_flux);
        for (int s = 0; s < 2; ++s) {
            cudaFree(energy[s]);
            cudaFree(flux[s]);
        }
    }
};

// World state
struct World {
    std::vector<Material> materials;
    std::vector<ElementStatic> elements_static;
    std::vector<ElementDynamic> elements_dynamic;
    std::vector<ElementDynamic> elements_dynamic_swap;
    DeviceMesh* device = nullptr;

    ~World() { delete device; }
};

// Material type IDs
constexpr idx_t DEFAULT_MAT_ID = 0;
constexpr idx_t INFLOW_MAT_ID = 1;
constexpr idx_t OUTFLOW_MAT_ID = 2;

__global__ void simulateKernel(
    const uint32_t* __restrict__ material_idx,
    const uint32_t* __restrict__ num_connections,
    const uint32_t* __restrict__ neighbors,
    const val_t* __restrict__ conn_flux,
    const val_t* __restrict__ mat_transfer,
    const val_t* __restrict__ mat_external,
    const val_t* __restrict__ in_energy,
    const val_t* __restrict__ in_flux,
    val_t* __restrict__ out_energy,
    val_t* __restrict__ out_flux,
    const size_t n_elems);

template <typename T>
static void uploadArray(T*& dst, const std::vector<T>& src, const char* name) {
    const size_t bytes = src.size() * sizeof(T);
    checkCuda(cudaMalloc(reinterpret_cast<void**>(&dst), bytes), name);
    if (bytes > 0) {
        checkCuda(cudaMemcpy(dst, src.data(), bytes, cudaMemcpyHostToDevice), name);
    }
}

static void buildDeviceMesh(World& world) {
    world.device = new DeviceMesh();
    DeviceMesh& dm = *world.device;
    const size_t n = world.elements_static.size();
    dm.n_elems = n;
    dm.n_materials = world.materials.size();
    dm.host_energy.resize(n);
    dm.host_flux.resize(n);
    if (n == 0) return;

    std::vector<val_t> h_mat_transfer(dm.n_materials);
    std::vector<val_t> h_mat_external(dm.n_materials);
    for (size_t m = 0; m < dm.n_materials; ++m) {
        h_mat_transfer[m] = world.materials[m].transfer_coeff;
        h_mat_external[m] = world.materials[m].external_flow;
    }

    std::vector<uint32_t> h_material_idx(n);
    std::vector<uint32_t> h_num_connections(n);
    std::vector<uint32_t> h_neighbors(static_cast<size_t>(MAX_CONNECTIONS) * n, 0);
    std::vector<val_t> h_conn_flux(static_cast<size_t>(MAX_CONNECTIONS) * n, 0.0);
    std::vector<val_t> h_energy(n);
    std::vector<val_t> h_flux(n);

    for (size_t i = 0; i < n; ++i) {
        const ElementStatic& es = world.elements_static[i];
        h_material_idx[i] = static_cast<uint32_t>(es.material_idx);
        h_num_connections[i] = static_cast<uint32_t>(es.num_connections);
        for (idx_t j = 0; j < es.num_connections; ++j) {
            const size_t pos = static_cast<size_t>(j) * n + i;
            h_neighbors[pos] = static_cast<uint32_t>(es.connected_idx[j]);
            h_conn_flux[pos] = es.connected_flux[j];
        }
        h_energy[i] = world.elements_dynamic[i].current_energy;
        h_flux[i] = world.elements_dynamic[i].total_flux;
    }

    uploadArray(dm.mat_transfer, h_mat_transfer, "mat_transfer");
    uploadArray(dm.mat_external, h_mat_external, "mat_external");
    uploadArray(dm.material_idx, h_material_idx, "material_idx");
    uploadArray(dm.num_connections, h_num_connections, "num_connections");
    uploadArray(dm.neighbors, h_neighbors, "neighbors");
    uploadArray(dm.conn_flux, h_conn_flux, "conn_flux");

    const size_t state_bytes = n * sizeof(val_t);
    for (int s = 0; s < 2; ++s) {
        checkCuda(cudaMalloc(reinterpret_cast<void**>(&dm.energy[s]), state_bytes), "energy");
        checkCuda(cudaMalloc(reinterpret_cast<void**>(&dm.flux[s]), state_bytes), "flux");
        checkCuda(cudaMemset(dm.energy[s], 0, state_bytes), "energy");
        checkCuda(cudaMemset(dm.flux[s], 0, state_bytes), "flux");
    }
    checkCuda(cudaMemcpy(dm.energy[0], h_energy.data(), state_bytes, cudaMemcpyHostToDevice), "energy init");
    checkCuda(cudaMemcpy(dm.flux[0], h_flux.data(), state_bytes, cudaMemcpyHostToDevice), "flux init");

    // Warm up the kernel so module loading is not part of the timed region.
    const uint32_t n32 = static_cast<uint32_t>(n);
    const int threads = 256;
    const uint32_t blocks = (n32 + threads - 1) / threads;
    simulateKernel<<<blocks, threads>>>(
        dm.material_idx, dm.num_connections, dm.neighbors, dm.conn_flux,
        dm.mat_transfer, dm.mat_external,
        dm.energy[0], dm.flux[0], dm.energy[1], dm.flux[1], n);
    checkCuda(cudaGetLastError(), "simulateKernel warmup");
    checkCuda(cudaDeviceSynchronize(), "simulateKernel warmup sync");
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
    if (n_elems_root > 0) {
        const int last = n_elems_root - 1;
        world.elements_static[0 * n_elems_root + 0].material_idx = INFLOW_MAT_ID;
        world.elements_static[0 * n_elems_root + last].material_idx = OUTFLOW_MAT_ID;
        world.elements_static[last * n_elems_root + 0].material_idx = OUTFLOW_MAT_ID;
        world.elements_static[last * n_elems_root + last].material_idx = INFLOW_MAT_ID;
    }

    // Build device-resident connectivity/state before timing starts.
    buildDeviceMesh(world);
}

// Compute energy flux between two elements
inline val_t computeFlux(const Material& mat, const ElementDynamic& this_elem,
                        val_t connection_flux, const ElementDynamic& other_elem) {
    return (other_elem.current_energy - this_elem.current_energy) * 
           mat.transfer_coeff * connection_flux * 0.25;
}

__global__ void simulateKernel(
    const uint32_t* __restrict__ material_idx,
    const uint32_t* __restrict__ num_connections,
    const uint32_t* __restrict__ neighbors,
    const val_t* __restrict__ conn_flux,
    const val_t* __restrict__ mat_transfer,
    const val_t* __restrict__ mat_external,
    const val_t* __restrict__ in_energy,
    const val_t* __restrict__ in_flux,
    val_t* __restrict__ out_energy,
    val_t* __restrict__ out_flux,
    const size_t n_elems) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_elems) return;

    const uint32_t mat = __ldg(&material_idx[i]);
    const val_t transfer_coeff = __ldg(&mat_transfer[mat]);
    const val_t this_energy = __ldg(&in_energy[i]);
    const uint32_t nconn = __ldg(&num_connections[i]);

    val_t total_flux = __ldg(&mat_external[mat]);
    for (uint32_t j = 0; j < nconn; ++j) {
        const size_t pos = static_cast<size_t>(j) * n_elems + i;
        const uint32_t neighbor_idx = __ldg(&neighbors[pos]);
        const val_t connection_flux = __ldg(&conn_flux[pos]);
        const val_t neighbor_energy = __ldg(&in_energy[neighbor_idx]);
        total_flux += (neighbor_energy - this_energy) * transfer_coeff * connection_flux * 0.25;
    }

    out_energy[i] = this_energy + total_flux;
    out_flux[i] = __ldg(&in_flux[i]) + fabs(total_flux);
}

// Run simulation for n_iters iterations
void runSimulation(World& world, const int n_iters) {
    DeviceMesh& dm = *world.device;
    const size_t n_elems = dm.n_elems;
    if (n_elems == 0 || n_iters <= 0) return;

    const uint32_t n = static_cast<uint32_t>(n_elems);
    const int threads = 256;
    const uint32_t blocks = (n + threads - 1) / threads;

    int cur = 0;
    for (int iter = 0; iter < n_iters; ++iter) {
        const int next = cur ^ 1;
        simulateKernel<<<blocks, threads>>>(
            dm.material_idx, dm.num_connections, dm.neighbors, dm.conn_flux,
            dm.mat_transfer, dm.mat_external,
            dm.energy[cur], dm.flux[cur], dm.energy[next], dm.flux[next],
            n_elems);
        cur = next;
    }
    checkCuda(cudaGetLastError(), "simulateKernel launch");

    const size_t state_bytes = n_elems * sizeof(val_t);
    checkCuda(cudaMemcpy(dm.host_energy.data(), dm.energy[cur], state_bytes,
                         cudaMemcpyDeviceToHost), "energy copyback");
    checkCuda(cudaMemcpy(dm.host_flux.data(), dm.flux[cur], state_bytes,
                         cudaMemcpyDeviceToHost), "flux copyback");
    for (size_t i = 0; i < n_elems; ++i) {
        world.elements_dynamic[i].current_energy = dm.host_energy[i];
        world.elements_dynamic[i].total_flux = dm.host_flux[i];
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
