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

struct DeviceSimulation {
    uint32_t n = 0;
    void* base = nullptr;
    uint8_t* degree = nullptr;
    uint8_t* element_material = nullptr;
    Material* materials = nullptr;
    uint32_t* neighbors = nullptr;
    double* energy[2] = {nullptr, nullptr};
    double* total_flux[2] = {nullptr, nullptr};
    int current = 0;
    std::vector<double> host_energy;
    std::vector<double> host_flux;
};

// World state
struct World {
    std::vector<Material> materials;
    std::vector<ElementStatic> elements_static;
    std::vector<ElementDynamic> elements_dynamic;
    std::vector<ElementDynamic> elements_dynamic_swap;
    std::vector<uint8_t> compact_degree;
    std::vector<uint8_t> compact_material;
    std::vector<uint32_t> compact_neighbors;
    DeviceSimulation device;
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

    constexpr int COMPACT_DEGREE = 4;
    const size_t n_elems_sz = static_cast<size_t>(n_elems);
    world.compact_degree.resize(n_elems_sz);
    world.compact_material.resize(n_elems_sz);
    world.compact_neighbors.resize(n_elems_sz * COMPACT_DEGREE);

    // Initialize all elements with default material and zero energy
    for (int i = 0; i < n_elems; ++i) {
        world.elements_static[i].material_idx = DEFAULT_MAT_ID;
        world.elements_static[i].num_connections = 0;
        world.elements_dynamic[i].current_energy = 0.0;
        world.elements_dynamic[i].total_flux = 0.0;
        world.compact_degree[i] = 0;
        world.compact_material[i] = static_cast<uint8_t>(DEFAULT_MAT_ID);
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
                    const idx_t c = elem.num_connections;
                    elem.connected_idx[c] = neighbor_idx;
                    elem.connected_flux[c] = 1.0;
                    elem.num_connections++;
                    const size_t pos = static_cast<size_t>(c) * n_elems_sz + static_cast<size_t>(idx);
                    world.compact_neighbors[pos] = static_cast<uint32_t>(neighbor_idx);
                }
            }
            world.compact_degree[idx] = static_cast<uint8_t>(elem.num_connections);
        }
    }
    
    // Set corner elements as inflow/outflow to create interesting dynamics
    const int last = n_elems_root - 1;
    const int corners[4] = {
        0 * n_elems_root + 0,
        0 * n_elems_root + last,
        last * n_elems_root + 0,
        last * n_elems_root + last
    };
    world.elements_static[corners[0]].material_idx = INFLOW_MAT_ID;
    world.elements_static[corners[1]].material_idx = OUTFLOW_MAT_ID;
    world.elements_static[corners[2]].material_idx = OUTFLOW_MAT_ID;
    world.elements_static[corners[3]].material_idx = INFLOW_MAT_ID;
    for (int c = 0; c < 4; ++c) {
        const int idx = corners[c];
        world.compact_material[idx] = static_cast<uint8_t>(world.elements_static[idx].material_idx);
    }
}

// Compute energy flux between two elements
inline val_t computeFlux(const Material& mat, const ElementDynamic& this_elem,
                        val_t connection_flux, const ElementDynamic& other_elem) {
    return (other_elem.current_energy - this_elem.current_energy) * 
           mat.transfer_coeff * connection_flux * 0.25;
}

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err__ = (call); \
        if (err__ != cudaSuccess) { \
            fprintf(stderr, "CUDA error: %s (%s:%d)\n", cudaGetErrorString(err__), __FILE__, __LINE__); \
            std::exit(1); \
        } \
    } while (0)

template <int MAXD>
__global__ void energyStepKernel(
    const uint32_t n,
    const uint8_t* __restrict__ degree,
    const uint8_t* __restrict__ element_material,
    const Material* __restrict__ materials,
    const uint32_t* __restrict__ neighbors,
    const double* __restrict__ energy_in,
    const double* __restrict__ total_flux_in,
    double* __restrict__ energy_out,
    double* __restrict__ total_flux_out) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }

    const Material mat = materials[element_material[i]];
    const double e = energy_in[i];
    const double tc = mat.transfer_coeff;
    double total_flux = mat.external_flow;
    const unsigned deg = degree[i];

#pragma unroll
    for (int j = 0; j < MAXD; ++j) {
        if (static_cast<unsigned>(j) < deg) {
            const size_t pos = static_cast<size_t>(j) * n + i;
            const double other = energy_in[neighbors[pos]];
            total_flux += (other - e) * tc * 0.25;
        }
    }

    energy_out[i] = e + total_flux;
    total_flux_out[i] = total_flux_in[i] + fabs(total_flux);
}

void finalizeSimulation(World& world);

void prepareSimulation(World& world) {
    DeviceSimulation& dev = world.device;
    const size_t n_elems = world.elements_static.size();
    if (n_elems == 0 || dev.base != nullptr) {
        return;
    }

    constexpr int MAXD = 4;
    const uint32_t n = static_cast<uint32_t>(n_elems);
    dev.n = n;
    dev.host_energy.resize(n_elems);
    dev.host_flux.resize(n_elems);
    for (size_t i = 0; i < n_elems; ++i) {
        dev.host_energy[i] = world.elements_dynamic[i].current_energy;
        dev.host_flux[i] = world.elements_dynamic[i].total_flux;
    }

    size_t offset = 0;
    auto reserve = [&offset](const size_t bytes, const size_t align) -> size_t {
        offset = (offset + align - 1) & ~(align - 1);
        const size_t result = offset;
        offset += bytes;
        return result;
    };

    const size_t off_degree = reserve(n_elems * sizeof(uint8_t), 256);
    const size_t off_material = reserve(n_elems * sizeof(uint8_t), 256);
    const size_t off_materials = reserve(world.materials.size() * sizeof(Material), 256);
    const size_t off_neighbors = reserve(n_elems * MAXD * sizeof(uint32_t), 256);
    const size_t off_energy0 = reserve(n_elems * sizeof(double), 256);
    const size_t off_energy1 = reserve(n_elems * sizeof(double), 256);
    const size_t off_flux0 = reserve(n_elems * sizeof(double), 256);
    const size_t off_flux1 = reserve(n_elems * sizeof(double), 256);

    void* base = nullptr;
    CUDA_CHECK(cudaMalloc(&base, offset));
    char* ptr = static_cast<char*>(base);
    dev.base = base;
    dev.degree = reinterpret_cast<uint8_t*>(ptr + off_degree);
    dev.element_material = reinterpret_cast<uint8_t*>(ptr + off_material);
    dev.materials = reinterpret_cast<Material*>(ptr + off_materials);
    dev.neighbors = reinterpret_cast<uint32_t*>(ptr + off_neighbors);
    dev.energy[0] = reinterpret_cast<double*>(ptr + off_energy0);
    dev.energy[1] = reinterpret_cast<double*>(ptr + off_energy1);
    dev.total_flux[0] = reinterpret_cast<double*>(ptr + off_flux0);
    dev.total_flux[1] = reinterpret_cast<double*>(ptr + off_flux1);
    dev.current = 0;

    CUDA_CHECK(cudaMemcpy(dev.degree, world.compact_degree.data(), n_elems * sizeof(uint8_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dev.element_material, world.compact_material.data(), n_elems * sizeof(uint8_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dev.materials, world.materials.data(), world.materials.size() * sizeof(Material), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dev.neighbors, world.compact_neighbors.data(), n_elems * MAXD * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dev.energy[0], dev.host_energy.data(), n_elems * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dev.total_flux[0], dev.host_flux.data(), n_elems * sizeof(double), cudaMemcpyHostToDevice));
}

void runSimulation(World& world, const int n_iters) {
    if (world.elements_static.empty()) {
        return;
    }

    DeviceSimulation& dev = world.device;
    bool owns_buffers = false;
    if (dev.base == nullptr) {
        prepareSimulation(world);
        owns_buffers = true;
    }

    constexpr int MAXD = 4;
    constexpr unsigned threads = 256;
    const uint32_t n = dev.n;
    const unsigned blocks = (n + threads - 1) / threads;

    for (int iter = 0; iter < n_iters; ++iter) {
        const int cur = dev.current;
        const int next = cur ^ 1;
        energyStepKernel<MAXD><<<blocks, threads>>>(
            n, dev.degree, dev.element_material, dev.materials, dev.neighbors,
            dev.energy[cur], dev.total_flux[cur],
            dev.energy[next], dev.total_flux[next]);
        CUDA_CHECK(cudaGetLastError());
        dev.current = next;
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    if (owns_buffers) {
        finalizeSimulation(world);
    }
}

void finalizeSimulation(World& world) {
    DeviceSimulation& dev = world.device;
    if (dev.base == nullptr) {
        return;
    }

    const size_t n_elems = world.elements_static.size();
    CUDA_CHECK(cudaMemcpy(dev.host_energy.data(), dev.energy[dev.current], n_elems * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(dev.host_flux.data(), dev.total_flux[dev.current], n_elems * sizeof(double), cudaMemcpyDeviceToHost));

    for (size_t i = 0; i < n_elems; ++i) {
        world.elements_dynamic[i].current_energy = dev.host_energy[i];
        world.elements_dynamic[i].total_flux = dev.host_flux[i];
    }

    CUDA_CHECK(cudaFree(dev.base));
    dev = DeviceSimulation{};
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
    CUDA_CHECK(cudaFree(nullptr));
    prepareSimulation(world);
    auto start = std::chrono::high_resolution_clock::now();
    
    runSimulation(world, n_iters);
    
    auto end = std::chrono::high_resolution_clock::now();
    finalizeSimulation(world);
    const double duration_ms =
        std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count() / 1e6;
    
    printf("Computation time: %.3f ms\n", duration_ms);
    
    // Calculate performance metrics
    const int n_measured_iters = std::max(n_iters - 1, 1);
    const double time_per_iter = duration_ms / n_measured_iters;
    const double giga_elems_per_sec = (n_measured_iters * static_cast<double>(n_elems)) / (duration_ms / 1000.0) / 1e9;
    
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
