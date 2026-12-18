#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include <mpi.h>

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
    int n_rows = 0;
    int row_start = 0;
    int owned_rows = 0;
    int first_row = 0;
    bool has_below = false;
    bool has_above = false;
};

// Material type IDs
constexpr idx_t DEFAULT_MAT_ID = 0;
constexpr idx_t INFLOW_MAT_ID = 1;
constexpr idx_t OUTFLOW_MAT_ID = 2;

// Build a 2D square grid as an unstructured mesh
// This represents computation on arbitrarily-shaped geometries
void buildSquare2D(World& world, const int n_elems_root, const int row_start,
                   const int owned_rows, const int first_row,
                   const bool has_below, const bool has_above) {
    world.n_rows = n_elems_root;
    world.row_start = row_start;
    world.owned_rows = owned_rows;
    world.first_row = first_row;
    world.has_below = has_below;
    world.has_above = has_above;

    const int local_rows = owned_rows + (has_below ? 1 : 0) + (has_above ? 1 : 0);
    const size_t n_local = static_cast<size_t>(local_rows) * n_elems_root;
    
    // Initialize materials
    world.materials.emplace_back(Material{0.8, 0.0});    // Default material
    world.materials.emplace_back(Material{0.8, 0.5});    // Inflow material
    world.materials.emplace_back(Material{0.8, -0.5});   // Outflow material
    
    // Allocate elements
    world.elements_static.resize(n_local);
    world.elements_dynamic.resize(n_local);
    world.elements_dynamic_swap.resize(n_local);
    
    // Initialize all elements with default material and zero energy
    for (size_t i = 0; i < n_local; ++i) {
        world.elements_static[i].material_idx = DEFAULT_MAT_ID;
        world.elements_static[i].num_connections = 0;
        world.elements_dynamic[i].current_energy = 0.0;
        world.elements_dynamic[i].total_flux = 0.0;
        world.elements_dynamic_swap[i].current_energy = 0.0;
        world.elements_dynamic_swap[i].total_flux = 0.0;
    }
    
    const int last = n_elems_root - 1;

    // Build connectivity: each element connects to its neighbors in 2D grid
    for (int ox = 0; ox < owned_rows; ++ox) {
        const int x = row_start + ox;
        for (int y = 0; y < n_elems_root; ++y) {
            const int idx = (x - first_row) * n_elems_root + y;
            ElementStatic& elem = world.elements_static[idx];

            if (x == 0 && y == 0) elem.material_idx = INFLOW_MAT_ID;
            if (x == 0 && y == last) elem.material_idx = OUTFLOW_MAT_ID;
            if (x == last && y == 0) elem.material_idx = OUTFLOW_MAT_ID;
            if (x == last && y == last) elem.material_idx = INFLOW_MAT_ID;
            
            // Connect to neighbors (up, down, left, right)
            const int offsets[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
            
            for (int n = 0; n < 4; ++n) {
                const int nx = x + offsets[n][0];
                const int ny = y + offsets[n][1];
                
                // Check if neighbor is within bounds
                if (nx >= 0 && nx < n_elems_root && ny >= 0 && ny < n_elems_root) {
                    const int neighbor_idx = (nx - first_row) * n_elems_root + ny;
                    elem.connected_idx[elem.num_connections] = neighbor_idx;
                    elem.connected_flux[elem.num_connections] = 1.0;
                    elem.num_connections++;
                }
            }
        }
    }
}

// Compute energy flux between two elements
inline val_t computeFlux(const Material& mat, const ElementDynamic& this_elem,
                        val_t connection_flux, const ElementDynamic& other_elem) {
    return (other_elem.current_energy - this_elem.current_energy) * 
           mat.transfer_coeff * connection_flux * 0.25;
}

// Run simulation for n_iters iterations
void runSimulation(World& world, const int n_iters, MPI_Comm comm, int rank) {
    const int n_rows = world.n_rows;
    const int owned_rows = world.owned_rows;
    if (owned_rows == 0 || n_iters <= 0) {
        return;
    }

    const size_t owned_begin = static_cast<size_t>(world.has_below ? 1 : 0) * n_rows;
    const size_t owned_count = static_cast<size_t>(owned_rows) * n_rows;

    std::vector<double> send_buf(n_rows);
    std::vector<double> recv_buf(n_rows);
    const int prev_rank = world.has_below ? rank - 1 : MPI_PROC_NULL;
    const int next_rank = world.has_above ? rank + 1 : MPI_PROC_NULL;
    
    for (int iter = 0; iter < n_iters; ++iter) {
        // Update all owned elements
        for (size_t i = owned_begin; i < owned_begin + owned_count; ++i) {
            const ElementStatic& elem_static = world.elements_static[i];
            const ElementDynamic& elem_dyn = world.elements_dynamic[i];
            const Material& mat = world.materials[elem_static.material_idx];
            
            // Start with external flow
            val_t total_flux = mat.external_flow;
            
            // Add flux from all connected elements
            for (idx_t j = 0; j < elem_static.num_connections; ++j) {
                const idx_t neighbor_idx = elem_static.connected_idx[j];
                const ElementDynamic& neighbor_dyn = world.elements_dynamic[neighbor_idx];
                total_flux += computeFlux(mat, elem_dyn, elem_static.connected_flux[j], neighbor_dyn);
            }
            
            // Update element state
            ElementDynamic& elem_write = world.elements_dynamic_swap[i];
            elem_write.current_energy = elem_dyn.current_energy + total_flux;
            elem_write.total_flux = elem_dyn.total_flux + std::abs(total_flux);
        }
        
        // Swap buffers
        std::swap(world.elements_dynamic, world.elements_dynamic_swap);

        if (iter + 1 < n_iters) {
            for (int y = 0; y < n_rows; ++y) {
                send_buf[y] = world.elements_dynamic[owned_begin + y].current_energy;
            }
            MPI_Sendrecv(send_buf.data(), n_rows, MPI_DOUBLE, prev_rank, 0,
                         recv_buf.data(), n_rows, MPI_DOUBLE, prev_rank, 0,
                         comm, MPI_STATUS_IGNORE);
            if (world.has_below) {
                for (int y = 0; y < n_rows; ++y) {
                    world.elements_dynamic[y].current_energy = recv_buf[y];
                }
            }

            const size_t last_owned_row = owned_begin + owned_count - n_rows;
            for (int y = 0; y < n_rows; ++y) {
                send_buf[y] = world.elements_dynamic[last_owned_row + y].current_energy;
            }
            MPI_Sendrecv(send_buf.data(), n_rows, MPI_DOUBLE, next_rank, 0,
                         recv_buf.data(), n_rows, MPI_DOUBLE, next_rank, 0,
                         comm, MPI_STATUS_IGNORE);
            if (world.has_above) {
                for (int y = 0; y < n_rows; ++y) {
                    world.elements_dynamic[owned_begin + owned_count + y].current_energy = recv_buf[y];
                }
            }
        }
    }
}

// Validate simulation results
bool validateResults(const std::vector<double>& energies, const std::vector<double>& fluxes) {
    val_t energy_sum = 0.0;
    val_t flux_sum = 0.0;
    val_t energy_max = std::numeric_limits<val_t>::lowest();
    val_t energy_min = std::numeric_limits<val_t>::max();
    
    for (size_t i = 0; i < energies.size(); ++i) {
        energy_sum += energies[i];
        flux_sum += fluxes[i];
        energy_max = std::max(energies[i], energy_max);
        energy_min = std::min(energies[i], energy_min);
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

void gatherOwned(const World& world, const size_t owned_begin, const size_t owned_count,
                 const bool need_flux, const int rank, const int size,
                 std::vector<double>& all_energy, std::vector<double>& all_flux) {
    const int n_rows = world.n_rows;
    std::vector<double> local_energy(owned_count);
    std::vector<double> local_flux;
    if (need_flux) {
        local_flux.resize(owned_count);
    }

    for (size_t k = 0; k < owned_count; ++k) {
        const ElementDynamic& elem = world.elements_dynamic[owned_begin + k];
        local_energy[k] = elem.current_energy;
        if (need_flux) {
            local_flux[k] = elem.total_flux;
        }
    }

    const int rows_per_rank = n_rows / size;
    const int extra = n_rows % size;
    std::vector<int> recvcounts(size);
    std::vector<int> displs(size);
    for (int r = 0; r < size; ++r) {
        const int r_start = r * rows_per_rank + std::min(r, extra);
        const int r_rows = rows_per_rank + (r < extra ? 1 : 0);
        recvcounts[r] = r_rows * n_rows;
        displs[r] = r_start * n_rows;
    }

    const size_t global_count = static_cast<size_t>(n_rows) * n_rows;
    if (rank == 0) {
        all_energy.resize(global_count);
        if (need_flux) {
            all_flux.resize(global_count);
        }
    }

    double dummy = 0.0;
    double* send_energy = owned_count > 0 ? local_energy.data() : &dummy;
    MPI_Gatherv(send_energy, static_cast<int>(owned_count), MPI_DOUBLE,
                rank == 0 ? all_energy.data() : nullptr,
                recvcounts.data(), displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
    if (need_flux) {
        double* send_flux = owned_count > 0 ? local_flux.data() : &dummy;
        MPI_Gatherv(send_flux, static_cast<int>(owned_count), MPI_DOUBLE,
                    rank == 0 ? all_flux.data() : nullptr,
                    recvcounts.data(), displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
    }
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
    MPI_Init(&argc, &argv);
    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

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
            if (rank == 0) {
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 0;
        } else {
            if (rank == 0) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 1;
        }
    }
    
    const int n_elems = n_elems_root * n_elems_root;

    const int rows_per_rank = n_elems_root / size;
    const int extra_rows = n_elems_root % size;
    const int row_start = rank * rows_per_rank + std::min(rank, extra_rows);
    const int owned_rows = rows_per_rank + (rank < extra_rows ? 1 : 0);
    const int row_end = row_start + owned_rows;
    const bool has_below = owned_rows > 0 && row_start > 0;
    const bool has_above = owned_rows > 0 && row_end < n_elems_root;
    const int first_row = row_start - (has_below ? 1 : 0);
    
    if (rank == 0) {
        printf("Unstructured Mesh Energy Transfer Benchmark\n");
        printf("============================================\n");
        printf("Grid size: %d x %d = %d elements\n", n_elems_root, n_elems_root, n_elems);
        printf("Iterations: %d\n", n_iters);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("\n");
        
        // Build the unstructured mesh
        printf("Building unstructured mesh...\n");
    }
    World world;
    buildSquare2D(world, n_elems_root, row_start, owned_rows, first_row, has_below, has_above);
    
    // Calculate memory usage
    if (rank == 0) {
        const size_t static_mem = static_cast<size_t>(n_elems) * sizeof(ElementStatic);
        const size_t dynamic_mem = static_cast<size_t>(n_elems) * sizeof(ElementDynamic) * 2;
        const size_t total_mem = static_mem + dynamic_mem;
        printf("Memory usage: %.2f MB (static: %.2f MB, dynamic: %.2f MB)\n",
               total_mem / (1024.0 * 1024.0),
               static_mem / (1024.0 * 1024.0),
               dynamic_mem / (1024.0 * 1024.0));
        printf("\n");
        
        // Run simulation
        printf("Running simulation...\n");
    }
    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();
    
    runSimulation(world, n_iters, MPI_COMM_WORLD, rank);
    
    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();
    auto duration_ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    MPI_Allreduce(MPI_IN_PLACE, &duration_ms, 1, MPI_LONG, MPI_MAX, MPI_COMM_WORLD);
    
    if (rank == 0) {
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
    }
    
    // Compute hash for verification
    const size_t owned_begin = static_cast<size_t>(world.has_below ? 1 : 0) * n_elems_root;
    const size_t owned_count = static_cast<size_t>(owned_rows) * n_elems_root;
    uint64_t local_hash = 0;
    for (size_t k = 0; k < owned_count; ++k) {
        const size_t global_i = static_cast<size_t>(row_start) * n_elems_root + k;
        const ElementDynamic& elem = world.elements_dynamic[owned_begin + k];
        const uint64_t* e_ptr = reinterpret_cast<const uint64_t*>(&elem.current_energy);
        const uint64_t* f_ptr = reinterpret_cast<const uint64_t*>(&elem.total_flux);
        local_hash ^= (*e_ptr + global_i) * 0x9e3779b97f4a7c15ULL;
        local_hash ^= (*f_ptr + global_i) * 0xbf58476d1ce4e5b9ULL;
    }
    uint64_t hash = 0;
    MPI_Reduce(&local_hash, &hash, 1, MPI_UINT64_T, MPI_BXOR, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        printf("  Result hash: %016lX\n", hash);
        printf("\n");
    }
    
    std::vector<double> all_energy;
    std::vector<double> all_flux;
    if (validate || printResults) {
        gatherOwned(world, owned_begin, owned_count, validate, rank, size, all_energy, all_flux);
    }

    // Print results for external validation
    if (printResults && rank == 0) {
        print_results(all_energy, "ElementEnergy");
    }
    
    // Validation
    if (validate) {
        int valid = 1;
        if (rank == 0) {
            valid = validateResults(all_energy, all_flux) ? 1 : 0;
        }
        MPI_Bcast(&valid, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (!valid) {
            MPI_Finalize();
            return 1;
        }
    }
    
    MPI_Finalize();
    return 0;
}
