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

// World state (locally owned portion of the distributed mesh)
struct LocalWorld {
    std::vector<Material> materials;
    // Compressed sparse row connectivity for the local elements
    std::vector<idx_t> conn_offset;
    std::vector<idx_t> conn_idx;      // Indices into the padded local energy array
    std::vector<val_t> conn_flux;
    std::vector<uint8_t> material_idx;

    // Padded energy array: rows 1..local_rows are owned, rows 0 and
    // local_rows+1 are halo rows received from neighbouring ranks.
    std::vector<val_t> energy;
    std::vector<val_t> energy_swap;
    std::vector<val_t> total_flux;
    std::vector<val_t> total_flux_swap;

    int row_start = 0;
    int row_end = 0;
    int local_rows = 0;
};

// Material type IDs
constexpr idx_t DEFAULT_MAT_ID = 0;
constexpr idx_t INFLOW_MAT_ID = 1;
constexpr idx_t OUTFLOW_MAT_ID = 2;

// Partition rows of the grid in contiguous slabs across ranks.
static inline int rowStartForRank(int rank, int n_rows, int n_ranks) {
    return static_cast<int>((static_cast<long long>(rank) * n_rows) / n_ranks);
}

static inline int ownerOfRow(int row, int n_rows, int n_ranks) {
    return static_cast<int>(
        ((static_cast<long long>(row + 1) * n_ranks) - 1) / n_rows);
}

// Build a 2D square grid as an unstructured mesh, distributed over ranks
void buildSquare2D(LocalWorld& world, const int n_elems_root, int rank, int size) {
    world.row_start = rowStartForRank(rank, n_elems_root, size);
    world.row_end = rowStartForRank(rank + 1, n_elems_root, size);
    world.local_rows = world.row_end - world.row_start;
    const int local_count = world.local_rows * n_elems_root;

    // Initialize materials
    world.materials.emplace_back(Material{0.8, 0.0});    // Default material
    world.materials.emplace_back(Material{0.8, 0.5});    // Inflow material
    world.materials.emplace_back(Material{0.8, -0.5});   // Outflow material

    // Allocate padded energy arrays (top and bottom ghost rows)
    const size_t padded_size =
        static_cast<size_t>(world.local_rows + 2) * static_cast<size_t>(n_elems_root);
    world.energy.assign(world.local_rows > 0 ? padded_size : 0, 0.0);
    world.energy_swap.assign(world.local_rows > 0 ? padded_size : 0, 0.0);
    world.total_flux.assign(local_count, 0.0);
    world.total_flux_swap.assign(local_count, 0.0);

    world.conn_offset.resize(local_count + 1);
    world.conn_idx.reserve(static_cast<size_t>(local_count) * 4);
    world.conn_flux.reserve(static_cast<size_t>(local_count) * 4);
    world.material_idx.resize(local_count);

    world.conn_offset[0] = 0;

    // Build connectivity: each element connects to its neighbors in 2D grid
    for (int lx = 0; lx < world.local_rows; ++lx) {
        const int x = world.row_start + lx;
        for (int y = 0; y < n_elems_root; ++y) {
            const int i = lx * n_elems_root + y;
            const int global_idx = x * n_elems_root + y;

            idx_t mat = DEFAULT_MAT_ID;
            const int last = n_elems_root - 1;
            if (global_idx == 0 * n_elems_root + 0) mat = INFLOW_MAT_ID;
            if (global_idx == 0 * n_elems_root + last) mat = OUTFLOW_MAT_ID;
            if (global_idx == last * n_elems_root + 0) mat = OUTFLOW_MAT_ID;
            if (global_idx == last * n_elems_root + last) mat = INFLOW_MAT_ID;
            world.material_idx[i] = static_cast<uint8_t>(mat);

            // Connect to neighbors (up, down, left, right)
            const int offsets[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};

            for (int n = 0; n < 4; ++n) {
                const int nx = x + offsets[n][0];
                const int ny = y + offsets[n][1];

                // Check if neighbor is within bounds
                if (nx >= 0 && nx < n_elems_root && ny >= 0 && ny < n_elems_root) {
                    // Convert to padded local energy index
                    const idx_t padded_idx =
                        static_cast<idx_t>(nx - world.row_start + 1) * n_elems_root + ny;
                    world.conn_idx.push_back(padded_idx);
                    world.conn_flux.push_back(1.0);
                }
            }

            world.conn_offset[i + 1] = static_cast<idx_t>(world.conn_idx.size());
        }
    }
}

// Exchange ghost rows with neighbouring ranks
static inline void exchangeHalos(LocalWorld& world, int size, int n) {
    const int local_rows = world.local_rows;
    if (local_rows == 0) {
        return;
    }

    int above = (world.row_start > 0)
                    ? ownerOfRow(world.row_start - 1, n, size)
                    : MPI_PROC_NULL;
    int below = (world.row_end < n)
                    ? ownerOfRow(world.row_end, n, size)
                    : MPI_PROC_NULL;

    val_t* energy = world.energy.data();
    MPI_Request reqs[4];
    int nreq = 0;

    if (above != MPI_PROC_NULL) {
        // Receive the last row of the rank above into ghost row 0
        MPI_Irecv(energy, n, MPI_DOUBLE, above, 0, MPI_COMM_WORLD, &reqs[nreq++]);
        // Send our first owned row to the rank above as its bottom ghost
        MPI_Isend(energy + n, n, MPI_DOUBLE, above, 1, MPI_COMM_WORLD, &reqs[nreq++]);
    }
    if (below != MPI_PROC_NULL) {
        // Receive the first row of the rank below into ghost row local_rows+1
        MPI_Irecv(energy + static_cast<size_t>(local_rows + 1) * n, n, MPI_DOUBLE,
                  below, 1, MPI_COMM_WORLD, &reqs[nreq++]);
        // Send our last owned row to the rank below as its top ghost
        MPI_Isend(energy + static_cast<size_t>(local_rows) * n, n, MPI_DOUBLE,
                  below, 0, MPI_COMM_WORLD, &reqs[nreq++]);
    }

    if (nreq > 0) {
        MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE);
    }
}

// Compute energy flux between two elements
inline val_t computeFlux(const Material& mat, val_t this_energy,
                         val_t connection_flux, val_t other_energy) {
    return (other_energy - this_energy) *
           mat.transfer_coeff * connection_flux * 0.25;
}

// Run simulation for n_iters iterations
void runSimulation(LocalWorld& world, const int n_iters, int size, int n) {
    const size_t local_count = world.total_flux.size();
    const size_t halo_offset = static_cast<size_t>(n);

    for (int iter = 0; iter < n_iters; ++iter) {
        exchangeHalos(world, size, n);

        const idx_t* offset = world.conn_offset.data();
        const idx_t* nbr = world.conn_idx.data();
        const val_t* cflux = world.conn_flux.data();
        const uint8_t* matidx = world.material_idx.data();
        const val_t* cur = world.energy.data();
        val_t* next = world.energy_swap.data();
        const val_t* tf = world.total_flux.data();
        val_t* tf_next = world.total_flux_swap.data();
        const Material* mats = world.materials.data();

        // Update all locally owned elements
        for (size_t i = 0; i < local_count; ++i) {
            const val_t this_energy = cur[halo_offset + i];
            const Material& mat = mats[matidx[i]];

            // Start with external flow
            val_t total_flux = mat.external_flow;

            // Add flux from all connected elements
            const idx_t begin = offset[i];
            const idx_t end = offset[i + 1];
            for (idx_t e = begin; e < end; ++e) {
                total_flux += computeFlux(mat, this_energy, cflux[e], cur[nbr[e]]);
            }

            // Update element state
            next[halo_offset + i] = this_energy + total_flux;
            tf_next[i] = tf[i] + std::abs(total_flux);
        }

        // Swap buffers
        std::swap(world.energy, world.energy_swap);
        std::swap(world.total_flux, world.total_flux_swap);
    }
}

// Validate simulation results
bool validateResults(const std::vector<val_t>& energy,
                     const std::vector<val_t>& flux) {
    val_t energy_sum = 0.0;
    val_t flux_sum = 0.0;
    val_t energy_max = std::numeric_limits<val_t>::lowest();
    val_t energy_min = std::numeric_limits<val_t>::max();

    for (size_t i = 0; i < energy.size(); ++i) {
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

// Compute a simple global hash of the results for verification
uint64_t computeHash(const LocalWorld& world, int n) {
    uint64_t local_hash = 0;
    const size_t local_count = world.total_flux.size();
    const size_t halo_offset = static_cast<size_t>(n);
    const size_t global_base =
        static_cast<size_t>(world.row_start) * static_cast<size_t>(n);

    for (size_t i = 0; i < local_count; ++i) {
        const val_t energy = world.energy[halo_offset + i];
        const val_t flux = world.total_flux[i];
        uint64_t e_bits = 0;
        uint64_t f_bits = 0;
        std::memcpy(&e_bits, &energy, sizeof(uint64_t));
        std::memcpy(&f_bits, &flux, sizeof(uint64_t));
        const uint64_t gi = static_cast<uint64_t>(global_base + i);
        local_hash ^= (e_bits + gi) * 0x9e3779b97f4a7c15ULL;
        local_hash ^= (f_bits + gi) * 0xbf58476d1ce4e5b9ULL;
    }

    uint64_t global_hash = 0;
    MPI_Allreduce(&local_hash, &global_hash, 1, MPI_UINT64_T, MPI_BXOR,
                  MPI_COMM_WORLD);
    return global_hash;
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

    LocalWorld world;
    buildSquare2D(world, n_elems_root, rank, size);

    if (rank == 0) {
        // Calculate memory usage (global mesh size, matching original report)
        const size_t static_mem =
            static_cast<size_t>(n_elems) * (2 * sizeof(idx_t) +
            MAX_CONNECTIONS * (sizeof(idx_t) + sizeof(val_t)));
        const size_t dynamic_mem =
            static_cast<size_t>(n_elems) * 2 * sizeof(val_t) * 2;
        const size_t total_mem = static_mem + dynamic_mem;
        printf("Memory usage: %.2f MB (static: %.2f MB, dynamic: %.2f MB)\n",
               total_mem / (1024.0 * 1024.0),
               static_mem / (1024.0 * 1024.0),
               dynamic_mem / (1024.0 * 1024.0));
        printf("\n");
        printf("Running simulation...\n");
    }

    // Run simulation
    MPI_Barrier(MPI_COMM_WORLD);
    double start_time = MPI_Wtime();

    runSimulation(world, n_iters, size, n_elems_root);

    MPI_Barrier(MPI_COMM_WORLD);
    double end_time = MPI_Wtime();

    const double local_elapsed = end_time - start_time;
    double max_elapsed = 0.0;
    MPI_Reduce(&local_elapsed, &max_elapsed, 1, MPI_DOUBLE, MPI_MAX, 0,
               MPI_COMM_WORLD);

    if (rank == 0) {
        const long duration_ms = static_cast<long>(max_elapsed * 1000.0);
        printf("Computation time: %ld ms\n", duration_ms);

        // Calculate performance metrics
        const int n_measured_iters = std::max(n_iters - 1, 1);
        const double time_per_iter = static_cast<double>(duration_ms) / n_measured_iters;
        const double giga_elems_per_sec =
            (n_measured_iters * static_cast<double>(n_elems)) / (duration_ms / 1000.0) / 1e9;

        // Approximate FLOPS: ~22 FLOPS per element per iteration (from reference)
        const double gflops = giga_elems_per_sec * 22.0;

        printf("Performance:\n");
        printf("  Time per iteration: %.4f ms\n", time_per_iter);
        printf("  Elements/sec: %.4f GigaElements/s\n", giga_elems_per_sec);
        printf("  Performance: %.4f GFLOPS\n", gflops);
    }

    // Compute hash for verification
    const uint64_t hash = computeHash(world, n_elems_root);
    if (rank == 0) {
        printf("  Result hash: %016lX\n", hash);
        printf("\n");
    }

    // Gather local data on rank 0 for output/validation
    std::vector<double> energyData;
    std::vector<double> fluxData;
    std::vector<int> counts;
    std::vector<int> displs;
    if (rank == 0) {
        energyData.resize(n_elems);
        if (validate) fluxData.resize(n_elems);
        counts.resize(size);
        displs.resize(size);
    }
    if (size > 1) {
        for (int r = 0; r < size; ++r) {
            const int rs = rowStartForRank(r, n_elems_root, size);
            const int re = rowStartForRank(r + 1, n_elems_root, size);
            const int c = (re - rs) * n_elems_root;
            if (rank == 0) {
                counts[r] = c;
                displs[r] = rs * n_elems_root;
            }
        }
    } else if (rank == 0) {
        counts[0] = n_elems;
        displs[0] = 0;
    }

    if (printResults || validate) {
        const int local_count = static_cast<int>(world.total_flux.size());
        const double* local_energy = world.energy.data() + n_elems_root;
        MPI_Gatherv(local_energy, local_count, MPI_DOUBLE,
                    rank == 0 ? energyData.data() : nullptr,
                    rank == 0 ? counts.data() : nullptr,
                    rank == 0 ? displs.data() : nullptr,
                    MPI_DOUBLE, 0, MPI_COMM_WORLD);
        if (validate) {
            MPI_Gatherv(world.total_flux.data(), local_count, MPI_DOUBLE,
                        rank == 0 ? fluxData.data() : nullptr,
                        rank == 0 ? counts.data() : nullptr,
                        rank == 0 ? displs.data() : nullptr,
                        MPI_DOUBLE, 0, MPI_COMM_WORLD);
        }
        if (rank == 0) {
            if (printResults) {
                print_results(energyData, "ElementEnergy");
            }
        }
    }

    // Validation
    int valid_int = 1;
    if (validate) {
        if (rank == 0) {
            bool valid = validateResults(energyData, fluxData);
            valid_int = valid ? 1 : 0;
        }
        MPI_Bcast(&valid_int, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (!valid_int) {
            MPI_Finalize();
            return 1;
        }
    }

    MPI_Finalize();
    return 0;
}
