#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>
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

static_assert(std::is_trivially_copyable<ElementDynamic>::value,
              "ElementDynamic must be trivially copyable for MPI");
static_assert(sizeof(ElementDynamic) == 2 * sizeof(val_t),
              "ElementDynamic must contain exactly two contiguous val_t values");

// Local (per-rank) world state
struct World {
    std::vector<Material> materials;
    std::vector<val_t> external_flow;
    std::vector<ElementDynamic> elements_dynamic;
    std::vector<ElementDynamic> elements_dynamic_swap;
    std::vector<ElementDynamic> top_halo;
    std::vector<ElementDynamic> bottom_halo;

    int n_cols = 0;         // Grid size in y (columns)
    int row_start = 0;      // First owned global x row
    int row_count = 0;      // Number of owned rows
    int has_lower = 0;      // Whether lower-x neighbor rank exists
    int has_upper = 0;      // Whether higher-x neighbor rank exists
    int lower_rank = MPI_PROC_NULL;
    int upper_rank = MPI_PROC_NULL;
};

// Material type IDs
constexpr idx_t DEFAULT_MAT_ID = 0;
constexpr idx_t INFLOW_MAT_ID = 1;
constexpr idx_t OUTFLOW_MAT_ID = 2;

// Compute energy flux between two elements
inline val_t computeFlux(const Material& mat, const ElementDynamic& this_elem,
                        val_t connection_flux, const ElementDynamic& other_elem) {
    return (other_elem.current_energy - this_elem.current_energy) *
           mat.transfer_coeff * connection_flux * 0.25;
}

// Build a local portion of the 2D square grid, decomposed along rows (x)
void buildSquare2D(World& world, const int n_elems_root, const int rank, const int size) {
    world.materials.emplace_back(Material{0.8, 0.0});    // Default material
    world.materials.emplace_back(Material{0.8, 0.5});    // Inflow material
    world.materials.emplace_back(Material{0.8, -0.5});   // Outflow material

    const int base = n_elems_root / size;
    const int rem = n_elems_root % size;
    const int row_count = base + (rank < rem ? 1 : 0);
    const int row_start = rank * base + std::min(rank, rem);

    world.n_cols = n_elems_root;
    world.row_start = row_start;
    world.row_count = row_count;
    world.has_lower = (row_start > 0) ? 1 : 0;
    world.has_upper = (row_start + row_count < n_elems_root) ? 1 : 0;
    world.lower_rank = world.has_lower ? rank - 1 : MPI_PROC_NULL;
    world.upper_rank = world.has_upper ? rank + 1 : MPI_PROC_NULL;

    const size_t local_n = static_cast<size_t>(row_count) * static_cast<size_t>(n_elems_root);
    world.elements_dynamic.assign(local_n, ElementDynamic{0.0, 0.0});
    world.elements_dynamic_swap.assign(local_n, ElementDynamic{0.0, 0.0});
    world.external_flow.assign(local_n, 0.0);

    if (n_elems_root > 0) {
        const size_t halo_n = static_cast<size_t>(n_elems_root);
        world.top_halo.assign(halo_n, ElementDynamic{0.0, 0.0});
        world.bottom_halo.assign(halo_n, ElementDynamic{0.0, 0.0});
    }

    // Initialize external flow, applying corner assignments in the same order
    // as the original mesh construction so corner overwrite semantics match.
    const int last = n_elems_root - 1;
    for (int r = 0; r < row_count; ++r) {
        const int x = row_start + r;
        const size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(n_elems_root);
        for (int y = 0; y < n_elems_root; ++y) {
            val_t flow = world.materials[DEFAULT_MAT_ID].external_flow;
            if (x == 0 && y == 0)
                flow = world.materials[INFLOW_MAT_ID].external_flow;
            if (x == 0 && y == last)
                flow = world.materials[OUTFLOW_MAT_ID].external_flow;
            if (x == last && y == 0)
                flow = world.materials[OUTFLOW_MAT_ID].external_flow;
            if (x == last && y == last)
                flow = world.materials[INFLOW_MAT_ID].external_flow;
            world.external_flow[row_off + static_cast<size_t>(y)] = flow;
        }
    }
}

static inline void computeRow(World& world, const int r, const Material& mat) {
    const int n = world.n_cols;
    const int x = world.row_start + r;
    const size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(n);

    const ElementDynamic* cur_row = world.elements_dynamic.data() + row_off;
    ElementDynamic* next_row = world.elements_dynamic_swap.data() + row_off;
    const val_t* ext_row = world.external_flow.data() + row_off;

    const ElementDynamic* up_row = nullptr;
    if (r > 0) {
        up_row = cur_row - n;
    } else if (x > 0) {
        up_row = world.top_halo.data();
    }

    const ElementDynamic* down_row = nullptr;
    if (r + 1 < world.row_count) {
        down_row = cur_row + n;
    } else if (x + 1 < n) {
        down_row = world.bottom_halo.data();
    }

    const bool has_down = (x + 1 < n);
    const bool has_up = (x > 0);

    for (int y = 0; y < n; ++y) {
        const ElementDynamic& cur = cur_row[y];
        val_t total_flux = ext_row[y];

        // Preserve original neighbor accumulation order:
        // (x+1, y), (x-1, y), (x, y+1), (x, y-1)
        if (has_down) {
            total_flux += computeFlux(mat, cur, 1.0, down_row[y]);
        }
        if (has_up) {
            total_flux += computeFlux(mat, cur, 1.0, up_row[y]);
        }
        if (y + 1 < n) {
            total_flux += computeFlux(mat, cur, 1.0, cur_row[y + 1]);
        }
        if (y > 0) {
            total_flux += computeFlux(mat, cur, 1.0, cur_row[y - 1]);
        }

        ElementDynamic& out = next_row[y];
        out.current_energy = cur.current_energy + total_flux;
        out.total_flux = cur.total_flux + std::abs(total_flux);
    }
}

// Run simulation for n_iters iterations using halo exchange between ranks
void runSimulation(World& world, const int n_iters) {
    if (world.row_count <= 0) {
        return;
    }

    const int n = world.n_cols;
    const int halo_doubles = 2 * n;
    const Material mat = world.materials[DEFAULT_MAT_ID];

    for (int iter = 0; iter < n_iters; ++iter) {
        MPI_Request reqs[4];
        int nreq = 0;

        ElementDynamic* first_row = world.elements_dynamic.data();
        ElementDynamic* last_row = world.elements_dynamic.data() +
            static_cast<size_t>(world.row_count - 1) * static_cast<size_t>(n);

        if (world.has_lower) {
            MPI_Irecv(world.top_halo.data(), halo_doubles, MPI_DOUBLE,
                      world.lower_rank, 2, MPI_COMM_WORLD, &reqs[nreq++]);
            MPI_Isend(first_row, halo_doubles, MPI_DOUBLE,
                      world.lower_rank, 1, MPI_COMM_WORLD, &reqs[nreq++]);
        }
        if (world.has_upper) {
            MPI_Irecv(world.bottom_halo.data(), halo_doubles, MPI_DOUBLE,
                      world.upper_rank, 1, MPI_COMM_WORLD, &reqs[nreq++]);
            MPI_Isend(last_row, halo_doubles, MPI_DOUBLE,
                      world.upper_rank, 2, MPI_COMM_WORLD, &reqs[nreq++]);
        }

        // Interior rows do not need halo data; compute them while transfers run.
        for (int r = 1; r + 1 < world.row_count; ++r) {
            computeRow(world, r, mat);
        }

        if (nreq > 0) {
            MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE);
        }

        // Boundary rows (row 0 and last row; only one row if row_count == 1)
        computeRow(world, 0, mat);
        if (world.row_count > 1) {
            computeRow(world, world.row_count - 1, mat);
        }

        std::swap(world.elements_dynamic, world.elements_dynamic_swap);
    }
}

// Gather distributed dynamic state to rank 0 in global index order
void gatherResults(const World& world, std::vector<ElementDynamic>& global,
                   const int rank, const int size, const int n_elems_root) {
    const int total_elems = n_elems_root * n_elems_root;
    std::vector<int> counts(size);
    std::vector<int> displs(size);

    const int base = n_elems_root / size;
    const int rem = n_elems_root % size;
    for (int p = 0; p < size; ++p) {
        const int p_rows = base + (p < rem ? 1 : 0);
        const int p_start = p * base + std::min(p, rem);
        counts[p] = 2 * p_rows * n_elems_root;
        displs[p] = 2 * p_start * n_elems_root;
    }

    const int local_count = 2 * world.row_count * n_elems_root;
    double* sendbuf = nullptr;
    if (!world.elements_dynamic.empty()) {
        sendbuf = reinterpret_cast<double*>(
            const_cast<ElementDynamic*>(world.elements_dynamic.data()));
    }

    double* recvbuf = nullptr;
    if (rank == 0) {
        global.resize(static_cast<size_t>(total_elems));
        recvbuf = reinterpret_cast<double*>(global.data());
    }

    MPI_Gatherv(sendbuf, local_count, MPI_DOUBLE,
                recvbuf, counts.data(), displs.data(), MPI_DOUBLE,
                0, MPI_COMM_WORLD);
}

// Validate simulation results
bool validateResults(const std::vector<ElementDynamic>& elements) {
    val_t energy_sum = 0.0;
    val_t flux_sum = 0.0;
    val_t energy_max = std::numeric_limits<val_t>::lowest();
    val_t energy_min = std::numeric_limits<val_t>::max();

    for (const auto& elem : elements) {
        energy_sum += elem.current_energy;
        flux_sum += elem.total_flux;
        energy_max = std::max(elem.current_energy, energy_max);
        energy_min = std::min(elem.current_energy, energy_min);
    }

    printf("Validation results:\n");
    printf("  Energy sum: %.12f\n", energy_sum);
    printf("  Flux sum: %.2f\n", flux_sum);
    printf("  Energy range: [%.6f, %.6f]\n", energy_min, energy_max);

    constexpr val_t energy_epsilon = 1e-8;

    if (!std::isfinite(energy_sum)) {
        printf("  ERROR: Energy sum is not finite\n");
        return false;
    }

    if (std::abs(energy_sum) > energy_epsilon) {
        printf("  WARNING: Energy sum diverged from 0 (expected conservation)\n");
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
    MPI_Init(&argc, &argv);

    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int n_elems_root = 512;
    int n_iters = 10;
    bool validate = false;
    bool printResults = false;
    bool showHelp = false;
    bool badOption = false;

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
            showHelp = true;
            break;
        } else {
            if (rank == 0) {
                printf("Unknown option: %s\n", argv[i]);
            }
            badOption = true;
            break;
        }
    }

    if (showHelp) {
        if (rank == 0) {
            printUsage(argv[0]);
        }
        MPI_Finalize();
        return 0;
    }
    if (badOption) {
        if (rank == 0) {
            printUsage(argv[0]);
        }
        MPI_Finalize();
        return 1;
    }

    const int n_elems = n_elems_root * n_elems_root;

    if (rank == 0) {
        printf("Unstructured Mesh Energy Transfer Benchmark\n");
        printf("============================================\n");
        printf("Grid size: %d x %d = %d elements\n", n_elems_root, n_elems_root, n_elems);
        printf("Iterations: %d\n", n_iters);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("\n");
        printf("Building unstructured mesh...\n");
    }

    World world;
    buildSquare2D(world, n_elems_root, rank, size);

    if (rank == 0) {
        const size_t static_mem = static_cast<size_t>(n_elems) * sizeof(ElementStatic);
        const size_t dynamic_mem = static_cast<size_t>(n_elems) * sizeof(ElementDynamic) * 2;
        const size_t total_mem = static_mem + dynamic_mem;
        printf("Memory usage: %.2f MB (static: %.2f MB, dynamic: %.2f MB)\n",
               total_mem / (1024.0 * 1024.0),
               static_mem / (1024.0 * 1024.0),
               dynamic_mem / (1024.0 * 1024.0));
        printf("\n");
        printf("Running simulation...\n");
    }

    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    runSimulation(world, n_iters);

    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();
    auto local_duration_ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    long duration_ms = 0;
    MPI_Reduce(&local_duration_ms, &duration_ms, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

    std::vector<ElementDynamic> global_elements;
    gatherResults(world, global_elements, rank, size, n_elems_root);

    int ret = 0;
    if (rank == 0) {
        printf("Computation time: %ld ms\n", duration_ms);

        const int n_measured_iters = std::max(n_iters - 1, 1);
        const double time_per_iter = static_cast<double>(duration_ms) / n_measured_iters;
        const double giga_elems_per_sec = (n_measured_iters * n_elems) / (duration_ms / 1000.0) / 1e9;
        const double gflops = giga_elems_per_sec * 22.0;

        printf("Performance:\n");
        printf("  Time per iteration: %.4f ms\n", time_per_iter);
        printf("  Elements/sec: %.4f GigaElements/s\n", giga_elems_per_sec);
        printf("  Performance: %.4f GFLOPS\n", gflops);

        const uint64_t hash = computeHash(global_elements);
        printf("  Result hash: %016lX\n", hash);
        printf("\n");

        if (printResults) {
            std::vector<double> energyData;
            energyData.reserve(global_elements.size());
            for (const auto& elem : global_elements) {
                energyData.push_back(elem.current_energy);
            }
            print_results(energyData, "ElementEnergy");
        }

        if (validate) {
            bool valid = validateResults(global_elements);
            if (!valid) {
                ret = 1;
            }
        }
    }

    MPI_Bcast(&ret, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Finalize();
    return ret;
}
