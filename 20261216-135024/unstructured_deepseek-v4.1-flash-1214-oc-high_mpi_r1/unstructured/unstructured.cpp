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
    int n_elems_root = 0;
    int rank = 0;
    int size = 1;
    int nx = 1;
    int ny = 1;
    int row_id = 0;
    int col_id = 0;
    int row_start = 0;
    int row_end = 0;
    int col_start = 0;
    int col_end = 0;
    int H = 0;
    int W = 0;
    int PW = 2;
    std::vector<val_t> energy;
    std::vector<val_t> energy_next;
    std::vector<val_t> flux;
    std::vector<val_t> flux_next;
    std::vector<val_t> external_flow;
    std::vector<val_t> transfer_coeff;
};

// Material type IDs
constexpr idx_t DEFAULT_MAT_ID = 0;
constexpr idx_t INFLOW_MAT_ID = 1;
constexpr idx_t OUTFLOW_MAT_ID = 2;

static void blockRange(int id, int num_blocks, int n, int& start, int& end) {
    const int q = n / num_blocks;
    const int rem = n % num_blocks;
    if (id < rem) {
        start = id * (q + 1);
        end = start + q + 1;
    } else {
        start = rem * (q + 1) + (id - rem) * q;
        end = start + q;
    }
}

static void chooseGrid(int size, int n_elems_root, int& nx, int& ny) {
    (void)n_elems_root;
    int best_nx = 1;
    int best_ny = size;
    int best_metric = 1 + size;
    for (int a = 1; a <= size; ++a) {
        if (size % a != 0) continue;
        const int b = size / a;
        const int metric = a + b;
        if (metric < best_metric) {
            best_metric = metric;
            best_nx = a;
            best_ny = b;
        }
    }
    nx = best_nx;
    ny = best_ny;
}

// Build a 2D square grid as an unstructured mesh
// This represents computation on arbitrarily-shaped geometries
void buildSquare2D(World& world, const int n_elems_root, int rank, int size) {
    world.n_elems_root = n_elems_root;
    world.rank = rank;
    world.size = size;
    chooseGrid(size, n_elems_root, world.nx, world.ny);
    world.row_id = rank / world.ny;
    world.col_id = rank % world.ny;

    blockRange(world.row_id, world.nx, n_elems_root, world.row_start, world.row_end);
    blockRange(world.col_id, world.ny, n_elems_root, world.col_start, world.col_end);

    world.H = world.row_end - world.row_start;
    world.W = world.col_end - world.col_start;
    world.PW = world.W + 2;

    // Initialize materials
    world.materials.clear();
    world.materials.emplace_back(Material{0.8, 0.0});    // Default material
    world.materials.emplace_back(Material{0.8, 0.5});    // Inflow material
    world.materials.emplace_back(Material{0.8, -0.5});   // Outflow material

    const size_t padded_size = static_cast<size_t>(world.H + 2) * static_cast<size_t>(world.PW);
    world.energy.assign(padded_size, 0.0);
    world.energy_next.assign(padded_size, 0.0);
    world.flux.assign(padded_size, 0.0);
    world.flux_next.assign(padded_size, 0.0);
    const size_t owned_size = static_cast<size_t>(world.H) * static_cast<size_t>(world.W);
    world.external_flow.assign(owned_size, 0.0);
    world.transfer_coeff.assign(owned_size, 0.0);

    const int last = n_elems_root - 1;
    for (int i = 0; i < world.H; ++i) {
        const int x = world.row_start + i;
        const int pbase = (i + 1) * world.PW + 1;
        const int obase = i * world.W;
        for (int j = 0; j < world.W; ++j) {
            const int y = world.col_start + j;
            idx_t material_idx = DEFAULT_MAT_ID;
            if (x == 0 && y == 0) {
                material_idx = INFLOW_MAT_ID;
            } else if (x == 0 && y == last) {
                material_idx = OUTFLOW_MAT_ID;
            } else if (x == last && y == 0) {
                material_idx = OUTFLOW_MAT_ID;
            } else if (x == last && y == last) {
                material_idx = INFLOW_MAT_ID;
            }
            world.external_flow[obase + j] = world.materials[material_idx].external_flow;
            world.transfer_coeff[obase + j] = world.materials[material_idx].transfer_coeff;
            world.energy[pbase + j] = 0.0;
            world.flux[pbase + j] = 0.0;
        }
    }
}

static void exchangeHalos(World& world, MPI_Comm comm, MPI_Datatype col_type,
                          int top_rank, int bottom_rank, int left_rank, int right_rank) {
    const int H = world.H;
    const int W = world.W;
    const int PW = world.PW;
    val_t* e = world.energy.data();
    MPI_Request reqs[8];
    int nreq = 0;

    if (top_rank != MPI_PROC_NULL) {
        MPI_Irecv(e + 1, W, MPI_DOUBLE, top_rank, 0, comm, &reqs[nreq++]);
        MPI_Isend(e + PW + 1, W, MPI_DOUBLE, top_rank, 0, comm, &reqs[nreq++]);
    }
    if (bottom_rank != MPI_PROC_NULL) {
        MPI_Irecv(e + (H + 1) * PW + 1, W, MPI_DOUBLE, bottom_rank, 0, comm, &reqs[nreq++]);
        MPI_Isend(e + H * PW + 1, W, MPI_DOUBLE, bottom_rank, 0, comm, &reqs[nreq++]);
    }
    if (left_rank != MPI_PROC_NULL) {
        MPI_Irecv(e + PW, 1, col_type, left_rank, 0, comm, &reqs[nreq++]);
        MPI_Isend(e + PW + 1, 1, col_type, left_rank, 0, comm, &reqs[nreq++]);
    }
    if (right_rank != MPI_PROC_NULL) {
        MPI_Irecv(e + PW + W + 1, 1, col_type, right_rank, 0, comm, &reqs[nreq++]);
        MPI_Isend(e + PW + W, 1, col_type, right_rank, 0, comm, &reqs[nreq++]);
    }
    if (nreq > 0) {
        MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE);
    }
}

// Run simulation for n_iters iterations
void runSimulation(World& world, const int n_iters, MPI_Comm comm) {
    const int H = world.H;
    const int W = world.W;
    if (H == 0 || W == 0) {
        return;
    }
    const int n = world.n_elems_root;
    const int PW = world.PW;

    MPI_Datatype col_type;
    MPI_Type_vector(H, 1, PW, MPI_DOUBLE, &col_type);
    MPI_Type_commit(&col_type);

    const int top_rank = (world.row_start > 0) ? (world.rank - world.ny) : MPI_PROC_NULL;
    const int bottom_rank = (world.row_end < n) ? (world.rank + world.ny) : MPI_PROC_NULL;
    const int left_rank = (world.col_start > 0) ? (world.rank - 1) : MPI_PROC_NULL;
    const int right_rank = (world.col_end < n) ? (world.rank + 1) : MPI_PROC_NULL;

    for (int iter = 0; iter < n_iters; ++iter) {
        if (iter > 0) {
            exchangeHalos(world, comm, col_type, top_rank, bottom_rank, left_rank, right_rank);
        }
        const val_t* __restrict__ ec = world.energy.data();
        val_t* __restrict__ en = world.energy_next.data();
        const val_t* __restrict__ fc = world.flux.data();
        val_t* __restrict__ fn = world.flux_next.data();
        const val_t* __restrict__ ef = world.external_flow.data();
        const val_t* __restrict__ tc = world.transfer_coeff.data();

        const int i_start = (world.row_start == 0) ? 1 : 0;
        const int i_end = (world.row_end == n) ? H - 1 : H;
        const int j_start = (world.col_start == 0) ? 1 : 0;
        const int j_end = (world.col_end == n) ? W - 1 : W;

        for (int i = i_start; i < i_end; ++i) {
            const int pbase = (i + 1) * PW + 1;
            const int obase = i * W;
            for (int j = j_start; j < j_end; ++j) {
                const int p = pbase + j;
                const int o = obase + j;
                const val_t e = ec[p];
                const val_t coeff = tc[o];
                val_t total_flux = ef[o];
                total_flux += (ec[p + PW] - e) * coeff * 1.0 * 0.25;
                total_flux += (ec[p - PW] - e) * coeff * 1.0 * 0.25;
                total_flux += (ec[p + 1] - e) * coeff * 1.0 * 0.25;
                total_flux += (ec[p - 1] - e) * coeff * 1.0 * 0.25;
                en[p] = e + total_flux;
                fn[p] = fc[p] + std::abs(total_flux);
            }
        }

        auto process_element = [&](int i, int j) {
            const int r = world.row_start + i;
            const int c = world.col_start + j;
            const int p = (i + 1) * PW + 1 + j;
            const int o = i * W + j;
            const val_t e = ec[p];
            const val_t coeff = tc[o];
            val_t total_flux = ef[o];

            if (r + 1 < n) {
                total_flux += (ec[p + PW] - e) * coeff * 1.0 * 0.25;
            }
            if (r > 0) {
                total_flux += (ec[p - PW] - e) * coeff * 1.0 * 0.25;
            }
            if (c + 1 < n) {
                total_flux += (ec[p + 1] - e) * coeff * 1.0 * 0.25;
            }
            if (c > 0) {
                total_flux += (ec[p - 1] - e) * coeff * 1.0 * 0.25;
            }

            en[p] = e + total_flux;
            fn[p] = fc[p] + std::abs(total_flux);
        };

        const int top_rows_end = std::min(i_start, H);
        for (int i = 0; i < top_rows_end; ++i) {
            for (int j = 0; j < W; ++j) {
                process_element(i, j);
            }
        }
        const int bottom_rows_begin = std::max(i_start, i_end);
        for (int i = bottom_rows_begin; i < H; ++i) {
            for (int j = 0; j < W; ++j) {
                process_element(i, j);
            }
        }
        const int left_cols_end = std::min(j_start, W);
        const int right_cols_begin = std::max(j_start, j_end);
        for (int i = i_start; i < i_end; ++i) {
            for (int j = 0; j < left_cols_end; ++j) {
                process_element(i, j);
            }
            for (int j = right_cols_begin; j < W; ++j) {
                process_element(i, j);
            }
        }

        // Swap buffers
        std::swap(world.energy, world.energy_next);
        std::swap(world.flux, world.flux_next);
    }

    MPI_Type_free(&col_type);
}

// Validate simulation results
bool validateResults(const std::vector<val_t>& energies, const std::vector<val_t>& fluxes) {
    val_t energy_sum = 0.0;
    val_t flux_sum = 0.0;
    val_t energy_max = std::numeric_limits<val_t>::lowest();
    val_t energy_min = std::numeric_limits<val_t>::max();

    for (size_t i = 0; i < energies.size(); ++i) {
        const val_t energy = energies[i];
        const val_t flux = fluxes[i];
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
uint64_t computeHash(const World& world, MPI_Comm comm) {
    const int n = world.n_elems_root;
    const int H = world.H;
    const int W = world.W;
    const int PW = world.PW;
    uint64_t hash_local = 0;

    for (int i = 0; i < H; ++i) {
        const int r = world.row_start + i;
        const int pbase = (i + 1) * PW + 1;
        for (int j = 0; j < W; ++j) {
            const int c = world.col_start + j;
            const uint64_t i_global = static_cast<uint64_t>(r) * static_cast<uint64_t>(n) +
                                      static_cast<uint64_t>(c);
            const int p = pbase + j;
            const uint64_t* e_ptr = reinterpret_cast<const uint64_t*>(&world.energy[p]);
            const uint64_t* f_ptr = reinterpret_cast<const uint64_t*>(&world.flux[p]);
            hash_local ^= (*e_ptr + i_global) * 0x9e3779b97f4a7c15ULL;
            hash_local ^= (*f_ptr + i_global) * 0xbf58476d1ce4e5b9ULL;
        }
    }

    uint64_t hash_global = 0;
    MPI_Reduce(&hash_local, &hash_global, 1, MPI_UINT64_T, MPI_BXOR, 0, comm);
    return hash_global;
}

static std::vector<val_t> gatherOwned(const World& world, const std::vector<val_t>& padded,
                                      MPI_Comm comm) {
    const int size = world.size;
    const int rank = world.rank;
    const int n = world.n_elems_root;
    const int H = world.H;
    const int W = world.W;
    const int PW = world.PW;

    std::vector<int> counts(size);
    std::vector<int> displs(size);
    int total = 0;
    for (int rnk = 0; rnk < size; ++rnk) {
        const int rid = rnk / world.ny;
        const int cid = rnk % world.ny;
        int rs, re, cs, ce;
        blockRange(rid, world.nx, n, rs, re);
        blockRange(cid, world.ny, n, cs, ce);
        const int cnt = (re - rs) * (ce - cs);
        counts[rnk] = cnt;
        displs[rnk] = total;
        total += cnt;
    }

    std::vector<val_t> local_pack(static_cast<size_t>(H) * static_cast<size_t>(W));
    for (int i = 0; i < H; ++i) {
        const int pbase = (i + 1) * PW + 1;
        for (int j = 0; j < W; ++j) {
            local_pack[static_cast<size_t>(i) * W + j] = padded[pbase + j];
        }
    }

    std::vector<val_t> gathered;
    if (rank == 0) {
        gathered.resize(static_cast<size_t>(total));
    }

    MPI_Gatherv(local_pack.data(), static_cast<int>(local_pack.size()), MPI_DOUBLE,
                rank == 0 ? gathered.data() : nullptr, counts.data(), displs.data(),
                MPI_DOUBLE, 0, comm);

    if (rank != 0) {
        return std::vector<val_t>();
    }

    std::vector<val_t> global(static_cast<size_t>(n) * static_cast<size_t>(n));
    for (int rnk = 0; rnk < size; ++rnk) {
        const int rid = rnk / world.ny;
        const int cid = rnk % world.ny;
        int rs, re, cs, ce;
        blockRange(rid, world.nx, n, rs, re);
        blockRange(cid, world.ny, n, cs, ce);
        const int h = re - rs;
        const int w = ce - cs;
        const int base = displs[rnk];
        for (int i = 0; i < h; ++i) {
            const int grow = (rs + i) * n;
            for (int j = 0; j < w; ++j) {
                global[grow + cs + j] = gathered[base + i * w + j];
            }
        }
    }
    return global;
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
    World world;
    buildSquare2D(world, n_elems_root, rank, size);

    // Calculate memory usage
    const size_t static_mem = static_cast<size_t>(n_elems) * sizeof(ElementStatic);
    const size_t dynamic_mem = static_cast<size_t>(n_elems) * sizeof(ElementDynamic) * 2;
    const size_t total_mem = static_mem + dynamic_mem;
    if (rank == 0) {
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

    runSimulation(world, n_iters, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();
    auto duration_ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    MPI_Allreduce(MPI_IN_PLACE, &duration_ms, 1, MPI_LONG, MPI_MAX, MPI_COMM_WORLD);

    const uint64_t hash = computeHash(world, MPI_COMM_WORLD);

    std::vector<val_t> global_energy;
    std::vector<val_t> global_flux;
    if (validate || printResults) {
        global_energy = gatherOwned(world, world.energy, MPI_COMM_WORLD);
        if (validate) {
            global_flux = gatherOwned(world, world.flux, MPI_COMM_WORLD);
        }
    }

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

        // Compute hash for verification
        printf("  Result hash: %016lX\n", hash);
        printf("\n");

        // Print results for external validation
        if (printResults) {
            print_results(global_energy, "ElementEnergy");
        }

        // Validation
        if (validate) {
            bool valid = validateResults(global_energy, global_flux);
            if (!valid) {
                MPI_Finalize();
                return 1;
            }
        }
    }

    MPI_Finalize();
    return 0;
}
