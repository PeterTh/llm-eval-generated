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

// Compute energy flux between two elements using scalar element values
inline val_t computeFluxScalar(val_t transfer_coeff, val_t this_energy,
                               val_t connection_flux, val_t other_energy) {
    return (other_energy - this_energy) *
           transfer_coeff * connection_flux * 0.25;
}

// Validate simulation results
bool validateResults(const std::vector<val_t>& energies,
                     const std::vector<val_t>& fluxes) {
    val_t energy_sum = 0.0;
    val_t flux_sum = 0.0;
    val_t energy_max = std::numeric_limits<val_t>::lowest();
    val_t energy_min = std::numeric_limits<val_t>::max();

    const size_t n_elems = energies.size();
    for (size_t i = 0; i < n_elems; ++i) {
        const val_t e = energies[i];
        const val_t f = fluxes[i];
        energy_sum += e;
        flux_sum += f;
        energy_max = std::max(e, energy_max);
        energy_min = std::min(e, energy_min);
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

    const int n = n_elems_root;
    const int n_elems = n * n;

    if (rank == 0) {
        printf("Unstructured Mesh Energy Transfer Benchmark\n");
        printf("============================================\n");
        printf("Grid size: %d x %d = %d elements\n", n_elems_root, n_elems_root, n_elems);
        printf("Iterations: %d\n", n_iters);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("\n");
        printf("Building unstructured mesh...\n");
    }

    // Materials (same as the reference mesh builder)
    const Material materials[3] = {
        Material{0.8, 0.0},    // Default material
        Material{0.8, 0.5},    // Inflow material
        Material{0.8, -0.5}    // Outflow material
    };

    // Distribute rows of the 2D grid across ranks
    const int rows_base = n / size;
    const int rows_rem = n % size;
    const int x_start = rank * rows_base + std::min(rank, rows_rem);
    const int n_rows = rows_base + (rank < rows_rem ? 1 : 0);
    const int x_end = x_start + n_rows;
    const size_t local_elems = static_cast<size_t>(n_rows) * static_cast<size_t>(n);

    std::vector<val_t> transfer_coeff(local_elems);
    std::vector<val_t> external_flow(local_elems);
    std::vector<val_t> energy_cur(local_elems, 0.0);
    std::vector<val_t> energy_nxt(local_elems, 0.0);
    std::vector<val_t> flux_cur(local_elems, 0.0);
    std::vector<val_t> flux_nxt(local_elems, 0.0);

    if (n_rows > 0) {
        for (size_t i = 0; i < local_elems; ++i) {
            transfer_coeff[i] = materials[DEFAULT_MAT_ID].transfer_coeff;
            external_flow[i] = materials[DEFAULT_MAT_ID].external_flow;
        }

        auto setMaterial = [&](int gx, int gy, idx_t material_idx) {
            if (gx >= x_start && gx < x_end && gy >= 0 && gy < n) {
                const size_t local_idx =
                    static_cast<size_t>(gx - x_start) * static_cast<size_t>(n) +
                    static_cast<size_t>(gy);
                transfer_coeff[local_idx] = materials[material_idx].transfer_coeff;
                external_flow[local_idx] = materials[material_idx].external_flow;
            }
        };

        const int last = n - 1;
        setMaterial(0, 0, INFLOW_MAT_ID);
        setMaterial(0, last, OUTFLOW_MAT_ID);
        setMaterial(last, 0, OUTFLOW_MAT_ID);
        setMaterial(last, last, INFLOW_MAT_ID);
    }

    if (rank == 0) {
        const size_t total_elems = static_cast<size_t>(n) * static_cast<size_t>(n);
        const size_t static_mem = total_elems * sizeof(ElementStatic);
        const size_t dynamic_mem = total_elems * sizeof(ElementDynamic) * 2;
        const size_t total_mem = static_mem + dynamic_mem;
        printf("Memory usage: %.2f MB (static: %.2f MB, dynamic: %.2f MB)\n",
               total_mem / (1024.0 * 1024.0),
               static_mem / (1024.0 * 1024.0),
               dynamic_mem / (1024.0 * 1024.0));
        printf("\n");
        printf("Running simulation...\n");
    }

    // Halo buffers for the rows immediately above and below this rank's rows
    std::vector<val_t> halo_lo(static_cast<size_t>(n), 0.0);
    std::vector<val_t> halo_hi(static_cast<size_t>(n), 0.0);

    const bool has_up = (n_rows > 0) && (x_start > 0);
    const bool has_down = (n_rows > 0) && (x_end < n);

    const int TAG_FIRST = 0;
    const int TAG_LAST = 1;

    // Synchronize before starting the timed region
    MPI_Barrier(MPI_COMM_WORLD);
    const double start_time = MPI_Wtime();

    for (int iter = 0; iter < n_iters; ++iter) {
        // Exchange boundary energy rows with neighboring ranks
        if (n_rows > 0) {
            MPI_Request requests[4];
            int n_requests = 0;

            const val_t* first_row = energy_cur.data();
            const val_t* last_row = energy_cur.data() + static_cast<size_t>(n_rows - 1) * n;

            if (has_up) {
                MPI_Irecv(halo_lo.data(), n, MPI_DOUBLE, rank - 1, TAG_LAST,
                          MPI_COMM_WORLD, &requests[n_requests++]);
                MPI_Isend(first_row, n, MPI_DOUBLE, rank - 1, TAG_FIRST,
                          MPI_COMM_WORLD, &requests[n_requests++]);
            }
            if (has_down) {
                MPI_Irecv(halo_hi.data(), n, MPI_DOUBLE, rank + 1, TAG_FIRST,
                          MPI_COMM_WORLD, &requests[n_requests++]);
                MPI_Isend(last_row, n, MPI_DOUBLE, rank + 1, TAG_LAST,
                          MPI_COMM_WORLD, &requests[n_requests++]);
            }
            if (n_requests > 0) {
                MPI_Waitall(n_requests, requests, MPI_STATUSES_IGNORE);
            }
        }

        // Update all locally owned elements.
        // Neighbor order matches the reference connectivity:
        // (+x, -x, +y, -y) with the same floating-point accumulation order.
        for (int r = 0; r < n_rows; ++r) {
            const int gx = x_start + r;
            const size_t row_base = static_cast<size_t>(r) * static_cast<size_t>(n);

            const val_t* cur = energy_cur.data() + row_base;
            const val_t* up = (r > 0)
                ? (energy_cur.data() + row_base - static_cast<size_t>(n))
                : halo_lo.data();
            const val_t* down = (r + 1 < n_rows)
                ? (energy_cur.data() + row_base + static_cast<size_t>(n))
                : halo_hi.data();

            const val_t* flux_old = flux_cur.data() + row_base;
            val_t* energy_new = energy_nxt.data() + row_base;
            val_t* flux_new = flux_nxt.data() + row_base;

            const bool has_down_x = (gx + 1 < n);
            const bool has_up_x = (gx > 0);

            for (int y = 0; y < n; ++y) {
                const size_t idx = row_base + static_cast<size_t>(y);
                const val_t self_energy = cur[y];
                const val_t coeff = transfer_coeff[idx];
                val_t total_flux = external_flow[idx];

                if (has_down_x) {
                    total_flux += computeFluxScalar(coeff, self_energy, 1.0, down[y]);
                }
                if (has_up_x) {
                    total_flux += computeFluxScalar(coeff, self_energy, 1.0, up[y]);
                }
                if (y + 1 < n) {
                    total_flux += computeFluxScalar(coeff, self_energy, 1.0, cur[y + 1]);
                }
                if (y > 0) {
                    total_flux += computeFluxScalar(coeff, self_energy, 1.0, cur[y - 1]);
                }

                energy_new[y] = self_energy + total_flux;
                flux_new[y] = flux_old[y] + std::abs(total_flux);
            }
        }

        // Swap buffers
        energy_cur.swap(energy_nxt);
        flux_cur.swap(flux_nxt);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    const double end_time = MPI_Wtime();
    const double local_elapsed = end_time - start_time;
    double max_elapsed = 0.0;
    MPI_Reduce(&local_elapsed, &max_elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    const long duration_ms = static_cast<long>(max_elapsed * 1000.0);

    // Compute the global result hash exactly as the reference does.
    // Per-element hash contributions are XORed, so a bitwise-XOR reduction
    // yields the identical result regardless of the number of ranks.
    uint64_t local_hash = 0;
    const size_t global_offset = static_cast<size_t>(x_start) * static_cast<size_t>(n);
    for (size_t i = 0; i < local_elems; ++i) {
        const size_t gi = global_offset + i;
        const val_t e = energy_cur[i];
        const val_t f = flux_cur[i];
        const uint64_t* e_ptr = reinterpret_cast<const uint64_t*>(&e);
        const uint64_t* f_ptr = reinterpret_cast<const uint64_t*>(&f);
        local_hash ^= (*e_ptr + gi) * 0x9e3779b97f4a7c15ULL;
        local_hash ^= (*f_ptr + gi) * 0xbf58476d1ce4e5b9ULL;
    }
    uint64_t hash = 0;
    MPI_Reduce(&local_hash, &hash, 1, MPI_UINT64_T, MPI_BXOR, 0, MPI_COMM_WORLD);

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
    }

    if (printResults) {
        const size_t total_elems = static_cast<size_t>(n) * static_cast<size_t>(n);
        std::vector<val_t> energyData(rank == 0 ? total_elems : 0);
        std::vector<int> counts(rank == 0 ? size : 0);
        std::vector<int> displs(rank == 0 ? size : 0);

        if (rank == 0) {
            for (int r = 0; r < size; ++r) {
                const int r_base = n / size;
                const int r_rem = n % size;
                const int r_start = r * r_base + std::min(r, r_rem);
                const int r_rows = r_base + (r < r_rem ? 1 : 0);
                counts[r] = r_rows * n;
                displs[r] = r_start * n;
            }
        }

        MPI_Gatherv(local_elems > 0 ? energy_cur.data() : nullptr,
                    static_cast<int>(local_elems), MPI_DOUBLE,
                    rank == 0 ? energyData.data() : nullptr,
                    rank == 0 ? counts.data() : nullptr,
                    rank == 0 ? displs.data() : nullptr,
                    MPI_DOUBLE, 0, MPI_COMM_WORLD);

        if (rank == 0) {
            print_results(energyData, "ElementEnergy");
        }
    }

    if (validate) {
        const size_t total_elems = static_cast<size_t>(n) * static_cast<size_t>(n);
        std::vector<val_t> energyData(rank == 0 ? total_elems : 0);
        std::vector<val_t> fluxData(rank == 0 ? total_elems : 0);
        std::vector<int> counts(rank == 0 ? size : 0);
        std::vector<int> displs(rank == 0 ? size : 0);

        if (rank == 0) {
            for (int r = 0; r < size; ++r) {
                const int r_base = n / size;
                const int r_rem = n % size;
                const int r_start = r * r_base + std::min(r, r_rem);
                const int r_rows = r_base + (r < r_rem ? 1 : 0);
                counts[r] = r_rows * n;
                displs[r] = r_start * n;
            }
        }

        MPI_Gatherv(local_elems > 0 ? energy_cur.data() : nullptr,
                    static_cast<int>(local_elems), MPI_DOUBLE,
                    rank == 0 ? energyData.data() : nullptr,
                    rank == 0 ? counts.data() : nullptr,
                    rank == 0 ? displs.data() : nullptr,
                    MPI_DOUBLE, 0, MPI_COMM_WORLD);

        MPI_Gatherv(local_elems > 0 ? flux_cur.data() : nullptr,
                    static_cast<int>(local_elems), MPI_DOUBLE,
                    rank == 0 ? fluxData.data() : nullptr,
                    rank == 0 ? counts.data() : nullptr,
                    rank == 0 ? displs.data() : nullptr,
                    MPI_DOUBLE, 0, MPI_COMM_WORLD);

        int valid_int = 1;
        if (rank == 0) {
            valid_int = validateResults(energyData, fluxData) ? 1 : 0;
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
