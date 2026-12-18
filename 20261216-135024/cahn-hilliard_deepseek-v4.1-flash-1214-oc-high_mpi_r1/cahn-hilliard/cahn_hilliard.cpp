#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <mpi.h>

#include "../common/results_output.hpp"

// 3D index calculation
inline constexpr size_t idx3(const size_t x, const size_t y, const size_t z, const size_t nx, const size_t ny) noexcept {
    return z * (nx * ny) + y * nx + x;
}

// Exchange halo layers in z between neighboring MPI ranks.
// The field is stored with one ghost z-layer on each side:
//   pz = 0            : lower ghost layer (global z0 - 1)
//   pz = 1 .. lz      : local interior layers (global z0 .. z0 + lz - 1)
//   pz = lz + 1       : upper ghost layer (global z0 + lz)
// Global boundaries use clamped (duplicate) values.
void exchangeHalos(std::vector<double>& field, const size_t lz, const size_t layer,
                   const int lowerRank, const int upperRank) {
    if (lz == 0) return;

    MPI_Request reqs[4];
    int nreq = 0;

    constexpr int TAG_BOTTOM_TO_LOWER = 10; // send bottom interior to lower's top ghost
    constexpr int TAG_TOP_TO_UPPER = 11;    // send top interior to upper's bottom ghost

    if (lowerRank != MPI_PROC_NULL) {
        // Send our bottom interior layer (pz = 1) to the lower rank's top ghost.
        MPI_Isend(field.data() + layer, static_cast<int>(layer), MPI_DOUBLE,
                  lowerRank, TAG_BOTTOM_TO_LOWER, MPI_COMM_WORLD, &reqs[nreq++]);
        // Receive the lower rank's top interior layer into our bottom ghost (pz = 0).
        MPI_Irecv(field.data(), static_cast<int>(layer), MPI_DOUBLE,
                  lowerRank, TAG_TOP_TO_UPPER, MPI_COMM_WORLD, &reqs[nreq++]);
    } else {
        // Global bottom boundary: clamped condition, ghost equals first interior layer.
        std::memcpy(field.data(), field.data() + layer, layer * sizeof(double));
    }

    if (upperRank != MPI_PROC_NULL) {
        // Send our top interior layer (pz = lz) to the upper rank's bottom ghost.
        MPI_Isend(field.data() + lz * layer, static_cast<int>(layer), MPI_DOUBLE,
                  upperRank, TAG_TOP_TO_UPPER, MPI_COMM_WORLD, &reqs[nreq++]);
        // Receive the upper rank's bottom interior layer into our top ghost (pz = lz + 1).
        MPI_Irecv(field.data() + (lz + 1) * layer, static_cast<int>(layer), MPI_DOUBLE,
                  upperRank, TAG_BOTTOM_TO_LOWER, MPI_COMM_WORLD, &reqs[nreq++]);
    } else {
        // Global top boundary: clamped condition, ghost equals last interior layer.
        std::memcpy(field.data() + (lz + 1) * layer, field.data() + lz * layer,
                    layer * sizeof(double));
    }

    if (nreq > 0) {
        MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE);
    }
}

// Compute chemical potential on the local slab.
void computeChemicalPotential(std::vector<double>& mu, const std::vector<double>& c,
                              const size_t nx, const size_t ny, const size_t lz,
                              const double dx, const double dy, const double dz,
                              const double gamma, const double e_AA, const double e_BB, const double e_AB) {
    const size_t layer = nx * ny;
    const double dx2 = dx * dx;
    const double dy2 = dy * dy;
    const double dz2 = dz * dz;

    for (size_t pz = 1; pz <= lz; ++pz) {
        const double* c0 = c.data() + pz * layer;
        const double* cm = c.data() + (pz - 1) * layer;
        const double* cp = c.data() + (pz + 1) * layer;
        double* m0 = mu.data() + pz * layer;

        for (size_t y = 0; y < ny; ++y) {
            const size_t yn = (y > 0) ? y - 1 : 0;
            const size_t yp = (y < ny - 1) ? y + 1 : y;
            const size_t row = y * nx;
            const size_t row_n = yn * nx;
            const size_t row_p = yp * nx;

            for (size_t x = 0; x < nx; ++x) {
                const size_t xn = (x > 0) ? x - 1 : 0;
                const size_t xp = (x < nx - 1) ? x + 1 : x;
                const size_t i = row + x;
                const double cv = c0[i];

                const double cxx = (c0[row + xp] + c0[row + xn] - 2.0 * cv) / dx2;
                const double cyy = (c0[row_p + x] + c0[row_n + x] - 2.0 * cv) / dy2;
                const double czz = (cp[i] + cm[i] - 2.0 * cv) / dz2;
                const double lap = cxx + cyy + czz;

                m0[i] = 4.5 * ((cv + 1.0) * e_AA + (cv - 1.0) * e_BB - 2.0 * cv * e_AB)
                      + 3.0 * cv + cv * cv * cv
                      - gamma * lap;
            }
        }
    }
}

// Cahn-Hilliard update step on the local slab.
void cahnHilliardUpdate(std::vector<double>& cnew, const std::vector<double>& cold,
                        const std::vector<double>& mu,
                        const size_t nx, const size_t ny, const size_t lz,
                        const double D, const double dt, const double dx, const double dy, const double dz) {
    const size_t layer = nx * ny;
    const double dx2 = dx * dx;
    const double dy2 = dy * dy;
    const double dz2 = dz * dz;

    for (size_t pz = 1; pz <= lz; ++pz) {
        const double* cold0 = cold.data() + pz * layer;
        const double* mu0 = mu.data() + pz * layer;
        const double* mum = mu.data() + (pz - 1) * layer;
        const double* mup = mu.data() + (pz + 1) * layer;
        double* cnew0 = cnew.data() + pz * layer;

        for (size_t y = 0; y < ny; ++y) {
            const size_t yn = (y > 0) ? y - 1 : 0;
            const size_t yp = (y < ny - 1) ? y + 1 : y;
            const size_t row = y * nx;
            const size_t row_n = yn * nx;
            const size_t row_p = yp * nx;

            for (size_t x = 0; x < nx; ++x) {
                const size_t xn = (x > 0) ? x - 1 : 0;
                const size_t xp = (x < nx - 1) ? x + 1 : x;
                const size_t i = row + x;

                const double mxx = (mu0[row + xp] + mu0[row + xn] - 2.0 * mu0[i]) / dx2;
                const double myy = (mu0[row_p + x] + mu0[row_n + x] - 2.0 * mu0[i]) / dy2;
                const double mzz = (mup[i] + mum[i] - 2.0 * mu0[i]) / dz2;
                const double lap = mxx + myy + mzz;

                cnew0[i] = cold0[i] + dt * D * lap;
            }
        }
    }
}

// Initialize concentration field on the local slab.
void initializeConcentration(std::vector<double>& c, const size_t nx, const size_t ny, const size_t nz,
                             const size_t z0, const size_t lz) {
    const size_t layer = nx * ny;
    const size_t vol = nx * ny * nz;

    for (size_t lpz = 0; lpz < lz; ++lpz) {
        const size_t z = z0 + lpz;
        double* c0 = c.data() + (lpz + 1) * layer;
        for (size_t y = 0; y < ny; ++y) {
            for (size_t x = 0; x < nx; ++x) {
                // Generate pseudo-random value in [-1, 1]
                const size_t linear_id = z * (nx * ny) + y * nx + x;
                const double pseudo = ((((linear_id + 1) * 1299709) % vol) / static_cast<double>(vol));
                c0[y * nx + x] = -1.0 + 2.0 * pseudo;
            }
        }
    }
}

bool validateResult(const std::vector<double>& c, [[maybe_unused]] const size_t nx, [[maybe_unused]] const size_t ny, [[maybe_unused]] const size_t nz) {
    // Check for NaN or Inf
    for (const auto& val : c) {
        if (std::isnan(val) || std::isinf(val)) {
            printf("Validation failed: found NaN or Inf value\n");
            return false;
        }
    }

    // Check if values are in reasonable range for concentration field
    // After Cahn-Hilliard evolution, values should typically remain bounded
    double minVal = c[0];
    double maxVal = c[0];
    for (const auto& val : c) {
        minVal = std::min(minVal, val);
        maxVal = std::max(maxVal, val);
    }

    printf("Concentration range: [%.6f, %.6f]\n", minVal, maxVal);

    // Values should generally stay within reasonable bounds
    if (maxVal > 10.0 || minVal < -10.0) {
        printf("Validation failed: values out of expected range\n");
        return false;
    }

    return true;
}

void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -x <num>     Grid size in X dimension (default: 64)\n");
    printf("  -y <num>     Grid size in Y dimension (default: same as X)\n");
    printf("  -z <num>     Grid size in Z dimension (default: same as X)\n");
    printf("  -i <num>     Number of time steps (default: 20)\n");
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

    size_t nx = 64;
    size_t ny = 0;
    size_t nz = 0;
    int iterations = 20;
    bool validate = false;
    bool printResults = false;

    // Parse command line arguments
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-x") == 0 && i + 1 < argc) {
            nx = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-y") == 0 && i + 1 < argc) {
            ny = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-z") == 0 && i + 1 < argc) {
            nz = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-i") == 0 && i + 1 < argc) {
            iterations = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            printResults = true;
        } else if (strcmp(argv[i], "-h") == 0) {
            if (rank == 0) printUsage(argv[0]);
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

    if (ny == 0) ny = nx;
    if (nz == 0) nz = nx;

    // Decompose the grid along z across MPI ranks.
    const size_t base = nz / static_cast<size_t>(size);
    const size_t rem = nz % static_cast<size_t>(size);
    const size_t lz = base + (static_cast<size_t>(rank) < rem ? 1 : 0);
    const size_t z0 = static_cast<size_t>(rank) * base +
                      std::min(static_cast<size_t>(rank), rem);

    // Determine neighboring non-empty ranks.
    const int lowerRank = (rank > 0) ? rank - 1 : MPI_PROC_NULL;
    int upperRank = MPI_PROC_NULL;
    if (rank + 1 < size) {
        const size_t nextCount =
            base + (static_cast<size_t>(rank + 1) < rem ? 1 : 0);
        if (nextCount > 0) upperRank = rank + 1;
    }

    if (rank == 0) {
        printf("Cahn-Hilliard Phase Separation Benchmark\n");
        printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
        printf("Time steps: %d\n", iterations);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // Physical parameters
    const double dx = 1.0;
    const double dy = 1.0;
    const double dz = 1.0;
    const double dt = 0.01;
    const double e_AA = -(2.0 / 9.0);
    const double e_BB = -(2.0 / 9.0);
    const double e_AB = (2.0 / 9.0);
    const double gamma = 0.5;
    const double D = 1.0;

    const size_t gridSize = nx * ny * nz;
    const size_t layer = nx * ny;
    const size_t paddedSize = (lz + 2) * layer;

    // Allocate arrays (with one ghost layer on each z boundary)
    std::vector<double> cold(paddedSize);
    std::vector<double> cnew(paddedSize);
    std::vector<double> mu(paddedSize);

    // Initialize concentration field
    if (rank == 0) printf("Initializing concentration field...\n");
    initializeConcentration(cold, nx, ny, nz, z0, lz);

    // Run simulation
    if (rank == 0) printf("Running Cahn-Hilliard simulation...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    for (int t = 0; t < iterations; ++t) {
        if (lz > 0) {
            // Halo exchange for concentration field
            exchangeHalos(cold, lz, layer, lowerRank, upperRank);

            // Compute chemical potential
            computeChemicalPotential(mu, cold, nx, ny, lz, dx, dy, dz,
                                     gamma, e_AA, e_BB, e_AB);

            // Halo exchange for chemical potential
            exchangeHalos(mu, lz, layer, lowerRank, upperRank);

            // Update concentration
            cahnHilliardUpdate(cnew, cold, mu, nx, ny, lz, D, dt, dx, dy, dz);
        }

        // Swap buffers
        std::swap(cold, cnew);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    long local_ms = duration.count();
    long max_ms = 0;
    MPI_Reduce(&local_ms, &max_ms, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("Computation time: %ld ms\n", max_ms);

        // Calculate performance
        double cellUpdates = (double)gridSize * iterations;
        double mcups = cellUpdates / (max_ms / 1000.0) / 1e6;
        printf("Performance: %.3f MCellUpdates/s\n", mcups);
    }

    // Gather the global concentration field on rank 0 when needed.
    std::vector<double> gathered;
    if (printResults || validate) {
        std::vector<int> counts(size);
        std::vector<int> displs(size);
        for (int r = 0; r < size; ++r) {
            const size_t rCount = base + (static_cast<size_t>(r) < rem ? 1 : 0);
            const size_t rZ0 = static_cast<size_t>(r) * base +
                               std::min(static_cast<size_t>(r), rem);
            counts[r] = static_cast<int>(rCount * layer);
            displs[r] = static_cast<int>(rZ0 * layer);
        }
        if (rank == 0) gathered.resize(gridSize);
        MPI_Gatherv(lz > 0 ? cold.data() + layer : cold.data(),
                    static_cast<int>(lz * layer), MPI_DOUBLE,
                    rank == 0 ? gathered.data() : nullptr,
                    counts.data(), displs.data(), MPI_DOUBLE,
                    0, MPI_COMM_WORLD);
    }

    // Print results for external validation
    if (printResults && rank == 0) {
        print_results(gathered, "Concentration");
    }

    // Validation
    if (validate) {
        int valid = 0;
        if (rank == 0) {
            printf("Validating result...\n");
            valid = validateResult(gathered, nx, ny, nz) ? 1 : 0;
            printf(valid ? "Validation: PASSED\n" : "Validation: FAILED\n");
        }
        MPI_Bcast(&valid, 1, MPI_INT, 0, MPI_COMM_WORLD);
        MPI_Finalize();
        return valid ? 0 : 1;
    }

    MPI_Finalize();
    return 0;
}
