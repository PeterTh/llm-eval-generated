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

struct MpiDecomp {
    int rank = 0;
    int size = 1;
    size_t nx = 0;
    size_t ny = 0;
    size_t nz = 0;
    size_t plane = 0;
    size_t z0 = 0;
    size_t nz_local = 0;
    size_t z1 = 0;
};

// Exchange z halo planes of a padded local array (2 halo planes: lower at 0, upper at nz_local+1)
void exchangeHalo(std::vector<double>& a, const MpiDecomp& d) {
    if (d.nz_local == 0) return;

    const size_t plane = d.plane;
    const int count = static_cast<int>(plane);
    const bool has_lower = (d.z0 > 0);
    const bool has_upper = (d.z1 < d.nz);

    MPI_Request reqs[4];
    int nreq = 0;

    if (has_lower) {
        MPI_Irecv(a.data(), count, MPI_DOUBLE, d.rank - 1, 0, MPI_COMM_WORLD, &reqs[nreq++]);
    } else {
        std::memcpy(a.data(), a.data() + plane, plane * sizeof(double));
    }

    if (has_upper) {
        MPI_Irecv(a.data() + (d.nz_local + 1) * plane, count, MPI_DOUBLE, d.rank + 1, 1,
                  MPI_COMM_WORLD, &reqs[nreq++]);
    } else {
        std::memcpy(a.data() + (d.nz_local + 1) * plane, a.data() + d.nz_local * plane,
                    plane * sizeof(double));
    }

    if (has_lower) {
        MPI_Isend(a.data() + plane, count, MPI_DOUBLE, d.rank - 1, 1, MPI_COMM_WORLD, &reqs[nreq++]);
    }
    if (has_upper) {
        MPI_Isend(a.data() + d.nz_local * plane, count, MPI_DOUBLE, d.rank + 1, 0, MPI_COMM_WORLD,
                  &reqs[nreq++]);
    }

    if (nreq > 0) {
        MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE);
    }
}

// Compute chemical potential on local slab
void computeChemicalPotential(const std::vector<double>& c, std::vector<double>& mu,
                              const MpiDecomp& d,
                              const double dx, const double dy, const double dz,
                              const double gamma, const double e_AA, const double e_BB, const double e_AB) {
    const size_t nx = d.nx;
    const size_t ny = d.ny;
    const size_t plane = d.plane;
    const double dx2 = dx * dx;
    const double dy2 = dy * dy;
    const double dz2 = dz * dz;

    for (size_t lz = 0; lz < d.nz_local; ++lz) {
        const size_t zbase = (lz + 1) * plane;
        for (size_t y = 0; y < ny; ++y) {
            const size_t yp = (y < ny - 1) ? y + 1 : y;
            const size_t yn = (y > 0) ? y - 1 : 0;
            const size_t row = zbase + y * nx;
            const size_t row_p = zbase + yp * nx;
            const size_t row_n = zbase + yn * nx;
            for (size_t x = 0; x < nx; ++x) {
                const size_t xp = (x < nx - 1) ? x + 1 : x;
                const size_t xn = (x > 0) ? x - 1 : 0;
                const size_t idx = row + x;
                const double cv = c[idx];

                const double cxx = (c[row + xp] + c[row + xn] - 2.0 * cv) / dx2;
                const double cyy = (c[row_p + x] + c[row_n + x] - 2.0 * cv) / dy2;
                const double czz = (c[idx + plane] + c[idx - plane] - 2.0 * cv) / dz2;
                const double lap = cxx + cyy + czz;

                mu[idx] = 4.5 * ((cv + 1.0) * e_AA + (cv - 1.0) * e_BB - 2.0 * cv * e_AB)
                         + 3.0 * cv + cv * cv * cv
                         - gamma * lap;
            }
        }
    }
}

// Cahn-Hilliard update step on local slab
void cahnHilliardUpdate(std::vector<double>& cnew, const std::vector<double>& cold,
                        const std::vector<double>& mu, const MpiDecomp& d,
                        const double D, const double dt, const double dx, const double dy, const double dz) {
    const size_t nx = d.nx;
    const size_t ny = d.ny;
    const size_t plane = d.plane;
    const double dx2 = dx * dx;
    const double dy2 = dy * dy;
    const double dz2 = dz * dz;

    for (size_t lz = 0; lz < d.nz_local; ++lz) {
        const size_t zbase = (lz + 1) * plane;
        for (size_t y = 0; y < ny; ++y) {
            const size_t yp = (y < ny - 1) ? y + 1 : y;
            const size_t yn = (y > 0) ? y - 1 : 0;
            const size_t row = zbase + y * nx;
            const size_t row_p = zbase + yp * nx;
            const size_t row_n = zbase + yn * nx;
            for (size_t x = 0; x < nx; ++x) {
                const size_t xp = (x < nx - 1) ? x + 1 : x;
                const size_t xn = (x > 0) ? x - 1 : 0;
                const size_t idx = row + x;

                const double cxx = (mu[row + xp] + mu[row + xn] - 2.0 * mu[idx]) / dx2;
                const double cyy = (mu[row_p + x] + mu[row_n + x] - 2.0 * mu[idx]) / dy2;
                const double czz = (mu[idx + plane] + mu[idx - plane] - 2.0 * mu[idx]) / dz2;
                const double lap = cxx + cyy + czz;

                cnew[idx] = cold[idx] + dt * D * lap;
            }
        }
    }
}

// Initialize concentration field on local slab
void initializeConcentration(std::vector<double>& c, const MpiDecomp& d) {
    const size_t vol = d.nx * d.ny * d.nz;
    const size_t nx = d.nx;
    const size_t ny = d.ny;
    const size_t plane = d.plane;

    for (size_t lz = 0; lz < d.nz_local; ++lz) {
        const size_t z = d.z0 + lz;
        const size_t zbase = (lz + 1) * plane;
        for (size_t y = 0; y < ny; ++y) {
            for (size_t x = 0; x < nx; ++x) {
                const size_t idx = zbase + y * nx + x;
                const size_t linear_id = z * (nx * ny) + y * nx + x;
                const double pseudo = ((((linear_id + 1) * 1299709) % vol) / static_cast<double>(vol));
                c[idx] = -1.0 + 2.0 * pseudo;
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

    MpiDecomp decomp;
    MPI_Comm_rank(MPI_COMM_WORLD, &decomp.rank);
    MPI_Comm_size(MPI_COMM_WORLD, &decomp.size);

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
            if (decomp.rank == 0) printUsage(argv[0]);
            MPI_Finalize();
            return 0;
        } else {
            if (decomp.rank == 0) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 1;
        }
    }

    if (ny == 0) ny = nx;
    if (nz == 0) nz = nx;

    decomp.nx = nx;
    decomp.ny = ny;
    decomp.nz = nz;
    decomp.plane = nx * ny;

    // Decompose the z dimension into contiguous slabs across MPI ranks
    const size_t base = nz / static_cast<size_t>(decomp.size);
    const size_t rem = nz % static_cast<size_t>(decomp.size);
    const size_t r = static_cast<size_t>(decomp.rank);
    decomp.z0 = r * base + std::min(r, rem);
    decomp.nz_local = base + (r < rem ? 1 : 0);
    decomp.z1 = decomp.z0 + decomp.nz_local;

    if (decomp.rank == 0) {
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

    size_t gridSize = nx * ny * nz;
    size_t paddedSize = (decomp.nz_local + 2) * decomp.plane;

    // Allocate locally padded arrays (one halo plane on each side in z)
    std::vector<double> cold(paddedSize, 0.0);
    std::vector<double> cnew(paddedSize, 0.0);
    std::vector<double> mu(paddedSize, 0.0);

    // Initialize concentration field
    if (decomp.rank == 0) printf("Initializing concentration field...\n");
    initializeConcentration(cold, decomp);

    // Run simulation
    if (decomp.rank == 0) printf("Running Cahn-Hilliard simulation...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    for (int t = 0; t < iterations; ++t) {
        exchangeHalo(cold, decomp);

        // Compute chemical potential
        computeChemicalPotential(cold, mu, decomp, dx, dy, dz,
                                 gamma, e_AA, e_BB, e_AB);

        exchangeHalo(mu, decomp);

        // Update concentration
        cahnHilliardUpdate(cnew, cold, mu, decomp, D, dt, dx, dy, dz);

        // Swap buffers
        std::swap(cold, cnew);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    long local_duration_ms = duration.count();
    long max_duration_ms = 0;
    MPI_Reduce(&local_duration_ms, &max_duration_ms, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

    if (decomp.rank == 0) {
        printf("Computation time: %ld ms\n", max_duration_ms);

        // Calculate performance
        double cellUpdates = (double)gridSize * iterations;
        double mcups = cellUpdates / (max_duration_ms / 1000.0) / 1e6;
        printf("Performance: %.3f MCellUpdates/s\n", mcups);
    }

    // Gather the final concentration field on rank 0 for output/validation
    if (printResults || validate) {
        const size_t localN = decomp.nz_local * decomp.plane;
        std::vector<int> counts(decomp.size);
        std::vector<int> displs(decomp.size);
        for (int p = 0; p < decomp.size; ++p) {
            const size_t pr = static_cast<size_t>(p);
            const size_t pz0 = pr * base + std::min(pr, rem);
            const size_t pnz = base + (pr < rem ? 1 : 0);
            counts[p] = static_cast<int>(pnz * decomp.plane);
            displs[p] = static_cast<int>(pz0 * decomp.plane);
        }

        std::vector<double> global;
        if (decomp.rank == 0) global.resize(gridSize);

        MPI_Gatherv(cold.data() + decomp.plane, static_cast<int>(localN), MPI_DOUBLE,
                    (decomp.rank == 0) ? global.data() : nullptr,
                    counts.data(), displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);

        if (decomp.rank == 0) {
            // Print results for external validation
            if (printResults) {
                print_results(global, "Concentration");
            }

            // Validation
            if (validate) {
                printf("Validating result...\n");
                bool valid = validateResult(global, nx, ny, nz);

                if (valid) {
                    printf("Validation: PASSED\n");
                    MPI_Finalize();
                    return 0;
                } else {
                    printf("Validation: FAILED\n");
                    MPI_Finalize();
                    return 1;
                }
            }
        }
    }

    MPI_Finalize();
    return 0;
}
