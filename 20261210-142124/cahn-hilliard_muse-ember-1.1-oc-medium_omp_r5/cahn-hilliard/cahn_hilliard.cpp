#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <omp.h>

#include "../common/results_output.hpp"

// 3D index calculation
inline constexpr size_t idx3(const size_t x, const size_t y, const size_t z, const size_t nx, const size_t ny) noexcept {
    return z * (nx * ny) + y * nx + x;
}

// Number of threads for the row-parallel decomposition. Respects the
// OpenMP thread limit (OMP_NUM_THREADS / available cores), but adaptively
// avoids oversubscription: at least ~4096 cells of work per thread (below
// that, barrier cost dominates gains), never more threads than rows in
// the collapsed (z,y) iteration space, and at most 64 threads (a
// memory-bound 7-point stencil saturates DRAM bandwidth well before
// that; spawning hundreds of threads for a small grid is counterproductive).
inline int teamSizeForWork(const size_t cells, const size_t rows) {
    const size_t maxThreads = static_cast<size_t>(omp_get_max_threads());
    if (maxThreads <= 1 || cells == 0 || rows == 0) return 1;
    const size_t byWork = (cells + 4095) / 4096;
    size_t team = std::min(maxThreads, std::min(rows, byWork));
    team = std::min<size_t>(team, 64);
    return static_cast<int>(std::max<size_t>(team, 1));
}

// Process one (y,z) row of the chemical-potential kernel.
// Neighbour offsets are clamped at the boundaries exactly as in the
// original computeLaplacian, but hoisted out of the x loop: interior
// points use direct +/-1, +/-nx, +/-nx*ny offsets with no branches,
// no index multiplications and no divisions.
inline void processMuRow(const double* __restrict__ c, double* __restrict__ mu,
                         const size_t y, const size_t z,
                         const size_t nx, const size_t ny, const size_t nz,
                         const double invDx2, const double invDy2, const double invDz2,
                         const double gamma, const double e_AA, const double e_BB, const double e_AB) {
    const size_t plane = nx * ny;
    const ptrdiff_t yOffP = (y + 1 < ny) ? static_cast<ptrdiff_t>(nx) : 0;
    const ptrdiff_t yOffM = (y > 0) ? -static_cast<ptrdiff_t>(nx) : 0;
    const ptrdiff_t zOffP = (z + 1 < nz) ? static_cast<ptrdiff_t>(plane) : 0;
    const ptrdiff_t zOffM = (z > 0) ? -static_cast<ptrdiff_t>(plane) : 0;

    const size_t base = idx3(0, y, z, nx, ny);
    const double* __restrict__ row = c + base;
    double* __restrict__ muRow = mu + base;

    const auto pointValue = [&](const double cv, const double xm, const double xp,
                                const double ym, const double yp,
                                const double zm, const double zp) -> double {
        const double lap = (xm + xp - 2.0 * cv) * invDx2
                         + (ym + yp - 2.0 * cv) * invDy2
                         + (zm + zp - 2.0 * cv) * invDz2;
        return 4.5 * ((cv + 1.0) * e_AA + (cv - 1.0) * e_BB - 2.0 * cv * e_AB)
             + 3.0 * cv + cv * cv * cv
             - gamma * lap;
    };

    // x = 0 (left neighbour clamped to itself)
    {
        const double cv = row[0];
        const double xp = (nx > 1) ? row[1] : cv;
        muRow[0] = pointValue(cv, cv, xp,
                              row[yOffM], row[yOffP], row[zOffM], row[zOffP]);
    }
    // Interior x = 1 .. nx-2
    for (size_t x = 1; x + 1 < nx; ++x) {
        muRow[x] = pointValue(row[x], row[x - 1], row[x + 1],
                              row[x + yOffM], row[x + yOffP],
                              row[x + zOffM], row[x + zOffP]);
    }
    // x = nx-1 (right neighbour clamped to itself)
    if (nx > 1) {
        const size_t x = nx - 1;
        const double cv = row[x];
        muRow[x] = pointValue(cv, row[x - 1], cv,
                              row[x + yOffM], row[x + yOffP],
                              row[x + zOffM], row[x + zOffP]);
    }
}

// Process one (y,z) row of the Cahn-Hilliard update kernel.
inline void processUpdateRow(const double* __restrict__ cold, const double* __restrict__ mu,
                             double* __restrict__ cnew,
                             const size_t y, const size_t z,
                             const size_t nx, const size_t ny, const size_t nz,
                             const double dtD,
                             const double invDx2, const double invDy2, const double invDz2) {
    const size_t plane = nx * ny;
    const ptrdiff_t yOffP = (y + 1 < ny) ? static_cast<ptrdiff_t>(nx) : 0;
    const ptrdiff_t yOffM = (y > 0) ? -static_cast<ptrdiff_t>(nx) : 0;
    const ptrdiff_t zOffP = (z + 1 < nz) ? static_cast<ptrdiff_t>(plane) : 0;
    const ptrdiff_t zOffM = (z > 0) ? -static_cast<ptrdiff_t>(plane) : 0;

    const size_t base = idx3(0, y, z, nx, ny);
    const double* __restrict__ coldRow = cold + base;
    const double* __restrict__ muRow = mu + base;
    double* __restrict__ cnewRow = cnew + base;

    const auto pointValue = [&](const double cv, const double xm, const double xp,
                                const double ym, const double yp,
                                const double zm, const double zp) -> double {
        const double lap = (xm + xp - 2.0 * cv) * invDx2
                         + (ym + yp - 2.0 * cv) * invDy2
                         + (zm + zp - 2.0 * cv) * invDz2;
        return lap;
    };

    // x = 0
    {
        const double cv = muRow[0];
        const double xp = (nx > 1) ? muRow[1] : cv;
        cnewRow[0] = coldRow[0] + dtD * pointValue(cv, cv, xp,
                                                   muRow[yOffM], muRow[yOffP],
                                                   muRow[zOffM], muRow[zOffP]);
    }
    // Interior x = 1 .. nx-2
    for (size_t x = 1; x + 1 < nx; ++x) {
        const double cv = muRow[x];
        cnewRow[x] = coldRow[x] + dtD * pointValue(cv, muRow[x - 1], muRow[x + 1],
                                                   muRow[x + yOffM], muRow[x + yOffP],
                                                   muRow[x + zOffM], muRow[x + zOffP]);
    }
    // x = nx-1
    if (nx > 1) {
        const size_t x = nx - 1;
        const double cv = muRow[x];
        cnewRow[x] = coldRow[x] + dtD * pointValue(cv, muRow[x - 1], cv,
                                                   muRow[x + yOffM], muRow[x + yOffP],
                                                   muRow[x + zOffM], muRow[x + zOffP]);
    }
}

// Compute chemical potential. Must be called by all threads of the
// enclosing parallel team (worksharing construct, implicit barrier).
void computeChemicalPotential(const double* __restrict__ c, double* __restrict__ mu,
                              const size_t nx, const size_t ny, const size_t nz,
                              const double invDx2, const double invDy2, const double invDz2,
                              const double gamma, const double e_AA, const double e_BB, const double e_AB) {
#pragma omp for collapse(2) schedule(static)
    for (size_t z = 0; z < nz; ++z) {
        for (size_t y = 0; y < ny; ++y) {
            processMuRow(c, mu, y, z, nx, ny, nz,
                         invDx2, invDy2, invDz2, gamma, e_AA, e_BB, e_AB);
        }
    }
}

// Cahn-Hilliard update step. Must be called by all threads of the
// enclosing parallel team (worksharing construct, implicit barrier).
void cahnHilliardUpdate(double* __restrict__ cnew, const double* __restrict__ cold,
                        const double* __restrict__ mu,
                        const size_t nx, const size_t ny, const size_t nz,
                        const double dtD,
                        const double invDx2, const double invDy2, const double invDz2) {
#pragma omp for collapse(2) schedule(static)
    for (size_t z = 0; z < nz; ++z) {
        for (size_t y = 0; y < ny; ++y) {
            processUpdateRow(cold, mu, cnew, y, z, nx, ny, nz,
                             dtD, invDx2, invDy2, invDz2);
        }
    }
}

// Initialize concentration field
void initializeConcentration(std::vector<double>& c, const size_t nx, const size_t ny, const size_t nz) {
    const size_t vol = nx * ny * nz;
    double* __restrict__ data = c.data();

    // Same static collapsed schedule as the time-stepping kernels, so
    // first-touch page placement matches the owning compute threads.
#pragma omp parallel for collapse(2) schedule(static) \
        num_threads(teamSizeForWork(vol, nz * ny))
    for (size_t z = 0; z < nz; ++z) {
        for (size_t y = 0; y < ny; ++y) {
            const size_t base = z * (nx * ny) + y * nx;
            for (size_t x = 0; x < nx; ++x) {
                const size_t linear_id = base + x;
                const double pseudo = ((((linear_id + 1) * 1299709) % vol) / static_cast<double>(vol));
                data[linear_id] = -1.0 + 2.0 * pseudo;
            }
        }
    }
}

bool validateResult(const std::vector<double>& c, [[maybe_unused]] const size_t nx, [[maybe_unused]] const size_t ny, [[maybe_unused]] const size_t nz) {
    if (c.empty()) {
        printf("Validation failed: empty field\n");
        return false;
    }
    const size_t n = c.size();
    const double* __restrict__ data = c.data();

    // Check for NaN or Inf
    bool foundBad = false;
#pragma omp parallel for reduction(||:foundBad) schedule(static) \
        num_threads(teamSizeForWork(n, nz * ny))
    for (size_t i = 0; i < n; ++i) {
        if (std::isnan(data[i]) || std::isinf(data[i])) {
            foundBad = true;
        }
    }
    if (foundBad) {
        printf("Validation failed: found NaN or Inf value\n");
        return false;
    }

    double minVal = c[0];
    double maxVal = c[0];
#pragma omp parallel for reduction(min:minVal) reduction(max:maxVal) schedule(static) \
        num_threads(teamSizeForWork(n, nz * ny))
    for (size_t i = 0; i < n; ++i) {
        minVal = std::min(minVal, data[i]);
        maxVal = std::max(maxVal, data[i]);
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
            printUsage(argv[0]);
            return 0;
        } else {
            printf("Unknown option: %s\n", argv[i]);
            printUsage(argv[0]);
            return 1;
        }
    }

    if (ny == 0) ny = nx;
    if (nz == 0) nz = nx;

    printf("Cahn-Hilliard Phase Separation Benchmark\n");
    printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
    printf("Time steps: %d\n", iterations);
    printf("Validation: %s\n", validate ? "enabled" : "disabled");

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

    // Hoisted stencil coefficients (reciprocals replace per-cell divisions;
    // with dx=dy=dz=1 these multiplications are exact).
    const double invDx2 = 1.0 / (dx * dx);
    const double invDy2 = 1.0 / (dy * dy);
    const double invDz2 = 1.0 / (dz * dz);
    const double dtD = dt * D;

    size_t gridSize = nx * ny * nz;

    // Allocate arrays
    std::vector<double> cold(gridSize);
    std::vector<double> cnew(gridSize);
    std::vector<double> mu(gridSize);

    // Initialize concentration field
    printf("Initializing concentration field...\n");
    initializeConcentration(cold, nx, ny, nz);

    // Run simulation. A single persistent thread team executes all time
    // steps: the implicit barrier at the end of each `omp for` makes the
    // full mu field available to the update kernel, and the implicit
    // barrier of the `single` construct makes the buffer swap visible
    // to all threads before the next step. No fork/join per kernel.
    printf("Running Cahn-Hilliard simulation...\n");
    double* coldPtr = cold.data();
    double* cnewPtr = cnew.data();
    double* muPtr = mu.data();

    auto start = std::chrono::high_resolution_clock::now();

#pragma omp parallel num_threads(teamSizeForWork(gridSize, nz * ny))
    {
        for (int t = 0; t < iterations; ++t) {
            computeChemicalPotential(coldPtr, muPtr, nx, ny, nz,
                                     invDx2, invDy2, invDz2,
                                     gamma, e_AA, e_BB, e_AB);

            cahnHilliardUpdate(cnewPtr, coldPtr, muPtr, nx, ny, nz, dtD,
                               invDx2, invDy2, invDz2);

            // Swap buffers (single thread; barrier synchronizes the swap)
#pragma omp single
            {
                double* tmp = coldPtr;
                coldPtr = cnewPtr;
                cnewPtr = tmp;
            }
        }
    }

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    // After an even number of steps the result is back in `cold`;
    // after an odd number it is in the swapped buffer. Ensure `cold`
    // (the vector) holds the final field as the original code did
    // via std::swap of the vectors.
    if (coldPtr != cold.data()) {
        std::swap(cold, cnew);
    }

    printf("Computation time: %ld ms\n", duration.count());

    // Calculate performance
    double cellUpdates = (double)gridSize * iterations;
    double mcups = cellUpdates / (duration.count() / 1000.0) / 1e6;
    printf("Performance: %.3f MCellUpdates/s\n", mcups);

    // Print results for external validation
    if (printResults) {
        print_results(cold, "Concentration");
    }

    // Validation
    if (validate) {
        printf("Validating result...\n");
        bool valid = validateResult(cold, nx, ny, nz);

        if (valid) {
            printf("Validation: PASSED\n");
            return 0;
        } else {
            printf("Validation: FAILED\n");
            return 1;
        }
    }

    return 0;
}
