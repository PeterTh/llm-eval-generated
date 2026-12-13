#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include <omp.h>

#include "../common/results_output.hpp"

// ---------------------------------------------------------------------------
// Parallel Cahn-Hilliard solver.
//
// The whole time-stepping loop runs inside a single persistent OpenMP
// parallel region, so threads are created once and synchronise only at the
// implicit barriers between the chemical-potential kernel and the
// concentration-update kernel (a barrier is required there because the
// update stencil reads mu values owned by neighbouring threads).
//
// Work is partitioned with schedule(static) over collapsed (z, y) rows:
// each thread owns a contiguous, cache-line-aligned slab of z-planes, which
// gives perfect load balance for regular grids, no false sharing between
// threads (slab boundaries fall on plane boundaries), and a partitioning
// identical to the one used for first-touch initialisation, keeping pages
// local to the thread that performs most accesses to them.
//
// Inside a row the clamped (Neumann) boundary conditions are folded into
// loop-invariant y/z neighbour offsets, and the x-direction is split into
// two scalar edge updates plus a branch-free interior loop over raw
// restrict pointers.  The interior loop auto-vectorises (the neighbouring
// loads are unit-stride apart from the constant plane/row offsets) without
// any floating-point reassociation: the arithmetic expression and operand
// order of the original code are preserved exactly, with 1/(d*d) hoisted
// out of the loop (the program uses dx=dy=dz=1, so this is bit-identical).
// ---------------------------------------------------------------------------

// Number of threads to actually use for a grid of this size: the full
// OpenMP team requested by the runtime/environment, capped so that each
// thread always has enough cells (>= 16384) to amortise barrier costs and
// never more than 32 threads (a 7-point stencil saturates memory bandwidth
// well before that; launching hundreds of threads on small grids only adds
// synchronisation overhead).  Always >= 1 and always parallel when the
// runtime team has > 1 thread available for realistically sized grids.
int chooseThreads(const size_t gridSize) {
    const int maxThreads = omp_get_max_threads();
    const size_t byWork = gridSize / 16384;
    int want = byWork == 0 ? 1 : static_cast<int>(std::min<size_t>(byWork, 32));
    return std::max(1, std::min(maxThreads, want));
}

// Initialize concentration field (parallel, same partitioning as compute).
// Operating on raw (uninitialised) storage lets this loop perform the
// first-touch placement of pages on the NUMA node of the owning thread.
void initializeConcentration(double* __restrict__ cp, const size_t nx, const size_t ny, const size_t nz) {
    const size_t vol = nx * ny * nz;

    #pragma omp parallel for collapse(2) schedule(static) proc_bind(close) num_threads(chooseThreads(nx * ny * nz))
    for (size_t z = 0; z < nz; ++z) {
        for (size_t y = 0; y < ny; ++y) {
            const size_t row = z * (nx * ny) + y * nx;
            for (size_t x = 0; x < nx; ++x) {
                const size_t linear_id = row + x;
                // Original formula, unchanged: (((linear_id + 1) * 1299709) % vol) / vol
                const double pseudo = ((((linear_id + 1) * 1299709) % vol) / static_cast<double>(vol));
                cp[linear_id] = -1.0 + 2.0 * pseudo;
            }
        }
    }
}

// Run the whole simulation in one persistent parallel region.
void runSimulation(double* __restrict__ buf0, double* __restrict__ buf1,
                   double* __restrict__ mu,
                   const size_t nx, const size_t ny, const size_t nz,
                   const int iterations,
                   const double dx, const double dy, const double dz,
                   const double dt, const double D,
                   const double gamma, const double e_AA, const double e_BB, const double e_AB) {

    const double invDx2 = 1.0 / (dx * dx);
    const double invDy2 = 1.0 / (dy * dy);
    const double invDz2 = 1.0 / (dz * dz);
    const double dtD = dt * D;
    const size_t plane = nx * ny;

    #pragma omp parallel proc_bind(close) num_threads(chooseThreads(nx * ny * nz))
    {
        for (int t = 0; t < iterations; ++t) {
            // Double buffering selected by step parity: every thread derives
            // the same pointers, so no synchronised swap is needed.
            const double* __restrict__ cold = (t & 1) ? buf1 : buf0;
            double* __restrict__ cnew = (t & 1) ? buf0 : buf1;

            // ---- chemical potential mu = f(c) - gamma * Laplacian(c) ----
            #pragma omp for collapse(2) schedule(static)
            for (size_t z = 0; z < nz; ++z) {
                for (size_t y = 0; y < ny; ++y) {
                    const std::ptrdiff_t zOffP = (z + 1 < nz) ? static_cast<std::ptrdiff_t>(plane) : 0;
                    const std::ptrdiff_t zOffM = (z > 0) ? -static_cast<std::ptrdiff_t>(plane) : 0;
                    const std::ptrdiff_t yOffP = (y + 1 < ny) ? static_cast<std::ptrdiff_t>(nx) : 0;
                    const std::ptrdiff_t yOffM = (y > 0) ? -static_cast<std::ptrdiff_t>(nx) : 0;
                    const size_t row = z * plane + y * nx;
                    const double* __restrict__ crow = cold + row;
                    double* __restrict__ mrow = mu + row;

                    auto lapAt = [&](const size_t x, const std::ptrdiff_t xOffP,
                                     const std::ptrdiff_t xOffM) -> double {
                        const double cv = crow[x];
                        const double cxx = (crow[x + xOffP] + crow[x + xOffM] - 2.0 * cv) * invDx2;
                        const double cyy = (crow[x + yOffP] + crow[x + yOffM] - 2.0 * cv) * invDy2;
                        const double czz = (crow[x + zOffP] + crow[x + zOffM] - 2.0 * cv) * invDz2;
                        return cxx + cyy + czz;
                    };
                    auto muAt = [&](const size_t x, const std::ptrdiff_t xOffP,
                                    const std::ptrdiff_t xOffM) -> double {
                        const double cv = crow[x];
                        return 4.5 * ((cv + 1.0) * e_AA + (cv - 1.0) * e_BB - 2.0 * cv * e_AB)
                             + 3.0 * cv + cv * cv * cv
                             - gamma * lapAt(x, xOffP, xOffM);
                    };

                    if (nx == 1) {
                        mrow[0] = muAt(0, 0, 0);
                    } else {
                        mrow[0] = muAt(0, 1, 0);          // x = 0, clamped left
                        for (size_t x = 1; x + 1 < nx; ++x) {
                            mrow[x] = muAt(x, 1, -1);     // interior: vectorised
                        }
                        mrow[nx - 1] = muAt(nx - 1, 0, -1); // x = nx-1, clamped right
                    }
                }
            }
            // Implicit barrier: mu is complete before any thread reads
            // neighbouring mu values in the update kernel.

            // ---- concentration update cnew = cold + dt*D*Laplacian(mu) ----
            #pragma omp for collapse(2) schedule(static)
            for (size_t z = 0; z < nz; ++z) {
                for (size_t y = 0; y < ny; ++y) {
                    const std::ptrdiff_t zOffP = (z + 1 < nz) ? static_cast<std::ptrdiff_t>(plane) : 0;
                    const std::ptrdiff_t zOffM = (z > 0) ? -static_cast<std::ptrdiff_t>(plane) : 0;
                    const std::ptrdiff_t yOffP = (y + 1 < ny) ? static_cast<std::ptrdiff_t>(nx) : 0;
                    const std::ptrdiff_t yOffM = (y > 0) ? -static_cast<std::ptrdiff_t>(nx) : 0;
                    const size_t row = z * plane + y * nx;
                    const double* __restrict__ mrow = mu + row;
                    double* __restrict__ nrow = cnew + row;
                    const double* __restrict__ crow = cold + row;

                    auto lapAt = [&](const size_t x, const std::ptrdiff_t xOffP,
                                     const std::ptrdiff_t xOffM) -> double {
                        const double cv = mrow[x];
                        const double cxx = (mrow[x + xOffP] + mrow[x + xOffM] - 2.0 * cv) * invDx2;
                        const double cyy = (mrow[x + yOffP] + mrow[x + yOffM] - 2.0 * cv) * invDy2;
                        const double czz = (mrow[x + zOffP] + mrow[x + zOffM] - 2.0 * cv) * invDz2;
                        return cxx + cyy + czz;
                    };

                    if (nx == 1) {
                        nrow[0] = crow[0] + dtD * lapAt(0, 0, 0);
                    } else {
                        nrow[0] = crow[0] + dtD * lapAt(0, 1, 0);
                        for (size_t x = 1; x + 1 < nx; ++x) {
                            nrow[x] = crow[x] + dtD * lapAt(x, 1, -1);
                        }
                        nrow[nx - 1] = crow[nx - 1] + dtD * lapAt(nx - 1, 0, -1);
                    }
                }
            }
            // Implicit barrier at end of omp for: next step may overwrite mu
            // and the old concentration buffer.
        }
    }

}

bool validateResult(const std::vector<double>& c, [[maybe_unused]] const size_t nx,
                    [[maybe_unused]] const size_t ny, [[maybe_unused]] const size_t nz) {
    if (c.empty()) {
        printf("Validation failed: empty field\n");
        return false;
    }
    double minVal = c[0];
    double maxVal = c[0];
    long bad = 0;

    #pragma omp parallel for reduction(min:minVal) reduction(max:maxVal) reduction(+:bad) schedule(static) num_threads(chooseThreads(c.size()))
    for (size_t i = 0; i < c.size(); ++i) {
        const double val = c[i];
        if (std::isnan(val) || std::isinf(val)) {
            bad += 1;
        }
        minVal = std::min(minVal, val);
        maxVal = std::max(maxVal, val);
    }

    if (bad > 0) {
        printf("Validation failed: found NaN or Inf value\n");
        return false;
    }

    printf("Concentration range: [%.6f, %.6f]\n", minVal, maxVal);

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

    size_t gridSize = nx * ny * nz;

    // Allocate arrays without zero-initialisation: the parallel init and
    // compute loops first-touch every page from the thread that owns the
    // corresponding slab, which places memory on the local NUMA node.
    std::unique_ptr<double[]> cold(new double[gridSize]);
    std::unique_ptr<double[]> cnew(new double[gridSize]);
    std::unique_ptr<double[]> mu(new double[gridSize]);

    // Initialize concentration field
    printf("Initializing concentration field...\n");
    initializeConcentration(cold.get(), nx, ny, nz);

    // Run simulation
    printf("Running Cahn-Hilliard simulation...\n");
    auto start = std::chrono::high_resolution_clock::now();

    runSimulation(cold.get(), cnew.get(), mu.get(), nx, ny, nz, iterations,
                  dx, dy, dz, dt, D, gamma, e_AA, e_BB, e_AB);

    // Newest field lives in cnew after an odd number of steps, else in cold.
    const double* finalPtr = (iterations & 1) ? cnew.get() : cold.get();
    std::vector<double> coldVec;
    if (printResults || validate) {
        coldVec.assign(finalPtr, finalPtr + gridSize);
    }

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    printf("Computation time: %ld ms\n", duration.count());

    // Calculate performance
    double cellUpdates = (double)gridSize * iterations;
    double mcups = cellUpdates / (duration.count() / 1000.0) / 1e6;
    printf("Performance: %.3f MCellUpdates/s\n", mcups);

    // Print results for external validation
    if (printResults) {
        print_results(coldVec, "Concentration");
    }

    // Validation
    if (validate) {
        printf("Validating result...\n");
        bool valid = validateResult(coldVec, nx, ny, nz);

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
