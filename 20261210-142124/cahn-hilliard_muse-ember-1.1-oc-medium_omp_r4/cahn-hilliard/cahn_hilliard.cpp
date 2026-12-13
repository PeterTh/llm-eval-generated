#define _GNU_SOURCE 1
#include <algorithm>
#include <chrono>
#include <fstream>
#include <map>
#include <string>
#include <utility>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <omp.h>
#ifdef __linux__
#include <sched.h>
#endif

#include "../common/results_output.hpp"

// 3D index calculation
inline constexpr size_t idx3(const size_t x, const size_t y, const size_t z, const size_t nx, const size_t ny) noexcept {
    return z * (nx * ny) + y * nx + x;
}


#ifdef __linux__
// Best-effort thread placement: order the currently allowed CPUs so that
// physical cores come first (one SMT sibling per core, then the second
// sibling), packed by socket.  Thread i is later pinned to entry i of this
// list.  Returns an empty list (no pinning) if anything is unavailable, in
// which case the runtime's default placement is used unchanged.
inline std::vector<int> orderedAllowedCpus(int& physicalCores) {
    physicalCores = 0;
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) {
        return {};
    }
    std::map<std::pair<int, int>, std::vector<int>> byCore;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, &allowed)) continue;
        int pkg = cpu, core = 0;  // fallback: every CPU is its own "core"
        const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/";
        std::ifstream fPkg(base + "physical_package_id");
        std::ifstream fCore(base + "core_id");
        if (fPkg && fCore && (fPkg >> pkg) && (fCore >> core)) {
            byCore[{pkg, core}].push_back(cpu);
        } else {
            byCore[{cpu, 0}].push_back(cpu);
        }
    }
    physicalCores = static_cast<int>(byCore.size());
    std::vector<int> ordered;
    size_t maxSiblings = 0;
    for (const auto& kv : byCore) maxSiblings = std::max(maxSiblings, kv.second.size());
    for (size_t level = 0; level < maxSiblings; ++level) {
        for (const auto& kv : byCore) {
            if (level < kv.second.size()) ordered.push_back(kv.second[level]);
        }
    }
    return ordered;
}

inline void pinCurrentThread(const std::vector<int>& cpus, const int tid) {
    if (cpus.empty()) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpus[static_cast<size_t>(tid) % cpus.size()], &set);
    sched_setaffinity(0, sizeof(set), &set);  // best effort; ignore failure
}
#endif  // __linux__

// Laplacian from the (already boundary-clamped) neighbour values.
// The arithmetic is identical to the original computeLaplacian().
inline double laplacianFromNeighbours(const double cv,
                                      const double xp, const double xn,
                                      const double yp, const double yn,
                                      const double zp, const double zn,
                                      const double dx2, const double dy2, const double dz2) noexcept {
    const double cxx = (xp + xn - 2.0 * cv) / dx2;
    const double cyy = (yp + yn - 2.0 * cv) / dy2;
    const double czz = (zp + zn - 2.0 * cv) / dz2;
    return cxx + cyy + czz;
}

inline double chemicalPotentialFrom(const double cv, const double lap,
                                    const double gamma, const double e_AA,
                                    const double e_BB, const double e_AB) noexcept {
    return 4.5 * ((cv + 1.0) * e_AA + (cv - 1.0) * e_BB - 2.0 * cv * e_AB)
           + 3.0 * cv + cv * cv * cv - gamma * lap;
}

// Compute chemical potential.
//
// Must be called by every thread of the enclosing parallel team (it contains
// a worksharing `omp for`).  Work is split over collapsed (z,y) rows with a
// static schedule: each thread receives one contiguous slab of the grid, so
//   * the assignment is identical at every call (first-touch NUMA locality
//     established by initializeConcentration() is preserved step after step),
//   * cache-line false sharing is confined to slab boundaries,
//   * load balance is exact for this uniform stencil and needs no atomics.
// Within a row the x=0 / x=nx-1 boundary cells are handled separately, which
// leaves a branch-free interior loop over raw __restrict__ pointers that the
// compiler can vectorize.  The y/z neighbours are clamped by row selection,
// exactly as in the original code.
void computeChemicalPotential(const double* __restrict__ c, double* __restrict__ mu,
                              const size_t nx, const size_t ny, const size_t nz,
                              const double dx, const double dy, const double dz,
                              const double gamma, const double e_AA, const double e_BB, const double e_AB) {
    const double dx2 = dx * dx;
    const double dy2 = dy * dy;
    const double dz2 = dz * dz;
    const size_t slice = nx * ny;

    #pragma omp for collapse(2) schedule(static)
    for (size_t z = 0; z < nz; ++z) {
        for (size_t y = 0; y < ny; ++y) {
            const size_t zp = (z < nz - 1) ? z + 1 : z;
            const size_t zn = (z > 0) ? z - 1 : 0;
            const size_t yp = (y < ny - 1) ? y + 1 : y;
            const size_t yn = (y > 0) ? y - 1 : 0;

            const double* __restrict__ row  = c + z * slice + y * nx;
            const double* __restrict__ rowYp = c + z * slice + yp * nx;
            const double* __restrict__ rowYm = c + z * slice + yn * nx;
            const double* __restrict__ rowZp = c + zp * slice + y * nx;
            const double* __restrict__ rowZm = c + zn * slice + y * nx;
            double* __restrict__ muRow = mu + z * slice + y * nx;

            if (nx == 1) {
                const double cv = row[0];
                const double lap = laplacianFromNeighbours(cv, cv, cv,
                                                           rowYp[0], rowYm[0],
                                                           rowZp[0], rowZm[0],
                                                           dx2, dy2, dz2);
                muRow[0] = chemicalPotentialFrom(cv, lap, gamma, e_AA, e_BB, e_AB);
                continue;
            }

            // x = 0 (xn clamps to x itself)
            {
                const double cv = row[0];
                const double lap = laplacianFromNeighbours(cv, row[1], cv,
                                                           rowYp[0], rowYm[0],
                                                           rowZp[0], rowZm[0],
                                                           dx2, dy2, dz2);
                muRow[0] = chemicalPotentialFrom(cv, lap, gamma, e_AA, e_BB, e_AB);
            }

            // Interior x = 1 .. nx-2: no boundary branches, vectorizable.
            #pragma omp simd
            for (size_t x = 1; x < nx - 1; ++x) {
                const double cv = row[x];
                const double lap = laplacianFromNeighbours(cv, row[x + 1], row[x - 1],
                                                           rowYp[x], rowYm[x],
                                                           rowZp[x], rowZm[x],
                                                           dx2, dy2, dz2);
                muRow[x] = chemicalPotentialFrom(cv, lap, gamma, e_AA, e_BB, e_AB);
            }

            // x = nx-1 (xp clamps to x itself)
            {
                const size_t x = nx - 1;
                const double cv = row[x];
                const double lap = laplacianFromNeighbours(cv, cv, row[x - 1],
                                                           rowYp[x], rowYm[x],
                                                           rowZp[x], rowZm[x],
                                                           dx2, dy2, dz2);
                muRow[x] = chemicalPotentialFrom(cv, lap, gamma, e_AA, e_BB, e_AB);
            }
        }
    }
}

// Cahn-Hilliard update step.  Same calling / partitioning contract as
// computeChemicalPotential().
void cahnHilliardUpdate(double* __restrict__ cnew, const double* __restrict__ cold,
                        const double* __restrict__ mu,
                        const size_t nx, const size_t ny, const size_t nz,
                        const double D, const double dt, const double dx, const double dy, const double dz) {
    const double dx2 = dx * dx;
    const double dy2 = dy * dy;
    const double dz2 = dz * dz;
    const double dtD = dt * D;
    const size_t slice = nx * ny;

    #pragma omp for collapse(2) schedule(static)
    for (size_t z = 0; z < nz; ++z) {
        for (size_t y = 0; y < ny; ++y) {
            const size_t zp = (z < nz - 1) ? z + 1 : z;
            const size_t zn = (z > 0) ? z - 1 : 0;
            const size_t yp = (y < ny - 1) ? y + 1 : y;
            const size_t yn = (y > 0) ? y - 1 : 0;

            const double* __restrict__ row  = mu + z * slice + y * nx;
            const double* __restrict__ rowYp = mu + z * slice + yp * nx;
            const double* __restrict__ rowYm = mu + z * slice + yn * nx;
            const double* __restrict__ rowZp = mu + zp * slice + y * nx;
            const double* __restrict__ rowZm = mu + zn * slice + y * nx;
            const double* __restrict__ coldRow = cold + z * slice + y * nx;
            double* __restrict__ cnewRow = cnew + z * slice + y * nx;

            if (nx == 1) {
                const double cv = row[0];
                const double lap = laplacianFromNeighbours(cv, cv, cv,
                                                           rowYp[0], rowYm[0],
                                                           rowZp[0], rowZm[0],
                                                           dx2, dy2, dz2);
                cnewRow[0] = coldRow[0] + dtD * lap;
                continue;
            }

            // x = 0
            {
                const double cv = row[0];
                const double lap = laplacianFromNeighbours(cv, row[1], cv,
                                                           rowYp[0], rowYm[0],
                                                           rowZp[0], rowZm[0],
                                                           dx2, dy2, dz2);
                cnewRow[0] = coldRow[0] + dtD * lap;
            }

            // Interior x = 1 .. nx-2
            #pragma omp simd
            for (size_t x = 1; x < nx - 1; ++x) {
                const double cv = row[x];
                const double lap = laplacianFromNeighbours(cv, row[x + 1], row[x - 1],
                                                           rowYp[x], rowYm[x],
                                                           rowZp[x], rowZm[x],
                                                           dx2, dy2, dz2);
                cnewRow[x] = coldRow[x] + dtD * lap;
            }

            // x = nx-1
            {
                const size_t x = nx - 1;
                const double cv = row[x];
                const double lap = laplacianFromNeighbours(cv, cv, row[x - 1],
                                                           rowYp[x], rowYm[x],
                                                           rowZp[x], rowZm[x],
                                                           dx2, dy2, dz2);
                cnewRow[x] = coldRow[x] + dtD * lap;
            }
        }
    }
}

// Initialize concentration field.  Runs inside the same parallel team, with
// the same static partitioning as the time-stepping kernels, so every page
// is first-touched by the thread that will own it for the whole run.
void initializeConcentration(double* __restrict__ c, const size_t nx, const size_t ny, const size_t nz) {
    const size_t vol = nx * ny * nz;
    const size_t slice = nx * ny;

    #pragma omp for collapse(2) schedule(static)
    for (size_t z = 0; z < nz; ++z) {
        for (size_t y = 0; y < ny; ++y) {
            double* __restrict__ row = c + z * slice + y * nx;
            for (size_t x = 0; x < nx; ++x) {
                // Generate pseudo-random value in [-1, 1]
                const size_t linear_id = z * slice + y * nx + x;
                const double pseudo = ((((linear_id + 1) * 1299709) % vol) / static_cast<double>(vol));
                row[x] = -1.0 + 2.0 * pseudo;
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

    // Allocate arrays
    std::vector<double> coldVec(gridSize);
    std::vector<double> cnewVec(gridSize);
    std::vector<double> muVec(gridSize);

    // Raw buffers swapped inside the parallel region (swapping the shared
    // pointers under an `omp single` barrier is cheaper than swapping
    // vectors and keeps the per-thread partitioning unchanged).
    double* coldPtr = coldVec.data();
    double* cnewPtr = cnewVec.data();
    double* muPtr = muVec.data();

    // Initialize concentration field
    printf("Initializing concentration field...\n");

    // Run simulation
    printf("Running Cahn-Hilliard simulation...\n");

    using time_point = std::chrono::high_resolution_clock::time_point;
    time_point start{};
    time_point end{};

#ifdef __linux__
    int physicalCores = 0;
    const std::vector<int> cpuOrder = orderedAllowedCpus(physicalCores);
#else
    const int physicalCores = 0;
    const std::vector<int> cpuOrder;
#endif
    // This stencil is memory-bandwidth bound: SMT siblings share the very
    // execution/memory resources it saturates, and the extra barrier
    // participants only add synchronization cost, so never field more
    // threads than physical cores (still respecting any lower limit the
    // caller set via OMP_NUM_THREADS).
    int teamSize = omp_get_max_threads();
    if (physicalCores > 0) teamSize = std::min(teamSize, physicalCores);
    teamSize = std::max(teamSize, 1);

    // One persistent parallel team for initialization and all time steps:
    // avoids a fork/join per kernel per step.  The implicit barrier at the
    // end of each `omp for` separates the chemical-potential pass from the
    // update pass that reads neighbouring mu values, and the barrier of
    // `omp single` separates the buffer swap from the next step.  Every
    // thread therefore always works on the same static slab of each buffer.
    #pragma omp parallel shared(coldPtr, cnewPtr, muPtr, start, end, nx, ny, nz, iterations, dx, dy, dz, dt, D, gamma, e_AA, e_BB, e_AB, cpuOrder, teamSize) proc_bind(close) num_threads(teamSize)
    {
#ifdef __linux__
        pinCurrentThread(cpuOrder, omp_get_thread_num());
#endif
        initializeConcentration(coldPtr, nx, ny, nz);

        #pragma omp single
        start = std::chrono::high_resolution_clock::now();

        for (int t = 0; t < iterations; ++t) {
            // Compute chemical potential
            computeChemicalPotential(coldPtr, muPtr, nx, ny, nz, dx, dy, dz,
                                     gamma, e_AA, e_BB, e_AB);

            // Update concentration
            cahnHilliardUpdate(cnewPtr, coldPtr, muPtr, nx, ny, nz, D, dt, dx, dy, dz);

            // Swap buffers (single thread + implicit barrier)
            #pragma omp single
            std::swap(coldPtr, cnewPtr);
        }

        #pragma omp single
        end = std::chrono::high_resolution_clock::now();
    }

    // If an odd number of swaps left the result in cnewVec's buffer, swap
    // the vectors serially so `coldVec` again holds the current field.
    if (coldPtr != coldVec.data()) {
        std::swap(coldVec, cnewVec);
    }
    std::vector<double>& cold = coldVec;

    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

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
