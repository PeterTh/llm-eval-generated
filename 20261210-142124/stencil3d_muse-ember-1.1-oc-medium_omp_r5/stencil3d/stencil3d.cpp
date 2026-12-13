#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

#include <omp.h>

#include "../common/results_output.hpp"

using Real = double;

// 7-point stencil step executed by all threads of the enclosing team.
// src and dst are distinct (double buffering), so rows can be updated
// in place-free fashion without any synchronization inside the loop.
// Work is partitioned over (z,y) rows: each row is either copied
// verbatim (boundary row) or updated with the stencil (interior row,
// boundary cells in x copied). This fuses the original separate
// boundary-copy pass into the main pass and leaves only one read of
// src / one write of dst per cell.
inline void stencilStep(const Real* __restrict__ src, Real* __restrict__ dst,
                        const size_t nx, const size_t ny, const size_t nz) {
    const std::ptrdiff_t strideY = static_cast<std::ptrdiff_t>(nx);
    const std::ptrdiff_t strideZ = static_cast<std::ptrdiff_t>(nx * ny);
    const std::ptrdiff_t nxLim = static_cast<std::ptrdiff_t>(nx) - 1;

    #pragma omp for collapse(2) schedule(static)
    for (std::ptrdiff_t z = 0; z < static_cast<std::ptrdiff_t>(nz); ++z) {
        for (std::ptrdiff_t y = 0; y < static_cast<std::ptrdiff_t>(ny); ++y) {
            const std::ptrdiff_t rowOff = z * strideZ + y * strideY;
            const Real* __restrict__ sRow = src + rowOff;
            Real* __restrict__ dRow = dst + rowOff;

            if (z == 0 || y == 0 || z == static_cast<std::ptrdiff_t>(nz) - 1 ||
                y == static_cast<std::ptrdiff_t>(ny) - 1) {
                // Whole boundary row: copy verbatim (vectorized by memcpy).
                std::memcpy(dRow, sRow, nx * sizeof(Real));
                continue;
            }

            // x boundary cells of an interior row.
            dRow[0] = sRow[0];
            if (nx > 1) {
                dRow[nx - 1] = sRow[nx - 1];
            }
            if (nx <= 2) {
                continue;
            }

            const Real* __restrict__ sC = sRow;
            const Real* __restrict__ sF = sRow - strideY;
            const Real* __restrict__ sB = sRow + strideY;
            const Real* __restrict__ sBot = sRow - strideZ;
            const Real* __restrict__ sTop = sRow + strideZ;

            #pragma omp simd
            for (std::ptrdiff_t x = 1; x < nxLim; ++x) {
                // Preserve the original summation order and division so
                // results are bit-identical to the serial code.
                const Real center = sC[x];
                const Real left = sC[x - 1];
                const Real right = sC[x + 1];
                const Real front = sF[x];
                const Real back = sB[x];
                const Real bottom = sBot[x];
                const Real top = sTop[x];
                dRow[x] = (center + left + right + front + back + bottom + top) / 7.0;
            }
        }
    }
}

bool validateResult(const std::vector<Real>& grid, [[maybe_unused]] const size_t nx, [[maybe_unused]] const size_t ny, [[maybe_unused]] const size_t nz) {
    if (grid.empty()) {
        printf("Validation failed: empty grid\n");
        return false;
    }

    Real minVal = grid[0];
    Real maxVal = grid[0];
    int bad = 0;

    int numThreads = omp_get_max_threads();
    {
        const size_t byWork = std::max<size_t>(grid.size() / 262144, 1);
        numThreads = static_cast<int>(std::min({static_cast<size_t>(numThreads), byWork, size_t{32}}));
    }

    #pragma omp parallel for num_threads(numThreads) schedule(static) reduction(min:minVal) reduction(max:maxVal) reduction(max:bad)
    for (size_t i = 0; i < grid.size(); ++i) {
        const Real val = grid[i];
        if (std::isnan(val) || std::isinf(val)) {
            bad = 1;
        }
        minVal = std::min(minVal, val);
        maxVal = std::max(maxVal, val);
    }

    if (bad) {
        printf("Validation failed: found NaN or Inf value\n");
        return false;
    }

    printf("Value range: [%.6f, %.6f]\n", minVal, maxVal);

    if (maxVal > 1e6 || minVal < -1e6) {
        printf("Validation failed: values out of expected range\n");
        return false;
    }

    return true;
}

void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -x <num>     Grid size in X dimension (default: 128)\n");
    printf("  -y <num>     Grid size in Y dimension (default: same as X)\n");
    printf("  -z <num>     Grid size in Z dimension (default: same as X)\n");
    printf("  -i <num>     Number of iterations (default: 10)\n");
    printf("  -v           Enable validation\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

int main(int argc, char** argv) {
    size_t nx = 128;
    size_t ny = 0;  // Will be set to nx if not specified
    size_t nz = 0;  // Will be set to nx if not specified
    int iterations = 10;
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

    printf("3D Stencil Benchmark\n");
    printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
    printf("Iterations: %d\n", iterations);
    printf("Validation: %s\n", validate ? "enabled" : "disabled");

    const size_t gridSize = nx * ny * nz;

    // Allocate grids (double buffering). vector allocation does not
    // touch the pages; the parallel initialization below first-touches
    // them with the same static partitioning used for computation, so
    // pages land on the NUMA node of the thread that later updates them.
    std::vector<Real> grid1(gridSize);
    std::vector<Real> grid2(gridSize);

    Real* src = grid1.data();
    Real* dst = grid2.data();

    std::chrono::high_resolution_clock::time_point start;
    std::chrono::high_resolution_clock::time_point end;

    printf("Initializing grid...\n");
    printf("Running stencil computation...\n");

    // Size-aware team size: enough threads to saturate memory bandwidth
    // for large grids, but never so many that launch/barrier overhead or
    // oversubscription dominates small ones. Respects OMP_NUM_THREADS
    // as an upper bound (omp_get_max_threads). At least ~256K cells per
    // thread and at most 32 threads (more threads than that contend on
    // memory bandwidth / barriers for this stencil).
    int numThreads = omp_get_max_threads();
    {
        const size_t byWork = std::max<size_t>(gridSize / 262144, 1);
        const size_t byRows = std::max<size_t>((nz * ny) / 2, 1);
        numThreads = static_cast<int>(std::min(
            {static_cast<size_t>(numThreads), byWork, byRows, size_t{32}}));
        numThreads = std::max(numThreads, 1);
    }

    // One persistent team for initialization + all iterations: avoids
    // fork/join overhead per iteration and keeps thread affinity for
    // NUMA first-touch locality.
    #pragma omp parallel num_threads(numThreads) shared(src, dst, start, end, grid1, grid2, gridSize, nx, ny, nz, iterations)
    {
        #pragma omp for schedule(static)
        for (size_t idx = 0; idx < gridSize; ++idx) {
            grid1[idx] = static_cast<Real>(idx % 19) * 1.0;
        }
        // Implicit barrier at end of omp for: grid fully initialized.

        #pragma omp single
        {
            start = std::chrono::high_resolution_clock::now();
        }
        // Implicit barrier at end of single: timed region starts together.

        for (int iter = 0; iter < iterations; ++iter) {
            stencilStep(src, dst, nx, ny, nz);
            // Implicit barrier at end of omp for inside stencilStep:
            // dst is fully written before it becomes the next src.

            #pragma omp single
            {
                std::swap(src, dst);
            }
            // Implicit barrier at end of single: swap visible to all.
        }

        #pragma omp single
        {
            end = std::chrono::high_resolution_clock::now();
        }
    }

    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    printf("Computation time: %ld ms\n", duration.count());

    // Calculate performance metrics
    const double cellUpdates = (nx >= 2 && ny >= 2 && nz >= 2)
        ? static_cast<double>((nx - 2) * (ny - 2) * (nz - 2)) * iterations
        : 0.0;
    const double secs = duration.count() / 1000.0;
    double mcups = 0.0;
    if (secs > 0.0) {
        mcups = cellUpdates / secs / 1e6;  // Million cell updates per second
    }
    printf("Performance: %.3f MCellUpdates/s\n", mcups);

    // Print results for external validation
    const std::vector<Real>& finalGrid = (iterations % 2 == 0) ? grid1 : grid2;
    if (printResults) {
        print_results(finalGrid, "Grid");
    }

    // Validation
    if (validate) {
        printf("Validating result...\n");
        bool valid = validateResult(finalGrid, nx, ny, nz);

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
