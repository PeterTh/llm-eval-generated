#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include <omp.h>

#include "../common/results_output.hpp"

using Real = double;

// 3D index calculation
inline constexpr size_t idx3(const size_t x, const size_t y, const size_t z, const size_t nx, const size_t ny) noexcept {
    return z * (nx * ny) + y * nx + x;
}

// Compute the stencil for output slices z in [outZ0, outZ1).
// Input slice for global z is at in + (z - inBaseZ) * sliceElems, where
// inBaseZ is the global z of in[0] (0 for a full grid, ez0 for a scratch
// slab); likewise outBaseZ for out.
// Boundary slices/rows/columns are copied from input, exactly as the
// original code did (interior pass + boundary copy pass). Fusing the
// boundary handling into this pass avoids a second full-grid scan.
// The arithmetic expression and its operand order are unchanged, so
// results are bit-identical to the sequential version.
static inline void computeZRange(const Real* __restrict__ in, const size_t inBaseZ,
                                 Real* __restrict__ out, const size_t outBaseZ,
                                 const size_t outZ0, const size_t outZ1,
                                 const size_t nx, const size_t ny, const size_t nz,
                                 const size_t sliceElems) {
    if (nx == 0 || ny == 0 || nz == 0) return;
    for (size_t z = outZ0; z < outZ1; ++z) {
        const Real* __restrict__ inSlice = in + (z - inBaseZ) * sliceElems;
        Real* __restrict__ outSlice = out + (z - outBaseZ) * sliceElems;
        if (z == 0 || z == nz - 1) {
            std::memcpy(outSlice, inSlice, sliceElems * sizeof(Real));
            continue;
        }
        const Real* __restrict__ inPrev = inSlice - sliceElems;
        const Real* __restrict__ inNext = inSlice + sliceElems;
        // y = 0 and y = ny-1 rows are boundary: copy.
        std::memcpy(outSlice, inSlice, nx * sizeof(Real));
        std::memcpy(outSlice + (ny - 1) * nx, inSlice + (ny - 1) * nx, nx * sizeof(Real));
        for (size_t y = 1; y < ny - 1; ++y) {
            const size_t rowOff = y * nx;
            const Real* __restrict__ inRow = inSlice + rowOff;
            Real* __restrict__ outRow = outSlice + rowOff;
            outRow[0] = inRow[0];
            outRow[nx - 1] = inRow[nx - 1];
            const Real* __restrict__ inFront = inPrev + rowOff;
            const Real* __restrict__ inBack = inNext + rowOff;
            const Real* __restrict__ inCurFront = inRow - nx;
            const Real* __restrict__ inCurBack = inRow + nx;
            for (size_t x = 1; x < nx - 1; ++x) {
                const Real center = inRow[x];
                const Real left = inRow[x - 1];
                const Real right = inRow[x + 1];
                const Real front = inCurFront[x];
                const Real back = inCurBack[x];
                const Real bottom = inFront[x];
                const Real top = inBack[x];
                outRow[x] = (center + left + right + front + back + bottom + top) / 7.0;
            }
        }
    }
}

// Balanced contiguous partition of [0, n) over numThreads threads.
static inline void partitionRange(const size_t n, const int tid, const int numThreads,
                                  size_t& start, size_t& end) noexcept {
    const size_t base = (numThreads > 0) ? n / static_cast<size_t>(numThreads) : n;
    const size_t rem = (numThreads > 0) ? n % static_cast<size_t>(numThreads) : 0;
    const size_t t = static_cast<size_t>(tid);
    start = t * base + std::min(t, rem);
    end = start + base + (t < rem ? 1 : 0);
}

void initializeGrid(std::vector<Real>& grid, const size_t nx, const size_t ny, const size_t nz) {
    const size_t sliceElems = nx * ny;
    if (sliceElems == 0 || nz == 0) return;
    // First-touch: use the same partition as the stencil loop so the
    // thread that initializes a slice later computes on it (NUMA-local).
#pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        const int nthr = omp_get_num_threads();
        size_t zStart = 0, zEnd = 0;
        partitionRange(nz, tid, nthr, zStart, zEnd);
        for (size_t z = zStart; z < zEnd; ++z) {
        Real* __restrict__ slice = grid.data() + z * sliceElems;
        const size_t base = z * sliceElems;
        for (size_t y = 0; y < ny; ++y) {
            Real* __restrict__ row = slice + y * nx;
            const size_t rowBase = base + y * nx;
            for (size_t x = 0; x < nx; ++x) {
                row[x] = ((rowBase + x) % 19) * 1.0;
            }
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
#pragma omp parallel for schedule(static) reduction(min:minVal) reduction(max:maxVal) reduction(+:bad)
    for (size_t i = 0; i < grid.size(); ++i) {
        const Real val = grid[i];
        if (std::isnan(val) || std::isinf(val)) bad += 1;
        minVal = std::min(minVal, val);
        maxVal = std::max(maxVal, val);
    }
    if (bad != 0) {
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
    size_t ny = 0;
    size_t nz = 0;
    int iterations = 10;
    bool validate = false;
    bool printResults = false;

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

    const size_t sliceElems = nx * ny;
    const size_t gridSize = sliceElems * nz;

    std::vector<Real> grid1(gridSize);
    std::vector<Real> grid2(gridSize);

    printf("Initializing grid...\n");
    initializeGrid(grid1, nx, ny, nz);

    // ---- Choose z-block height for two-step temporal blocking ----
    // Two logical iterations are fused per block: step 1 (expanded by
    // one halo slice on each side) goes into a per-thread scratch slab
    // that stays in cache, step 2 reads the slab and writes the core
    // slices of the other grid. The intermediate grid never reaches
    // memory, roughly halving memory traffic. The fused pair writes to
    // the grid that is not being read in that pair, and a barrier at
    // the end of each pair separates successive pairs.
    // A trailing odd iteration uses a plain single step.
    // Block height is sized so the scratch slab ((ZB+2) slices) is
    // cache-resident, but large enough to amortise the halo slices.
    size_t blockZ = 8;
    {
        const size_t sliceBytes = sliceElems * sizeof(Real);
        constexpr size_t targetScratchBytes = 2ull * 1024 * 1024;
        if (sliceBytes > 0) {
            size_t zb = targetScratchBytes / sliceBytes; // expanded height
            if (zb > 2) zb -= 2; else zb = 1;
            if (zb < 4) zb = 4;
            if (zb > 16) zb = 16;
            blockZ = zb;
        }
        if (blockZ == 0) blockZ = 1;
        if (nz > 0 && blockZ > nz) blockZ = nz;
    }
    const int pairCount = (iterations > 0) ? iterations / 2 : 0;
    const bool hasTrailing = (iterations > 0) && (iterations % 2 == 1);
    // Temporal fusion only pays off when the grids do not fit in cache
    // (it trades extra halo computation for less memory traffic); for
    // cache-resident grids the plain single step is faster.
    const bool useTemporal = pairCount > 0 && nz >= 3 && nx >= 3 && ny >= 3 &&
                             gridSize * sizeof(Real) > (256ull << 20);

    printf("Running stencil computation...\n");
    auto start = std::chrono::high_resolution_clock::now();

    // One persistent parallel region for the whole time loop: no
    // fork/join per iteration. Parity of the pair number selects the
    // input/output grids (each thread derives the same pointers).
#pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        const int nthr = omp_get_num_threads();
        size_t myZ0 = 0, myZ1 = 0;
        partitionRange(nz, tid, nthr, myZ0, myZ1);

        // Per-thread scratch slab for the intermediate step.
        std::unique_ptr<Real[]> scratch;
        if (useTemporal && myZ1 > myZ0) {
            scratch.reset(new Real[(blockZ + 2) * sliceElems]);
        }
        Real* const g1 = grid1.data();
        Real* const g2 = grid2.data();

        for (int pair = 0; pair < pairCount; ++pair) {
            if (useTemporal) {
                Real* inPtr = (pair % 2 == 0) ? g1 : g2;
                Real* outPtr = (pair % 2 == 0) ? g2 : g1;
                for (size_t z0 = myZ0; z0 < myZ1; z0 += blockZ) {
                    const size_t z1 = std::min(z0 + blockZ, myZ1);
                    const size_t ez0 = (z0 > 0) ? z0 - 1 : 0;
                    const size_t ez1 = std::min(z1 + 1, nz);
                    // Step 1: input -> scratch (expanded range incl. halo).
                    computeZRange(inPtr, 0, scratch.get(), ez0, ez0, ez1, nx, ny, nz, sliceElems);
                    // Step 2: scratch -> output grid (core range).
                    computeZRange(scratch.get(), ez0, outPtr, 0, z0, z1, nx, ny, nz, sliceElems);
                }
            } else {
                // Degenerate sizes: plain single steps (still parallel).
                for (int step = 0; step < 2; ++step) {
                    Real* inPtr = ((pair * 2 + step) % 2 == 0) ? g1 : g2;
                    Real* outPtr = (inPtr == g1) ? g2 : g1;
                    computeZRange(inPtr, 0, outPtr, 0, myZ0, myZ1, nx, ny, nz, sliceElems);
#pragma omp barrier
                }
                continue;
            }
#pragma omp barrier
        }

        if (hasTrailing) {
            Real* inPtr;
            Real* outPtr;
            if (useTemporal) {
                // After pairCount fused pairs the live grid is g2 when
                // pairCount is odd, g1 otherwise.
                inPtr = (pairCount % 2 == 1) ? g2 : g1;
            } else {
                inPtr = ((iterations - 1) % 2 == 0) ? g1 : g2;
            }
            outPtr = (inPtr == g1) ? g2 : g1;
            computeZRange(inPtr, 0, outPtr, 0, myZ0, myZ1, nx, ny, nz, sliceElems);
        }
    }

    auto end = std::chrono::high_resolution_clock::now();
    auto durationMs = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    auto durationUs = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

    printf("Computation time: %ld ms\n", static_cast<long>(durationMs.count()));

    double cellUpdates = 0.0;
    if (nx >= 2 && ny >= 2 && nz >= 2) {
        cellUpdates = (double)((nx-2) * (ny-2) * (nz-2)) * (iterations > 0 ? iterations : 0);
    }
    double secs = durationUs.count() / 1e6;
    double mcups = (secs > 0.0) ? cellUpdates / secs / 1e6 : 0.0;
    printf("Performance: %.3f MCellUpdates/s\n", mcups);

    // Determine which grid holds the result.
    const std::vector<Real>& finalGrid = [&]() -> const std::vector<Real>& {
        if (iterations <= 0) {
            return (iterations % 2 == 0) ? grid1 : grid2;
        }
        bool inGrid1;
        if (useTemporal) {
            bool liveInGrid1 = (pairCount % 2 == 0); // after fused pairs
            if (hasTrailing) liveInGrid1 = !liveInGrid1;
            inGrid1 = liveInGrid1;
        } else {
            inGrid1 = (iterations % 2 == 0);
        }
        return inGrid1 ? grid1 : grid2;
    }();

    if (printResults) {
        print_results(finalGrid, "Grid");
    }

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
