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

namespace {

struct AlignedFree {
    void operator()(Real* p) const noexcept { std::free(p); }
};

using AlignedBuffer = std::unique_ptr<Real, AlignedFree>;

AlignedBuffer allocateAligned(const size_t count) {
    const size_t alignment = 64;
    size_t bytes = count * sizeof(Real);
    bytes = ((bytes + alignment - 1) / alignment) * alignment;
    if (bytes == 0) bytes = alignment;
    void* p = std::aligned_alloc(alignment, bytes);
    if (p == nullptr) {
        p = std::malloc(bytes);
    }
    return AlignedBuffer(static_cast<Real*>(p), AlignedFree{});
}

// Choose z/y tile sizes so a tile's input footprint (including one halo
// plane/row on each side) is roughly 256 KiB, fitting comfortably in L2
// alongside the output tile. Full rows are kept in x for streaming and
// vectorization. Tiles also stay numerous enough for load balance.
void chooseTileSizes(const size_t nx, const size_t ny, const size_t nz,
                     const int numThreads,
                     size_t& blockZ, size_t& blockY) {
    blockZ = 8;
    const size_t nxEff = nx == 0 ? 1 : nx;
    size_t by = 32768 / ((blockZ + 2) * nxEff);  // ~256 KiB of input (8 B/elem)
    if (by == 0) by = 1;
    if (by > 64) by = 64;
    blockY = by;

    const auto tileCount = [&]() -> size_t {
        const size_t tz = (nz + blockZ - 1) / (blockZ == 0 ? 1 : blockZ);
        const size_t ty = (ny + blockY - 1) / (blockY == 0 ? 1 : blockY);
        return tz * ty;
    };
    // Shrink tiles if there would be too few tiles to feed all threads.
    const size_t want = numThreads > 0 ? static_cast<size_t>(numThreads) * 4 : 1;
    while (tileCount() < want && blockY > 1) blockY /= 2;
    while (tileCount() < want && blockZ > 1) blockZ /= 2;
    if (blockY == 0) blockY = 1;
    if (blockZ == 0) blockZ = 1;
}

// Process one iteration over this thread's assigned slab of z-planes,
// in cache-sized z/y tiles. Inputs are read-only during an iteration and
// outputs are disjoint, so tiles need no synchronization.
inline void processSlab(const Real* __restrict__ in,
                        Real* __restrict__ out,
                        const size_t slabZ0, const size_t slabZ1,
                        const size_t nx, const size_t ny, const size_t nz,
                        const size_t blockZ, const size_t blockY) {
    if (slabZ0 >= slabZ1 || nx == 0 || ny == 0 || nz == 0) return;
    const size_t slice = nx * ny;

    for (size_t z0 = slabZ0; z0 < slabZ1; z0 += blockZ) {
        const size_t z1 = std::min(z0 + blockZ, slabZ1);
        for (size_t y0 = 0; y0 < ny; y0 += blockY) {
            const size_t y1 = std::min(y0 + blockY, ny);
            for (size_t z = z0; z < z1; ++z) {
                const Real* __restrict__ inPlane = in + z * slice;
                Real* __restrict__ outPlane = out + z * slice;
                if (z == 0 || z == nz - 1) {
                    // Boundary plane: every cell is a boundary cell.
                    for (size_t y = y0; y < y1; ++y) {
                        const Real* __restrict__ inRow = inPlane + y * nx;
                        Real* __restrict__ outRow = outPlane + y * nx;
                        std::memcpy(outRow, inRow, nx * sizeof(Real));
                    }
                } else {
                    const Real* __restrict__ inPlanePrev = inPlane - slice;
                    const Real* __restrict__ inPlaneNext = inPlane + slice;
                    for (size_t y = y0; y < y1; ++y) {
                        const Real* __restrict__ inRow = inPlane + y * nx;
                        Real* __restrict__ outRow = outPlane + y * nx;
                        if (y == 0 || y == ny - 1) {
                            std::memcpy(outRow, inRow, nx * sizeof(Real));
                            continue;
                        }
                        outRow[0] = inRow[0];
                        if (nx > 1) outRow[nx - 1] = inRow[nx - 1];
                        if (nx <= 2) continue;
                        const Real* __restrict__ rowPrev = inRow - nx;
                        const Real* __restrict__ rowNext = inRow + nx;
                        const Real* __restrict__ planePrevRow = inPlanePrev + y * nx;
                        const Real* __restrict__ planeNextRow = inPlaneNext + y * nx;
#pragma omp simd
                        for (size_t x = 1; x < nx - 1; ++x) {
                            // Same summation order as the original code.
                            outRow[x] = (inRow[x] + inRow[x - 1] + inRow[x + 1] +
                                         rowPrev[x] + rowNext[x] +
                                         planePrevRow[x] + planeNextRow[x]) / 7.0;
                        }
                    }
                }
            }
        }
    }
}

bool validateResultPtr(const Real* __restrict__ grid, const size_t n) {
    if (n == 0) return true;
    // 1. No NaN or Inf values
    for (size_t i = 0; i < n; ++i) {
        if (std::isnan(grid[i]) || std::isinf(grid[i])) {
            printf("Validation failed: found NaN or Inf value\n");
            return false;
        }
    }
    // 2. Values should be reasonable (bounded)
    Real minVal = grid[0];
    Real maxVal = grid[0];
    for (size_t i = 0; i < n; ++i) {
        minVal = std::min(minVal, grid[i]);
        maxVal = std::max(maxVal, grid[i]);
    }
    printf("Value range: [%.6f, %.6f]\n", minVal, maxVal);
    if (maxVal > 1e6 || minVal < -1e6) {
        printf("Validation failed: values out of expected range\n");
        return false;
    }
    return true;
}

}  // namespace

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
    if (iterations < 0) iterations = 0;

    printf("3D Stencil Benchmark\n");
    printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
    printf("Iterations: %d\n", iterations);
    printf("Validation: %s\n", validate ? "enabled" : "disabled");

    const size_t gridSize = nx * ny * nz;

    // Allocate grids (double buffering), uninitialized: the parallel
    // first-touch during initialization places pages on the NUMA node
    // of the thread that will compute on them.
    AlignedBuffer buf1 = allocateAligned(gridSize);
    AlignedBuffer buf2 = allocateAligned(gridSize);
    if ((gridSize > 0 && buf1 == nullptr) || (gridSize > 0 && buf2 == nullptr)) {
        printf("Allocation failed\n");
        return 1;
    }
    Real* cur = buf1.get();
    Real* nxt = buf2.get();

    // Team size: respect an explicit OMP_NUM_THREADS. Otherwise avoid
    // oversubscribing this memory-bandwidth-bound kernel: DRAM bandwidth
    // saturates well before the largest teams do, and very large teams
    // mostly add barrier latency. Also keep at least ~16K cells of work
    // per thread so small grids do not pay synchronization overhead.
    int teamThreads = omp_get_max_threads();
    if (std::getenv("OMP_NUM_THREADS") == nullptr) {
        const size_t workThreads = gridSize / 16384;
        int capped = 32;
        if (workThreads > 0 && workThreads < static_cast<size_t>(capped)) {
            capped = static_cast<int>(workThreads);
        }
        if (capped < 1) capped = 1;
        if (teamThreads > capped) teamThreads = capped;
    }
    if (teamThreads < 1) teamThreads = 1;

    size_t blockZ = 8, blockY = 8;
    chooseTileSizes(nx, ny, nz, teamThreads, blockZ, blockY);

    printf("Initializing grid...\n");
    printf("Running stencil computation...\n");

    std::chrono::high_resolution_clock::time_point startTime;
    std::chrono::high_resolution_clock::time_point endTime;

    // One persistent parallel team for initialization and all iterations.
    // Each thread statically owns a contiguous slab of z-planes (balanced
    // to within one plane), so its working set stays in its private caches
    // across iterations (the output of one iteration is the input of the
    // next, written by the same thread) and pages are NUMA-local.
    // proc_bind(close) keeps threads on distinct cores / near their memory.
#pragma omp parallel num_threads(teamThreads) proc_bind(close) shared(cur, nxt, startTime, endTime)
    {
        const int tid = omp_get_thread_num();
        const int nthr = omp_get_num_threads();
        const size_t base = nthr > 0 ? nz / static_cast<size_t>(nthr) : nz;
        const size_t rem = nthr > 0 ? nz % static_cast<size_t>(nthr) : 0;
        const size_t t = static_cast<size_t>(tid);
        const size_t slabZ0 = t * base + std::min(t, rem);
        const size_t slabZ1 = slabZ0 + base + (t < rem ? 1 : 0);
        const size_t slice = nx * ny;

        // Parallel first-touch initialization of this thread's slab.
        size_t idx = slabZ0 * slice;
        for (size_t z = slabZ0; z < slabZ1; ++z) {
            for (size_t y = 0; y < ny; ++y) {
                for (size_t x = 0; x < nx; ++x) {
                    cur[idx] = static_cast<Real>(idx % 19) * 1.0;
                    ++idx;
                }
            }
        }

#pragma omp barrier
#pragma omp single
        { startTime = std::chrono::high_resolution_clock::now(); }

        for (int iter = 0; iter < iterations; ++iter) {
            processSlab(cur, nxt, slabZ0, slabZ1, nx, ny, nz, blockZ, blockY);
#pragma omp barrier
#pragma omp single
            {
                Real* tmp = cur;
                cur = nxt;
                nxt = tmp;
            }  // implicit barrier: every thread sees the swapped pointers
        }

#pragma omp single
        { endTime = std::chrono::high_resolution_clock::now(); }
    }

    const auto durationMs =
        std::chrono::duration_cast<std::chrono::milliseconds>(endTime - startTime);
    const double elapsedSec =
        std::chrono::duration<double>(endTime - startTime).count();

    printf("Computation time: %ld ms\n", static_cast<long>(durationMs.count()));

    // Calculate performance metrics
    const double interior =
        (nx >= 2 && ny >= 2 && nz >= 2)
            ? static_cast<double>((nx - 2) * (ny - 2) * (nz - 2))
            : 0.0;
    const double cellUpdates = interior * static_cast<double>(iterations);
    const double mcups = elapsedSec > 0.0 ? cellUpdates / elapsedSec / 1e6 : 0.0;
    printf("Performance: %.3f MCellUpdates/s\n", mcups);

    // Print results for external validation
    if (printResults) {
        const std::vector<Real> finalGrid(cur, cur + gridSize);
        print_results(finalGrid, "Grid");
    }

    // Validation
    if (validate) {
        printf("Validating result...\n");
        const bool valid = validateResultPtr(cur, gridSize);
        if (valid) {
            printf("Validation: PASSED\n");
            return 0;
        }
        printf("Validation: FAILED\n");
        return 1;
    }

    return 0;
}
