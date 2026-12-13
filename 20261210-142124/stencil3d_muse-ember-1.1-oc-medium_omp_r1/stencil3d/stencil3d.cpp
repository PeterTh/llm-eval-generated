#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <fstream>
#include <sched.h>
#include <string>
#endif

#include <omp.h>

#include "../common/results_output.hpp"

using Real = double;

// 3D index calculation
inline constexpr size_t idx3(const size_t x, const size_t y, const size_t z, const size_t nx, const size_t ny) noexcept {
    return z * (nx * ny) + y * nx + x;
}

// Allocate the grid without touching its pages. Pages are first faulted by
// the OpenMP threads in initializeGrid(), which uses the same static
// partitioning as the stencil loop, so each thread first-touches (and
// hence NUMA-locally owns) the slab it will later compute on. A serial
// std::vector<Real>(n) zero-initialisation would fault every page on the
// main thread's NUMA node and cap multi-socket bandwidth.
inline Real* allocateGrid(const size_t n) {
    const size_t alignment = 64;
    size_t bytes = n * sizeof(Real);
    bytes = ((bytes + alignment - 1) / alignment) * alignment;
    if (bytes == 0) {
        bytes = alignment;
    }
    void* ptr = nullptr;
    if (posix_memalign(&ptr, alignment, bytes) != 0) {
        return nullptr;
    }
    return static_cast<Real*>(ptr);
}

// --- Thread placement (Linux) -------------------------------------------------
// libgomp parses OMP_PROC_BIND/OMP_PLACES before main() runs, so setenv()
// there is ineffective. Instead, pin each thread explicitly to a CPU taken
// from the allowed affinity set, spread across packages/NUMA nodes and
// physical cores before SMT siblings. Pinning is essential here: with
// unbound threads a thread may first-touch a page on one NUMA node during
// initialisation and compute on it from another node in the stencil loop,
// which can halve attainable bandwidth. Only CPUs in the caller's affinity
// mask are used, and placement is skipped entirely when the user has
// configured libgomp placement (OMP_PROC_BIND / OMP_PLACES) themselves.
#if defined(__linux__)
namespace placement {
cpu_set_t g_origMask{};
bool g_hasOrigMask = false;
size_t g_coreCount = 0;

inline bool readIntFile(const std::string& path, int& value) {
    std::ifstream in(path);
    return static_cast<bool>(in >> value);
}

// Allowed CPUs ordered as: one per physical core (by package, then core),
// followed by SMT siblings in the same order.
inline std::vector<int> computeSpreadOrder() {
    std::vector<int> order;
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (sched_getaffinity(0, sizeof(mask), &mask) != 0) {
        return order;
    }
    g_origMask = mask;
    g_hasOrigMask = true;

    std::vector<int> allowed;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (CPU_ISSET(cpu, &mask)) {
            allowed.push_back(cpu);
        }
    }
    if (allowed.empty()) {
        return order;
    }

    // Group allowed CPUs by (package, core) using sysfs topology.
    std::map<std::pair<int, int>, std::vector<int>> coreCpus;
    for (const int cpu : allowed) {
        const std::string base =
            "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/";
        int package = 0;
        int core = cpu;
        if (!readIntFile(base + "physical_package_id", package) ||
            !readIntFile(base + "core_id", core)) {
            return allowed;  // No topology info: plain numeric order.
        }
        coreCpus[{package, core}].push_back(cpu);
    }

    std::map<int, std::vector<int>> leadersByPackage;
    std::map<int, std::vector<int>> siblingsByPackage;
    for (const auto& entry : coreCpus) {
        leadersByPackage[entry.first.first].push_back(entry.second.front());
        for (size_t i = 1; i < entry.second.size(); ++i) {
            siblingsByPackage[entry.first.first].push_back(entry.second[i]);
        }
    }
    // Leaders ordered by (package, core); pinCurrentThread() then picks
    // evenly spaced entries, which spreads threads over distinct cache
    // domains / memory controllers instead of packing them onto adjacent
    // cores that share an L3 and evict each other's stencil planes.
    for (const auto& entry : leadersByPackage) {
        order.insert(order.end(), entry.second.begin(), entry.second.end());
    }
    g_coreCount = order.size();
    for (const auto& entry : siblingsByPackage) {
        order.insert(order.end(), entry.second.begin(), entry.second.end());
    }
    return order;
}

inline void pinCurrentThread(const std::vector<int>& spreadOrder) {
    if (spreadOrder.empty()) {
        return;
    }
    const int tid = omp_get_thread_num();
    const int teamSize = omp_get_num_threads();
    const size_t coreCount = g_coreCount > 0 ? g_coreCount : spreadOrder.size();
    size_t idx;
    if (teamSize <= static_cast<int>(coreCount)) {
        // Evenly spaced over physical cores.
        idx = static_cast<size_t>(tid) * coreCount / static_cast<size_t>(teamSize);
    } else if (teamSize <= static_cast<int>(spreadOrder.size())) {
        idx = static_cast<size_t>(tid);
    } else {
        idx = static_cast<size_t>(tid) % spreadOrder.size();
    }
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(spreadOrder[idx], &set);
    sched_setaffinity(0, sizeof(set), &set);
}

inline void restoreAffinity() {
    if (g_hasOrigMask) {
        sched_setaffinity(0, sizeof(g_origMask), &g_origMask);
    }
}
}  // namespace placement
#endif  // defined(__linux__)

// Parallel initialisation. Static collapse(2) over (z, y): each thread
// receives one contiguous run of rows, matching the compute partitioning.
void initializeGrid(Real* __restrict__ grid, const size_t nx, const size_t ny, const size_t nz,
                    const std::vector<int>& spreadOrder) {
#pragma omp parallel
    {
#if defined(__linux__)
        placement::pinCurrentThread(spreadOrder);
#endif
#pragma omp for collapse(2) schedule(static)
        for (size_t z = 0; z < nz; ++z) {
            for (size_t y = 0; y < ny; ++y) {
                const size_t base = idx3(0, y, z, nx, ny);
                Real* __restrict__ row = grid + base;
                for (size_t x = 0; x < nx; ++x) {
                    row[x] = (base + x) % 19 * 1.0;
                }
            }
        }
    }
}

// 7-point stencil computation.
// Must be called by all threads of an enclosing OpenMP parallel region
// (it contains a worksharing construct); the implicit barrier at the end
// of the loop makes the output ready for the next iteration's swap.
// Boundary rows are copied with memcpy and interior x-endpoints are copied
// inline, all inside the same worksharing loop. This replaces the original
// separate full-volume boundary scan (O(nx*ny*nz) with a branch per cell)
// by an O(surface) cost and a single barrier per iteration.
void stencilIteration(const Real* __restrict__ input,
                      Real* __restrict__ output,
                      const size_t nx, const size_t ny, const size_t nz) {
    if (nx == 0 || ny == 0 || nz == 0) {
        return;
    }
    const size_t plane = nx * ny;
#pragma omp for collapse(2) schedule(static)
    for (size_t z = 0; z < nz; ++z) {
        for (size_t y = 0; y < ny; ++y) {
            const size_t rowIdx = (z * ny + y) * nx;
            const Real* __restrict__ inRow = input + rowIdx;
            Real* __restrict__ outRow = output + rowIdx;

            if (z == 0 || z + 1 == nz || y == 0 || y + 1 == ny) {
                // Whole row lies on the boundary: copy it verbatim.
                std::memcpy(outRow, inRow, nx * sizeof(Real));
                continue;
            }

            // x-boundaries of an interior row.
            outRow[0] = inRow[0];
            if (nx > 1) {
                outRow[nx - 1] = inRow[nx - 1];
            }

            const Real* __restrict__ frontRow = inRow - nx;
            const Real* __restrict__ backRow = inRow + nx;
            const Real* __restrict__ bottomRow = inRow - plane;
            const Real* __restrict__ topRow = inRow + plane;

            // Interior points. The addition order is identical to the
            // original scalar code, so results are bit-identical; only
            // the execution is vectorised across x and parallel across
            // (z, y) rows. Each thread writes disjoint rows and reads
            // neighbouring planes, so no synchronisation is needed
            // inside the loop.
#pragma omp simd
            for (size_t x = 1; x < nx - 1; ++x) {
                outRow[x] = (inRow[x] + inRow[x - 1] + inRow[x + 1] +
                             frontRow[x] + backRow[x] +
                             bottomRow[x] + topRow[x]) / 7.0;
            }
        }
    }
}

bool validateResult(const Real* __restrict__ grid, const size_t gridSize) {
    if (gridSize == 0) {
        return true;
    }
    // 1. No NaN or Inf values
    for (size_t i = 0; i < gridSize; ++i) {
        if (std::isnan(grid[i]) || std::isinf(grid[i])) {
            printf("Validation failed: found NaN or Inf value\n");
            return false;
        }
    }

    // 2. Values should be reasonable (bounded)
    Real minVal = grid[0];
    Real maxVal = grid[0];
    for (size_t i = 1; i < gridSize; ++i) {
        minVal = std::min(minVal, grid[i]);
        maxVal = std::max(maxVal, grid[i]);
    }

    printf("Value range: [%.6f, %.6f]\n", minVal, maxVal);

    // After averaging, values should be somewhat bounded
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
    // Spread order for explicit thread pinning (see placement namespace).
    // Skipped when the user configured libgomp placement themselves.
    std::vector<int> spreadOrder;
#if defined(__linux__)
    if (std::getenv("OMP_PROC_BIND") == nullptr &&
        std::getenv("OMP_PLACES") == nullptr &&
        std::getenv("GOMP_CPU_AFFINITY") == nullptr) {
        spreadOrder = placement::computeSpreadOrder();
    }
#endif
    (void)spreadOrder;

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

    // Allocate grids (double buffering), untouched so that the parallel
    // initialisation below performs NUMA first-touch.
    Real* grid1 = allocateGrid(gridSize);
    Real* grid2 = allocateGrid(gridSize);
    if (grid1 == nullptr || grid2 == nullptr) {
        printf("Failed to allocate grid memory\n");
        free(grid1);
        free(grid2);
        return 1;
    }

    // Initialize (parallel; also first-touches each thread's slab)
    printf("Initializing grid...\n");
    initializeGrid(grid1, nx, ny, nz, spreadOrder);

    // Run stencil iterations inside a single persistent parallel region:
    // the team is created once and reused for every iteration, avoiding
    // repeated fork/join overhead. The implicit barrier at the end of
    // each stencilIteration() guarantees the swapped grids are ready.
    printf("Running stencil computation...\n");
    auto start = std::chrono::high_resolution_clock::now();

#pragma omp parallel
    {
#if defined(__linux__)
        placement::pinCurrentThread(spreadOrder);
#endif
        for (int iter = 0; iter < iterations; ++iter) {
            if (iter % 2 == 0) {
                stencilIteration(grid1, grid2, nx, ny, nz);
            } else {
                stencilIteration(grid2, grid1, nx, ny, nz);
            }
        }
    }
#if defined(__linux__)
    placement::restoreAffinity();
#endif

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    printf("Computation time: %ld ms\n", duration.count());

    // Calculate performance metrics
    const size_t interior = (nx > 2 ? nx - 2 : 0) * (ny > 2 ? ny - 2 : 0) * (nz > 2 ? nz - 2 : 0);
    double cellUpdates = (double)interior * (iterations > 0 ? iterations : 0);
    double mcups = cellUpdates / (duration.count() / 1000.0) / 1e6;  // Million cell updates per second
    printf("Performance: %.3f MCellUpdates/s\n", mcups);

    // Print results for external validation
    const Real* finalGrid = (iterations % 2 == 0) ? grid1 : grid2;
    if (printResults) {
        std::vector<Real> finalCopy(finalGrid, finalGrid + gridSize);
        print_results(finalCopy, "Grid");
    }

    // Validation
    if (validate) {
        printf("Validating result...\n");
        bool valid = validateResult(finalGrid, gridSize);

        if (valid) {
            printf("Validation: PASSED\n");
            free(grid1);
            free(grid2);
            return 0;
        } else {
            printf("Validation: FAILED\n");
            free(grid1);
            free(grid2);
            return 1;
        }
    }

    free(grid1);
    free(grid2);
    return 0;
}
