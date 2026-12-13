#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstddef>
#include <vector>

#include <omp.h>

#include "../common/results_output.hpp"

using Real = double;

// 3D index calculation
inline constexpr size_t idx3(const size_t x, const size_t y, const size_t z, const size_t nx, const size_t ny) noexcept {
    return z * (nx * ny) + y * nx + x;
}

void initializeGrid(std::vector<Real>& grid, const size_t nx, const size_t ny, const size_t nz) {
    const std::ptrdiff_t nx_i = static_cast<std::ptrdiff_t>(nx);
    const std::ptrdiff_t ny_i = static_cast<std::ptrdiff_t>(ny);
    const std::ptrdiff_t nz_i = static_cast<std::ptrdiff_t>(nz);
    const std::ptrdiff_t plane = nx_i * ny_i;
    Real* __restrict__ data = grid.data();
    // Collapse z/y: contiguous static chunks (first-touch locality, matches
    // the partition used by the stencil loop below).
#pragma omp parallel for collapse(2) schedule(static)
    for (std::ptrdiff_t z = 0; z < nz_i; ++z) {
        for (std::ptrdiff_t y = 0; y < ny_i; ++y) {
            Real* __restrict__ row = data + z * plane + y * nx_i;
            const std::ptrdiff_t base = z * plane + y * nx_i;
            for (std::ptrdiff_t x = 0; x < nx_i; ++x) {
                row[x] = static_cast<Real>((base + x) % 19) * 1.0;
            }
        }
    }
}

// 7-point stencil computation for all iterations inside one persistent
// OpenMP parallel region (single fork/join, one barrier per iteration).
// Rows (z,y) are collapsed so small nz still provides enough parallelism;
// static scheduling gives each thread contiguous rows, minimizing false
// sharing and keeping neighbouring planes in cache. Boundary rows are
// memcpy'd and x-boundary cells copied within the same workshare, so
// there is no extra full-grid boundary sweep.
void runStencilIterations(std::vector<Real>& grid1, std::vector<Real>& grid2,
                          const size_t nx, const size_t ny, const size_t nz,
                          const int iterations) {
    const std::ptrdiff_t nx_i = static_cast<std::ptrdiff_t>(nx);
    const std::ptrdiff_t ny_i = static_cast<std::ptrdiff_t>(ny);
    const std::ptrdiff_t nz_i = static_cast<std::ptrdiff_t>(nz);
    const std::ptrdiff_t plane = nx_i * ny_i;
    const size_t rowBytes = nx * sizeof(Real);

#pragma omp parallel
    {
        // Private per-thread views of the two buffers; each thread swaps
        // its own copies after the implicit barrier at the end of the
        // workshare, so no shared-pointer race is possible.
        Real* __restrict__ input = grid1.data();
        Real* __restrict__ output = grid2.data();

        for (int iter = 0; iter < iterations; ++iter) {
#pragma omp for collapse(2) schedule(static)
            for (std::ptrdiff_t z = 0; z < nz_i; ++z) {
                for (std::ptrdiff_t y = 0; y < ny_i; ++y) {
                    const std::ptrdiff_t base = z * plane + y * nx_i;
                    Real* __restrict__ outRow = output + base;
                    const Real* __restrict__ inRow = input + base;

                    if (z == 0 || z == nz_i - 1 || y == 0 || y == ny_i - 1) {
                        std::memcpy(outRow, inRow, rowBytes);
                    } else {
                        outRow[0] = inRow[0];
                        outRow[nx_i - 1] = inRow[nx_i - 1];
#pragma omp simd
                        for (std::ptrdiff_t x = 1; x < nx_i - 1; ++x) {
                            const Real center = inRow[x];
                            const Real left = inRow[x - 1];
                            const Real right = inRow[x + 1];
                            const Real front = inRow[x - nx_i];
                            const Real back = inRow[x + nx_i];
                            const Real bottom = inRow[x - plane];
                            const Real top = inRow[x + plane];
                            outRow[x] = (center + left + right + front + back + bottom + top) / 7.0;
                        }
                    }
                }
            }
            // Implicit barrier above: all threads have finished reading
            // `input` before anyone overwrites it in the next iteration.
            Real* __restrict__ tmp = input;
            input = output;
            output = tmp;
        }
    }
}

bool validateResult(const std::vector<Real>& grid, [[maybe_unused]] const size_t nx, [[maybe_unused]] const size_t ny, [[maybe_unused]] const size_t nz) {
    // Simple sanity checks
    
    // 1. No NaN or Inf values
    for (const auto& val : grid) {
        if (std::isnan(val) || std::isinf(val)) {
            printf("Validation failed: found NaN or Inf value\n");
            return false;
        }
    }
    
    // 2. Values should be reasonable (bounded)
    Real minVal = grid[0];
    Real maxVal = grid[0];
    for (const auto& val : grid) {
        minVal = std::min(minVal, val);
        maxVal = std::max(maxVal, val);
    }
    
    printf("Value range: [%.6f, %.6f]\n", minVal, maxVal);
    
    // After averaging, values should be somewhat bounded
    if (maxVal > 1e6 || minVal < -1e6) {
        printf("Validation failed: values out of expected range\n");
        return false;
    }
    
    // 3. Boundary values should not change significantly
    // (they are copied, so they should be close to initial values)
    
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
    
    size_t gridSize = nx * ny * nz;
    
    // Allocate grids (double buffering)
    std::vector<Real> grid1(gridSize);
    std::vector<Real> grid2(gridSize);
    
    // Initialize
    printf("Initializing grid...\n");
    initializeGrid(grid1, nx, ny, nz);
    
    // Run stencil iterations
    printf("Running stencil computation...\n");
    auto start = std::chrono::high_resolution_clock::now();
    
    runStencilIterations(grid1, grid2, nx, ny, nz, iterations);
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    
    printf("Computation time: %ld ms\n", duration.count());
    
    // Calculate performance metrics
    double cellUpdates = (double)((nx-2) * (ny-2) * (nz-2)) * iterations;
    double mcups = cellUpdates / (duration.count() / 1000.0) / 1e6;  // Million cell updates per second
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
