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

// Apply the unit-spacing Laplacian along a row. At each face the missing
// neighbor is the center cell, including when a dimension has length one.
template<class Operation>
inline void stencilRow(const double* row, const double* north, const double* south,
                       const double* below, const double* above, size_t nx,
                       double* out, Operation operation) {
    auto cell = [&](size_t x, size_t left, size_t right) {
        const double twice = 2.0 * row[x];
        const double xx = row[right] + row[left] - twice;
        const double yy = south[x] + north[x] - twice;
        const double zz = above[x] + below[x] - twice;
        out[x] = operation(x, row[x], xx + yy + zz);
    };

    if (nx == 0) return;
    cell(0, 0, nx > 1 ? 1 : 0);
    #pragma omp simd
    for (size_t x = 1; x < nx - 1; ++x)
        cell(x, x - 1, x + 1);
    if (nx > 1) cell(nx - 1, nx - 2, nx - 1);
}

constexpr auto chemicalPotential = [](size_t, double cv, double laplacian) {
    constexpr double e_AA = -(2.0 / 9.0);
    constexpr double e_BB = -(2.0 / 9.0);
    constexpr double e_AB = 2.0 / 9.0;
    constexpr double gamma = 0.5;
    return 4.5 * ((cv + 1.0) * e_AA + (cv - 1.0) * e_BB - 2.0 * cv * e_AB)
           + 3.0 * cv + cv * cv * cv - gamma * laplacian;
};

// Stream through a tile in z. Keep only the three chemical-potential
// planes needed by the update, with a one-cell halo at tile boundaries.
void updateTile(const double* cold, double* next, double* scratch,
                size_t nx, size_t ny, size_t nz,
                size_t y0, size_t y1, size_t z0, size_t z1) {
    const size_t plane = nx * ny;
    const size_t first = y0 ? y0 - 1 : 0;
    const size_t last = std::min(ny, y1 + 1);
    const size_t stride = (last - first) * nx;
    auto potentialPlane = [&](size_t z, double* dest) {
        for (size_t y = first; y < last; ++y) {
            const double* row = cold + z * plane + y * nx;
            stencilRow(row, y ? row - nx : row, y + 1 < ny ? row + nx : row,
                       z ? row - plane : row, z + 1 < nz ? row + plane : row,
                       nx, dest + (y - first) * nx, chemicalPotential);
        }
    };

    double* below = scratch;
    double* center = below + stride;
    double* above = center + stride;
    if (z0) potentialPlane(z0 - 1, below);
    potentialPlane(z0, center);
    for (size_t z = z0; z < z1; ++z) {
        if (z + 1 < nz) potentialPlane(z + 1, above);
        for (size_t y = y0; y < y1; ++y) {
            const size_t offset = (y - first) * nx;
            const size_t i = z * plane + y * nx;
            const double* row = center + offset;
            stencilRow(row, y ? row - nx : row, y + 1 < ny ? row + nx : row,
                       z ? below + offset : row, z + 1 < nz ? above + offset : row,
                       nx, next + i, [=](size_t x, double, double laplacian) {
                           constexpr double dt = 0.01;
                           constexpr double D = 1.0;
                           return cold[i + x] + dt * D * laplacian;
                       });
        }
        std::swap(below, center);
        std::swap(center, above);
    }
}

bool validateResult(const std::vector<double>& c, int threads) {
    double minVal = c[0];
    double maxVal = c[0];
    bool invalid = false;
    #pragma omp parallel for simd num_threads(threads) schedule(static) \
        reduction(min:minVal) reduction(max:maxVal) reduction(||:invalid)
    for (size_t i = 0; i < c.size(); ++i) {
        invalid |= !std::isfinite(c[i]);
        minVal = std::min(minVal, c[i]);
        maxVal = std::max(maxVal, c[i]);
    }
    if (invalid) {
        printf("Validation failed: found NaN or Inf value\n");
        return false;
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
    
    const size_t gridSize = nx * ny * nz;
    std::vector<double> cold(gridSize), cnew(gridSize);

    // Target about 4096 values per scratch plane. Limit the team on small
    // grids to amortize the barrier, and split long z ranges for locality.
    auto ceilDiv = [](size_t n, size_t d) { return n / d + (n % d != 0); };
    const size_t tileY = std::clamp<size_t>(4096 / std::max<size_t>(nx, 1), 4, 32);
    const size_t tilesY = std::max<size_t>(1, ceilDiv(ny, tileY));
    const size_t workers = std::min<size_t>(omp_get_max_threads(), ceilDiv(gridSize, 16384));
    const size_t tilesZ = std::min(nz, std::max(ceilDiv(nz, 64), ceilDiv(workers, tilesY)));
    const int threads = std::max<size_t>(1, std::min(workers, tilesY * tilesZ));

    printf("Initializing concentration field...\n");
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (size_t i = 0; i < gridSize; ++i) {
        const double pseudo = ((i + 1) * 1299709 % gridSize) / static_cast<double>(gridSize);
        cold[i] = -1.0 + 2.0 * pseudo;
    }

    printf("Running Cahn-Hilliard simulation...\n");
    auto start = std::chrono::high_resolution_clock::now();
    #pragma omp parallel num_threads(threads)
    {
        auto scratch = std::make_unique_for_overwrite<double[]>(3 * std::min(ny, tileY + 2) * nx);
        double* current = cold.data();
        double* next = cnew.data();
        for (int t = 0; t < iterations; ++t) {
            #pragma omp for collapse(2) schedule(static)
            for (size_t z = 0; z < tilesZ; ++z) {
                for (size_t y = 0; y < tilesY; ++y) {
                    updateTile(current, next, scratch.get(), nx, ny, nz,
                               y * ny / tilesY, (y + 1) * ny / tilesY,
                               z * nz / tilesZ, (z + 1) * nz / tilesZ);
                }
            }
            // The worksharing barrier completes all writes before each
            // thread swaps its private pointers for the next time step.
            std::swap(current, next);
        }
    }
    if (iterations > 0 && iterations % 2) cold.swap(cnew);

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    
    printf("Computation time: %ld ms\n", duration.count());
    
    // Calculate performance
    double cellUpdates = (double)gridSize * iterations;
    double mcups = cellUpdates / std::chrono::duration<double>(end - start).count() / 1e6;
    printf("Performance: %.3f MCellUpdates/s\n", mcups);
    
    // Print results for external validation
    if (printResults) {
        print_results(cold, "Concentration");
    }
    
    // Validation
    if (validate) {
        printf("Validating result...\n");
        bool valid = validateResult(cold, threads);
        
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
