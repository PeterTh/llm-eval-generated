#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <omp.h>
#include <vector>

#include "../common/results_output.hpp"

// Both stencils use the same clamped, unit-spacing Laplacian. Keep the
// two end points out of the SIMD loop so all interior loads are contiguous.
template<class Operation>
inline void stencilRow(const double* row, const double* ym, const double* yp,
                       const double* zm, const double* zp, size_t nx, Operation apply) {
    auto cell = [&](size_t x, size_t left, size_t right) {
        const double twice = 2.0 * row[x];
        const double xx = row[right] + row[left] - twice;
        const double yy = yp[x] + ym[x] - twice;
        const double zz = zp[x] + zm[x] - twice;
        apply(x, row[x], xx + yy + zz);
    };

    cell(0, 0, nx > 1 ? 1 : 0);
    #pragma omp simd
    for (size_t x = 1; x < nx - 1; ++x)
        cell(x, x - 1, x + 1);
    if (nx > 1)
        cell(nx - 1, nx - 2, nx - 1);
}

void advanceBlock(const double* cold, double* cnew, double* scratch,
                  size_t nx, size_t ny, size_t nz,
                  size_t yBegin, size_t yEnd, size_t zBegin, size_t zEnd) {
    constexpr double e_AA = -(2.0 / 9.0);
    constexpr double e_BB = -(2.0 / 9.0);
    constexpr double e_AB = 2.0 / 9.0;
    constexpr double gamma = 0.5;
    constexpr double dt = 0.01;
    constexpr double D = 1.0;
    const size_t plane = nx * ny;
    const size_t first = yBegin == 0 ? 0 : yBegin - 1;
    const size_t last = std::min(ny, yEnd + 1);
    const size_t pitch = (last - first) * nx;

    // Include a one-row halo so no thread needs another thread's potential.
    auto potential = [&](size_t z, double* mu) {
        for (size_t y = first; y < last; ++y) {
            const double* row = cold + z * plane + y * nx;
            double* out = mu + (y - first) * nx;
            stencilRow(row, y ? row - nx : row, y + 1 < ny ? row + nx : row,
                       z ? row - plane : row, z + 1 < nz ? row + plane : row, nx,
                       [=](size_t x, double cv, double lap) {
                out[x] = 4.5 * ((cv + 1.0) * e_AA + (cv - 1.0) * e_BB - 2.0 * cv * e_AB)
                       + 3.0 * cv + cv * cv * cv - gamma * lap;
            });
        }
    };

    // Rotate three planes of potential through the thread's cache.
    double* prev = scratch;
    double* curr = prev + pitch;
    double* next = curr + pitch;
    if (zBegin > 0) potential(zBegin - 1, prev);
    potential(zBegin, curr);
    for (size_t z = zBegin; z < zEnd; ++z) {
        if (z + 1 < nz) potential(z + 1, next);
        for (size_t y = yBegin; y < yEnd; ++y) {
            const size_t offset = (y - first) * nx;
            const double* row = curr + offset;
            const size_t index = z * plane + y * nx;
            stencilRow(row, y ? row - nx : row, y + 1 < ny ? row + nx : row,
                       z ? prev + offset : row, z + 1 < nz ? next + offset : row, nx,
                       [=](size_t x, double, double lap) {
                cnew[index + x] = cold[index + x] + dt * D * lap;
            });
        }
        std::swap(prev, curr);
        std::swap(curr, next);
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
    
    const size_t gridSize = nx * ny * nz;
    std::vector<double> cold(gridSize);
    std::vector<double> cnew(gridSize);
    // Limit team overhead on small grids and keep at least one row per worker.
    const int threads = std::min<size_t>(omp_get_max_threads(),
        std::max<size_t>(1, std::min(ny * nz, gridSize / 16384)));

    printf("Initializing concentration field...\n");
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (size_t i = 0; i < gridSize; ++i) {
        const double pseudo = ((i + 1) * 1299709 % gridSize) / static_cast<double>(gridSize);
        cold[i] = -1.0 + 2.0 * pseudo;
    }

    printf("Running Cahn-Hilliard simulation...\n");
    auto start = std::chrono::high_resolution_clock::now();

    #pragma omp parallel num_threads(threads)
    {
        const size_t team = omp_get_num_threads();
        const size_t id = omp_get_thread_num();
        // Keep roughly 4096 cells per scratch plane. Partition the sequence
        // of (y strip, z plane) pairs evenly, splitting strips only at thread
        // boundaries so that consecutive planes reuse the same potential.
        const size_t rows = std::clamp<size_t>(4096 / std::max<size_t>(nx, 1), 8, 32);
        const size_t strips = gridSize ? std::max((ny + rows - 1) / rows,
                                                  (team + nz - 1) / nz) : 0;
        const size_t begin = strips * nz * id / team;
        const size_t end = strips * nz * (id + 1) / team;
        auto scratch = std::make_unique_for_overwrite<double[]>(3 * nx * (rows + 2));
        double* src = cold.data();
        double* dst = cnew.data();
        for (int t = 0; t < iterations; ++t) {
            for (size_t pos = begin; pos < end; ) {
                const size_t strip = pos / nz;
                const size_t base = strip * nz;
                const size_t stop = std::min(end, base + nz);
                advanceBlock(src, dst, scratch.get(), nx, ny, nz,
                             strip * ny / strips, (strip + 1) * ny / strips,
                             pos - base, stop - base);
                pos = stop;
            }
            // Only the pointers are private. All writes must finish before
            // any thread reads the new concentration field.
            #pragma omp barrier
            std::swap(src, dst);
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
