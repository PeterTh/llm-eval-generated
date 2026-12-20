#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <span>
#include <vector>
#include <omp.h>

#include "../common/results_output.hpp"

// Both stencils use unit grid spacing. Handle the clamped end points
// separately so the interior loop has only contiguous loads.
template<class Operation>
inline void stencilRow(double* out, const double* center, const double* ym,
                       const double* yp, const double* zm, const double* zp,
                       size_t nx, Operation apply) {
    auto cell = [&](size_t x, size_t left, size_t right) {
        const double twice = 2.0 * center[x];
        const double xx = center[right] + center[left] - twice;
        const double yy = yp[x] + ym[x] - twice;
        const double zz = zp[x] + zm[x] - twice;
        out[x] = apply(x, xx + yy + zz);
    };
    cell(0, 0, nx > 1 ? 1 : 0);
    #pragma omp simd
    for (size_t x = 1; x < nx - 1; ++x)
        cell(x, x - 1, x + 1);
    if (nx > 1)
        cell(nx - 1, nx - 2, nx - 1);
}

// Compute one strip of potential, including the rows needed by the
// neighboring concentration updates.
inline void potentialPlane(double* mu, const double* c, size_t nx, size_t ny,
                           size_t nz, size_t yBegin, size_t yEnd, size_t z) {
    constexpr double e_AA = -(2.0 / 9.0), e_BB = -(2.0 / 9.0), e_AB = 2.0 / 9.0;
    constexpr double gamma = 0.5;
    const size_t plane = nx * ny;
    for (size_t y = yBegin; y < yEnd; ++y) {
        const double* row = c + z * plane + y * nx;
        stencilRow(mu + (y - yBegin) * nx, row,
                   y ? row - nx : row, y + 1 < ny ? row + nx : row,
                   z ? row - plane : row, z + 1 < nz ? row + plane : row,
                   nx, [row](size_t x, double lap) {
            const double cv = row[x];
            return 4.5 * ((cv + 1.0) * e_AA + (cv - 1.0) * e_BB - 2.0 * cv * e_AB)
                   + 3.0 * cv + cv * cv * cv - gamma * lap;
        });
    }
}

void evolve(double* cold, double* cnew, size_t nx, size_t ny, size_t nz,
            int iterations, int threads) {
    constexpr double dt = 0.01, D = 1.0;
    // Keep three strips in private cache and distribute whole strips evenly.
    const size_t rows = std::clamp<size_t>(16384 / nx, 8, 32);
    const size_t minStrips = (ny + rows - 1) / rows;
    // Prefer a whole number of tiles per worker, even on non-cubic grids.
    size_t slabs = std::min(nz, (threads + minStrips - 1) / minStrips);
    while (slabs < nz && threads % slabs != 0)
        ++slabs;
    const size_t group = threads / slabs;
    const size_t strips = std::min(ny, ((minStrips + group - 1) / group) * group);
    const size_t pitch = ((ny + strips - 1) / strips + 2) * nx;

    #pragma omp parallel num_threads(threads) firstprivate(cold, cnew)
    {
        auto buffer = std::make_unique_for_overwrite<double[]>(3 * pitch);
        for (int t = 0; t < iterations; ++t) {
            #pragma omp for collapse(2) schedule(static)
            for (size_t slab = 0; slab < slabs; ++slab) {
                for (size_t strip = 0; strip < strips; ++strip) {
                    const size_t y0 = strip * ny / strips;
                    const size_t y1 = (strip + 1) * ny / strips;
                    const size_t lo = y0 ? y0 - 1 : 0;
                    const size_t hi = std::min(y1 + 1, ny);
                    const size_t z0 = slab * nz / slabs;
                    const size_t z1 = (slab + 1) * nz / slabs;
                    double* prev = buffer.get();
                    double* curr = prev + pitch;
                    double* next = curr + pitch;
                    if (z0)
                        potentialPlane(prev, cold, nx, ny, nz, lo, hi, z0 - 1);
                    potentialPlane(curr, cold, nx, ny, nz, lo, hi, z0);
                    for (size_t z = z0; z < z1; ++z) {
                        if (z + 1 < nz)
                            potentialPlane(next, cold, nx, ny, nz, lo, hi, z + 1);
                        for (size_t y = y0; y < y1; ++y) {
                            const size_t offset = (y - lo) * nx;
                            const size_t index = (z * ny + y) * nx;
                            const double* row = curr + offset;
                            stencilRow(cnew + index, row,
                                       y ? row - nx : row, y + 1 < ny ? row + nx : row,
                                       z ? prev + offset : row, z + 1 < nz ? next + offset : row,
                                       nx, [c = cold + index](size_t x, double lap) {
                                return c[x] + dt * D * lap;
                            });
                        }
                        std::swap(prev, curr);
                        std::swap(curr, next);
                    }
                }
            }
            // The worksharing barrier completes all writes before the next step.
            std::swap(cold, cnew);
        }
    }
}

bool validateResult(std::span<const double> c) {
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
    // Avoid serial zero filling and excessive barrier costs for small grids.
    const int threads = static_cast<int>(std::min<size_t>(
        omp_get_max_threads(), gridSize ? 1 + (gridSize - 1) / 32768 : 1));
    auto cold = std::make_unique_for_overwrite<double[]>(gridSize);
    auto cnew = std::make_unique_for_overwrite<double[]>(gridSize);

    printf("Initializing concentration field...\n");
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (size_t i = 0; i < gridSize; ++i) {
        const double pseudo = ((i + 1) * 1299709 % gridSize) / static_cast<double>(gridSize);
        cold[i] = -1.0 + 2.0 * pseudo;
    }

    printf("Running Cahn-Hilliard simulation...\n");
    auto start = std::chrono::high_resolution_clock::now();
    if (gridSize && iterations > 0) {
        evolve(cold.get(), cnew.get(), nx, ny, nz, iterations, threads);
        if (iterations % 2)
            cold.swap(cnew);
    }

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    
    printf("Computation time: %ld ms\n", duration.count());
    
    // Calculate performance
    double cellUpdates = (double)gridSize * iterations;
    double mcups = cellUpdates / std::chrono::duration<double>(end - start).count() / 1e6;
    printf("Performance: %.3f MCellUpdates/s\n", mcups);
    
    // Print results for external validation
    if (printResults) {
        cnew.reset();
        print_results(std::vector<double>(cold.get(), cold.get() + gridSize), "Concentration");
    }
    
    // Validation
    if (validate) {
        printf("Validating result...\n");
        bool valid = validateResult({cold.get(), gridSize});
        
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
