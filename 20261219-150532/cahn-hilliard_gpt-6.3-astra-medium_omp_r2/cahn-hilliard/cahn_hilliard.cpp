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

// Both stencils use unit spacing and clamp neighbors at the grid faces.
template<class Operation>
inline void stencilRow(const double* row, double* output, size_t nx,
                       const double* bottom, const double* top,
                       const double* back, const double* front, Operation apply) {
    auto update = [&](size_t x, size_t left, size_t right) {
        const double twice = 2.0 * row[x];
        const double lap = (row[right] + row[left] - twice)
                         + (top[x] + bottom[x] - twice)
                         + (front[x] + back[x] - twice);
        output[x] = apply(x, row[x], lap);
    };

    update(0, 0, nx > 1 ? 1 : 0);
    #pragma omp simd
    for (size_t x = 1; x < nx - 1; ++x)
        update(x, x - 1, x + 1);
    if (nx > 1)
        update(nx - 1, nx - 2, nx - 1);
}

// Stream along z, retaining only the three potential planes used by the update.
void updateTile(const double* cold, double* cnew, double* scratch, size_t pitch,
                size_t nx, size_t ny, size_t nz, size_t y0, size_t y1, size_t z0, size_t z1) {
    // Physical parameters
    const double dt = 0.01;
    const double e_AA = -(2.0 / 9.0);
    const double e_BB = -(2.0 / 9.0);
    const double e_AB = (2.0 / 9.0);
    const double gamma = 0.5;
    const double D = 1.0;
    const size_t plane = nx * ny;
    const size_t first = y0 ? y0 - 1 : 0;
    const size_t last = std::min(ny, y1 + 1);

    // Recompute the one-row and one-plane halos so that tiles
    // share only the read-only concentration field.
    auto potential = [&](size_t z, double* dest) {
        for (size_t y = first; y < last; ++y) {
            const double* row = cold + z * plane + y * nx;
            stencilRow(row, dest + (y - first) * nx, nx,
                y ? row - nx : row, y + 1 < ny ? row + nx : row,
                z ? row - plane : row, z + 1 < nz ? row + plane : row,
                [=](size_t, double cv, double lap) {
                    return 4.5 * ((cv + 1.0) * e_AA + (cv - 1.0) * e_BB - 2.0 * cv * e_AB)
                         + 3.0 * cv + cv * cv * cv - gamma * lap;
                });
        }
    };

    double* prev = scratch;
    double* curr = prev + pitch;
    double* nextPlane = curr + pitch;
    if (z0) potential(z0 - 1, prev);
    potential(z0, curr);
    for (size_t z = z0; z < z1; ++z) {
        if (z + 1 < nz) potential(z + 1, nextPlane);
        for (size_t y = y0; y < y1; ++y) {
            const size_t offset = (y - first) * nx;
            const size_t base = z * plane + y * nx;
            const double* row = curr + offset;
            stencilRow(row, cnew + base, nx,
                y ? row - nx : row, y + 1 < ny ? row + nx : row,
                z ? prev + offset : row, z + 1 < nz ? nextPlane + offset : row,
                [=](size_t x, double, double lap) {
                    return cold[base + x] + dt * D * lap;
                });
        }
        std::swap(prev, curr);
        std::swap(curr, nextPlane);
    }
}

bool validateResult(const double* c, size_t count, int threads) {
    if (!count) return false;
    double minVal = c[0];
    double maxVal = c[0];
    bool invalid = false;
    #pragma omp parallel for simd schedule(static) num_threads(threads) \
        reduction(min:minVal) reduction(max:maxVal) reduction(||:invalid)
    for (size_t i = 0; i < count; ++i) {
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
    // First-touch the fields in parallel and avoid zeroing scratch storage.
    auto initial = std::make_unique_for_overwrite<double[]>(gridSize);
    auto next = std::make_unique_for_overwrite<double[]>(gridSize);
    // Limit synchronization overhead on small grids.
    const int threads = gridSize ? std::min<size_t>({size_t(omp_get_max_threads()), ny * nz,
                                                     1 + (gridSize - 1) / 16384}) : 1;

    printf("Initializing concentration field...\n");
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (size_t i = 0; i < gridSize; ++i) {
        const double pseudo = ((i + 1) * 1299709 % gridSize) / static_cast<double>(gridSize);
        initial[i] = -1.0 + 2.0 * pseudo;
    }

    printf("Running Cahn-Hilliard simulation...\n");
    auto start = std::chrono::high_resolution_clock::now();

    #pragma omp parallel num_threads(threads)
    {
        double* cold = initial.get();
        double* cnew = next.get();
        // Aim for roughly 4K cells per scratch plane. Choose a multiple
        // or divisor of the team size so each thread gets equal work.
        const size_t team = omp_get_num_threads();
        const size_t rows = std::clamp<size_t>(4096 / std::max<size_t>(nx, 1), 8, 32);
        size_t strips = std::max<size_t>(1, (ny + rows / 2) / rows);
        // Shallow grids need more strips to expose enough parallel work.
        if (nz) strips = std::max(strips, std::min(ny, (team + nz - 1) / nz));
        if (strips >= team) {
            strips = ((strips + team / 2) / team) * team;
        } else {
            while (team % strips && strips < ny) ++strips;
        }
        const size_t slabs = gridSize ? std::min(nz, std::max<size_t>(1, team / strips)) : 0;
        const size_t pitch = std::min(ny, (ny + strips - 1) / strips + 2) * nx;
        auto scratch = std::make_unique_for_overwrite<double[]>(3 * pitch);

        for (int t = 0; t < iterations; ++t) {
            #pragma omp for collapse(2) schedule(static)
            for (size_t block = 0; block < slabs; ++block) {
                for (size_t part = 0; part < strips; ++part) {
                    const size_t z0 = nz * block / slabs;
                    const size_t z1 = nz * (block + 1) / slabs;
                    const size_t y0 = ny * part / strips;
                    const size_t y1 = ny * (part + 1) / strips;
                    updateTile(cold, cnew, scratch.get(), pitch, nx, ny, nz, y0, y1, z0, z1);
                }
            }
            // Pointers are private, so swapping needs no extra barrier.
            std::swap(cold, cnew);
        }
    }

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    
    printf("Computation time: %ld ms\n", duration.count());
    
    // Calculate performance
    double cellUpdates = (double)gridSize * iterations;
    double mcups = cellUpdates / std::chrono::duration<double>(end - start).count() / 1e6;
    printf("Performance: %.3f MCellUpdates/s\n", mcups);
    
    const double* result = iterations > 0 && iterations % 2 ? next.get() : initial.get();
    // The shared output helper takes a vector. Release the unused field
    // before staging the result to keep peak memory bounded.
    if (printResults) {
        if (result == next.get()) initial.reset();
        else next.reset();
        print_results(std::vector<double>(result, result + gridSize), "Concentration");
    }
    
    // Validation
    if (validate) {
        printf("Validating result...\n");
        bool valid = validateResult(result, gridSize, threads);
        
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
