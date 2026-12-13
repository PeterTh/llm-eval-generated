#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

#include <omp.h>

#include "../common/results_output.hpp"

namespace {

// 64-byte aligned, uninitialized storage.  Large allocations are mmap-backed
// and are first touched by whichever thread initializes the corresponding
// slab (see initializeConcentration), giving good NUMA placement when the
// same static partitioning is reused for every time step.
double* allocateAligned(const size_t count) {
    size_t bytes = count * sizeof(double);
    bytes = ((bytes + 63) / 64) * 64;
    if (bytes == 0) bytes = 64;
    void* ptr = nullptr;
    if (posix_memalign(&ptr, 64, bytes) != 0 || ptr == nullptr) {
        std::fprintf(stderr, "Failed to allocate %zu doubles\n", count);
        std::exit(1);
    }
    return static_cast<double*>(ptr);
}

// Initialize concentration field.  Must be called by all threads of the
// enclosing parallel region; the worksharing loop splits rows (z,y) into
// contiguous static chunks.
void initializeConcentration(double* __restrict__ c, const size_t nx, const size_t ny,
                             const size_t nz, const size_t vol) {
    const size_t rows = ny * nz;
#pragma omp for schedule(static)
    for (size_t row = 0; row < rows; ++row) {
        const size_t base = row * nx;
        double* __restrict__ cr = c + base;
        for (size_t x = 0; x < nx; ++x) {
            const size_t linear_id = base + x;
            const double pseudo =
                static_cast<double>(((linear_id + 1) * 1299709) % vol) / static_cast<double>(vol);
            cr[x] = -1.0 + 2.0 * pseudo;
        }
    }
}

// Compute chemical potential.  Must be called by all threads of the
// enclosing parallel region (worksharing loop inside).
void computeChemicalPotential(const double* __restrict__ c, double* __restrict__ mu,
                              const size_t nx, const size_t ny, const size_t nz,
                              const double invDx2, const double invDy2, const double invDz2,
                              const double gamma, const double e_AA, const double e_BB,
                              const double e_AB) {
    const size_t nxy = nx * ny;
    const size_t rows = ny * nz;
#pragma omp for schedule(static)
    for (size_t row = 0; row < rows; ++row) {
        const size_t y = row % ny;
        const size_t z = row / ny;
        const size_t base = row * nx;
        const double* __restrict__ cr = c + base;
        double* __restrict__ mr = mu + base;
        // Clamped (replicated-edge) neighbour offsets in y and z for this row.
        const std::ptrdiff_t oy_p = (y + 1 < ny) ? static_cast<std::ptrdiff_t>(nx) : 0;
        const std::ptrdiff_t oy_n = (y > 0) ? -static_cast<std::ptrdiff_t>(nx) : 0;
        const std::ptrdiff_t oz_p = (z + 1 < nz) ? static_cast<std::ptrdiff_t>(nxy) : 0;
        const std::ptrdiff_t oz_n = (z > 0) ? -static_cast<std::ptrdiff_t>(nxy) : 0;

        auto element = [&](const size_t x) -> double {
            const double cv = cr[x];
            const double xp = (x < nx - 1) ? cr[x + 1] : cv;
            const double xn = (x > 0) ? cr[x - 1] : cv;
            const double cxx = (xp + xn - 2.0 * cv) * invDx2;
            const double cyy = (cr[x + oy_p] + cr[x + oy_n] - 2.0 * cv) * invDy2;
            const double czz = (cr[x + oz_p] + cr[x + oz_n] - 2.0 * cv) * invDz2;
            const double lap = cxx + cyy + czz;
            return 4.5 * ((cv + 1.0) * e_AA + (cv - 1.0) * e_BB - 2.0 * cv * e_AB) + 3.0 * cv +
                   cv * cv * cv - gamma * lap;
        };

        if (nx == 1) {
            mr[0] = element(0);
        } else if (nx == 2) {
            mr[0] = element(0);
            mr[1] = element(1);
        } else {
            mr[0] = element(0);
#pragma omp simd
            for (size_t x = 1; x < nx - 1; ++x) {
                const double cv = cr[x];
                const double cxx = (cr[x + 1] + cr[x - 1] - 2.0 * cv) * invDx2;
                const double cyy = (cr[x + oy_p] + cr[x + oy_n] - 2.0 * cv) * invDy2;
                const double czz = (cr[x + oz_p] + cr[x + oz_n] - 2.0 * cv) * invDz2;
                const double lap = cxx + cyy + czz;
                mr[x] = 4.5 * ((cv + 1.0) * e_AA + (cv - 1.0) * e_BB - 2.0 * cv * e_AB) +
                        3.0 * cv + cv * cv * cv - gamma * lap;
            }
            mr[nx - 1] = element(nx - 1);
        }
    }
}

// Cahn-Hilliard update step.  Must be called by all threads of the
// enclosing parallel region (worksharing loop inside).
void cahnHilliardUpdate(double* __restrict__ cnew, const double* __restrict__ cold,
                        const double* __restrict__ mu, const size_t nx, const size_t ny,
                        const size_t nz, const double factor, const double invDx2,
                        const double invDy2, const double invDz2) {
    const size_t nxy = nx * ny;
    const size_t rows = ny * nz;
#pragma omp for schedule(static)
    for (size_t row = 0; row < rows; ++row) {
        const size_t y = row % ny;
        const size_t z = row / ny;
        const size_t base = row * nx;
        const double* __restrict__ cr = cold + base;
        const double* __restrict__ mr = mu + base;
        double* __restrict__ nr = cnew + base;
        const std::ptrdiff_t oy_p = (y + 1 < ny) ? static_cast<std::ptrdiff_t>(nx) : 0;
        const std::ptrdiff_t oy_n = (y > 0) ? -static_cast<std::ptrdiff_t>(nx) : 0;
        const std::ptrdiff_t oz_p = (z + 1 < nz) ? static_cast<std::ptrdiff_t>(nxy) : 0;
        const std::ptrdiff_t oz_n = (z > 0) ? -static_cast<std::ptrdiff_t>(nxy) : 0;

        auto element = [&](const size_t x) -> double {
            const double cv = mr[x];
            const double xp = (x < nx - 1) ? mr[x + 1] : cv;
            const double xn = (x > 0) ? mr[x - 1] : cv;
            const double cxx = (xp + xn - 2.0 * cv) * invDx2;
            const double cyy = (mr[x + oy_p] + mr[x + oy_n] - 2.0 * cv) * invDy2;
            const double czz = (mr[x + oz_p] + mr[x + oz_n] - 2.0 * cv) * invDz2;
            const double lap = cxx + cyy + czz;
            return cr[x] + factor * lap;
        };

        if (nx == 1) {
            nr[0] = element(0);
        } else if (nx == 2) {
            nr[0] = element(0);
            nr[1] = element(1);
        } else {
            nr[0] = element(0);
#pragma omp simd
            for (size_t x = 1; x < nx - 1; ++x) {
                const double cv = mr[x];
                const double cxx = (mr[x + 1] + mr[x - 1] - 2.0 * cv) * invDx2;
                const double cyy = (mr[x + oy_p] + mr[x + oy_n] - 2.0 * cv) * invDy2;
                const double czz = (mr[x + oz_p] + mr[x + oz_n] - 2.0 * cv) * invDz2;
                const double lap = cxx + cyy + czz;
                nr[x] = cr[x] + factor * lap;
            }
            nr[nx - 1] = element(nx - 1);
        }
    }
}

bool validateResult(const double* __restrict__ c, const size_t n) {
    double minVal = c[0];
    double maxVal = c[0];
    for (size_t i = 0; i < n; ++i) {
        const double val = c[i];
        if (std::isnan(val) || std::isinf(val)) {
            printf("Validation failed: found NaN or Inf value\n");
            return false;
        }
        minVal = std::min(minVal, val);
        maxVal = std::max(maxVal, val);
    }
    printf("Concentration range: [%.6f, %.6f]\n", minVal, maxVal);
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

}  // namespace

int main(int argc, char** argv) {
    size_t nx = 64;
    size_t ny = 0;
    size_t nz = 0;
    int iterations = 20;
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

    printf("Cahn-Hilliard Phase Separation Benchmark\n");
    printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
    printf("Time steps: %d\n", iterations);
    printf("Validation: %s\n", validate ? "enabled" : "disabled");

    const double dx = 1.0;
    const double dy = 1.0;
    const double dz = 1.0;
    const double dt = 0.01;
    const double e_AA = -(2.0 / 9.0);
    const double e_BB = -(2.0 / 9.0);
    const double e_AB = (2.0 / 9.0);
    const double gamma = 0.5;
    const double D = 1.0;

    const double invDx2 = 1.0 / (dx * dx);
    const double invDy2 = 1.0 / (dy * dy);
    const double invDz2 = 1.0 / (dz * dz);
    const double factor = dt * D;

    const size_t gridSize = nx * ny * nz;

    double* cold = allocateAligned(gridSize);
    double* cnew = allocateAligned(gridSize);
    double* mu = allocateAligned(gridSize);

    printf("Initializing concentration field...\n");
    printf("Running Cahn-Hilliard simulation...\n");

    omp_set_dynamic(0);

    std::chrono::high_resolution_clock::time_point start{};
    std::chrono::high_resolution_clock::time_point end{};

    // One persistent team for initialization and all time steps: avoids
    // fork/join overhead per phase, keeps the static partitioning (and
    // hence NUMA/cache locality) identical across phases, and uses only
    // the two necessary barriers per step (end of each worksharing loop).
#pragma omp parallel
    {
        initializeConcentration(cold, nx, ny, nz, gridSize);

#pragma omp single
        { start = std::chrono::high_resolution_clock::now(); }

        for (int t = 0; t < iterations; ++t) {
            computeChemicalPotential(cold, mu, nx, ny, nz, invDx2, invDy2, invDz2, gamma, e_AA,
                                     e_BB, e_AB);
            cahnHilliardUpdate(cnew, cold, mu, nx, ny, nz, factor, invDx2, invDy2, invDz2);
#pragma omp single
            { std::swap(cold, cnew); }
        }

#pragma omp single
        { end = std::chrono::high_resolution_clock::now(); }
    }

    const long long elapsedMs =
        std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();

    printf("Computation time: %lld ms\n", elapsedMs);

    const double cellUpdates = static_cast<double>(gridSize) * iterations;
    const double mcups = elapsedMs > 0 ? cellUpdates / (elapsedMs / 1000.0) / 1e6 : 0.0;
    printf("Performance: %.3f MCellUpdates/s\n", mcups);

    int ret = 0;
    if (printResults) {
        const std::vector<double> result(cold, cold + gridSize);
        print_results(result, "Concentration");
    }

    if (validate) {
        printf("Validating result...\n");
        const bool valid = validateResult(cold, gridSize);
        if (valid) {
            printf("Validation: PASSED\n");
        } else {
            printf("Validation: FAILED\n");
            ret = 1;
        }
    }

    std::free(cold);
    std::free(cnew);
    std::free(mu);
    return ret;
}
