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

// ---------------------------------------------------------------------------
// OpenMP-parallel Cahn-Hilliard benchmark.
//
// Design:
//  * One persistent OpenMP team is used for the whole time-stepping loop
//    (fork/join once, not once per kernel per step).  The work-sharing
//    constructs inside the kernels provide the barriers that separate the
//    chemical-potential stencil from the update stencil and successive
//    time steps.
//  * Work is distributed over contiguous (z,y) rows with schedule(static):
//    each thread owns a contiguous slab of the 3D grid for every kernel and
//    every time step.  This maximises cache/NUMA locality, preserves the
//    parallel first-touch placement established by the (also parallel)
//    initialisation kernel, and minimises false sharing (row granularity).
//  * Buffers are allocated with aligned_alloc (uninitialised, unlike
//    std::vector's zero fill, which would first-touch every page on the
//    main thread's NUMA node).  Parallel initialisation first-touches the
//    pages on the node of the thread that will compute on them.
//  * Two buffers ping-pong by time-step parity, so no shared pointer swap
//    (and no extra barrier) is needed between steps.
//  * Stencils are inlined on raw restrict pointers with the clamped
//    boundary handled by choosing neighbour row pointers (zero offset at
//    a boundary reproduces the original clamped semantics exactly) and
//    scalar code for the x edges.  The interior x-loop is branch-free and
//    vectorisable.  Reciprocal spacings and dt*D are hoisted out of the
//    loops (identical results for the dx=dy=dz=1 used here).
// ---------------------------------------------------------------------------

namespace {

inline double laplacian(const double cv,
                        const double xp, const double xm,
                        const double yp, const double yn,
                        const double zp, const double zn,
                        const double inv_dx2, const double inv_dy2,
                        const double inv_dz2) noexcept {
    return (xp + xm - 2.0 * cv) * inv_dx2 + (yp + yn - 2.0 * cv) * inv_dy2 +
           (zp + zn - 2.0 * cv) * inv_dz2;
}

inline double chemicalPotentialValue(const double cv, const double lap,
                                     const double gamma, const double e_AA,
                                     const double e_BB, const double e_AB) noexcept {
    return 4.5 * ((cv + 1.0) * e_AA + (cv - 1.0) * e_BB - 2.0 * cv * e_AB) +
           3.0 * cv + cv * cv * cv - gamma * lap;
}

// Neighbour row pointers for one (y,z) row: at a clamped boundary the
// offset is zero, i.e. the neighbour is the centre row itself.
struct RowPtrs {
    const double* ym;
    const double* yp;
    const double* zm;
    const double* zp;
};

inline RowPtrs neighbourRows(const double* __restrict__ row, const size_t y,
                             const size_t z, const size_t nx, const size_t ny,
                             const size_t nz) noexcept {
    RowPtrs r;
    r.ym = (y > 0) ? row - nx : row;
    r.yp = (y + 1 < ny) ? row + nx : row;
    const size_t plane = nx * ny;
    r.zm = (z > 0) ? row - plane : row;
    r.zp = (z + 1 < nz) ? row + plane : row;
    return r;
}

// Must be called by all threads of the team (work-sharing construct).
// Parallel first-touch also places pages on the owning thread's NUMA node.
void initializeConcentration(double* __restrict__ c, const size_t nx,
                             const size_t ny, const size_t nz,
                             const size_t vol) {
    const size_t rows = ny * nz;
    const size_t step = (vol > 0) ? (size_t{1299709} % vol) : 0;
#pragma omp for schedule(static)
    for (size_t zy = 0; zy < rows; ++zy) {
        double* __restrict__ row = c + zy * nx;
        // Exact original sequence: (((id+1)*1299709) % vol) / vol, advanced
        // incrementally by 1299709 (mod vol) along the row.
        uint64_t cur = (vol > 0)
            ? (static_cast<uint64_t>(zy * nx + 1) * 1299709ULL) % vol
            : 0;
        for (size_t x = 0; x < nx; ++x) {
            row[x] = -1.0 + 2.0 * (static_cast<double>(cur) / static_cast<double>(vol));
            cur += step;
            if (cur >= vol) cur -= vol;
        }
    }
}

// Chemical potential mu(c).  Work-sharing: implicit barrier at the end.
void computeChemicalPotential(const double* __restrict__ c,
                              double* __restrict__ mu, const size_t nx,
                              const size_t ny, const size_t nz,
                              const double inv_dx2, const double inv_dy2,
                              const double inv_dz2, const double gamma,
                              const double e_AA, const double e_BB,
                              const double e_AB) {
    const size_t rows = ny * nz;
#pragma omp for schedule(static)
    for (size_t zy = 0; zy < rows; ++zy) {
        const size_t z = (ny > 0) ? zy / ny : 0;
        const size_t y = (ny > 0) ? zy % ny : 0;
        const double* __restrict__ crow = c + zy * nx;
        double* __restrict__ mrow = mu + zy * nx;
        const RowPtrs r = neighbourRows(crow, y, z, nx, ny, nz);

        // x = 0 edge (clamped in x).
        {
            const double cv = crow[0];
            const double xp = (nx > 1) ? crow[1] : cv;
            const double lap = laplacian(cv, xp, cv, r.yp[0], r.ym[0], r.zp[0],
                                         r.zm[0], inv_dx2, inv_dy2, inv_dz2);
            mrow[0] = chemicalPotentialValue(cv, lap, gamma, e_AA, e_BB, e_AB);
        }
        // Interior: branch-free, vectorisable.
        if (nx > 2) {
#pragma omp simd
            for (size_t x = 1; x < nx - 1; ++x) {
                const double cv = crow[x];
                const double lap = laplacian(cv, crow[x + 1], crow[x - 1],
                                             r.yp[x], r.ym[x], r.zp[x], r.zm[x],
                                             inv_dx2, inv_dy2, inv_dz2);
                mrow[x] = chemicalPotentialValue(cv, lap, gamma, e_AA, e_BB, e_AB);
            }
        }
        // x = nx-1 edge (clamped in x).
        if (nx > 1) {
            const double cv = crow[nx - 1];
            const double lap = laplacian(cv, cv, crow[nx - 2], r.yp[nx - 1],
                                         r.ym[nx - 1], r.zp[nx - 1], r.zm[nx - 1],
                                         inv_dx2, inv_dy2, inv_dz2);
            mrow[nx - 1] = chemicalPotentialValue(cv, lap, gamma, e_AA, e_BB, e_AB);
        }
    }
}

// Concentration update cnew = cold + dt*D * laplacian(mu).
void cahnHilliardUpdate(double* __restrict__ cnew,
                        const double* __restrict__ cold,
                        const double* __restrict__ mu, const size_t nx,
                        const size_t ny, const size_t nz, const double dtD,
                        const double inv_dx2, const double inv_dy2,
                        const double inv_dz2) {
    const size_t rows = ny * nz;
#pragma omp for schedule(static)
    for (size_t zy = 0; zy < rows; ++zy) {
        const size_t z = (ny > 0) ? zy / ny : 0;
        const size_t y = (ny > 0) ? zy % ny : 0;
        const double* __restrict__ murow = mu + zy * nx;
        const double* __restrict__ crow = cold + zy * nx;
        double* __restrict__ nrow = cnew + zy * nx;
        const RowPtrs r = neighbourRows(murow, y, z, nx, ny, nz);

        {
            const double mv = murow[0];
            const double xp = (nx > 1) ? murow[1] : mv;
            const double lap = laplacian(mv, xp, mv, r.yp[0], r.ym[0], r.zp[0],
                                         r.zm[0], inv_dx2, inv_dy2, inv_dz2);
            nrow[0] = crow[0] + dtD * lap;
        }
        if (nx > 2) {
#pragma omp simd
            for (size_t x = 1; x < nx - 1; ++x) {
                const double mv = murow[x];
                const double lap = laplacian(mv, murow[x + 1], murow[x - 1],
                                             r.yp[x], r.ym[x], r.zp[x], r.zm[x],
                                             inv_dx2, inv_dy2, inv_dz2);
                nrow[x] = crow[x] + dtD * lap;
            }
        }
        if (nx > 1) {
            const double mv = murow[nx - 1];
            const double lap = laplacian(mv, mv, murow[nx - 2], r.yp[nx - 1],
                                         r.ym[nx - 1], r.zp[nx - 1], r.zm[nx - 1],
                                         inv_dx2, inv_dy2, inv_dz2);
            nrow[nx - 1] = crow[nx - 1] + dtD * lap;
        }
    }
}

double* allocateBuffer(const size_t n) {
    constexpr size_t align = 64;
    const size_t bytes = ((n * sizeof(double) + align - 1) / align) * align;
    void* p = std::aligned_alloc(align, bytes == 0 ? align : bytes);
    if (p == nullptr) {
        std::fprintf(stderr, "Allocation failed for %zu elements\n", n);
        std::exit(1);
    }
    return static_cast<double*>(p);
}

bool validateResult(const double* __restrict__ c, const size_t n) {
    if (n == 0) {
        printf("Validation failed: empty field\n");
        return false;
    }
    double minVal = c[0];
    double maxVal = c[0];
    long long bad = 0;
    int vthreads = omp_get_max_threads();
    {
        size_t byWork = n / 8192;
        if (byWork == 0) byWork = 1;
        size_t want = std::min({static_cast<size_t>(vthreads), byWork, size_t{32}});
        vthreads = static_cast<int>(want < 1 ? 1 : want);
    }
#pragma omp parallel for schedule(static) num_threads(vthreads) reduction(min:minVal) reduction(max:maxVal) reduction(+:bad)
    for (size_t i = 0; i < n; ++i) {
        const double val = c[i];
        if (std::isnan(val) || std::isinf(val)) {
            ++bad;
        } else {
            minVal = std::min(minVal, val);
            maxVal = std::max(maxVal, val);
        }
    }
    if (bad > 0) {
        printf("Validation failed: found NaN or Inf value\n");
        return false;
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

    // Physical parameters (unchanged).
    const double dx = 1.0;
    const double dy = 1.0;
    const double dz = 1.0;
    const double dt = 0.01;
    const double e_AA = -(2.0 / 9.0);
    const double e_BB = -(2.0 / 9.0);
    const double e_AB = (2.0 / 9.0);
    const double gamma = 0.5;
    const double D = 1.0;

    const double inv_dx2 = 1.0 / (dx * dx);
    const double inv_dy2 = 1.0 / (dy * dy);
    const double inv_dz2 = 1.0 / (dz * dz);
    const double dtD = dt * D;

    const size_t gridSize = nx * ny * nz;
    const size_t rows = ny * nz;

    // Team size: respect the OpenMP runtime setting (OMP_NUM_THREADS),
    // but do not spawn more threads than there is work for, and cap at 32:
    // this stencil is memory-bandwidth bound, so beyond a few dozen
    // threads extra threads only add barrier/spin overhead (observed
    // directly: 128-256 threads run several times slower than 32 here).
    int numThreads = omp_get_max_threads();
    {
        size_t byWork = gridSize / 8192;
        if (byWork == 0) byWork = 1;
        size_t want = static_cast<size_t>(numThreads);
        want = std::min(want, byWork);
        want = std::min(want, rows == 0 ? size_t{1} : rows);
        want = std::min(want, size_t{32});
        numThreads = static_cast<int>(want < 1 ? 1 : want);
    }

    double* buf0 = allocateBuffer(gridSize);
    double* buf1 = allocateBuffer(gridSize);
    double* mu = allocateBuffer(gridSize);

    // Parallel initialisation (first-touch; same static partitioning and
    // team size as the time-stepping kernels below).
    printf("Initializing concentration field...\n");
#pragma omp parallel num_threads(numThreads)
    {
        initializeConcentration(buf0, nx, ny, nz, gridSize);
    }

    printf("Running Cahn-Hilliard simulation...\n");
    auto start = std::chrono::high_resolution_clock::now();

#pragma omp parallel num_threads(numThreads)
    {
        for (int t = 0; t < iterations; ++t) {
            double* __restrict__ cin = (t & 1) ? buf1 : buf0;
            double* __restrict__ cout = (t & 1) ? buf0 : buf1;
            computeChemicalPotential(cin, mu, nx, ny, nz, inv_dx2, inv_dy2,
                                     inv_dz2, gamma, e_AA, e_BB, e_AB);
            cahnHilliardUpdate(cout, cin, mu, nx, ny, nz, dtD, inv_dx2,
                               inv_dy2, inv_dz2);
            // Implicit barrier at the end of the update makes cout visible
            // as the next step's cin (selected by parity, no pointer swap).
        }
    }

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    printf("Computation time: %ld ms\n", duration.count());

    double cellUpdates = (double)gridSize * iterations;
    double mcups = cellUpdates / (duration.count() / 1000.0) / 1e6;
    printf("Performance: %.3f MCellUpdates/s\n", mcups);

    const double* result = (iterations > 0 && (iterations & 1)) ? buf1 : buf0;

    if (printResults) {
        const std::vector<double> cold(result, result + gridSize);
        print_results(cold, "Concentration");
    }

    bool valid = true;
    if (validate) {
        printf("Validating result...\n");
        valid = validateResult(result, gridSize);
        if (valid) {
            printf("Validation: PASSED\n");
        } else {
            printf("Validation: FAILED\n");
        }
    }

    std::free(buf0);
    std::free(buf1);
    std::free(mu);

    return (validate && !valid) ? 1 : 0;
}
