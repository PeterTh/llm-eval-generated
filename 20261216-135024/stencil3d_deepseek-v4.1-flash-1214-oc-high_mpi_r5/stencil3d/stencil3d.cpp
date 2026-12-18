#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <mpi.h>

#include "../common/results_output.hpp"

using Real = double;

// 3D index calculation
inline constexpr size_t idx3(const size_t x, const size_t y, const size_t z, const size_t nx, const size_t ny) noexcept {
    return z * (nx * ny) + y * nx + x;
}

static void initializeGrid(std::vector<Real>& grid, const size_t nx, const size_t ny,
                           const size_t z0, const size_t local_nz) {
    const size_t plane = nx * ny;
    for (size_t lz = 0; lz < local_nz; ++lz) {
        const size_t gz = z0 + lz;
        Real* const dst = grid.data() + (lz + 1) * plane;
        for (size_t y = 0; y < ny; ++y) {
            for (size_t x = 0; x < nx; ++x) {
                const size_t idx = idx3(x, y, gz, nx, ny);
                dst[y * nx + x] = (idx % 19) * 1.0;
            }
        }
    }
}

static inline void computePlane(const Real* __restrict__ in,
                                Real* __restrict__ out,
                                const size_t p,
                                const size_t nx, const size_t ny,
                                const size_t gz, const size_t nz) {
    const size_t plane = nx * ny;
    const Real* const src = in + p * plane;
    Real* const dst = out + p * plane;

    if (gz == 0 || gz == nz - 1) {
        std::memcpy(dst, src, plane * sizeof(Real));
        return;
    }

    // Copy boundary rows (y = 0 and y = ny - 1)
    std::memcpy(dst, src, nx * sizeof(Real));
    std::memcpy(dst + (ny - 1) * nx, src + (ny - 1) * nx, nx * sizeof(Real));

    const Real* const below = in + (p - 1) * plane;
    const Real* const above = in + (p + 1) * plane;

    for (size_t y = 1; y + 1 < ny; ++y) {
        const size_t row = y * nx;
        dst[row] = src[row];
        dst[row + nx - 1] = src[row + nx - 1];
        for (size_t x = 1; x + 1 < nx; ++x) {
            const size_t i = row + x;
            const Real center = src[i];
            const Real left = src[i - 1];
            const Real right = src[i + 1];
            const Real front = src[i - nx];
            const Real back = src[i + nx];
            const Real bottom = below[i];
            const Real top = above[i];
            dst[i] = (center + left + right + front + back + bottom + top) / 7.0;
        }
    }
}

static void stencilIteration(std::vector<Real>& input,
                             std::vector<Real>& output,
                             const size_t nx, const size_t ny, const size_t nz,
                             const size_t z0, const size_t local_nz,
                             const int prev, const int next, MPI_Comm comm) {
    if (local_nz == 0) return;
    const size_t plane = nx * ny;
    Real* const in = input.data();

    MPI_Request reqs[4];
    int nreq = 0;

    if (prev >= 0) {
        MPI_Irecv(in, plane, MPI_DOUBLE, prev, 10, comm, &reqs[nreq++]);
    }
    if (next >= 0) {
        MPI_Irecv(in + (local_nz + 1) * plane, plane, MPI_DOUBLE, next, 20, comm, &reqs[nreq++]);
    }
    if (prev >= 0) {
        MPI_Isend(in + plane, plane, MPI_DOUBLE, prev, 20, comm, &reqs[nreq++]);
    }
    if (next >= 0) {
        MPI_Isend(in + local_nz * plane, plane, MPI_DOUBLE, next, 10, comm, &reqs[nreq++]);
    }

    // Compute planes that do not depend on halo data while communication is in flight.
    for (size_t p = 2; p + 1 <= local_nz; ++p) {
        const size_t gz = z0 + (p - 1);
        computePlane(in, output.data(), p, nx, ny, gz, nz);
    }

    if (nreq > 0) MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE);

    computePlane(in, output.data(), 1, nx, ny, z0, nz);
    if (local_nz > 1) {
        computePlane(in, output.data(), local_nz, nx, ny, z0 + local_nz - 1, nz);
    }
}

static bool validateResult(const std::vector<Real>& grid) {
    for (const auto& val : grid) {
        if (std::isnan(val) || std::isinf(val)) {
            printf("Validation failed: found NaN or Inf value\n");
            return false;
        }
    }

    Real minVal = grid[0];
    Real maxVal = grid[0];
    for (const auto& val : grid) {
        minVal = std::min(minVal, val);
        maxVal = std::max(maxVal, val);
    }

    printf("Value range: [%.6f, %.6f]\n", minVal, maxVal);

    if (maxVal > 1e6 || minVal < -1e6) {
        printf("Validation failed: values out of expected range\n");
        return false;
    }

    return true;
}

static void printUsage(const char* progName) {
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
    MPI_Init(&argc, &argv);
    int rank = 0, nranks = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);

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
            if (rank == 0) printUsage(argv[0]);
            MPI_Finalize();
            return 0;
        } else {
            if (rank == 0) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 1;
        }
    }

    if (ny == 0) ny = nx;
    if (nz == 0) nz = nx;

    if (rank == 0) {
        printf("3D Stencil Benchmark\n");
        printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
        printf("Iterations: %d\n", iterations);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // Partition z planes among ranks
    const size_t base = nz / (size_t)nranks;
    const size_t rem = nz % (size_t)nranks;
    const size_t z0 = (size_t)rank * base + (rank < (int)rem ? (size_t)rank : rem);
    const size_t local_nz = base + ((size_t)rank < rem ? 1 : 0);

    auto countOf = [&](int r) -> size_t {
        return base + ((size_t)r < rem ? 1 : 0);
    };
    int prev = -1, next = -1;
    if (local_nz > 0) {
        for (int r = rank - 1; r >= 0; --r) {
            if (countOf(r) > 0) { prev = r; break; }
        }
        for (int r = rank + 1; r < nranks; ++r) {
            if (countOf(r) > 0) { next = r; break; }
        }
    }

    const size_t plane = nx * ny;
    const size_t localSize = (local_nz + 2) * plane;

    std::vector<Real> grid1(localSize);
    std::vector<Real> grid2(localSize);

    if (rank == 0) printf("Initializing grid...\n");
    initializeGrid(grid1, nx, ny, z0, local_nz);

    if (rank == 0) printf("Running stencil computation...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    for (int iter = 0; iter < iterations; ++iter) {
        if (iter % 2 == 0) {
            stencilIteration(grid1, grid2, nx, ny, nz, z0, local_nz, prev, next, MPI_COMM_WORLD);
        } else {
            stencilIteration(grid2, grid1, nx, ny, nz, z0, local_nz, prev, next, MPI_COMM_WORLD);
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    long local_ms = duration.count();
    long max_ms = 0;
    MPI_Reduce(&local_ms, &max_ms, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

    std::vector<Real>& finalLocal = (iterations % 2 == 0) ? grid1 : grid2;

    if (rank == 0) {
        printf("Computation time: %ld ms\n", max_ms);

        double cellUpdates = (double)((nx-2) * (ny-2) * (nz-2)) * iterations;
        double mcups = cellUpdates / (max_ms / 1000.0) / 1e6;
        printf("Performance: %.3f MCellUpdates/s\n", mcups);
    }

    if (printResults || validate) {
        std::vector<int> counts(nranks), displs(nranks);
        for (int r = 0; r < nranks; ++r) {
            const size_t cz = countOf(r);
            const size_t startZ = (size_t)r * base + (r < (int)rem ? (size_t)r : rem);
            counts[r] = (int)(cz * plane);
            displs[r] = (int)(startZ * plane);
        }

        std::vector<Real> fullGrid;
        if (rank == 0) fullGrid.resize(nx * ny * nz);

        const Real* sendbuf = finalLocal.data() + plane;
        Real* recvbuf = (rank == 0) ? fullGrid.data() : nullptr;
        MPI_Gatherv(sendbuf, counts[rank], MPI_DOUBLE,
                    recvbuf, counts.data(), displs.data(), MPI_DOUBLE,
                    0, MPI_COMM_WORLD);

        if (rank == 0) {
            if (printResults) {
                print_results(fullGrid, "Grid");
            }

            if (validate) {
                printf("Validating result...\n");
                bool valid = validateResult(fullGrid);
                if (valid) {
                    printf("Validation: PASSED\n");
                    MPI_Finalize();
                    return 0;
                } else {
                    printf("Validation: FAILED\n");
                    MPI_Finalize();
                    return 1;
                }
            }
        }
    }

    MPI_Finalize();
    return 0;
}
