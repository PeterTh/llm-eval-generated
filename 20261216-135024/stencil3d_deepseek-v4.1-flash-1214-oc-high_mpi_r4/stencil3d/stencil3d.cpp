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

void initializeGrid(std::vector<Real>& grid, const size_t nx, const size_t ny,
                    const size_t z0, const size_t lz) {
    const size_t planeSize = nx * ny;
    for (size_t k = 0; k < lz; ++k) {
        const size_t gz = z0 + k;
        Real* plane = grid.data() + (k + 1) * planeSize;
        for (size_t y = 0; y < ny; ++y) {
            const size_t rowBase = gz * planeSize + y * nx;
            for (size_t x = 0; x < nx; ++x) {
                const size_t gidx = rowBase + x;
                plane[y * nx + x] = (gidx % 19) * 1.0;
            }
        }
    }
}

// 7-point stencil computation for the owned z slab (with one halo plane on each side)
void stencilIteration(const std::vector<Real>& input,
                      std::vector<Real>& output,
                      const size_t nx, const size_t ny, const size_t nz,
                      const size_t z0, const size_t lz) {
    const size_t planeSize = nx * ny;

    for (size_t k = 0; k < lz; ++k) {
        const size_t gz = z0 + k;
        const Real* inPlane = input.data() + (k + 1) * planeSize;
        Real* outPlane = output.data() + (k + 1) * planeSize;

        if (gz == 0 || gz == nz - 1) {
            std::memcpy(outPlane, inPlane, planeSize * sizeof(Real));
            continue;
        }

        const Real* bottom = input.data() + k * planeSize;
        const Real* top = input.data() + (k + 2) * planeSize;

        // Copy x/y boundary values for this interior z plane
        std::memcpy(outPlane, inPlane, nx * sizeof(Real));
        std::memcpy(outPlane + (ny - 1) * nx, inPlane + (ny - 1) * nx, nx * sizeof(Real));
        for (size_t y = 1; y < ny - 1; ++y) {
            const size_t row = y * nx;
            outPlane[row] = inPlane[row];
            outPlane[row + nx - 1] = inPlane[row + nx - 1];
        }

        for (size_t y = 1; y < ny - 1; ++y) {
            const size_t row = y * nx;
            const Real* inRow = inPlane + row;
            const Real* bRow = bottom + row;
            const Real* tRow = top + row;
            Real* outRow = outPlane + row;

            for (size_t x = 1; x < nx - 1; ++x) {
                const Real center = inRow[x];
                const Real left = inRow[x - 1];
                const Real right = inRow[x + 1];
                const Real front = inRow[x - nx];
                const Real back = inRow[x + nx];
                const Real bot = bRow[x];
                const Real tp = tRow[x];

                // Simple averaging stencil
                outRow[x] = (center + left + right + front + back + bot + tp) / 7.0;
            }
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
    MPI_Init(&argc, &argv);

    int rank = 0;
    int nprocs = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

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

    // Distribute the z dimension across ranks
    const size_t base = nz / static_cast<size_t>(nprocs);
    const size_t rem = nz % static_cast<size_t>(nprocs);
    const size_t r = static_cast<size_t>(rank);
    const size_t z0 = r * base + std::min(r, rem);
    const size_t lz = base + (r < rem ? 1 : 0);
    const size_t activeRanks = std::min<size_t>(nz, static_cast<size_t>(nprocs));
    const bool active = (lz > 0);

    const size_t planeSize = nx * ny;
    const size_t slabSize = planeSize * (lz + 2);

    // Allocate local slabs (double buffering), one halo plane on each z side
    std::vector<Real> grid1(slabSize, 0.0);
    std::vector<Real> grid2(slabSize, 0.0);

    // Initialize
    if (rank == 0) printf("Initializing grid...\n");
    if (active) {
        initializeGrid(grid1, nx, ny, z0, lz);
    }

    // Run stencil iterations
    if (rank == 0) printf("Running stencil computation...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    double startTime = MPI_Wtime();

    const int nextRank = (active && r + 1 < activeRanks) ? static_cast<int>(r + 1) : MPI_PROC_NULL;
    const int prevRank = (active && r > 0) ? static_cast<int>(r - 1) : MPI_PROC_NULL;

    for (int iter = 0; iter < iterations; ++iter) {
        std::vector<Real>& in = (iter % 2 == 0) ? grid1 : grid2;
        std::vector<Real>& out = (iter % 2 == 0) ? grid2 : grid1;

        if (active) {
            Real* topOwned = in.data() + lz * planeSize;      // send to next rank
            Real* bottomHalo = in.data();                     // receive from prev rank
            Real* bottomOwned = in.data() + planeSize;        // send to prev rank
            Real* topHalo = in.data() + (lz + 1) * planeSize; // receive from next rank

            MPI_Sendrecv(topOwned, static_cast<int>(planeSize), MPI_DOUBLE, nextRank, 10,
                         bottomHalo, static_cast<int>(planeSize), MPI_DOUBLE, prevRank, 10,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Sendrecv(bottomOwned, static_cast<int>(planeSize), MPI_DOUBLE, prevRank, 11,
                         topHalo, static_cast<int>(planeSize), MPI_DOUBLE, nextRank, 11,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);

            stencilIteration(in, out, nx, ny, nz, z0, lz);
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double endTime = MPI_Wtime();

    double localElapsed = endTime - startTime;
    double maxElapsed = 0.0;
    MPI_Reduce(&localElapsed, &maxElapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    long long durationMs = static_cast<long long>(maxElapsed * 1000.0);

    if (rank == 0) {
        printf("Computation time: %lld ms\n", durationMs);

        // Calculate performance metrics
        double cellUpdates = (double)((nx-2) * (ny-2) * (nz-2)) * iterations;
        double mcups = cellUpdates / (durationMs / 1000.0) / 1e6;  // Million cell updates per second
        printf("Performance: %.3f MCellUpdates/s\n", mcups);
    }

    // Gather the final grid on rank 0 when whole-grid output/validation is needed
    const std::vector<Real>& finalSlab = (iterations % 2 == 0) ? grid1 : grid2;
    std::vector<Real> finalGrid;

    if (printResults || validate) {
        std::vector<int> counts(static_cast<size_t>(nprocs), 0);
        std::vector<int> displs(static_cast<size_t>(nprocs), 0);
        for (int p = 0; p < nprocs; ++p) {
            const size_t rp = static_cast<size_t>(p);
            const size_t zp0 = rp * base + std::min(rp, rem);
            const size_t lzp = base + (rp < rem ? 1 : 0);
            counts[rp] = static_cast<int>(planeSize * lzp);
            displs[rp] = static_cast<int>(zp0 * planeSize);
        }
        const size_t count = active ? planeSize * lz : 0;

        if (rank == 0) {
            finalGrid.resize(nx * ny * nz);
        }

        const Real* sendPtr = active ? finalSlab.data() + planeSize : finalSlab.data();
        Real* recvPtr = (rank == 0) ? finalGrid.data() : nullptr;

        MPI_Gatherv(sendPtr, static_cast<int>(count), MPI_DOUBLE,
                    recvPtr, counts.data(), displs.data(), MPI_DOUBLE,
                    0, MPI_COMM_WORLD);

        if (rank == 0) {
            if (printResults) {
                print_results(finalGrid, "Grid");
            }

            if (validate) {
                printf("Validating result...\n");
                bool valid = validateResult(finalGrid, nx, ny, nz);

                if (valid) {
                    printf("Validation: PASSED\n");
                } else {
                    printf("Validation: FAILED\n");
                }
            }
        }
    }

    int localExit = 0;
    if (validate && rank == 0) {
        // Recompute validity flag for exit status without extra output
        bool ok = true;
        for (const auto& val : finalGrid) {
            if (std::isnan(val) || std::isinf(val)) { ok = false; break; }
        }
        if (ok) {
            Real minVal = finalGrid[0];
            Real maxVal = finalGrid[0];
            for (const auto& val : finalGrid) {
                minVal = std::min(minVal, val);
                maxVal = std::max(maxVal, val);
            }
            if (maxVal > 1e6 || minVal < -1e6) ok = false;
        }
        localExit = ok ? 0 : 1;
    }
    int globalExit = 0;
    if (validate) {
        MPI_Reduce(&localExit, &globalExit, 1, MPI_INT, MPI_MAX, 0, MPI_COMM_WORLD);
    }

    MPI_Finalize();
    return globalExit;
}
