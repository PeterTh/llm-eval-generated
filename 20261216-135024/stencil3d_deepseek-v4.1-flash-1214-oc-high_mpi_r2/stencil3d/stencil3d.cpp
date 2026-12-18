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

struct Domain {
    size_t nx = 0, ny = 0, nz = 0;
    size_t x0 = 0, y0 = 0, z0 = 0;
    size_t lx = 0, ly = 0, lz = 0;
    size_t ldx = 0, ldy = 0, ldz = 0;
    size_t strideY = 0, strideZ = 0;
    int rank = 0, size = 1;
    int coords[3] = {0, 0, 0};
};

inline size_t localIdx(const Domain& d, const size_t x, const size_t y, const size_t z) noexcept {
    return z * d.strideZ + y * d.strideY + x;
}

void initializeGrid(std::vector<Real>& grid, const Domain& d) {
    const size_t nx = d.nx;
    const size_t ny = d.ny;
    for (size_t z = 1; z <= d.lz; ++z) {
        const size_t gz = d.z0 + z - 1;
        for (size_t y = 1; y <= d.ly; ++y) {
            const size_t gy = d.y0 + y - 1;
            const size_t gbase = gz * (nx * ny) + gy * nx;
            const size_t lbase = z * d.strideZ + y * d.strideY;
            for (size_t x = 1; x <= d.lx; ++x) {
                const size_t gx = d.x0 + x - 1;
                const size_t gidx = gbase + gx;
                grid[lbase + x] = (gidx % 19) * 1.0;
            }
        }
    }
}

// 7-point stencil computation on the owned interior of the local subdomain
void stencilIteration(const std::vector<Real>& input,
                      std::vector<Real>& output,
                      const Domain& d) {
    const Real* __restrict in = input.data();
    Real* __restrict out = output.data();
    const size_t strideY = d.strideY;
    const size_t strideZ = d.strideZ;

    const size_t gxBeginLocal = 1 + ((d.x0 == 0) ? 1 : 0);
    const size_t gxEndLocal = d.lx - ((d.x0 + d.lx == d.nx) ? 1 : 0);
    const size_t gyBeginLocal = 1 + ((d.y0 == 0) ? 1 : 0);
    const size_t gyEndLocal = d.ly - ((d.y0 + d.ly == d.ny) ? 1 : 0);
    const size_t gzBeginLocal = 1 + ((d.z0 == 0) ? 1 : 0);
    const size_t gzEndLocal = d.lz - ((d.z0 + d.lz == d.nz) ? 1 : 0);

    // Rows on the global z or y boundary are simply copied
    for (size_t z = 1; z <= d.lz; ++z) {
        const bool zBoundary = (z < gzBeginLocal) || (z > gzEndLocal);
        for (size_t y = 1; y <= d.ly; ++y) {
            const bool yBoundary = (y < gyBeginLocal) || (y > gyEndLocal);
            const size_t base = z * strideZ + y * strideY;
            if (zBoundary || yBoundary) {
                std::memcpy(&out[base + 1], &in[base + 1], d.lx * sizeof(Real));
            } else {
                for (size_t x = 1; x <= d.lx; ++x) {
                    const size_t idx = base + x;
                    if (x < gxBeginLocal || x > gxEndLocal) {
                        out[idx] = in[idx];
                    } else {
                        const Real center = in[idx];
                        const Real left = in[idx - 1];
                        const Real right = in[idx + 1];
                        const Real front = in[idx - strideY];
                        const Real back = in[idx + strideY];
                        const Real bottom = in[idx - strideZ];
                        const Real top = in[idx + strideZ];
                        out[idx] = (center + left + right + front + back + bottom + top) / 7.0;
                    }
                }
            }
        }
    }
}

struct FaceTypes {
    MPI_Datatype sendNeg[3];
    MPI_Datatype sendPos[3];
    MPI_Datatype recvNeg[3];
    MPI_Datatype recvPos[3];
};

static MPI_Datatype makeFaceType(const int full[3], const int sub[3], const int start[3]) {
    MPI_Datatype t;
    MPI_Type_create_subarray(3, full, sub, start, MPI_ORDER_C, MPI_DOUBLE, &t);
    MPI_Type_commit(&t);
    return t;
}

void createFaceTypes(const Domain& d, FaceTypes& ft) {
    const int full[3] = {
        static_cast<int>(d.ldz),
        static_cast<int>(d.ldy),
        static_cast<int>(d.ldx)
    };
    const int lz = static_cast<int>(d.lz);
    const int ly = static_cast<int>(d.ly);
    const int lx = static_cast<int>(d.lx);

    // X dimension (dim 0)
    {
        const int sub[3] = {lz, ly, 1};
        const int sNeg[3] = {1, 1, 1};
        const int sPos[3] = {1, 1, lx};
        const int rNeg[3] = {1, 1, 0};
        const int rPos[3] = {1, 1, lx + 1};
        ft.sendNeg[0] = makeFaceType(full, sub, sNeg);
        ft.sendPos[0] = makeFaceType(full, sub, sPos);
        ft.recvNeg[0] = makeFaceType(full, sub, rNeg);
        ft.recvPos[0] = makeFaceType(full, sub, rPos);
    }
    // Y dimension (dim 1)
    {
        const int sub[3] = {lz, 1, lx};
        const int sNeg[3] = {1, 1, 1};
        const int sPos[3] = {1, ly, 1};
        const int rNeg[3] = {1, 0, 1};
        const int rPos[3] = {1, ly + 1, 1};
        ft.sendNeg[1] = makeFaceType(full, sub, sNeg);
        ft.sendPos[1] = makeFaceType(full, sub, sPos);
        ft.recvNeg[1] = makeFaceType(full, sub, rNeg);
        ft.recvPos[1] = makeFaceType(full, sub, rPos);
    }
    // Z dimension (dim 2)
    {
        const int sub[3] = {1, ly, lx};
        const int sNeg[3] = {1, 1, 1};
        const int sPos[3] = {lz, 1, 1};
        const int rNeg[3] = {0, 1, 1};
        const int rPos[3] = {lz + 1, 1, 1};
        ft.sendNeg[2] = makeFaceType(full, sub, sNeg);
        ft.sendPos[2] = makeFaceType(full, sub, sPos);
        ft.recvNeg[2] = makeFaceType(full, sub, rNeg);
        ft.recvPos[2] = makeFaceType(full, sub, rPos);
    }
}

void freeFaceTypes(FaceTypes& ft) {
    for (int i = 0; i < 3; ++i) {
        MPI_Type_free(&ft.sendNeg[i]);
        MPI_Type_free(&ft.sendPos[i]);
        MPI_Type_free(&ft.recvNeg[i]);
        MPI_Type_free(&ft.recvPos[i]);
    }
}

void exchangeHalos(std::vector<Real>& grid,
                   const FaceTypes& ft,
                   MPI_Comm cart,
                   const int src[3],
                   const int dst[3]) {
    MPI_Request reqs[12];
    int n = 0;
    Real* buf = grid.data();

    for (int dim = 0; dim < 3; ++dim) {
        if (src[dim] != MPI_PROC_NULL) {
            MPI_Irecv(buf, 1, ft.recvNeg[dim], src[dim], dim, cart, &reqs[n++]);
            MPI_Isend(buf, 1, ft.sendNeg[dim], src[dim], dim, cart, &reqs[n++]);
        }
        if (dst[dim] != MPI_PROC_NULL) {
            MPI_Irecv(buf, 1, ft.recvPos[dim], dst[dim], dim, cart, &reqs[n++]);
            MPI_Isend(buf, 1, ft.sendPos[dim], dst[dim], dim, cart, &reqs[n++]);
        }
    }
    MPI_Waitall(n, reqs, MPI_STATUSES_IGNORE);
}

void printUsage(const char* progName, const int rank) {
    if (rank != 0) return;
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

// Distributed validation with identical reporting semantics to the original
bool validateResult(const std::vector<Real>& grid, const Domain& d, MPI_Comm comm) {
    bool localBad = false;
    Real localMin = 0.0;
    Real localMax = 0.0;
    bool hasValue = false;

    for (size_t z = 1; z <= d.lz; ++z) {
        for (size_t y = 1; y <= d.ly; ++y) {
            const size_t base = z * d.strideZ + y * d.strideY;
            for (size_t x = 1; x <= d.lx; ++x) {
                const Real val = grid[base + x];
                if (std::isnan(val) || std::isinf(val)) {
                    localBad = true;
                }
                if (!hasValue) {
                    localMin = localMax = val;
                    hasValue = true;
                } else {
                    localMin = std::min(localMin, val);
                    localMax = std::max(localMax, val);
                }
            }
        }
    }

    int bad = localBad ? 1 : 0;
    int anyBad = 0;
    MPI_Allreduce(&bad, &anyBad, 1, MPI_INT, MPI_MAX, comm);
    if (anyBad) {
        if (d.rank == 0) {
            printf("Validation failed: found NaN or Inf value\n");
        }
        return false;
    }

    // Every rank owns at least one cell in normal configurations; guard empty
    // subdomains by substituting neutral values.
    if (!hasValue) {
        localMin = 1e300;
        localMax = -1e300;
    }
    Real globalMin = 0.0;
    Real globalMax = 0.0;
    MPI_Allreduce(&localMin, &globalMin, 1, MPI_DOUBLE, MPI_MIN, comm);
    MPI_Allreduce(&localMax, &globalMax, 1, MPI_DOUBLE, MPI_MAX, comm);

    if (d.rank == 0) {
        printf("Value range: [%.6f, %.6f]\n", globalMin, globalMax);
        if (globalMax > 1e6 || globalMin < -1e6) {
            printf("Validation failed: values out of expected range\n");
        }
    }

    int rangeFail = (globalMax > 1e6 || globalMin < -1e6) ? 1 : 0;
    if (rangeFail) return false;
    return true;
}

void gatherGrid(const std::vector<Real>& grid, const Domain& d, MPI_Comm cart, std::vector<Real>& globalGrid) {
    const size_t localCount = d.lx * d.ly * d.lz;
    std::vector<Real> local(localCount);
    size_t pos = 0;
    for (size_t z = 1; z <= d.lz; ++z) {
        for (size_t y = 1; y <= d.ly; ++y) {
            const size_t base = z * d.strideZ + y * d.strideY;
            std::memcpy(&local[pos], &grid[base + 1], d.lx * sizeof(Real));
            pos += d.lx;
        }
    }

    std::vector<int> recvCounts;
    std::vector<int> displs;
    std::vector<Real> gathered;
    int cartDims[3] = {1, 1, 1};

    if (d.rank == 0) {
        recvCounts.resize(d.size);
        displs.resize(d.size);
        int cartPeriods[3], cartCoords[3];
        MPI_Cart_get(cart, 3, cartDims, cartPeriods, cartCoords);
        size_t total = 0;
        for (int r = 0; r < d.size; ++r) {
            int c[3];
            MPI_Cart_coords(cart, r, 3, c);
            const size_t x0 = d.nx * static_cast<size_t>(c[0]) / static_cast<size_t>(cartDims[0]);
            const size_t x1 = d.nx * static_cast<size_t>(c[0] + 1) / static_cast<size_t>(cartDims[0]);
            const size_t y0 = d.ny * static_cast<size_t>(c[1]) / static_cast<size_t>(cartDims[1]);
            const size_t y1 = d.ny * static_cast<size_t>(c[1] + 1) / static_cast<size_t>(cartDims[1]);
            const size_t z0 = d.nz * static_cast<size_t>(c[2]) / static_cast<size_t>(cartDims[2]);
            const size_t z1 = d.nz * static_cast<size_t>(c[2] + 1) / static_cast<size_t>(cartDims[2]);
            const size_t cnt = (x1 - x0) * (y1 - y0) * (z1 - z0);
            recvCounts[r] = static_cast<int>(cnt);
            displs[r] = static_cast<int>(total);
            total += cnt;
        }
        gathered.resize(total);
    }

    MPI_Gatherv(local.data(), static_cast<int>(localCount), MPI_DOUBLE,
                d.rank == 0 ? gathered.data() : nullptr,
                d.rank == 0 ? recvCounts.data() : nullptr,
                d.rank == 0 ? displs.data() : nullptr,
                MPI_DOUBLE, 0, cart);

    if (d.rank == 0) {
        globalGrid.assign(d.nx * d.ny * d.nz, 0.0);
        for (int r = 0; r < d.size; ++r) {
            int c[3];
            MPI_Cart_coords(cart, r, 3, c);
            const size_t x0 = d.nx * static_cast<size_t>(c[0]) / static_cast<size_t>(cartDims[0]);
            const size_t x1 = d.nx * static_cast<size_t>(c[0] + 1) / static_cast<size_t>(cartDims[0]);
            const size_t y0 = d.ny * static_cast<size_t>(c[1]) / static_cast<size_t>(cartDims[1]);
            const size_t y1 = d.ny * static_cast<size_t>(c[1] + 1) / static_cast<size_t>(cartDims[1]);
            const size_t z0 = d.nz * static_cast<size_t>(c[2]) / static_cast<size_t>(cartDims[2]);
            const size_t z1 = d.nz * static_cast<size_t>(c[2] + 1) / static_cast<size_t>(cartDims[2]);
            const size_t rlx = x1 - x0;
            const size_t rly = y1 - y0;
            const size_t rlz = z1 - z0;
            const Real* src = &gathered[static_cast<size_t>(displs[r])];
            size_t p = 0;
            for (size_t z = 0; z < rlz; ++z) {
                for (size_t y = 0; y < rly; ++y) {
                    std::memcpy(&globalGrid[idx3(x0, y0 + y, z0 + z, d.nx, d.ny)],
                                &src[p], rlx * sizeof(Real));
                    p += rlx;
                }
            }
        }
    }
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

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
            printUsage(argv[0], rank);
            MPI_Finalize();
            return 0;
        } else {
            if (rank == 0) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0], rank);
            }
            MPI_Finalize();
            return 1;
        }
    }

    if (ny == 0) ny = nx;
    if (nz == 0) nz = nx;

    // Choose a balanced 3D Cartesian decomposition. Sort so the largest factor
    // is assigned to Z (contiguous slabs) for better memory locality.
    int dims[3] = {0, 0, 0};
    MPI_Dims_create(size, 3, dims);
    std::sort(dims, dims + 3);
    int periods[3] = {0, 0, 0};
    MPI_Comm cart;
    MPI_Cart_create(MPI_COMM_WORLD, 3, dims, periods, 0, &cart);

    Domain d;
    d.nx = nx; d.ny = ny; d.nz = nz;
    d.size = size;
    MPI_Comm_rank(cart, &d.rank);
    MPI_Cart_coords(cart, d.rank, 3, d.coords);

    d.x0 = nx * static_cast<size_t>(d.coords[0]) / static_cast<size_t>(dims[0]);
    const size_t x1 = nx * static_cast<size_t>(d.coords[0] + 1) / static_cast<size_t>(dims[0]);
    d.y0 = ny * static_cast<size_t>(d.coords[1]) / static_cast<size_t>(dims[1]);
    const size_t y1 = ny * static_cast<size_t>(d.coords[1] + 1) / static_cast<size_t>(dims[1]);
    d.z0 = nz * static_cast<size_t>(d.coords[2]) / static_cast<size_t>(dims[2]);
    const size_t z1 = nz * static_cast<size_t>(d.coords[2] + 1) / static_cast<size_t>(dims[2]);
    d.lx = x1 - d.x0;
    d.ly = y1 - d.y0;
    d.lz = z1 - d.z0;
    d.ldx = d.lx + 2;
    d.ldy = d.ly + 2;
    d.ldz = d.lz + 2;
    d.strideY = d.ldx;
    d.strideZ = d.ldx * d.ldy;

    int src[3], dst[3];
    for (int dim = 0; dim < 3; ++dim) {
        MPI_Cart_shift(cart, dim, 1, &src[dim], &dst[dim]);
    }

    if (rank == 0) {
        printf("3D Stencil Benchmark\n");
        printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
        printf("Iterations: %d\n", iterations);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    const size_t localSize = d.ldx * d.ldy * d.ldz;

    // Allocate local grids with halo layers (double buffering)
    std::vector<Real> grid1(localSize);
    std::vector<Real> grid2(localSize);

    // Initialize
    if (rank == 0) printf("Initializing grid...\n");
    initializeGrid(grid1, d);

    FaceTypes ft;
    createFaceTypes(d, ft);

    // Run stencil iterations
    if (rank == 0) printf("Running stencil computation...\n");
    MPI_Barrier(cart);
    auto start = std::chrono::high_resolution_clock::now();

    for (int iter = 0; iter < iterations; ++iter) {
        if (iter % 2 == 0) {
            exchangeHalos(grid1, ft, cart, src, dst);
            stencilIteration(grid1, grid2, d);
        } else {
            exchangeHalos(grid2, ft, cart, src, dst);
            stencilIteration(grid2, grid1, d);
        }
    }

    MPI_Barrier(cart);
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    long local_ms = duration.count();
    long global_ms = 0;
    MPI_Reduce(&local_ms, &global_ms, 1, MPI_LONG, MPI_MAX, 0, cart);

    if (rank == 0) {
        printf("Computation time: %ld ms\n", global_ms);

        // Calculate performance metrics
        double cellUpdates = (double)((nx - 2) * (ny - 2) * (nz - 2)) * iterations;
        double mcups = cellUpdates / (global_ms / 1000.0) / 1e6;  // Million cell updates per second
        printf("Performance: %.3f MCellUpdates/s\n", mcups);
    }

    // Print results for external validation
    const std::vector<Real>& finalGrid = (iterations % 2 == 0) ? grid1 : grid2;
    if (printResults) {
        std::vector<Real> globalGrid;
        gatherGrid(finalGrid, d, cart, globalGrid);
        if (rank == 0) {
            print_results(globalGrid, "Grid");
        }
    }

    // Validation
    if (validate) {
        if (rank == 0) printf("Validating result...\n");
        bool valid = validateResult(finalGrid, d, cart);

        if (rank == 0) {
            if (valid) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
            }
        }
        freeFaceTypes(ft);
        MPI_Comm_free(&cart);
        MPI_Finalize();
        return valid ? 0 : 1;
    }

    freeFaceTypes(ft);
    MPI_Comm_free(&cart);
    MPI_Finalize();
    return 0;
}
