#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include <mpi.h>

#include "../common/results_output.hpp"

using Real = double;

// Balanced contiguous partition of [0, n) among `parts` chunks.
inline void balancedPartition(const size_t n, const int parts, const int coord,
                              size_t& start, size_t& len) noexcept {
    const size_t p = static_cast<size_t>(parts);
    const size_t c = static_cast<size_t>(coord);
    const size_t base = n / p;
    const size_t rem = n % p;
    len = base + (c < rem ? 1 : 0);
    start = c * base + (c < rem ? c : rem);
}

static void chooseProcessDims(const int nprocs, const size_t grid[3], int dims[3]) {
    dims[0] = dims[1] = dims[2] = 1;
    if (nprocs <= 1) return;

    std::vector<int> factors;
    int rem = nprocs;
    for (int p = 2; static_cast<long long>(p) * p <= rem; ++p) {
        while (rem % p == 0) {
            factors.push_back(p);
            rem /= p;
        }
    }
    if (rem > 1) factors.push_back(rem);
    std::sort(factors.begin(), factors.end(), [](int a, int b) { return a > b; });

    for (int p : factors) {
        int bestWithCapacity = -1;
        int bestAny = -1;
        double bestWithCapacityExtent = -1.0;
        double bestAnyExtent = -1.0;
        for (int d = 0; d < 3; ++d) {
            const double extent = static_cast<double>(grid[d]) / static_cast<double>(dims[d]);
            if (static_cast<long long>(dims[d]) * p <= static_cast<long long>(grid[d])) {
                if (extent > bestWithCapacityExtent) {
                    bestWithCapacityExtent = extent;
                    bestWithCapacity = d;
                }
            }
            if (extent > bestAnyExtent) {
                bestAnyExtent = extent;
                bestAny = d;
            }
        }
        const int chosen = (bestWithCapacity >= 0) ? bestWithCapacity : bestAny;
        dims[chosen] *= p;
    }
}

struct Domain {
    MPI_Comm comm = MPI_COMM_WORLD;
    int rank = 0;
    int size = 1;
    int dims[3] = {1, 1, 1};
    int coords[3] = {0, 0, 0};

    size_t nx = 0, ny = 0, nz = 0;
    size_t x0 = 0, x1 = 0;
    size_t y0 = 0, y1 = 0;
    size_t z0 = 0, z1 = 0;
    size_t lx = 0, ly = 0, lz = 0;

    size_t PX = 2, PY = 2, PZ = 2;
    size_t YS = 2, ZS = 4;

    bool active = false;
    int nbr[6] = {MPI_PROC_NULL, MPI_PROC_NULL, MPI_PROC_NULL,
                  MPI_PROC_NULL, MPI_PROC_NULL, MPI_PROC_NULL};
};

static void buildDomain(Domain& d, const size_t nx, const size_t ny, const size_t nz) {
    d.nx = nx;
    d.ny = ny;
    d.nz = nz;

    MPI_Comm_size(MPI_COMM_WORLD, &d.size);
    MPI_Comm_rank(MPI_COMM_WORLD, &d.rank);

    size_t grid[3] = {nx, ny, nz};
    chooseProcessDims(d.size, grid, d.dims);

    int periods[3] = {0, 0, 0};
    MPI_Cart_create(MPI_COMM_WORLD, 3, d.dims, periods, 0, &d.comm);
    MPI_Comm_rank(d.comm, &d.rank);
    MPI_Cart_coords(d.comm, d.rank, 3, d.coords);

    balancedPartition(nx, d.dims[0], d.coords[0], d.x0, d.lx);
    balancedPartition(ny, d.dims[1], d.coords[1], d.y0, d.ly);
    balancedPartition(nz, d.dims[2], d.coords[2], d.z0, d.lz);
    d.x1 = d.x0 + d.lx;
    d.y1 = d.y0 + d.ly;
    d.z1 = d.z0 + d.lz;

    d.PX = d.lx + 2;
    d.PY = d.ly + 2;
    d.PZ = d.lz + 2;
    d.YS = d.PX;
    d.ZS = d.PX * d.PY;
    d.active = (d.lx > 0 && d.ly > 0 && d.lz > 0);

    if (!d.active) return;

    for (int axis = 0; axis < 3; ++axis) {
        int src = MPI_PROC_NULL;
        int dst = MPI_PROC_NULL;
        MPI_Cart_shift(d.comm, axis, 1, &src, &dst);

        if (src != MPI_PROC_NULL) {
            size_t s = 0, l = 0;
            balancedPartition(grid[axis], d.dims[axis], d.coords[axis] - 1, s, l);
            if (l == 0) src = MPI_PROC_NULL;
        }
        if (dst != MPI_PROC_NULL) {
            size_t s = 0, l = 0;
            balancedPartition(grid[axis], d.dims[axis], d.coords[axis] + 1, s, l);
            if (l == 0) dst = MPI_PROC_NULL;
        }
        d.nbr[axis * 2] = src;
        d.nbr[axis * 2 + 1] = dst;
    }
}

static void initializeGrid(std::vector<Real>& grid, const Domain& d) {
    if (!d.active) return;
    Real* const g = grid.data();
    for (size_t iz = 1; iz <= d.lz; ++iz) {
        const size_t gz = d.z0 + iz - 1;
        const size_t zbase = iz * d.ZS;
        const size_t globalZBase = gz * d.ny;
        for (size_t iy = 1; iy <= d.ly; ++iy) {
            const size_t gy = d.y0 + iy - 1;
            const size_t row = zbase + iy * d.YS;
            const size_t globalRowBase = (globalZBase + gy) * d.nx;
            for (size_t ix = 1; ix <= d.lx; ++ix) {
                const size_t gx = d.x0 + ix - 1;
                const size_t idx = globalRowBase + gx;
                g[row + ix] = static_cast<Real>(idx % 19);
            }
        }
    }
}

struct Exchanger {
    const Domain* dom = nullptr;
    std::array<size_t, 6> faceCount{};
    std::array<std::vector<Real>, 6> sendBuf;
    std::array<std::vector<Real>, 6> recvBuf;

    explicit Exchanger(const Domain& d) : dom(&d) {
        faceCount[0] = faceCount[1] = d.ly * d.lz;
        faceCount[2] = faceCount[3] = d.lx * d.lz;
        faceCount[4] = faceCount[5] = d.lx * d.ly;
        if (d.active) {
            for (int dir = 0; dir < 6; ++dir) {
                sendBuf[dir].resize(faceCount[dir]);
                recvBuf[dir].resize(faceCount[dir]);
            }
        }
    }

    static void packFace(const Domain& d, const std::vector<Real>& in, const int dir,
                         std::vector<Real>& buf) {
        const Real* const a = in.data();
        const size_t YS = d.YS;
        const size_t ZS = d.ZS;
        size_t k = 0;
        switch (dir) {
            case 0: {
                for (size_t iz = 1; iz <= d.lz; ++iz) {
                    const size_t zbase = iz * ZS;
                    for (size_t iy = 1; iy <= d.ly; ++iy)
                        buf[k++] = a[zbase + iy * YS + 1];
                }
                break;
            }
            case 1: {
                const size_t ix = d.lx;
                for (size_t iz = 1; iz <= d.lz; ++iz) {
                    const size_t zbase = iz * ZS;
                    for (size_t iy = 1; iy <= d.ly; ++iy)
                        buf[k++] = a[zbase + iy * YS + ix];
                }
                break;
            }
            case 2: {
                for (size_t iz = 1; iz <= d.lz; ++iz) {
                    const size_t row = iz * ZS + YS;
                    for (size_t ix = 1; ix <= d.lx; ++ix)
                        buf[k++] = a[row + ix];
                }
                break;
            }
            case 3: {
                for (size_t iz = 1; iz <= d.lz; ++iz) {
                    const size_t row = iz * ZS + d.ly * YS;
                    for (size_t ix = 1; ix <= d.lx; ++ix)
                        buf[k++] = a[row + ix];
                }
                break;
            }
            case 4: {
                const size_t zbase = ZS;
                for (size_t iy = 1; iy <= d.ly; ++iy) {
                    const size_t row = zbase + iy * YS;
                    for (size_t ix = 1; ix <= d.lx; ++ix)
                        buf[k++] = a[row + ix];
                }
                break;
            }
            default: {
                const size_t zbase = d.lz * ZS;
                for (size_t iy = 1; iy <= d.ly; ++iy) {
                    const size_t row = zbase + iy * YS;
                    for (size_t ix = 1; ix <= d.lx; ++ix)
                        buf[k++] = a[row + ix];
                }
                break;
            }
        }
    }

    static void unpackFace(const Domain& d, std::vector<Real>& in, const int dir,
                           const std::vector<Real>& buf) {
        Real* const a = in.data();
        const size_t YS = d.YS;
        const size_t ZS = d.ZS;
        size_t k = 0;
        switch (dir) {
            case 0: {
                for (size_t iz = 1; iz <= d.lz; ++iz) {
                    const size_t zbase = iz * ZS;
                    for (size_t iy = 1; iy <= d.ly; ++iy)
                        a[zbase + iy * YS] = buf[k++];
                }
                break;
            }
            case 1: {
                const size_t ix = d.lx + 1;
                for (size_t iz = 1; iz <= d.lz; ++iz) {
                    const size_t zbase = iz * ZS;
                    for (size_t iy = 1; iy <= d.ly; ++iy)
                        a[zbase + iy * YS + ix] = buf[k++];
                }
                break;
            }
            case 2: {
                for (size_t iz = 1; iz <= d.lz; ++iz) {
                    const size_t row = iz * ZS;
                    for (size_t ix = 1; ix <= d.lx; ++ix)
                        a[row + ix] = buf[k++];
                }
                break;
            }
            case 3: {
                for (size_t iz = 1; iz <= d.lz; ++iz) {
                    const size_t row = iz * ZS + (d.ly + 1) * YS;
                    for (size_t ix = 1; ix <= d.lx; ++ix)
                        a[row + ix] = buf[k++];
                }
                break;
            }
            case 4: {
                for (size_t iy = 1; iy <= d.ly; ++iy) {
                    const size_t row = iy * YS;
                    for (size_t ix = 1; ix <= d.lx; ++ix)
                        a[row + ix] = buf[k++];
                }
                break;
            }
            default: {
                const size_t zbase = (d.lz + 1) * ZS;
                for (size_t iy = 1; iy <= d.ly; ++iy) {
                    const size_t row = zbase + iy * YS;
                    for (size_t ix = 1; ix <= d.lx; ++ix)
                        a[row + ix] = buf[k++];
                }
                break;
            }
        }
    }

    void exchange(std::vector<Real>& input) {
        const Domain& d = *dom;
        if (!d.active) return;

        MPI_Request reqs[12];
        int nreq = 0;

        for (int dir = 0; dir < 6; ++dir) {
            if (d.nbr[dir] != MPI_PROC_NULL) {
                MPI_Irecv(recvBuf[dir].data(), static_cast<int>(faceCount[dir]), MPI_DOUBLE,
                          d.nbr[dir], 0, d.comm, &reqs[nreq++]);
            }
        }
        for (int dir = 0; dir < 6; ++dir) {
            if (d.nbr[dir] != MPI_PROC_NULL) {
                packFace(d, input, dir, sendBuf[dir]);
                MPI_Isend(sendBuf[dir].data(), static_cast<int>(faceCount[dir]), MPI_DOUBLE,
                          d.nbr[dir], 0, d.comm, &reqs[nreq++]);
            }
        }
        if (nreq > 0) {
            MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE);
        }
        for (int dir = 0; dir < 6; ++dir) {
            if (d.nbr[dir] != MPI_PROC_NULL) {
                unpackFace(d, input, dir, recvBuf[dir]);
            }
        }
    }
};

// 7-point stencil computation
static void stencilIteration(std::vector<Real>& input,
                             std::vector<Real>& output,
                             const Domain& d,
                             Exchanger& exchanger) {
    if (!d.active) return;

    exchanger.exchange(input);

    const Real* __restrict inp = input.data();
    Real* __restrict outp = output.data();

    const size_t YS = d.YS;
    const size_t ZS = d.ZS;
    const ptrdiff_t sYS = static_cast<ptrdiff_t>(YS);
    const ptrdiff_t sZS = static_cast<ptrdiff_t>(ZS);

    const ptrdiff_t ixS = (d.x0 == 0) ? 2 : 1;
    const ptrdiff_t ixE = (d.x1 == d.nx) ? static_cast<ptrdiff_t>(d.lx) - 1
                                          : static_cast<ptrdiff_t>(d.lx);
    const ptrdiff_t iyS = (d.y0 == 0) ? 2 : 1;
    const ptrdiff_t iyE = (d.y1 == d.ny) ? static_cast<ptrdiff_t>(d.ly) - 1
                                          : static_cast<ptrdiff_t>(d.ly);
    const ptrdiff_t izS = (d.z0 == 0) ? 2 : 1;
    const ptrdiff_t izE = (d.z1 == d.nz) ? static_cast<ptrdiff_t>(d.lz) - 1
                                          : static_cast<ptrdiff_t>(d.lz);

    if (ixS <= ixE && iyS <= iyE && izS <= izE) {
        for (ptrdiff_t iz = izS; iz <= izE; ++iz) {
            const size_t zoff = static_cast<size_t>(iz) * ZS;
            const Real* const zIn = inp + zoff;
            Real* const zOut = outp + zoff;
            for (ptrdiff_t iy = iyS; iy <= iyE; ++iy) {
                const size_t yoff = static_cast<size_t>(iy) * YS;
                const Real* const row = zIn + yoff;
                Real* const orow = zOut + yoff;
                for (ptrdiff_t ix = ixS; ix <= ixE; ++ix) {
                    orow[ix] = (row[ix] + row[ix - 1] + row[ix + 1]
                              + row[ix - sYS] + row[ix + sYS]
                              + row[ix - sZS] + row[ix + sZS]) / 7.0;
                }
            }
        }
    }

    // Copy owned points lying on the global domain boundary.
    if (d.x0 == 0) {
        for (size_t iz = 1; iz <= d.lz; ++iz) {
            const size_t zbase = iz * ZS;
            for (size_t iy = 1; iy <= d.ly; ++iy) {
                const size_t p = zbase + iy * YS + 1;
                outp[p] = inp[p];
            }
        }
    }
    if (d.x1 == d.nx) {
        const size_t ix = d.lx;
        for (size_t iz = 1; iz <= d.lz; ++iz) {
            const size_t zbase = iz * ZS;
            for (size_t iy = 1; iy <= d.ly; ++iy) {
                const size_t p = zbase + iy * YS + ix;
                outp[p] = inp[p];
            }
        }
    }
    if (d.y0 == 0) {
        for (size_t iz = 1; iz <= d.lz; ++iz) {
            const size_t row = iz * ZS + YS;
            for (size_t ix = 1; ix <= d.lx; ++ix) outp[row + ix] = inp[row + ix];
        }
    }
    if (d.y1 == d.ny) {
        for (size_t iz = 1; iz <= d.lz; ++iz) {
            const size_t row = iz * ZS + d.ly * YS;
            for (size_t ix = 1; ix <= d.lx; ++ix) outp[row + ix] = inp[row + ix];
        }
    }
    if (d.z0 == 0) {
        const size_t zbase = ZS;
        for (size_t iy = 1; iy <= d.ly; ++iy) {
            const size_t row = zbase + iy * YS;
            for (size_t ix = 1; ix <= d.lx; ++ix) outp[row + ix] = inp[row + ix];
        }
    }
    if (d.z1 == d.nz) {
        const size_t zbase = d.lz * ZS;
        for (size_t iy = 1; iy <= d.ly; ++iy) {
            const size_t row = zbase + iy * YS;
            for (size_t ix = 1; ix <= d.lx; ++ix) outp[row + ix] = inp[row + ix];
        }
    }
}

static void gatherAndPrintResults(const std::vector<Real>& localGrid,
                                  const Domain& d,
                                  const char* name) {
    const int nprocs = d.size;
    std::vector<int> counts(nprocs, 0);
    std::vector<int> displs(nprocs, 0);
    int totalCount = 0;
    for (int r = 0; r < nprocs; ++r) {
        int rc[3];
        MPI_Cart_coords(d.comm, r, 3, rc);
        size_t sx = 0, lx = 0, sy = 0, ly = 0, sz = 0, lz = 0;
        balancedPartition(d.nx, d.dims[0], rc[0], sx, lx);
        balancedPartition(d.ny, d.dims[1], rc[1], sy, ly);
        balancedPartition(d.nz, d.dims[2], rc[2], sz, lz);
        const size_t cnt = lx * ly * lz;
        counts[r] = static_cast<int>(cnt);
        displs[r] = totalCount;
        totalCount += counts[r];
    }

    std::vector<Real> sendBlock;
    if (d.active) {
        sendBlock.resize(d.lx * d.ly * d.lz);
        size_t k = 0;
        for (size_t iz = 1; iz <= d.lz; ++iz) {
            const size_t zbase = iz * d.ZS;
            for (size_t iy = 1; iy <= d.ly; ++iy) {
                const size_t row = zbase + iy * d.YS;
                for (size_t ix = 1; ix <= d.lx; ++ix)
                    sendBlock[k++] = localGrid[row + ix];
            }
        }
    }

    std::vector<Real> recvBlock;
    const size_t gridSize = d.nx * d.ny * d.nz;
    if (d.rank == 0) recvBlock.resize(gridSize);

    MPI_Gatherv(sendBlock.data(), static_cast<int>(sendBlock.size()), MPI_DOUBLE,
                recvBlock.data(), counts.data(), displs.data(), MPI_DOUBLE,
                0, d.comm);

    if (d.rank == 0) {
        std::vector<Real> fullGrid(gridSize);
        for (int r = 0; r < nprocs; ++r) {
            int rc[3];
            MPI_Cart_coords(d.comm, r, 3, rc);
            size_t sx = 0, lx = 0, sy = 0, ly = 0, sz = 0, lz = 0;
            balancedPartition(d.nx, d.dims[0], rc[0], sx, lx);
            balancedPartition(d.ny, d.dims[1], rc[1], sy, ly);
            balancedPartition(d.nz, d.dims[2], rc[2], sz, lz);
            size_t pos = static_cast<size_t>(displs[r]);
            for (size_t z = 0; z < lz; ++z) {
                const size_t gz = sz + z;
                for (size_t y = 0; y < ly; ++y) {
                    const size_t gy = sy + y;
                    const size_t globalRow = (gz * d.ny + gy) * d.nx + sx;
                    for (size_t x = 0; x < lx; ++x)
                        fullGrid[globalRow + x] = recvBlock[pos++];
                }
            }
        }
        print_results(fullGrid, name);
    }
}

static bool validateResult(const std::vector<Real>& grid, const Domain& d) {
    int localFinite = 1;
    Real localMin = std::numeric_limits<Real>::max();
    Real localMax = std::numeric_limits<Real>::lowest();

    if (d.active) {
        const Real* const g = grid.data();
        for (size_t iz = 1; iz <= d.lz; ++iz) {
            const size_t zbase = iz * d.ZS;
            for (size_t iy = 1; iy <= d.ly; ++iy) {
                const size_t row = zbase + iy * d.YS;
                for (size_t ix = 1; ix <= d.lx; ++ix) {
                    const Real val = g[row + ix];
                    if (!localFinite) continue;
                    if (std::isnan(val) || std::isinf(val)) {
                        localFinite = 0;
                    } else {
                        localMin = std::min(localMin, val);
                        localMax = std::max(localMax, val);
                    }
                }
            }
        }
    }

    int allFinite = 1;
    MPI_Allreduce(&localFinite, &allFinite, 1, MPI_INT, MPI_MIN, d.comm);
    if (!allFinite) {
        if (d.rank == 0) printf("Validation failed: found NaN or Inf value\n");
        return false;
    }

    Real globalMin = 0.0;
    Real globalMax = 0.0;
    MPI_Allreduce(&localMin, &globalMin, 1, MPI_DOUBLE, MPI_MIN, d.comm);
    MPI_Allreduce(&localMax, &globalMax, 1, MPI_DOUBLE, MPI_MAX, d.comm);

    if (d.rank == 0) {
        printf("Value range: [%.6f, %.6f]\n", globalMin, globalMax);
    }

    const bool inRange = !(globalMax > 1e6 || globalMin < -1e6);
    if (!inRange && d.rank == 0) {
        printf("Validation failed: values out of expected range\n");
    }
    return inRange;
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

    int worldRank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &worldRank);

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
            if (worldRank == 0) printUsage(argv[0]);
            MPI_Finalize();
            return 0;
        } else {
            if (worldRank == 0) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 1;
        }
    }

    if (ny == 0) ny = nx;
    if (nz == 0) nz = nx;

    Domain dom;
    buildDomain(dom, nx, ny, nz);

    if (dom.rank == 0) {
        printf("3D Stencil Benchmark\n");
        printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
        printf("Iterations: %d\n", iterations);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    const size_t gridSize = nx * ny * nz;

    // Allocate distributed grids with one-cell halo padding (double buffering)
    const size_t localAllocSize = dom.PZ * dom.PY * dom.PX;
    std::vector<Real> grid1(localAllocSize, 0.0);
    std::vector<Real> grid2(localAllocSize, 0.0);
    (void)gridSize;

    if (dom.rank == 0) printf("Initializing grid...\n");
    initializeGrid(grid1, dom);

    Exchanger exchanger(dom);

    if (dom.rank == 0) printf("Running stencil computation...\n");
    MPI_Barrier(dom.comm);
    auto start = std::chrono::high_resolution_clock::now();

    for (int iter = 0; iter < iterations; ++iter) {
        if (iter % 2 == 0) {
            stencilIteration(grid1, grid2, dom, exchanger);
        } else {
            stencilIteration(grid2, grid1, dom, exchanger);
        }
    }

    MPI_Barrier(dom.comm);
    auto end = std::chrono::high_resolution_clock::now();
    auto localDuration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    long long localMs = localDuration.count();
    long long globalMs = 0;
    MPI_Reduce(&localMs, &globalMs, 1, MPI_LONG_LONG, MPI_MAX, 0, dom.comm);

    if (dom.rank == 0) {
        printf("Computation time: %lld ms\n", globalMs);
        double cellUpdates = (double)((nx - 2) * (ny - 2) * (nz - 2)) * iterations;
        double mcups = cellUpdates / (globalMs / 1000.0) / 1e6;
        printf("Performance: %.3f MCellUpdates/s\n", mcups);
    }

    const std::vector<Real>& finalGrid = (iterations % 2 == 0) ? grid1 : grid2;
    if (printResults) {
        gatherAndPrintResults(finalGrid, dom, "Grid");
    }

    int exitCode = 0;
    if (validate) {
        if (dom.rank == 0) printf("Validating result...\n");
        bool valid = validateResult(finalGrid, dom);
        if (dom.rank == 0) {
            if (valid) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
            }
        }
        exitCode = valid ? 0 : 1;
    }

    MPI_Comm_free(&dom.comm);
    MPI_Finalize();
    return exitCode;
}
