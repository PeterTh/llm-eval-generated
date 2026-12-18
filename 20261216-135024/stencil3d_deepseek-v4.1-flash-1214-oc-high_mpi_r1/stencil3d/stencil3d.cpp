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

static void partitionRange(const size_t n, const int parts, const int coord,
                           size_t& start, size_t& count) noexcept {
    const size_t base = n / static_cast<size_t>(parts);
    const size_t rem = n % static_cast<size_t>(parts);
    const size_t c = static_cast<size_t>(coord);
    start = c * base + (c < rem ? c : rem);
    count = base + (c < rem ? 1 : 0);
}

static void chooseDims(const int procs, const size_t nx, const size_t ny, const size_t nz,
                       int dims[3], int& active) noexcept {
    double bestScore = -1.0;
    int bestDims[3] = {1, 1, 1};
    int bestActive = 1;

    const int maxPx = static_cast<int>(std::min<size_t>(nx, static_cast<size_t>(procs)));
    const int maxPy = static_cast<int>(std::min<size_t>(ny, static_cast<size_t>(procs)));
    const int maxPz = static_cast<int>(std::min<size_t>(nz, static_cast<size_t>(procs)));

    for (int cand = procs; cand >= 1; --cand) {
        bool found = false;
        double candBest = -1.0;
        int candDims[3] = {1, 1, 1};
        const int limX = std::min(maxPx, cand);
        for (int px = 1; px <= limX; ++px) {
            if (cand % px != 0) continue;
            const int remX = cand / px;
            const int limY = std::min(maxPy, remX);
            for (int py = 1; py <= limY; ++py) {
                if (remX % py != 0) continue;
                const int pz = remX / py;
                if (pz < 1 || pz > maxPz) continue;
                const double bx = static_cast<double>(nx) / px;
                const double by = static_cast<double>(ny) / py;
                const double bz = static_cast<double>(nz) / pz;
                const double surface = bx * by + bx * bz + by * bz;
                const double volume = bx * by * bz;
                const double score = volume / surface;
                if (score > candBest) {
                    candBest = score;
                    candDims[0] = px;
                    candDims[1] = py;
                    candDims[2] = pz;
                    found = true;
                }
            }
        }
        if (found) {
            bestActive = cand;
            bestScore = candBest;
            bestDims[0] = candDims[0];
            bestDims[1] = candDims[1];
            bestDims[2] = candDims[2];
            break;
        }
    }

    (void)bestScore;
    dims[0] = bestDims[0];
    dims[1] = bestDims[1];
    dims[2] = bestDims[2];
    active = bestActive;
}

struct FaceTypes {
    MPI_Datatype x_src_lo, x_dst_lo, x_src_hi, x_dst_hi;
    MPI_Datatype y_src_lo, y_dst_lo, y_src_hi, y_dst_hi;
    MPI_Datatype z_src_lo, z_dst_lo, z_src_hi, z_dst_hi;
};

static MPI_Datatype makeFaceType(const size_t ldx, const size_t ldy, const size_t ldz,
                                 const size_t bx, const size_t by, const size_t bz,
                                 const size_t sx, const size_t sy, const size_t sz) {
    // The padded array has layout [z][y][x] in C order (x is contiguous).
    int sizes[3] = {static_cast<int>(ldz), static_cast<int>(ldy), static_cast<int>(ldx)};
    int subsizes[3] = {static_cast<int>(sz), static_cast<int>(sy), static_cast<int>(sx)};
    int starts[3] = {static_cast<int>(bz), static_cast<int>(by), static_cast<int>(bx)};
    MPI_Datatype type;
    MPI_Type_create_subarray(3, sizes, subsizes, starts, MPI_ORDER_C, MPI_DOUBLE, &type);
    MPI_Type_commit(&type);
    return type;
}

static FaceTypes createFaceTypes(const size_t sx, const size_t sy, const size_t sz) {
    const size_t ldx = sx + 2;
    const size_t ldy = sy + 2;
    const size_t ldz = sz + 2;
    FaceTypes ft;
    ft.x_src_lo = makeFaceType(ldx, ldy, ldz, 1, 1, 1, 1, sy, sz);
    ft.x_dst_lo = makeFaceType(ldx, ldy, ldz, 0, 1, 1, 1, sy, sz);
    ft.x_src_hi = makeFaceType(ldx, ldy, ldz, sx, 1, 1, 1, sy, sz);
    ft.x_dst_hi = makeFaceType(ldx, ldy, ldz, sx + 1, 1, 1, 1, sy, sz);
    ft.y_src_lo = makeFaceType(ldx, ldy, ldz, 1, 1, 1, sx, 1, sz);
    ft.y_dst_lo = makeFaceType(ldx, ldy, ldz, 1, 0, 1, sx, 1, sz);
    ft.y_src_hi = makeFaceType(ldx, ldy, ldz, 1, sy, 1, sx, 1, sz);
    ft.y_dst_hi = makeFaceType(ldx, ldy, ldz, 1, sy + 1, 1, sx, 1, sz);
    ft.z_src_lo = makeFaceType(ldx, ldy, ldz, 1, 1, 1, sx, sy, 1);
    ft.z_dst_lo = makeFaceType(ldx, ldy, ldz, 1, 1, 0, sx, sy, 1);
    ft.z_src_hi = makeFaceType(ldx, ldy, ldz, 1, 1, sz, sx, sy, 1);
    ft.z_dst_hi = makeFaceType(ldx, ldy, ldz, 1, 1, sz + 1, sx, sy, 1);
    return ft;
}

static void freeFaceTypes(FaceTypes& ft) {
    MPI_Type_free(&ft.x_src_lo);
    MPI_Type_free(&ft.x_dst_lo);
    MPI_Type_free(&ft.x_src_hi);
    MPI_Type_free(&ft.x_dst_hi);
    MPI_Type_free(&ft.y_src_lo);
    MPI_Type_free(&ft.y_dst_lo);
    MPI_Type_free(&ft.y_src_hi);
    MPI_Type_free(&ft.y_dst_hi);
    MPI_Type_free(&ft.z_src_lo);
    MPI_Type_free(&ft.z_dst_lo);
    MPI_Type_free(&ft.z_src_hi);
    MPI_Type_free(&ft.z_dst_hi);
}

static inline void computeRegion(const Real* __restrict__ in,
                                 Real* __restrict__ out,
                                 const size_t ldx,
                                 const size_t plane,
                                 const size_t xl, const size_t xh,
                                 const size_t yl, const size_t yh,
                                 const size_t zl, const size_t zh) noexcept {
    if (xl > xh || yl > yh || zl > zh) return;
    for (size_t lz = zl; lz <= zh; ++lz) {
        const Real* in_z = in + lz * plane;
        Real* out_z = out + lz * plane;
        for (size_t ly = yl; ly <= yh; ++ly) {
            const Real* in_r = in_z + ly * ldx;
            Real* out_r = out_z + ly * ldx;
            for (size_t lx = xl; lx <= xh; ++lx) {
                const Real center = in_r[lx];
                const Real left = in_r[lx - 1];
                const Real right = in_r[lx + 1];
                const Real front = in_r[lx - ldx];
                const Real back = in_r[lx + ldx];
                const Real bottom = in_r[lx - plane];
                const Real top = in_r[lx + plane];
                out_r[lx] = (center + left + right + front + back + bottom + top) / 7.0;
            }
        }
    }
}

struct LocalBox {
    size_t sx, sy, sz;
    size_t ldx, ldy, plane;
    size_t gx0, gy0, gz0;
    size_t nx, ny, nz;
    size_t xl, xh, yl, yh, zl, zh;
    int neighbors[6]; // x_lo, x_hi, y_lo, y_hi, z_lo, z_hi
};

static void initializeGridLocal(std::vector<Real>& grid1,
                                std::vector<Real>& grid2,
                                const LocalBox& b) {
    (void)grid2;
    for (size_t lz = 1; lz <= b.sz; ++lz) {
        const size_t gz = b.gz0 + lz - 1;
        for (size_t ly = 1; ly <= b.sy; ++ly) {
            const size_t gy = b.gy0 + ly - 1;
            const size_t base = gz * (b.nx * b.ny) + gy * b.nx + b.gx0;
            Real* row = grid1.data() + lz * b.plane + ly * b.ldx + 1;
            for (size_t lx = 0; lx < b.sx; ++lx) {
                const size_t idx = base + lx;
                row[lx] = static_cast<Real>(idx % 19);
            }
        }
    }
}

static inline void copyBoundaries(const std::vector<Real>& input,
                                  std::vector<Real>& output,
                                  const LocalBox& b) {
    const Real* in = input.data();
    Real* out = output.data();
    const size_t ldx = b.ldx;
    const size_t plane = b.plane;

    if (b.gx0 == 0) {
        for (size_t lz = 1; lz <= b.sz; ++lz) {
            for (size_t ly = 1; ly <= b.sy; ++ly) {
                const size_t i = lz * plane + ly * ldx + 1;
                out[i] = in[i];
            }
        }
    }
    if (b.gx0 + b.sx == b.nx) {
        const size_t lx = b.sx;
        for (size_t lz = 1; lz <= b.sz; ++lz) {
            for (size_t ly = 1; ly <= b.sy; ++ly) {
                const size_t i = lz * plane + ly * ldx + lx;
                out[i] = in[i];
            }
        }
    }
    if (b.gy0 == 0) {
        for (size_t lz = 1; lz <= b.sz; ++lz) {
            for (size_t lx = 1; lx <= b.sx; ++lx) {
                const size_t i = lz * plane + ldx + lx;
                out[i] = in[i];
            }
        }
    }
    if (b.gy0 + b.sy == b.ny) {
        const size_t ly = b.sy;
        for (size_t lz = 1; lz <= b.sz; ++lz) {
            for (size_t lx = 1; lx <= b.sx; ++lx) {
                const size_t i = lz * plane + ly * ldx + lx;
                out[i] = in[i];
            }
        }
    }
    if (b.gz0 == 0) {
        for (size_t ly = 1; ly <= b.sy; ++ly) {
            for (size_t lx = 1; lx <= b.sx; ++lx) {
                const size_t i = plane + ly * ldx + lx;
                out[i] = in[i];
            }
        }
    }
    if (b.gz0 + b.sz == b.nz) {
        const size_t lz = b.sz;
        for (size_t ly = 1; ly <= b.sy; ++ly) {
            for (size_t lx = 1; lx <= b.sx; ++lx) {
                const size_t i = lz * plane + ly * ldx + lx;
                out[i] = in[i];
            }
        }
    }
}

static void stencilIteration(std::vector<Real>& input,
                             std::vector<Real>& output,
                             const LocalBox& b,
                             const FaceTypes& ft,
                             MPI_Comm cart) {
    MPI_Request reqs[12];
    int nreq = 0;
    Real* base = input.data();

    MPI_Irecv(base, 1, ft.x_dst_lo, b.neighbors[0], 0, cart, &reqs[nreq++]);
    MPI_Irecv(base, 1, ft.x_dst_hi, b.neighbors[1], 0, cart, &reqs[nreq++]);
    MPI_Isend(base, 1, ft.x_src_lo, b.neighbors[0], 0, cart, &reqs[nreq++]);
    MPI_Isend(base, 1, ft.x_src_hi, b.neighbors[1], 0, cart, &reqs[nreq++]);

    MPI_Irecv(base, 1, ft.y_dst_lo, b.neighbors[2], 1, cart, &reqs[nreq++]);
    MPI_Irecv(base, 1, ft.y_dst_hi, b.neighbors[3], 1, cart, &reqs[nreq++]);
    MPI_Isend(base, 1, ft.y_src_lo, b.neighbors[2], 1, cart, &reqs[nreq++]);
    MPI_Isend(base, 1, ft.y_src_hi, b.neighbors[3], 1, cart, &reqs[nreq++]);

    MPI_Irecv(base, 1, ft.z_dst_lo, b.neighbors[4], 2, cart, &reqs[nreq++]);
    MPI_Irecv(base, 1, ft.z_dst_hi, b.neighbors[5], 2, cart, &reqs[nreq++]);
    MPI_Isend(base, 1, ft.z_src_lo, b.neighbors[4], 2, cart, &reqs[nreq++]);
    MPI_Isend(base, 1, ft.z_src_hi, b.neighbors[5], 2, cart, &reqs[nreq++]);

    const Real* in = input.data();
    Real* out = output.data();

    const size_t xl = b.xl, xh = b.xh;
    const size_t yl = b.yl, yh = b.yh;
    const size_t zl = b.zl, zh = b.zh;

    size_t cxl = 1, cxh = 0, cyl = 1, cyh = 0, czl = 1, czh = 0;
    bool hasCore = false;
    if (b.sx >= 3 && b.sy >= 3 && b.sz >= 3) {
        cxl = std::max<size_t>(xl, 2);
        cxh = std::min<size_t>(xh, b.sx - 1);
        cyl = std::max<size_t>(yl, 2);
        cyh = std::min<size_t>(yh, b.sy - 1);
        czl = std::max<size_t>(zl, 2);
        czh = std::min<size_t>(zh, b.sz - 1);
        hasCore = (cxl <= cxh && cyl <= cyh && czl <= czh);
    }

    if (hasCore) {
        computeRegion(in, out, b.ldx, b.plane, cxl, cxh, cyl, cyh, czl, czh);
    }

    copyBoundaries(input, output, b);

    MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE);

    if (hasCore) {
        computeRegion(in, out, b.ldx, b.plane, xl, xh, yl, yh, zl, czl - 1);
        computeRegion(in, out, b.ldx, b.plane, xl, xh, yl, yh, czh + 1, zh);
        computeRegion(in, out, b.ldx, b.plane, xl, xh, yl, cyl - 1, czl, czh);
        computeRegion(in, out, b.ldx, b.plane, xl, xh, cyh + 1, yh, czl, czh);
        computeRegion(in, out, b.ldx, b.plane, xl, cxl - 1, cyl, cyh, czl, czh);
        computeRegion(in, out, b.ldx, b.plane, cxh + 1, xh, cyl, cyh, czl, czh);
    } else {
        computeRegion(in, out, b.ldx, b.plane, xl, xh, yl, yh, zl, zh);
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
    int worldRank = 0;
    int worldSize = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &worldRank);
    MPI_Comm_size(MPI_COMM_WORLD, &worldSize);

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

    int dims[3] = {1, 1, 1};
    int active = 1;
    chooseDims(worldSize, nx, ny, nz, dims, active);

    MPI_Comm comm = MPI_COMM_NULL;
    MPI_Comm_split(MPI_COMM_WORLD, worldRank < active ? 0 : MPI_UNDEFINED, worldRank, &comm);
    if (comm == MPI_COMM_NULL) {
        MPI_Finalize();
        return 0;
    }

    int periods[3] = {0, 0, 0};
    MPI_Comm cart = MPI_COMM_NULL;
    MPI_Cart_create(comm, 3, dims, periods, 0, &cart);
    MPI_Comm_free(&comm);

    int rank = 0;
    MPI_Comm_rank(cart, &rank);

    if (rank == 0) {
        printf("3D Stencil Benchmark\n");
        printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
        printf("Iterations: %d\n", iterations);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }
    
    int coords[3] = {0, 0, 0};
    MPI_Cart_coords(cart, rank, 3, coords);

    LocalBox b;
    b.nx = nx;
    b.ny = ny;
    b.nz = nz;
    size_t csx = 0, csy = 0, csz = 0;
    partitionRange(nx, dims[0], coords[0], b.gx0, csx);
    partitionRange(ny, dims[1], coords[1], b.gy0, csy);
    partitionRange(nz, dims[2], coords[2], b.gz0, csz);
    b.sx = csx;
    b.sy = csy;
    b.sz = csz;
    b.ldx = b.sx + 2;
    b.ldy = b.sy + 2;
    b.plane = b.ldx * b.ldy;

    MPI_Cart_shift(cart, 0, 1, &b.neighbors[0], &b.neighbors[1]);
    MPI_Cart_shift(cart, 1, 1, &b.neighbors[2], &b.neighbors[3]);
    MPI_Cart_shift(cart, 2, 1, &b.neighbors[4], &b.neighbors[5]);

    b.xl = (b.gx0 == 0) ? 2 : 1;
    b.xh = (b.gx0 + b.sx == nx) ? (b.sx - 1) : b.sx;
    b.yl = (b.gy0 == 0) ? 2 : 1;
    b.yh = (b.gy0 + b.sy == ny) ? (b.sy - 1) : b.sy;
    b.zl = (b.gz0 == 0) ? 2 : 1;
    b.zh = (b.gz0 + b.sz == nz) ? (b.sz - 1) : b.sz;

    const size_t localSize = (b.sx + 2) * (b.sy + 2) * (b.sz + 2);
    std::vector<Real> grid1(localSize);
    std::vector<Real> grid2(localSize);

    FaceTypes ft = createFaceTypes(b.sx, b.sy, b.sz);

    if (rank == 0) printf("Initializing grid...\n");
    initializeGridLocal(grid1, grid2, b);

    MPI_Barrier(cart);
    if (rank == 0) printf("Running stencil computation...\n");
    auto start = std::chrono::high_resolution_clock::now();
    
    for (int iter = 0; iter < iterations; ++iter) {
        if (iter % 2 == 0) {
            stencilIteration(grid1, grid2, b, ft, cart);
        } else {
            stencilIteration(grid2, grid1, b, ft, cart);
        }
    }
    MPI_Barrier(cart);
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    long localDuration = static_cast<long>(duration.count());
    long maxDuration = 0;
    MPI_Reduce(&localDuration, &maxDuration, 1, MPI_LONG, MPI_MAX, 0, cart);
    
    if (rank == 0) {
        printf("Computation time: %ld ms\n", maxDuration);
        double cellUpdates = (double)((nx-2) * (ny-2) * (nz-2)) * iterations;
        double mcups = cellUpdates / (maxDuration / 1000.0) / 1e6;
        printf("Performance: %.3f MCellUpdates/s\n", mcups);
    }

    freeFaceTypes(ft);

    std::vector<Real> finalGrid;
    if (printResults || validate) {
        std::vector<int> counts(active);
        std::vector<int> displs(active);
        int total = 0;
        for (int r = 0; r < active; ++r) {
            int rc[3] = {0, 0, 0};
            MPI_Cart_coords(cart, r, 3, rc);
            size_t rx0, rx, ry0, ry, rz0, rz;
            partitionRange(nx, dims[0], rc[0], rx0, rx);
            partitionRange(ny, dims[1], rc[1], ry0, ry);
            partitionRange(nz, dims[2], rc[2], rz0, rz);
            (void)rx0;
            (void)ry0;
            (void)rz0;
            const int c = static_cast<int>(rx * ry * rz);
            counts[r] = c;
            displs[r] = total;
            total += c;
        }

        const std::vector<Real>& finalLocal = (iterations % 2 == 0) ? grid1 : grid2;
        std::vector<Real> sendbuf(b.sx * b.sy * b.sz);
        size_t pos = 0;
        for (size_t lz = 1; lz <= b.sz; ++lz) {
            for (size_t ly = 1; ly <= b.sy; ++ly) {
                const Real* row = finalLocal.data() + lz * b.plane + ly * b.ldx + 1;
                std::copy(row, row + b.sx, sendbuf.begin() + static_cast<std::ptrdiff_t>(pos));
                pos += b.sx;
            }
        }

        std::vector<Real> recvbuf;
        if (rank == 0) recvbuf.resize(static_cast<size_t>(total));
        Real* recvptr = (rank == 0) ? recvbuf.data() : sendbuf.data();
        MPI_Gatherv(sendbuf.data(), static_cast<int>(sendbuf.size()), MPI_DOUBLE,
                    recvptr, counts.data(), displs.data(), MPI_DOUBLE, 0, cart);

        if (rank == 0) {
            finalGrid.assign(nx * ny * nz, 0.0);
            for (int r = 0; r < active; ++r) {
                int rc[3] = {0, 0, 0};
                MPI_Cart_coords(cart, r, 3, rc);
                size_t rx0, rx, ry0, ry, rz0, rz;
                partitionRange(nx, dims[0], rc[0], rx0, rx);
                partitionRange(ny, dims[1], rc[1], ry0, ry);
                partitionRange(nz, dims[2], rc[2], rz0, rz);
                const size_t srcBase = static_cast<size_t>(displs[r]);
                for (size_t lz = 0; lz < rz; ++lz) {
                    for (size_t ly = 0; ly < ry; ++ly) {
                        const size_t dst = ((rz0 + lz) * ny + (ry0 + ly)) * nx + rx0;
                        const size_t src = srcBase + (lz * ry + ly) * rx;
                        std::memcpy(&finalGrid[dst], &recvbuf[src], rx * sizeof(Real));
                    }
                }
            }
        }
    }

    int exitCode = 0;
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
                exitCode = 1;
            }
        }
    }
    if (validate) {
        MPI_Bcast(&exitCode, 1, MPI_INT, 0, cart);
    }

    MPI_Comm_free(&cart);
    MPI_Finalize();
    return exitCode;
}
