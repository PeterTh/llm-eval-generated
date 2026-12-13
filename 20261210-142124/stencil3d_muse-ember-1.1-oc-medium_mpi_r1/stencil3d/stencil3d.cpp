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

// ---------------------------------------------------------------------------
// Local block layout: each rank owns an ox*oy*oz block of the global grid,
// stored in a padded array of (ox+2)*(oy+2)*(oz+2) with one ghost cell on
// every side.  Padding coordinates: owned cell (ix,iy,iz) lives at padded
// (ix+1, iy+1, iz+1).  x is contiguous (matching the original layout).
// ---------------------------------------------------------------------------

struct Exchange {
    // dir: 0=-x 1=+x 2=-y 3=+y 4=-z 5=+z
    int nbr[3][2] = {{MPI_PROC_NULL, MPI_PROC_NULL},
                     {MPI_PROC_NULL, MPI_PROC_NULL},
                     {MPI_PROC_NULL, MPI_PROC_NULL}};
    std::vector<Real> sendBuf[6];
    std::vector<Real> recvBuf[6];
    MPI_Request req[12];
    int nreq = 0;
};

// Owned extent / start for a 1D block distribution (first `rem` ranks get +1).
inline size_t blockLen(size_t n, int p, int c) {
    size_t base = (p > 0) ? n / (size_t)p : 0;
    size_t rem = (p > 0) ? n % (size_t)p : 0;
    return base + ((size_t)c < rem ? 1 : 0);
}
inline size_t blockStart(size_t n, int p, int c) {
    size_t base = (p > 0) ? n / (size_t)p : 0;
    size_t rem = (p > 0) ? n % (size_t)p : 0;
    return (size_t)c * base + std::min((size_t)c, rem);
}

// Choose a 3D Cartesian topology px*py*pz == P minimising (approximately)
// the halo surface of the largest block, preferring decompositions where
// every rank owns at least one cell along each split dimension.
static void chooseDims(int P, size_t nx, size_t ny, size_t nz, int dims[3]) {
    auto search = [&](bool requireNonEmpty, int best[3]) -> bool {
        bool found = false;
        double bestScore = 0.0;
        for (int px = 1; px <= P; ++px) {
            if (P % px != 0) continue;
            for (int py = 1; py <= P / px; ++py) {
                if ((P / px) % py != 0) continue;
                int pz = P / (px * py);
                if (requireNonEmpty &&
                    ((size_t)px > nx || (size_t)py > ny || (size_t)pz > nz))
                    continue;
                // Largest block extents (critical path).
                size_t mx = (nx + (size_t)px - 1) / (size_t)px;
                size_t my = (ny + (size_t)py - 1) / (size_t)py;
                size_t mz = (nz + (size_t)pz - 1) / (size_t)pz;
                double vol = (double)mx * (double)my * (double)mz;
                double comm = 0.0;
                if (px > 1) comm += (double)my * (double)mz;
                if (py > 1) comm += (double)mx * (double)mz;
                if (pz > 1) comm += (double)mx * (double)my;
                // Prefer smaller surface, then smaller critical block.
                double score = comm * 4.0 + vol * 1e-3;
                if (!found || score < bestScore) {
                    found = true;
                    bestScore = score;
                    best[0] = px; best[1] = py; best[2] = pz;
                }
            }
        }
        return found;
    };
    if (!search(true, dims)) search(false, dims);
}

// --- Halo packing ---------------------------------------------------------
// Face slices use owned extents only (no corner extension is needed for a
// 7-point stencil).

static inline void packX(const Real* src, size_t sx, size_t oy, size_t oz,
                         size_t LX, size_t LY, Real* buf) {
    size_t k = 0;
    for (size_t z = 0; z < oz; ++z)
        for (size_t y = 0; y < oy; ++y)
            buf[k++] = src[((z + 1) * LY + (y + 1)) * LX + sx];
}
static inline void unpackX(Real* dst, size_t dx, size_t oy, size_t oz,
                           size_t LX, size_t LY, const Real* buf) {
    size_t k = 0;
    for (size_t z = 0; z < oz; ++z)
        for (size_t y = 0; y < oy; ++y)
            dst[((z + 1) * LY + (y + 1)) * LX + dx] = buf[k++];
}
static inline void packY(const Real* src, size_t sy, size_t ox, size_t oz,
                         size_t LX, size_t LY, Real* buf) {
    for (size_t z = 0; z < oz; ++z) {
        const Real* row = src + ((z + 1) * LY + sy) * LX + 1;
        std::memcpy(buf + z * ox, row, ox * sizeof(Real));
    }
}
static inline void unpackY(Real* dst, size_t dy, size_t ox, size_t oz,
                           size_t LX, size_t LY, const Real* buf) {
    for (size_t z = 0; z < oz; ++z) {
        Real* row = dst + ((z + 1) * LY + dy) * LX + 1;
        std::memcpy(row, buf + z * ox, ox * sizeof(Real));
    }
}
static inline void packZ(const Real* src, size_t sz, size_t ox, size_t oy,
                         size_t LX, size_t LY, Real* buf) {
    for (size_t y = 0; y < oy; ++y) {
        const Real* row = src + (sz * LY + (y + 1)) * LX + 1;
        std::memcpy(buf + y * ox, row, ox * sizeof(Real));
    }
}
static inline void unpackZ(Real* dst, size_t dz, size_t ox, size_t oy,
                           size_t LX, size_t LY, const Real* buf) {
    for (size_t y = 0; y < oy; ++y) {
        Real* row = dst + (dz * LY + (y + 1)) * LX + 1;
        std::memcpy(row, buf + y * ox, ox * sizeof(Real));
    }
}

static void postExchange(const Real* src, Exchange& ex,
                         size_t ox, size_t oy, size_t oz,
                         size_t LX, size_t LY) {
    ex.nreq = 0;
    const size_t face[6] = {oy * oz, oy * oz, ox * oz, ox * oz, ox * oy, ox * oy};
    // Pack the six faces.
    if (ex.nbr[0][0] != MPI_PROC_NULL) packX(src, 1, oy, oz, LX, LY, ex.sendBuf[0].data());
    if (ex.nbr[0][1] != MPI_PROC_NULL) packX(src, ox, oy, oz, LX, LY, ex.sendBuf[1].data());
    if (ex.nbr[1][0] != MPI_PROC_NULL) packY(src, 1, ox, oz, LX, LY, ex.sendBuf[2].data());
    if (ex.nbr[1][1] != MPI_PROC_NULL) packY(src, oy, ox, oz, LX, LY, ex.sendBuf[3].data());
    if (ex.nbr[2][0] != MPI_PROC_NULL) packZ(src, 1, ox, oy, LX, LY, ex.sendBuf[4].data());
    if (ex.nbr[2][1] != MPI_PROC_NULL) packZ(src, oz, ox, oy, LX, LY, ex.sendBuf[5].data());

    static const int sendTag[6] = {10, 11, 20, 21, 30, 31};
    static const int recvTag[6] = {11, 10, 21, 20, 31, 30};
    const int dstRank[6] = {ex.nbr[0][0], ex.nbr[0][1], ex.nbr[1][0],
                            ex.nbr[1][1], ex.nbr[2][0], ex.nbr[2][1]};
    // Post receives first, then sends (all non-blocking).
    for (int d = 0; d < 6; ++d) {
        if (dstRank[d] == MPI_PROC_NULL || face[d] == 0) continue;
        MPI_Irecv(ex.recvBuf[d].data(), (int)face[d], MPI_DOUBLE, dstRank[d],
                  recvTag[d], MPI_COMM_WORLD, &ex.req[ex.nreq++]);
    }
    for (int d = 0; d < 6; ++d) {
        if (dstRank[d] == MPI_PROC_NULL || face[d] == 0) continue;
        MPI_Isend(ex.sendBuf[d].data(), (int)face[d], MPI_DOUBLE, dstRank[d],
                  sendTag[d], MPI_COMM_WORLD, &ex.req[ex.nreq++]);
    }
}

static void completeExchange(Real* src, Exchange& ex,
                             size_t ox, size_t oy, size_t oz,
                             size_t LX, size_t LY) {
    if (ex.nreq > 0) MPI_Waitall(ex.nreq, ex.req, MPI_STATUSES_IGNORE);
    ex.nreq = 0;
    if (ex.nbr[0][0] != MPI_PROC_NULL) unpackX(src, 0, oy, oz, LX, LY, ex.recvBuf[0].data());
    if (ex.nbr[0][1] != MPI_PROC_NULL) unpackX(src, LX - 1, oy, oz, LX, LY, ex.recvBuf[1].data());
    if (ex.nbr[1][0] != MPI_PROC_NULL) unpackY(src, 0, ox, oz, LX, LY, ex.recvBuf[2].data());
    if (ex.nbr[1][1] != MPI_PROC_NULL) unpackY(src, oy + 1, ox, oz, LX, LY, ex.recvBuf[3].data());
    if (ex.nbr[2][0] != MPI_PROC_NULL) unpackZ(src, 0, ox, oy, LX, LY, ex.recvBuf[4].data());
    if (ex.nbr[2][1] != MPI_PROC_NULL) unpackZ(src, oz + 1, ox, oy, LX, LY, ex.recvBuf[5].data());
}

// Interior owned cells whose neighbours are all local (no halo needed).
// Can run while halo exchange is in flight.
static void computeInner(const Real* __restrict__ in, Real* __restrict__ out,
                         size_t ox, size_t oy, size_t oz,
                         size_t LX, size_t LY) {
    if (ox < 3 || oy < 3 || oz < 3) return;
    const size_t sY = LX, sZ = LX * LY;
    for (size_t pz = 2; pz < oz; ++pz) {
        for (size_t py = 2; py < oy; ++py) {
            const Real* __restrict__ c = in + pz * sZ + py * sY;
            Real* __restrict__ o = out + pz * sZ + py * sY;
            for (size_t px = 2; px < ox; ++px) {
                const Real center = c[px];
                const Real left = c[px - 1];
                const Real right = c[px + 1];
                const Real front = c[px - (ptrdiff_t)sY];
                const Real back = c[px + (ptrdiff_t)sY];
                const Real bottom = c[px - (ptrdiff_t)sZ];
                const Real top = c[px + (ptrdiff_t)sZ];
                o[px] = (center + left + right + front + back + bottom + top) / 7.0;
            }
        }
    }
}

// Owned cells on the block boundary (halo-dependent, or global boundary).
static void computeShell(const Real* in, Real* out,
                         size_t ox, size_t oy, size_t oz,
                         size_t LX, size_t LY,
                         size_t gx0, size_t gy0, size_t gz0,
                         size_t nx, size_t ny, size_t nz) {
    const size_t sY = LX, sZ = LX * LY;
    for (size_t iz = 0; iz < oz; ++iz) {
        for (size_t iy = 0; iy < oy; ++iy) {
            for (size_t ix = 0; ix < ox; ++ix) {
                const bool inner = (ix > 0 && ix + 1 < ox && iy > 0 && iy + 1 < oy &&
                                    iz > 0 && iz + 1 < oz);
                if (inner) continue;
                const size_t px = ix + 1, py = iy + 1, pz = iz + 1;
                const size_t idx = pz * sZ + py * sY + px;
                const size_t gx = gx0 + ix, gy = gy0 + iy, gz = gz0 + iz;
                if (gx == 0 || gx + 1 == nx || gy == 0 || gy + 1 == ny ||
                    gz == 0 || gz + 1 == nz) {
                    out[idx] = in[idx];  // global boundary: copy, as original
                } else {
                    const Real center = in[idx];
                    const Real left = in[idx - 1];
                    const Real right = in[idx + 1];
                    const Real front = in[idx - sY];
                    const Real back = in[idx + sY];
                    const Real bottom = in[idx - sZ];
                    const Real top = in[idx + sZ];
                    out[idx] = (center + left + right + front + back + bottom + top) / 7.0;
                }
            }
        }
    }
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
    int rank = 0, world = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world);
    const bool isRoot = (rank == 0);

    size_t nx = 128;
    size_t ny = 0;
    size_t nz = 0;
    int iterations = 10;
    bool validate = false;
    bool printResults = false;

    int action = 0;  // 0=run, 1=help, 2=error
    const char* badOpt = nullptr;
    for (int i = 1; i < argc && action == 0; ++i) {
        if (strcmp(argv[i], "-x") == 0 && i + 1 < argc) {
            nx = (size_t)atoi(argv[++i]);
        } else if (strcmp(argv[i], "-y") == 0 && i + 1 < argc) {
            ny = (size_t)atoi(argv[++i]);
        } else if (strcmp(argv[i], "-z") == 0 && i + 1 < argc) {
            nz = (size_t)atoi(argv[++i]);
        } else if (strcmp(argv[i], "-i") == 0 && i + 1 < argc) {
            iterations = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            printResults = true;
        } else if (strcmp(argv[i], "-h") == 0) {
            action = 1;
        } else {
            action = 2;
            badOpt = argv[i];
        }
    }

    if (action == 1) {
        if (isRoot) printUsage(argv[0]);
        MPI_Finalize();
        return 0;
    }
    if (action == 2) {
        if (isRoot) {
            printf("Unknown option: %s\n", badOpt);
            printUsage(argv[0]);
        }
        MPI_Finalize();
        return 1;
    }

    if (ny == 0) ny = nx;
    if (nz == 0) nz = nx;
    if (nx == 0 || ny == 0 || nz == 0 || iterations < 0) {
        if (isRoot) printf("Invalid grid size or iteration count\n");
        MPI_Finalize();
        return 1;
    }

    // 3D Cartesian decomposition.
    int dims[3];
    chooseDims(world, nx, ny, nz, dims);
    const int periods[3] = {0, 0, 0};
    MPI_Comm cart;
    MPI_Cart_create(MPI_COMM_WORLD, 3, dims, periods, 0, &cart);
    int coords[3];
    MPI_Cart_coords(cart, rank, 3, coords);

    const size_t ox = blockLen(nx, dims[0], coords[0]);
    const size_t oy = blockLen(ny, dims[1], coords[1]);
    const size_t oz = blockLen(nz, dims[2], coords[2]);
    const size_t gx0 = blockStart(nx, dims[0], coords[0]);
    const size_t gy0 = blockStart(ny, dims[1], coords[1]);
    const size_t gz0 = blockStart(nz, dims[2], coords[2]);

    const size_t LX = ox + 2, LY = oy + 2, LZ = oz + 2;
    const size_t localPadded = LX * LY * LZ;

    if (isRoot) {
        printf("3D Stencil Benchmark\n");
        printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
        printf("Iterations: %d\n", iterations);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    std::vector<Real> bufA(localPadded, 0.0), bufB(localPadded, 0.0);
    Real* src = bufA.data();
    Real* dst = bufB.data();

    // Initialize owned cells with the original global values:
    // grid[globalIdx] = (globalIdx % 19) * 1.0, globalIdx = gz*nx*ny+gy*nx+gx.
    for (size_t iz = 0; iz < oz; ++iz) {
        const size_t gz = gz0 + iz;
        for (size_t iy = 0; iy < oy; ++iy) {
            const size_t gy = gy0 + iy;
            Real* row = src + ((iz + 1) * LY + (iy + 1)) * LX + 1;
            size_t gidx = (gz * ny + gy) * nx + gx0;
            for (size_t ix = 0; ix < ox; ++ix, ++gidx)
                row[ix] = (gidx % 19) * 1.0;
        }
    }

    // Halo exchange state.
    Exchange ex;
    // MPI_Cart_shift(cart,axis,dir,&rankSource,&rankDest): with dir=+1,
    // source is the - neighbour and dest the + neighbour.
    for (int a = 0; a < 3; ++a) {
        int srcRank = MPI_PROC_NULL, dstRank = MPI_PROC_NULL;
        MPI_Cart_shift(cart, a, 1, &srcRank, &dstRank);
        ex.nbr[a][0] = srcRank;  // neighbour in - direction
        ex.nbr[a][1] = dstRank;  // neighbour in + direction
    }
    ex.sendBuf[0].assign(oy * oz, 0.0); ex.recvBuf[0].assign(oy * oz, 0.0);
    ex.sendBuf[1].assign(oy * oz, 0.0); ex.recvBuf[1].assign(oy * oz, 0.0);
    ex.sendBuf[2].assign(ox * oz, 0.0); ex.recvBuf[2].assign(ox * oz, 0.0);
    ex.sendBuf[3].assign(ox * oz, 0.0); ex.recvBuf[3].assign(ox * oz, 0.0);
    ex.sendBuf[4].assign(ox * oy, 0.0); ex.recvBuf[4].assign(ox * oy, 0.0);
    ex.sendBuf[5].assign(ox * oy, 0.0); ex.recvBuf[5].assign(ox * oy, 0.0);

    if (isRoot) printf("Initializing grid...\n");
    if (isRoot) printf("Running stencil computation...\n");

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();

    for (int iter = 0; iter < iterations; ++iter) {
        // Overlap: post halo exchange, compute halo-independent interior,
        // then wait/unpack and compute the block-boundary shell.
        postExchange(src, ex, ox, oy, oz, LX, LY);
        computeInner(src, dst, ox, oy, oz, LX, LY);
        completeExchange(src, ex, ox, oy, oz, LX, LY);
        computeShell(src, dst, ox, oy, oz, LX, LY, gx0, gy0, gz0, nx, ny, nz);
        std::swap(src, dst);
    }

    double t1 = MPI_Wtime();
    double localElapsed = t1 - t0;
    double elapsed = 0.0;
    MPI_Reduce(&localElapsed, &elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (isRoot) {
        long ms = (long)(elapsed * 1000.0);
        printf("Computation time: %ld ms\n", ms);
        double interiorCells = (nx > 2 ? (double)(nx - 2) : 0.0) *
                               (ny > 2 ? (double)(ny - 2) : 0.0) *
                               (nz > 2 ? (double)(nz - 2) : 0.0);
        double cellUpdates = interiorCells * (double)iterations;
        double mcups = (elapsed > 0.0) ? cellUpdates / elapsed / 1e6 : 0.0;
        printf("Performance: %.3f MCellUpdates/s\n", mcups);
    }

    // Gather the full grid to rank 0 only when results are requested
    // (preserves the exact global ordering/semantics of print_results).
    std::vector<Real> finalGrid;
    if (printResults && isRoot) {
        finalGrid.assign(nx * ny * nz, 0.0);
        // Extents of every cart rank.
        std::vector<size_t> rox(world), roy(world), roz(world);
        std::vector<size_t> rgx(world), rgy(world), rgz(world);
        for (int cx = 0; cx < dims[0]; ++cx)
            for (int cy = 0; cy < dims[1]; ++cy)
                for (int cz = 0; cz < dims[2]; ++cz) {
                    int cr = -1;
                    int cc[3] = {cx, cy, cz};
                    MPI_Cart_rank(cart, cc, &cr);
                    rox[cr] = blockLen(nx, dims[0], cx);
                    roy[cr] = blockLen(ny, dims[1], cy);
                    roz[cr] = blockLen(nz, dims[2], cz);
                    rgx[cr] = blockStart(nx, dims[0], cx);
                    rgy[cr] = blockStart(ny, dims[1], cy);
                    rgz[cr] = blockStart(nz, dims[2], cz);
                }
        auto unpackBlock = [&](const Real* blk, int r) {
            size_t k = 0;
            for (size_t iz = 0; iz < roz[r]; ++iz)
                for (size_t iy = 0; iy < roy[r]; ++iy) {
                    Real* row = finalGrid.data() +
                                ((rgz[r] + iz) * ny + (rgy[r] + iy)) * nx + rgx[r];
                    std::memcpy(row, blk + k, rox[r] * sizeof(Real));
                    k += rox[r];
                }
        };
        std::vector<Real> tmp;
        for (int r = 0; r < world; ++r) {
            size_t vol = rox[r] * roy[r] * roz[r];
            if (r == rank) {
                // Pack own block (also handles world==1 without any MPI send).
                tmp.assign(vol, 0.0);
                size_t k = 0;
                for (size_t iz = 0; iz < oz; ++iz)
                    for (size_t iy = 0; iy < oy; ++iy) {
                        std::memcpy(tmp.data() + k,
                                    src + ((iz + 1) * LY + (iy + 1)) * LX + 1,
                                    ox * sizeof(Real));
                        k += ox;
                    }
                unpackBlock(tmp.data(), r);
            } else {
                tmp.assign(vol, 0.0);
                if (vol > 0)
                    MPI_Recv(tmp.data(), (int)vol, MPI_DOUBLE, r, 777,
                             MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                unpackBlock(tmp.data(), r);
            }
        }
    } else if (printResults && !isRoot) {
        // Pack owned block contiguously and send to rank 0.
        size_t vol = ox * oy * oz;
        std::vector<Real> blk(vol);
        size_t k = 0;
        for (size_t iz = 0; iz < oz; ++iz)
            for (size_t iy = 0; iy < oy; ++iy) {
                std::memcpy(blk.data() + k,
                            src + ((iz + 1) * LY + (iy + 1)) * LX + 1,
                            ox * sizeof(Real));
                k += ox;
            }
        if (vol > 0)
            MPI_Send(blk.data(), (int)vol, MPI_DOUBLE, 0, 777, MPI_COMM_WORLD);
    }

    if (printResults && isRoot) {
        print_results(finalGrid, "Grid");
    }

    int exitCode = 0;
    if (validate) {
        // Distributed equivalent of validateResult(): NaN/Inf scan and
        // global min/max via reductions, printed only by rank 0.
        int localBad = 0;
        double localMin = INFINITY, localMax = -INFINITY;
        const size_t sY = LX, sZ = LX * LY;
        for (size_t iz = 0; iz < oz; ++iz)
            for (size_t iy = 0; iy < oy; ++iy) {
                const Real* row = src + ((iz + 1) * sZ + (iy + 1) * sY) + 1;
                for (size_t ix = 0; ix < ox; ++ix) {
                    Real v = row[ix];
                    if (std::isnan(v) || std::isinf(v)) localBad = 1;
                    localMin = std::min(localMin, v);
                    localMax = std::max(localMax, v);
                }
            }
        int bad = 0;
        double gmin = 0.0, gmax = 0.0;
        MPI_Allreduce(&localBad, &bad, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&localMin, &gmin, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(&localMax, &gmax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

        bool valid = true;
        if (isRoot) {
            printf("Validating result...\n");
            if (bad) {
                printf("Validation failed: found NaN or Inf value\n");
                valid = false;
            } else {
                printf("Value range: [%.6f, %.6f]\n", gmin, gmax);
                if (gmax > 1e6 || gmin < -1e6) {
                    printf("Validation failed: values out of expected range\n");
                    valid = false;
                }
            }
            printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
        }
        // All ranks must agree on the exit code.
        MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_C_BOOL, MPI_LAND, MPI_COMM_WORLD);
        exitCode = valid ? 0 : 1;
    }

    MPI_Comm_free(&cart);
    MPI_Finalize();
    return exitCode;
}
