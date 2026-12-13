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

// 7-point stencil, 3-D Cartesian MPI decomposition.
// Each rank owns a contiguous block (lx,ly,lz) of the global grid, stored
// with a one-cell halo on every side (padded layout (lx+2,ly+2,lz+2)).
// Global-boundary cells are copied unchanged (original semantics); every
// other owned cell is updated as the average of itself and its 6 neighbours.
// Halo exchange is non-blocking (all six faces in flight at once) and
// overlapped with the halo-independent interior computation.

static inline size_t local_len(size_t n, int p, int coord, size_t &start) {
    size_t base = n / (size_t)p;
    size_t rem = n % (size_t)p;
    start = (size_t)coord * base + std::min((size_t)coord, rem);
    return base + ((size_t)coord < rem ? 1 : 0);
}

// Choose (px,py,pz), px*py*pz == P, minimizing halo volume (with a
// preference for balanced local blocks).  Restricted to px<=nx etc. when
// possible so no rank is empty.
static void choose_dims(int P, size_t nx, size_t ny, size_t nz,
                        int &px_out, int &py_out, int &pz_out) {
    long bestScore = -1;
    int bx = 1, by = 1, bz = P;
    for (int px = 1; px <= P; ++px) {
        if (P % px) continue;
        for (int py = 1; py <= P / px; ++py) {
            if ((P / px) % py) continue;
            int pz = P / px / py;
            bool ok = ((size_t)px <= nx && (size_t)py <= ny && (size_t)pz <= nz);
            // Average local dimensions.
            double ax = (double)nx / px, ay = (double)ny / py, az = (double)nz / pz;
            double comm = 0.0;
            if (px > 1) comm += 2.0 * ay * az;
            if (py > 1) comm += 2.0 * ax * az;
            if (pz > 1) comm += 2.0 * ax * ay;
            // Penalize imbalance of the worst (largest) block a little.
            double vol = ax * ay * az;
            double score_d = comm + 0.01 * vol;
            long score = (long)(score_d * 1024.0);
            if (!ok) score += (1L << 50);  // strongly disprefer empty ranks
            // Prefer more balanced dims on ties: smaller max/min ratio.
            double mx = std::max({ax, ay, az}), mn = std::max(1.0, std::min({ax, ay, az}));
            score += (long)((mx / mn) * 1024.0);
            if (bestScore < 0 || score < bestScore) {
                bestScore = score; bx = px; by = py; bz = pz;
            }
        }
    }
    px_out = bx; py_out = by; pz_out = bz;
}

bool validateResult(const std::vector<Real> &grid,
                    [[maybe_unused]] const size_t nx,
                    [[maybe_unused]] const size_t ny,
                    [[maybe_unused]] const size_t nz) {
    for (const auto &val : grid) {
        if (std::isnan(val) || std::isinf(val)) {
            printf("Validation failed: found NaN or Inf value\n");
            return false;
        }
    }
    Real minVal = grid[0], maxVal = grid[0];
    for (const auto &val : grid) {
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

void printUsage(const char *progName) {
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

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, nprocs = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
    const bool root = (rank == 0);

    size_t nx = 128, ny = 0, nz = 0;
    int iterations = 10;
    bool validate = false, printResults = false;
    int parseErr = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-x") == 0 && i + 1 < argc) nx = (size_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "-y") == 0 && i + 1 < argc) ny = (size_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "-z") == 0 && i + 1 < argc) nz = (size_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "-i") == 0 && i + 1 < argc) iterations = atoi(argv[++i]);
        else if (strcmp(argv[i], "-v") == 0) validate = true;
        else if (strcmp(argv[i], "-r") == 0) printResults = true;
        else if (strcmp(argv[i], "-h") == 0) { if (root) printUsage(argv[0]); MPI_Finalize(); return 0; }
        else { parseErr = 1; if (root) printf("Unknown option: %s\n", argv[i]); break; }
    }
    if (parseErr) {
        if (root) printUsage(argv[0]);
        MPI_Finalize();
        return 1;
    }
    if (ny == 0) ny = nx;
    if (nz == 0) nz = nx;
    if (iterations < 0) iterations = 0;

    if (root) {
        printf("3D Stencil Benchmark\n");
        printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
        printf("Iterations: %d\n", iterations);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    int px, py, pz;
    choose_dims(nprocs, nx, ny, nz, px, py, pz);
    int dims[3] = {px, py, pz};
    int periods[3] = {0, 0, 0};
    MPI_Comm cart = MPI_COMM_WORLD;
    if (nprocs > 1) {
        MPI_Cart_create(MPI_COMM_WORLD, 3, dims, periods, 0, &cart);
    }
    int coords[3] = {0, 0, 0};
    if (cart != MPI_COMM_WORLD) {
        int cartRank = 0;
        MPI_Comm_rank(cart, &cartRank);
        MPI_Cart_coords(cart, cartRank, 3, coords);
    }

    size_t x0, y0, z0;
    size_t lx = local_len(nx, px, coords[0], x0);
    size_t ly = local_len(ny, py, coords[1], y0);
    size_t lz = local_len(nz, pz, coords[2], z0);

    const size_t Lx = lx + 2, Ly = ly + 2, Lz = lz + 2;
    const size_t plane = Lx * Ly;
    const size_t paddedN = plane * Lz;
    const size_t localN = lx * ly * lz;

    // Neighbours (MPI_PROC_NULL at global boundaries).
    int nbrSrc[3] = {MPI_PROC_NULL, MPI_PROC_NULL, MPI_PROC_NULL};
    int nbrDst[3] = {MPI_PROC_NULL, MPI_PROC_NULL, MPI_PROC_NULL};
    if (cart != MPI_COMM_WORLD) {
        for (int d = 0; d < 3; ++d) MPI_Cart_shift(cart, d, 1, &nbrSrc[d], &nbrDst[d]);
    }

    std::vector<Real> buf0(paddedN), buf1(paddedN);
    Real *gridA = buf0.data(), *gridB = buf1.data();

    if (root) printf("Initializing grid...\n");
    // Initialize owned cells exactly as the serial code: (global_idx % 19).
    for (size_t gz = 0; gz < lz; ++gz) {
        for (size_t gy = 0; gy < ly; ++gy) {
            Real *row = gridA + ((gz + 1) * Ly + (gy + 1)) * Lx + 1;
            size_t gidx = (z0 + gz) * (nx * ny) + (y0 + gy) * nx + x0;
            for (size_t gx = 0; gx < lx; ++gx, ++gidx)
                row[gx] = (Real)(gidx % 19) * 1.0;
        }
    }

    // Halo pack buffers.
    const size_t szX = ly * lz, szY = lx * lz, szZ = lx * ly;
    std::vector<Real> sendXmn(std::max<size_t>(szX, 1)), sendXmx(std::max<size_t>(szX, 1));
    std::vector<Real> sendYmn(std::max<size_t>(szY, 1)), sendYmx(std::max<size_t>(szY, 1));
    std::vector<Real> sendZmn(std::max<size_t>(szZ, 1)), sendZmx(std::max<size_t>(szZ, 1));
    std::vector<Real> recvXmn(std::max<size_t>(szX, 1)), recvXmx(std::max<size_t>(szX, 1));
    std::vector<Real> recvYmn(std::max<size_t>(szY, 1)), recvYmx(std::max<size_t>(szY, 1));
    std::vector<Real> recvZmn(std::max<size_t>(szZ, 1)), recvZmx(std::max<size_t>(szZ, 1));

    auto P3 = [&](auto *g, size_t x, size_t y, size_t z) -> auto & {
        return g[((z + 1) * Ly + (y + 1)) * Lx + (x + 1)];
    };

    if (root) printf("Running stencil computation...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    for (int iter = 0; iter < iterations; ++iter) {
        Real * __restrict__ in = (iter % 2 == 0) ? gridA : gridB;
        Real * __restrict__ out = (iter % 2 == 0) ? gridB : gridA;

        // ---- Pack outgoing faces (from `in`) ----
        // x faces: plane (y,z), element (z*ly+y)
        if ((nbrDst[0] != MPI_PROC_NULL || nbrSrc[0] != MPI_PROC_NULL) && szX && lx) {
            for (size_t gz = 0; gz < lz; ++gz)
                for (size_t gy = 0; gy < ly; ++gy) {
                    sendXmn[gz * ly + gy] = P3(in, 0, gy, gz);
                    sendXmx[gz * ly + gy] = P3(in, lx - 1, gy, gz);
                }
        }
        // y faces: order (z,x)
        if ((nbrDst[1] != MPI_PROC_NULL || nbrSrc[1] != MPI_PROC_NULL) && szY && ly) {
            for (size_t gz = 0; gz < lz; ++gz) {
                memcpy(&sendYmn[gz * lx], &P3(in, 0, 0, gz), lx * sizeof(Real));
                memcpy(&sendYmx[gz * lx], &P3(in, 0, ly - 1, gz), lx * sizeof(Real));
            }
        }
        // z faces: order (y,x)
        if ((nbrDst[2] != MPI_PROC_NULL || nbrSrc[2] != MPI_PROC_NULL) && szZ && lz) {
            for (size_t gy = 0; gy < ly; ++gy) {
                memcpy(&sendZmn[gy * lx], &P3(in, 0, gy, 0), lx * sizeof(Real));
                memcpy(&sendZmx[gy * lx], &P3(in, 0, gy, lz - 1), lx * sizeof(Real));
            }
        }

        // ---- Post all communication ----
        MPI_Request reqs[12];
        int nreq = 0;
        // Tags by travel direction: data sent in -dir uses even tag, in
        // +dir odd tag, so a send matches the receiver on the far side.
        struct Face { int dir; int sign; Real *sbuf; Real *rbuf; int cnt; int stag; int rtag; };
        Face faces[6] = {
            {0, -1, sendXmn.data(), recvXmn.data(), (int)szX, 10, 11},
            {0, +1, sendXmx.data(), recvXmx.data(), (int)szX, 11, 10},
            {1, -1, sendYmn.data(), recvYmn.data(), (int)szY, 12, 13},
            {1, +1, sendYmx.data(), recvYmx.data(), (int)szY, 13, 12},
            {2, -1, sendZmn.data(), recvZmn.data(), (int)szZ, 14, 15},
            {2, +1, sendZmx.data(), recvZmx.data(), (int)szZ, 15, 14},
        };
        for (auto &f : faces) {
            int peer = (f.sign < 0) ? nbrSrc[f.dir] : nbrDst[f.dir];
            if (peer == MPI_PROC_NULL || f.cnt == 0) continue;
            MPI_Irecv(f.rbuf, f.cnt, MPI_DOUBLE, peer, f.rtag, cart, &reqs[nreq++]);
            MPI_Isend(f.sbuf, f.cnt, MPI_DOUBLE, peer, f.stag, cart, &reqs[nreq++]);
        }

        // ---- Overlap: deep interior (needs no halo) ----
        if (lx >= 3 && ly >= 3 && lz >= 3) {
            for (size_t gz = 1; gz + 1 < lz; ++gz) {
                size_t p0 = (gz + 1) * plane;
                for (size_t gy = 1; gy + 1 < ly; ++gy) {
                    size_t base = p0 + (gy + 1) * Lx + 1;
                    const Real * __restrict__ c = in + base;
                    Real * __restrict__ o = out + base;
                    for (size_t gx = 1; gx + 1 < lx; ++gx) {
                        o[gx] = (c[gx] + c[gx - 1] + c[gx + 1] + c[gx - (ptrdiff_t)Lx] +
                                 c[gx + Lx] + c[gx - (ptrdiff_t)plane] + c[gx + plane]) / 7.0;
                    }
                }
            }
        }

        // ---- Overlap: copy global-boundary cells ----
        auto copy_plane_x = [&](size_t gx) {
            for (size_t gz = 0; gz < lz; ++gz)
                for (size_t gy = 0; gy < ly; ++gy)
                    P3(out, gx, gy, gz) = P3(in, gx, gy, gz);
        };
        auto copy_plane_y = [&](size_t gy) {
            for (size_t gz = 0; gz < lz; ++gz)
                memcpy(&P3(out, 0, gy, gz), &P3(in, 0, gy, gz), lx * sizeof(Real));
        };
        auto copy_plane_z = [&](size_t gz) {
            for (size_t gy = 0; gy < ly; ++gy)
                memcpy(&P3(out, 0, gy, gz), &P3(in, 0, gy, gz), lx * sizeof(Real));
        };
        if (x0 == 0 && lx) copy_plane_x(0);
        if (x0 + lx == nx && lx) copy_plane_x(lx - 1);
        if (y0 == 0 && ly) copy_plane_y(0);
        if (y0 + ly == ny && ly) copy_plane_y(ly - 1);
        if (z0 == 0 && lz) copy_plane_z(0);
        if (z0 + lz == nz && lz) copy_plane_z(lz - 1);

        if (nreq) MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE);

        // ---- Unpack halos into padded `in` ----
        if (nbrSrc[0] != MPI_PROC_NULL && szX) {
            for (size_t gz = 0; gz < lz; ++gz)
                for (size_t gy = 0; gy < ly; ++gy)
                    in[((gz + 1) * Ly + (gy + 1)) * Lx + 0] = recvXmn[gz * ly + gy];        // from -x
        }
        if (nbrDst[0] != MPI_PROC_NULL && szX) {
            for (size_t gz = 0; gz < lz; ++gz)
                for (size_t gy = 0; gy < ly; ++gy)
                    in[((gz + 1) * Ly + (gy + 1)) * Lx + (lx + 1)] = recvXmx[gz * ly + gy]; // from +x
        }
        if (nbrSrc[1] != MPI_PROC_NULL && szY) {
            for (size_t gz = 0; gz < lz; ++gz)
                memcpy(&in[((gz + 1) * Ly + 0) * Lx + 1], &recvYmn[gz * lx], lx * sizeof(Real));
        }
        if (nbrDst[1] != MPI_PROC_NULL && szY) {
            for (size_t gz = 0; gz < lz; ++gz)
                memcpy(&in[((gz + 1) * Ly + (ly + 1)) * Lx + 1], &recvYmx[gz * lx], lx * sizeof(Real));
        }
        if (nbrSrc[2] != MPI_PROC_NULL && szZ) {
            for (size_t gy = 0; gy < ly; ++gy)
                memcpy(&in[(0 * Ly + (gy + 1)) * Lx + 1], &recvZmn[gy * lx], lx * sizeof(Real));
        }
        if (nbrDst[2] != MPI_PROC_NULL && szZ) {
            for (size_t gy = 0; gy < ly; ++gy)
                memcpy(&in[(lz + 1) * Ly * Lx + (gy + 1) * Lx + 1], &recvZmx[gy * lx], lx * sizeof(Real));
        }

        // ---- Remaining surface interior cells (need halo) ----
        auto cell = [&](size_t gx, size_t gy, size_t gz) {
            size_t Gx = x0 + gx, Gy = y0 + gy, Gz = z0 + gz;
            if (Gx == 0 || Gx + 1 == nx || Gy == 0 || Gy + 1 == ny || Gz == 0 || Gz + 1 == nz)
                return; // global boundary: already copied
            size_t idx = ((gz + 1) * Ly + (gy + 1)) * Lx + (gx + 1);
            const Real *c = in + idx;
            out[idx] = (c[0] + c[-1] + c[1] + c[-(ptrdiff_t)Lx] + c[Lx] +
                        c[-(ptrdiff_t)plane] + c[plane]) / 7.0;
        };
        if (lx && ly && lz) {
            for (size_t gz = 0; gz < lz; ++gz)
                for (size_t gy = 0; gy < ly; ++gy) { cell(0, gy, gz); if (lx > 1) cell(lx - 1, gy, gz); }
            if (lx > 2)
                for (size_t gz = 0; gz < lz; ++gz)
                    for (size_t gy : {(size_t)0, ly - 1})
                        for (size_t gx = 1; gx + 1 < lx; ++gx) cell(gx, gy, gz);
            if (lx > 2 && ly > 2)
                for (size_t gx = 1; gx + 1 < lx; ++gx)
                    for (size_t gy = 1; gy + 1 < ly; ++gy) {
                        cell(gx, gy, 0);
                        if (lz > 1) cell(gx, gy, lz - 1);
                    }
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    long local_ms = duration.count();
    long max_ms = 0;
    MPI_Reduce(&local_ms, &max_ms, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

    if (root) {
        printf("Computation time: %ld ms\n", max_ms);
        double cellUpdates = 0.0;
        if (nx > 2 && ny > 2 && nz > 2)
            cellUpdates = (double)((nx - 2) * (ny - 2) * (nz - 2)) * (double)iterations;
        double secs = max_ms / 1000.0;
        if (secs <= 0.0) secs = 0.001;
        double mcups = cellUpdates / secs / 1e6;
        printf("Performance: %.3f MCellUpdates/s\n", mcups);
    }

    int exitCode = 0;
    if (printResults || validate) {
        // Gather owned cells (packed in z,y,x order) to root, scatter into
        // a full global-order grid, then reuse the serial utilities.
        const Real *fin = (iterations % 2 == 0) ? gridA : gridB;
        std::vector<Real> packed;
        packed.reserve(localN);
        for (size_t gz = 0; gz < lz; ++gz)
            for (size_t gy = 0; gy < ly; ++gy) {
                const Real *row = &P3(fin, 0, gy, gz);
                packed.insert(packed.end(), row, row + lx);
            }
        std::vector<Real> full;
        if (root) full.resize(nx * ny * nz);
        // Learn every rank's block size and coordinates (in WORLD rank
        // order) so the gather does not assume any cart/world rank mapping.
        std::vector<int> counts(nprocs, 0), displs(nprocs, 0);
        std::vector<int> allCoords((size_t)nprocs * 3, 0);
        {
            int myN = (int)localN;
            MPI_Gather(&myN, 1, MPI_INT, root ? counts.data() : nullptr, 1, MPI_INT, 0, MPI_COMM_WORLD);
            MPI_Gather(coords, 3, MPI_INT, root ? allCoords.data() : nullptr, 3, MPI_INT, 0, MPI_COMM_WORLD);
        }
        if (root) {
            size_t off = 0;
            for (int r = 0; r < nprocs; ++r) { displs[r] = (int)off; off += (size_t)counts[r]; }
        }
        std::vector<Real> gathered;
        if (root) gathered.resize(nx * ny * nz);
        MPI_Gatherv(packed.data(), (int)localN, MPI_DOUBLE,
                    root ? gathered.data() : nullptr, counts.data(), displs.data(),
                    MPI_DOUBLE, 0, MPI_COMM_WORLD);
        if (root) {
            for (int r = 0; r < nprocs; ++r) {
                int *c = &allCoords[(size_t)r * 3];
                size_t sx, sy, sz;
                size_t ddx = local_len(nx, px, c[0], sx);
                size_t ddy = local_len(ny, py, c[1], sy);
                size_t ddz = local_len(nz, pz, c[2], sz);
                const Real *src = gathered.data() + displs[r];
                for (size_t gz = 0; gz < ddz; ++gz)
                    for (size_t gy = 0; gy < ddy; ++gy) {
                        Real *dst = &full[((sz + gz) * ny + (sy + gy)) * nx + sx];
                        memcpy(dst, src, ddx * sizeof(Real));
                        src += ddx;
                    }
            }
            if (printResults) print_results(full, "Grid");
            if (validate) {
                printf("Validating result...\n");
                bool valid = validateResult(full, nx, ny, nz);
                printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
                exitCode = valid ? 0 : 1;
            }
        }
        // All ranks must exit with the same code.
        MPI_Bcast(&exitCode, 1, MPI_INT, 0, MPI_COMM_WORLD);
    }

    if (cart != MPI_COMM_WORLD) MPI_Comm_free(&cart);
    MPI_Finalize();
    return exitCode;
}
