#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include <mpi.h>

#include "../common/results_output.hpp"

using Real = double;

// 7-point stencil, 3D Cartesian MPI decomposition.
// Each rank owns a contiguous sub-block (+1 halo layer). Halo faces (only
// face neighbours are needed for a 7-point stencil) are exchanged with
// non-blocking point-to-point communication, overlapped with the interior
// computation that does not depend on halo data.

namespace {

// Partition [0,n) into p parts; return {start,length} for part `coord`.
inline std::pair<int, int> partition(int n, int p, int coord) {
    const int base = n / p;
    const int rem = n % p;
    const int start = coord * base + std::min(coord, rem);
    const int len = base + (coord < rem ? 1 : 0);
    return {start, len};
}

// Choose px*py*pz == size minimising (weighted) halo surface of a sub-block.
void chooseDims(int size, int nx, int ny, int nz, int& px, int& py, int& pz) {
    double best = std::numeric_limits<double>::infinity();
    px = 1; py = 1; pz = size;
    bool haveFeasible = false;
    for (int pass = 0; pass < 2; ++pass) {
        for (int tx = 1; tx <= size; ++tx) {
            if (size % tx != 0) continue;
            for (int ty = 1; ty <= size / tx; ++ty) {
                if ((size / tx) % ty != 0) continue;
                const int tz = size / (tx * ty);
                if (pass == 0 && (tx > nx || ty > ny || tz > nz)) continue;
                const double lx = double(nx) / tx;
                const double ly = double(ny) / ty;
                const double lz = double(nz) / tz;
                // x-faces are strided (most expensive to pack), z-faces contiguous.
                double cost = 0.0;
                if (tx > 1) cost += 1.25 * ly * lz;
                if (ty > 1) cost += 1.10 * lx * lz;
                if (tz > 1) cost += 1.00 * lx * ly;
                // Mild penalty for load imbalance from indivisible dimensions.
                const double vol = lx * ly * lz;
                const double imbalance = (lx - std::floor(lx)) + (ly - std::floor(ly)) + (lz - std::floor(lz));
                cost += 1e-9 * imbalance * vol;
                if (cost < best) {
                    best = cost; px = tx; py = ty; pz = tz; haveFeasible = true;
                }
            }
        }
        if (haveFeasible) break;
    }
}

bool validateResult(const std::vector<Real>& grid, [[maybe_unused]] const size_t nx,
                    [[maybe_unused]] const size_t ny, [[maybe_unused]] const size_t nz) {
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

} // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    const bool isRoot = (rank == 0);

    int nx = 128, ny = 0, nz = 0, iterations = 10;
    bool validate = false, printResults = false;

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
            if (isRoot) printUsage(argv[0]);
            MPI_Finalize();
            return 0;
        } else {
            if (isRoot) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 1;
        }
    }
    if (ny == 0) ny = nx;
    if (nz == 0) nz = nx;
    if (nx <= 0 || ny <= 0 || nz <= 0 || iterations < 0) {
        if (isRoot) printUsage(argv[0]);
        MPI_Finalize();
        return 1;
    }

    if (isRoot) {
        printf("3D Stencil Benchmark\n");
        printf("Grid size: %d x %d x %d\n", nx, ny, nz);
        printf("Iterations: %d\n", iterations);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        fflush(stdout);
    }

    // --- 3D Cartesian decomposition ---
    int px, py, pz;
    chooseDims(size, nx, ny, nz, px, py, pz);
    const int dims[3] = {px, py, pz};
    const int periods[3] = {0, 0, 0};
    MPI_Comm cart;
    MPI_Cart_create(MPI_COMM_WORLD, 3, dims, periods, 0, &cart);
    int coords[3];
    MPI_Cart_coords(cart, rank, 3, coords);
    int nbrL[3], nbrR[3];
    for (int d = 0; d < 3; ++d) {
        MPI_Cart_shift(cart, d, 1, &nbrL[d], &nbrR[d]); // [neg, pos]
    }
    const bool hasL[3] = {nbrL[0] != MPI_PROC_NULL, nbrL[1] != MPI_PROC_NULL, nbrL[2] != MPI_PROC_NULL};
    const bool hasR[3] = {nbrR[0] != MPI_PROC_NULL, nbrR[1] != MPI_PROC_NULL, nbrR[2] != MPI_PROC_NULL};

    const auto [x0, lx] = partition(nx, px, coords[0]);
    const auto [y0, ly] = partition(ny, py, coords[1]);
    const auto [z0, lz] = partition(nz, pz, coords[2]);
    const int x1 = x0 + lx, y1 = y0 + ly, z1 = z0 + lz;

    // Padded local storage: owned indices 1..l in each dimension, halo at 0 and l+1.
    const int sx = lx + 2, syPad = ly + 2;
    const int sY = sx, sZ = sx * syPad;
    const size_t localPadded = size_t(sx) * size_t(syPad) * size_t(lz + 2);
    std::vector<Real> bufA(localPadded), bufB(localPadded);

    // Initialize owned block with the serial global index pattern.
    {
        const size_t gPlane = size_t(nx) * size_t(ny);
        for (int kz = 0; kz < lz; ++kz) {
            const size_t gz = size_t(z0 + kz);
            for (int ky = 0; ky < ly; ++ky) {
                const size_t gy = size_t(y0 + ky);
                Real* row = &bufA[(kz + 1) * sZ + (ky + 1) * sY + 1];
                const size_t base = gz * gPlane + gy * size_t(nx) + size_t(x0);
                for (int kx = 0; kx < lx; ++kx) {
                    row[kx] = Real((base + size_t(kx)) % 19) * 1.0;
                }
            }
        }
    }

    // Halo pack buffers (face areas). Separate left/right send buffers.
    const size_t xFace = size_t(std::max(ly, 0)) * size_t(std::max(lz, 0));
    const size_t yFace = size_t(std::max(lx, 0)) * size_t(std::max(lz, 0));
    const size_t zFace = size_t(std::max(lx, 0)) * size_t(std::max(ly, 0));
    std::vector<Real> sendXL(xFace), sendXR(xFace), recvXL(xFace), recvXR(xFace);
    std::vector<Real> sendYL(yFace), sendYR(yFace), recvYL(yFace), recvYR(yFace);
    std::vector<Real> sendZL(zFace), sendZR(zFace), recvZL(zFace), recvZR(zFace);

    // Global-interior owned range (local 0-based indices, inclusive); empty if lo>hi.
    const int ixLo = std::max(x0, 1) - x0, ixHi = std::min(x1 - 1, nx - 2) - x0;
    const int iyLo = std::max(y0, 1) - y0, iyHi = std::min(y1 - 1, ny - 2) - y0;
    const int izLo = std::max(z0, 1) - z0, izHi = std::min(z1 - 1, nz - 2) - z0;

    // Interior range that does not depend on halo data (overlap region).
    const int pxLo = std::max(ixLo, hasL[0] ? 1 : 0), pxHi = std::min(ixHi, hasR[0] ? lx - 2 : lx - 1);
    const int pyLo = std::max(iyLo, hasL[1] ? 1 : 0), pyHi = std::min(iyHi, hasR[1] ? ly - 2 : ly - 1);
    const int pzLo = std::max(izLo, hasL[2] ? 1 : 0), pzHi = std::min(izHi, hasR[2] ? lz - 2 : lz - 1);
    const bool hasInterior = (ixLo <= ixHi && iyLo <= iyHi && izLo <= izHi);
    const bool hasPhase1 = hasInterior && (pxLo <= pxHi && pyLo <= pyHi && pzLo <= pzHi);

    // Compute stencil for a rectangular block of owned (0-based) indices.
    auto computeBlock = [&](const Real* in, Real* out, int xLo, int xHi, int yLo, int yHi, int zLo, int zHi) {
        for (int kz = zLo; kz <= zHi; ++kz) {
            for (int ky = yLo; ky <= yHi; ++ky) {
                const Real* ip = in + (kz + 1) * sZ + (ky + 1) * sY + 1;
                Real* op = out + (kz + 1) * sZ + (ky + 1) * sY + 1;
                for (int kx = xLo; kx <= xHi; ++kx) {
                    const size_t idx = size_t(kx);
                    const Real center = ip[idx];
                    const Real left = ip[idx - 1];
                    const Real right = ip[idx + 1];
                    const Real front = ip[idx - sY];
                    const Real back = ip[idx + sY];
                    const Real bottom = ip[idx - sZ];
                    const Real top = ip[idx + sZ];
                    op[idx] = (center + left + right + front + back + bottom + top) / 7.0;
                }
            }
        }
    };

    // Copy global-boundary planes owned by this rank (in -> out). Independent of halos.
    auto copyBoundaries = [&](const Real* in, Real* out) {
        if (lx == 0 || ly == 0 || lz == 0) return;
        auto copyPlaneX = [&](int kx) {
            for (int kz = 0; kz < lz; ++kz)
                for (int ky = 0; ky < ly; ++ky) {
                    const size_t o = size_t((kz + 1) * sZ + (ky + 1) * sY + 1 + kx);
                    out[o] = in[o];
                }
        };
        auto copyPlaneY = [&](int ky) {
            for (int kz = 0; kz < lz; ++kz) {
                const size_t o = size_t((kz + 1) * sZ + (ky + 1) * sY + 1);
                std::memcpy(&out[o], &in[o], size_t(lx) * sizeof(Real));
            }
        };
        auto copyPlaneZ = [&](int kz) {
            for (int ky = 0; ky < ly; ++ky) {
                const size_t o = size_t((kz + 1) * sZ + (ky + 1) * sY + 1);
                std::memcpy(&out[o], &in[o], size_t(lx) * sizeof(Real));
            }
        };
        if (x0 == 0) copyPlaneX(0);
        if (x1 == nx) copyPlaneX(lx - 1);
        if (y0 == 0) copyPlaneY(0);
        if (y1 == ny) copyPlaneY(ly - 1);
        if (z0 == 0) copyPlaneZ(0);
        if (z1 == nz) copyPlaneZ(lz - 1);
    };

    if (isRoot) printf("Running stencil computation...\n");

    MPI_Barrier(cart);
    const double startT = MPI_Wtime();

    std::vector<Real>* curP = &bufA;
    std::vector<Real>* nxtP = &bufB;

    MPI_Request reqs[12];

    for (int iter = 0; iter < iterations; ++iter) {
        Real* in = curP->data();
        Real* out = nxtP->data();
        int nreq = 0;

        // Post receives first.
        if (hasL[0]) MPI_Irecv(recvXL.data(), int(xFace), MPI_DOUBLE, nbrL[0], 0, cart, &reqs[nreq++]);
        if (hasR[0]) MPI_Irecv(recvXR.data(), int(xFace), MPI_DOUBLE, nbrR[0], 0, cart, &reqs[nreq++]);
        if (hasL[1]) MPI_Irecv(recvYL.data(), int(yFace), MPI_DOUBLE, nbrL[1], 1, cart, &reqs[nreq++]);
        if (hasR[1]) MPI_Irecv(recvYR.data(), int(yFace), MPI_DOUBLE, nbrR[1], 1, cart, &reqs[nreq++]);
        if (hasL[2]) MPI_Irecv(recvZL.data(), int(zFace), MPI_DOUBLE, nbrL[2], 2, cart, &reqs[nreq++]);
        if (hasR[2]) MPI_Irecv(recvZR.data(), int(zFace), MPI_DOUBLE, nbrR[2], 2, cart, &reqs[nreq++]);

        // Pack and send faces.
        if (hasL[0] || hasR[0]) {
            for (int kz = 0; kz < lz; ++kz) {
                for (int ky = 0; ky < ly; ++ky) {
                    const Real* base = in + (kz + 1) * sZ + (ky + 1) * sY + 1;
                    Real* pl = sendXL.data() + size_t(kz) * size_t(ly) + size_t(ky);
                    Real* pr = sendXR.data() + size_t(kz) * size_t(ly) + size_t(ky);
                    *pl = base[0];
                    *pr = base[lx - 1];
                }
            }
            if (hasL[0]) MPI_Isend(sendXL.data(), int(xFace), MPI_DOUBLE, nbrL[0], 0, cart, &reqs[nreq++]);
            if (hasR[0]) MPI_Isend(sendXR.data(), int(xFace), MPI_DOUBLE, nbrR[0], 0, cart, &reqs[nreq++]);
        }
        if (hasL[1] || hasR[1]) {
            for (int kz = 0; kz < lz; ++kz) {
                std::memcpy(&sendYL[size_t(kz) * size_t(lx)], in + (kz + 1) * sZ + 1 * sY + 1, size_t(lx) * sizeof(Real));
                std::memcpy(&sendYR[size_t(kz) * size_t(lx)], in + (kz + 1) * sZ + ly * sY + 1, size_t(lx) * sizeof(Real));
            }
            if (hasL[1]) MPI_Isend(sendYL.data(), int(yFace), MPI_DOUBLE, nbrL[1], 1, cart, &reqs[nreq++]);
            if (hasR[1]) MPI_Isend(sendYR.data(), int(yFace), MPI_DOUBLE, nbrR[1], 1, cart, &reqs[nreq++]);
        }
        if (hasL[2] || hasR[2]) {
            if (hasL[2])
                for (int ky = 0; ky < ly; ++ky)
                    std::memcpy(&sendZL[size_t(ky) * size_t(lx)], in + 1 * sZ + (ky + 1) * sY + 1, size_t(lx) * sizeof(Real));
            if (hasR[2])
                for (int ky = 0; ky < ly; ++ky)
                    std::memcpy(&sendZR[size_t(ky) * size_t(lx)], in + lz * sZ + (ky + 1) * sY + 1, size_t(lx) * sizeof(Real));
            if (hasL[2]) MPI_Isend(sendZL.data(), int(zFace), MPI_DOUBLE, nbrL[2], 2, cart, &reqs[nreq++]);
            if (hasR[2]) MPI_Isend(sendZR.data(), int(zFace), MPI_DOUBLE, nbrR[2], 2, cart, &reqs[nreq++]);
        }

        // Overlap: boundary pass + halo-independent interior while transfers fly.
        copyBoundaries(in, out);
        if (hasPhase1) computeBlock(in, out, pxLo, pxHi, pyLo, pyHi, pzLo, pzHi);

        if (nreq > 0) MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE);

        // Unpack received halos.
        if (hasL[0]) {
            for (int kz = 0; kz < lz; ++kz)
                for (int ky = 0; ky < ly; ++ky)
                    in[(kz + 1) * sZ + (ky + 1) * sY + 0] = recvXL[size_t(kz) * size_t(ly) + size_t(ky)];
        }
        if (hasR[0]) {
            for (int kz = 0; kz < lz; ++kz)
                for (int ky = 0; ky < ly; ++ky)
                    in[(kz + 1) * sZ + (ky + 1) * sY + (lx + 1)] = recvXR[size_t(kz) * size_t(ly) + size_t(ky)];
        }
        if (hasL[1]) {
            for (int kz = 0; kz < lz; ++kz)
                std::memcpy(in + (kz + 1) * sZ + 0 * sY + 1, &recvYL[size_t(kz) * size_t(lx)], size_t(lx) * sizeof(Real));
        }
        if (hasR[1]) {
            for (int kz = 0; kz < lz; ++kz)
                std::memcpy(in + (kz + 1) * sZ + (ly + 1) * sY + 1, &recvYR[size_t(kz) * size_t(lx)], size_t(lx) * sizeof(Real));
        }
        if (hasL[2]) {
            for (int ky = 0; ky < ly; ++ky)
                std::memcpy(in + 0 * sZ + (ky + 1) * sY + 1, &recvZL[size_t(ky) * size_t(lx)], size_t(lx) * sizeof(Real));
        }
        if (hasR[2]) {
            for (int ky = 0; ky < ly; ++ky)
                std::memcpy(in + (lz + 1) * sZ + (ky + 1) * sY + 1, &recvZR[size_t(ky) * size_t(lx)], size_t(lx) * sizeof(Real));
        }

        // Halo-dependent shell: remaining global-interior points, decomposed
        // into x-faces, then y-faces (x-range trimmed), then z-faces (x,y trimmed).
        if (hasInterior) {
            const bool phase1CoversX = hasPhase1 && (pxLo <= ixLo) && (pxHi >= ixHi);
            if (!phase1CoversX) {
                // x faces over full interior y,z ranges
                if (hasL[0] && ixLo == 0) computeBlock(in, out, ixLo, ixLo, iyLo, iyHi, izLo, izHi);
                if (hasR[0] && ixHi == lx - 1) computeBlock(in, out, ixHi, ixHi, iyLo, iyHi, izLo, izHi);
                if (lx == 1 && hasL[0] && hasR[0]) {
                    // single x-slice already handled by first call (ixLo==ixHi==0); avoid double
                }
            }
            // y faces, x restricted to phase-1 x-range (or interior minus x-faces)
            int yFxLo = ixLo, yFxHi = ixHi;
            if (hasL[0] && ixLo == 0) yFxLo = ixLo + 1;
            if (hasR[0] && ixHi == lx - 1 && yFxHi == ixHi) yFxHi = ixHi - 1;
            if (hasPhase1) { yFxLo = pxLo; yFxHi = pxHi; }
            if (yFxLo <= yFxHi && !(hasPhase1 && pyLo <= iyLo && pyHi >= iyHi)) {
                if (hasL[1] && iyLo == 0) computeBlock(in, out, yFxLo, yFxHi, iyLo, iyLo, izLo, izHi);
                if (hasR[1] && iyHi == ly - 1 && iyHi != iyLo) computeBlock(in, out, yFxLo, yFxHi, iyHi, iyHi, izLo, izHi);
                else if (hasR[1] && iyHi == ly - 1 && iyHi == iyLo && !(hasL[1] && iyLo == 0))
                    computeBlock(in, out, yFxLo, yFxHi, iyHi, iyHi, izLo, izHi);
            }
            // z faces, x/y restricted to phase-1 ranges (or trimmed interior)
            int zFxLo = yFxLo, zFxHi = yFxHi, zFyLo = iyLo, zFyHi = iyHi;
            if (hasL[1] && iyLo == 0) zFyLo = iyLo + 1;
            if (hasR[1] && iyHi == ly - 1 && zFyHi == iyHi) zFyHi = iyHi - 1;
            if (hasPhase1) { zFyLo = pyLo; zFyHi = pyHi; }
            if (zFxLo <= zFxHi && zFyLo <= zFyHi && !(hasPhase1 && pzLo <= izLo && pzHi >= izHi)) {
                if (hasL[2] && izLo == 0) computeBlock(in, out, zFxLo, zFxHi, zFyLo, zFyHi, izLo, izLo);
                if (hasR[2] && izHi == lz - 1 && izHi != izLo) computeBlock(in, out, zFxLo, zFxHi, zFyLo, zFyHi, izHi, izHi);
                else if (hasR[2] && izHi == lz - 1 && izHi == izLo && !(hasL[2] && izLo == 0))
                    computeBlock(in, out, zFxLo, zFxHi, zFyLo, zFyHi, izHi, izHi);
            }
        }

        std::swap(curP, nxtP);
    }

    MPI_Barrier(cart);
    const double endT = MPI_Wtime();
    const double localElapsed = endT - startT;
    double elapsed = 0.0;
    MPI_Reduce(&localElapsed, &elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, cart);

    int exitCode = 0;
    if (isRoot) {
        const long ms = (long)std::llround(elapsed * 1000.0);
        printf("Computation time: %ld ms\n", ms);
        const double interior = double(std::max(nx - 2, 0)) * double(std::max(ny - 2, 0)) * double(std::max(nz - 2, 0));
        const double cellUpdates = interior * double(iterations);
        const double mcups = (elapsed > 0.0) ? cellUpdates / elapsed / 1e6 : 0.0;
        printf("Performance: %.3f MCellUpdates/s\n", mcups);
        fflush(stdout);
    }

    if (printResults || validate) {
        const Real* finalData = curP->data();
        // Pack owned block contiguously (z,y,x).
        std::vector<Real> packed(size_t(std::max(lx * ly * lz, 0)));
        {
            size_t o = 0;
            for (int kz = 0; kz < lz; ++kz)
                for (int ky = 0; ky < ly; ++ky) {
                    std::memcpy(&packed[o], &finalData[(kz + 1) * sZ + (ky + 1) * sY + 1], size_t(lx) * sizeof(Real));
                    o += size_t(lx);
                }
        }
        std::vector<Real> full;
        if (isRoot) {
            full.assign(size_t(nx) * size_t(ny) * size_t(nz), 0.0);
            std::vector<Real> recvBuf;
            for (int r = 0; r < size; ++r) {
                int c[3];
                MPI_Cart_coords(cart, r, 3, c);
                const auto [gx0, glx] = partition(nx, px, c[0]);
                const auto [gy0, gly] = partition(ny, py, c[1]);
                const auto [gz0, glz] = partition(nz, pz, c[2]);
                const int cnt = glx * gly * glz;
                const Real* src = nullptr;
                if (r == 0) {
                    src = packed.data();
                } else {
                    recvBuf.assign(size_t(cnt), 0.0);
                    if (cnt > 0) MPI_Recv(recvBuf.data(), cnt, MPI_DOUBLE, r, 99, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                    src = recvBuf.data();
                }
                size_t o = 0;
                for (int kz = 0; kz < glz; ++kz)
                    for (int ky = 0; ky < gly; ++ky) {
                        Real* dst = &full[(size_t(gz0 + kz) * size_t(ny) + size_t(gy0 + ky)) * size_t(nx) + size_t(gx0)];
                        std::memcpy(dst, src + o, size_t(glx) * sizeof(Real));
                        o += size_t(glx);
                    }
            }
        } else {
            if (!packed.empty()) MPI_Send(packed.data(), int(packed.size()), MPI_DOUBLE, 0, 99, MPI_COMM_WORLD);
            else { char dummy = 0; MPI_Send(&dummy, 0, MPI_BYTE, 0, 99, MPI_COMM_WORLD); }
        }

        if (isRoot) {
            if (printResults) print_results(full, "Grid");
            if (validate) {
                printf("Validating result...\n");
                const bool valid = validateResult(full, size_t(nx), size_t(ny), size_t(nz));
                if (valid) {
                    printf("Validation: PASSED\n");
                    exitCode = 0;
                } else {
                    printf("Validation: FAILED\n");
                    exitCode = 1;
                }
            }
        }
        MPI_Bcast(&exitCode, 1, MPI_INT, 0, MPI_COMM_WORLD);
    }

    MPI_Comm_free(&cart);
    MPI_Finalize();
    return exitCode;
}
