#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include <mpi.h>

#include "../common/results_output.hpp"

// ---------------------------------------------------------------------------
// MPI-parallel Cahn-Hilliard benchmark.
//
// The global nx*ny*nz grid is split over a 3D Cartesian MPI communicator
// (near-cubic factorisation of the rank count, adapted to the grid shape).
// Each rank owns a contiguous sub-domain stored in a padded array with one
// ghost cell per side, so the 7-point Laplacian needs no per-cell boundary
// branches.  Faces lying on the global boundary use clamped (replicated
// edge) values, exactly as in the serial code.
//
// Per time step there are two Laplacian passes (chemical potential, then
// the concentration update), hence two halo exchanges.  Halo exchange is
// non-blocking: faces are posted with MPI_Irecv/MPI_Isend and the interior
// cells that do not depend on any ghost layer are computed while messages
// are in flight; only the boundary shell is computed after MPI_Waitall.
// Face data is packed into contiguous scratch buffers (the x-face is
// strided in the padded layout; y/z faces are row-contiguous copies).
//
// Per-cell arithmetic is kept in the original order so the result is
// bit-identical to the serial program for any rank count / decomposition.
// ---------------------------------------------------------------------------

namespace {

// Choose (px,py,pz) with px*py*pz == nproc maximising the smallest local
// dimension, then minimising the average sub-domain surface area.
void chooseDecomp(int nproc, size_t nx, size_t ny, size_t nz, int dims[3]) {
    int best[3] = {1, 1, nproc};
    long long bestMin = -1;
    double bestSurf = std::numeric_limits<double>::max();
    for (int px = 1; px <= nproc; ++px) {
        if (nproc % px != 0) continue;
        const int rem = nproc / px;
        for (int py = 1; py <= rem; ++py) {
            if (rem % py != 0) continue;
            const int pz = rem / py;
            const long long mn =
                std::min({static_cast<long long>(nx / static_cast<size_t>(px)),
                          static_cast<long long>(ny / static_cast<size_t>(py)),
                          static_cast<long long>(nz / static_cast<size_t>(pz))});
            const double ax = static_cast<double>(nx) / px;
            const double ay = static_cast<double>(ny) / py;
            const double az = static_cast<double>(nz) / pz;
            const double surf = ax * ay + ay * az + ax * az;
            if (mn > bestMin || (mn == bestMin && surf < bestSurf)) {
                bestMin = mn;
                bestSurf = surf;
                best[0] = px; best[1] = py; best[2] = pz;
            }
        }
    }
    dims[0] = best[0]; dims[1] = best[1]; dims[2] = best[2];
}

// Contiguous chunk [start, start+len) of a dimension of size n held by
// coordinate `coord` of a p-way split.  Empty chunks occur only at the far
// end (coord >= n) when p > n.
inline void chunk(size_t n, int p, int coord, size_t& start, size_t& len) {
    const size_t base = n / static_cast<size_t>(p);
    const size_t rem = n % static_cast<size_t>(p);
    const size_t c = static_cast<size_t>(coord);
    len = base + (c < rem ? 1 : 0);
    start = c * base + std::min(c, rem);
}

struct Domain {
    MPI_Comm cart = MPI_COMM_NULL;
    int dims[3] = {1, 1, 1};
    int coords[3] = {0, 0, 0};
    int nbrLo[3] = {-1, -1, -1};
    int nbrHi[3] = {-1, -1, -1};
    size_t g0[3] = {0, 0, 0};    // global origin of this sub-domain
    size_t loc[3] = {0, 0, 0};   // interior sizes (lx, ly, lz)
    size_t pad[3] = {0, 0, 0};   // padded sizes (loc + 2)
    size_t plane = 0;            // pad[0] * pad[1]
    bool hasLo[3] = {false, false, false};
    bool hasHi[3] = {false, false, false};
    bool empty = true;

    // Contiguous scratch buffers for the six faces.
    std::vector<double> sendLo[3], sendHi[3], recvLo[3], recvHi[3];
    MPI_Request reqs[12];
    int nreq = 0;

    Domain() { for (auto& r : reqs) r = MPI_REQUEST_NULL; }

    size_t faceCount(int axis) const {
        const int a = (axis + 1) % 3, b = (axis + 2) % 3;
        return loc[a] * loc[b];
    }

    // Fill ghost faces on the global boundary by replicating edge values
    // (serial clamped boundary condition).
    void fillBoundaryGhosts(double* __restrict__ a) const {
        const size_t LX = pad[0];
        const size_t lx = loc[0], ly = loc[1], lz = loc[2];
        if (!hasLo[0])
            for (size_t z = 1; z <= lz; ++z)
                for (size_t y = 1; y <= ly; ++y) {
                    double* row = a + z * plane + y * LX;
                    row[0] = row[1];
                }
        if (!hasHi[0])
            for (size_t z = 1; z <= lz; ++z)
                for (size_t y = 1; y <= ly; ++y) {
                    double* row = a + z * plane + y * LX;
                    row[lx + 1] = row[lx];
                }
        if (!hasLo[1])
            for (size_t z = 1; z <= lz; ++z)
                std::memcpy(a + z * plane, a + z * plane + LX, LX * sizeof(double));
        if (!hasHi[1])
            for (size_t z = 1; z <= lz; ++z)
                std::memcpy(a + z * plane + (ly + 1) * LX, a + z * plane + ly * LX,
                            LX * sizeof(double));
        if (!hasLo[2]) std::memcpy(a, a + plane, plane * sizeof(double));
        if (!hasHi[2])
            std::memcpy(a + (lz + 1) * plane, a + lz * plane, plane * sizeof(double));
    }

    void packFaces(const double* __restrict__ a) {
        const size_t LX = pad[0];
        const size_t lx = loc[0], ly = loc[1], lz = loc[2];
        if (hasLo[0] || hasHi[0]) {
            size_t k = 0;
            if (hasLo[0])
                for (size_t z = 1; z <= lz; ++z)
                    for (size_t y = 1; y <= ly; ++y)
                        sendLo[0][k++] = a[z * plane + y * LX + 1];
            k = 0;
            if (hasHi[0])
                for (size_t z = 1; z <= lz; ++z)
                    for (size_t y = 1; y <= ly; ++y)
                        sendHi[0][k++] = a[z * plane + y * LX + lx];
        }
        if (hasLo[1])
            for (size_t z = 0; z < lz; ++z)
                std::memcpy(&sendLo[1][z * lx], a + (z + 1) * plane + LX + 1,
                            lx * sizeof(double));
        if (hasHi[1])
            for (size_t z = 0; z < lz; ++z)
                std::memcpy(&sendHi[1][z * lx], a + (z + 1) * plane + ly * LX + 1,
                            lx * sizeof(double));
        if (hasLo[2])
            for (size_t y = 0; y < ly; ++y)
                std::memcpy(&sendLo[2][y * lx], a + plane + (y + 1) * LX + 1,
                            lx * sizeof(double));
        if (hasHi[2])
            for (size_t y = 0; y < ly; ++y)
                std::memcpy(&sendHi[2][y * lx], a + lz * plane + (y + 1) * LX + 1,
                            lx * sizeof(double));
    }

    void unpackFaces(double* __restrict__ a) {
        const size_t LX = pad[0];
        const size_t lx = loc[0], ly = loc[1], lz = loc[2];
        if (hasLo[0]) {
            size_t k = 0;
            for (size_t z = 1; z <= lz; ++z)
                for (size_t y = 1; y <= ly; ++y)
                    a[z * plane + y * LX + 0] = recvLo[0][k++];
        }
        if (hasHi[0]) {
            size_t k = 0;
            for (size_t z = 1; z <= lz; ++z)
                for (size_t y = 1; y <= ly; ++y)
                    a[z * plane + y * LX + lx + 1] = recvHi[0][k++];
        }
        if (hasLo[1])
            for (size_t z = 0; z < lz; ++z)
                std::memcpy(a + (z + 1) * plane + 1, &recvLo[1][z * lx],
                            lx * sizeof(double));
        if (hasHi[1])
            for (size_t z = 0; z < lz; ++z)
                std::memcpy(a + (z + 1) * plane + (ly + 1) * LX + 1, &recvHi[1][z * lx],
                            lx * sizeof(double));
        if (hasLo[2])
            for (size_t y = 0; y < ly; ++y)
                std::memcpy(a + (y + 1) * LX + 1, &recvLo[2][y * lx],
                            lx * sizeof(double));
        if (hasHi[2])
            for (size_t y = 0; y < ly; ++y)
                std::memcpy(a + (lz + 1) * plane + (y + 1) * LX + 1, &recvHi[2][y * lx],
                            lx * sizeof(double));
    }

    // Post the non-blocking halo exchange for array `a`.
    void haloPost(double* __restrict__ a) {
        nreq = 0;
        if (empty) return;
        fillBoundaryGhosts(a);
        packFaces(a);
        for (int axis = 0; axis < 3; ++axis) {
            const int cnt = static_cast<int>(faceCount(axis));
            if (hasLo[axis]) {
                MPI_Irecv(recvLo[axis].data(), cnt, MPI_DOUBLE, nbrLo[axis], axis, cart,
                          &reqs[nreq++]);
                MPI_Isend(sendLo[axis].data(), cnt, MPI_DOUBLE, nbrLo[axis], axis, cart,
                          &reqs[nreq++]);
            }
            if (hasHi[axis]) {
                MPI_Irecv(recvHi[axis].data(), cnt, MPI_DOUBLE, nbrHi[axis], axis, cart,
                          &reqs[nreq++]);
                MPI_Isend(sendHi[axis].data(), cnt, MPI_DOUBLE, nbrHi[axis], axis, cart,
                          &reqs[nreq++]);
            }
        }
    }

    void haloWait(double* __restrict__ a) {
        if (nreq > 0) MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE);
        nreq = 0;
        if (!empty) unpackFaces(a);
    }

    // Interior range [lo,hi) in local coordinates that depends on no ghost
    // cell from a neighbour (global-boundary faces are already filled).
    void innerRange(int axis, size_t& lo, size_t& hi) const {
        lo = hasLo[axis] ? 1 : 0;
        hi = loc[axis] - (hasHi[axis] ? 1 : 0);
        if (hi < lo) hi = lo;
    }
};

// Kernel parameter bundle shared by both passes.
struct Params {
    double dx, dy, dz;
    // Reciprocals of dx*dx etc.  The program uses dx=dy=dz=1, for which
    // multiplication by the reciprocal is exact and bit-identical to the
    // division in the serial code; it also avoids three divisions per cell.
    double idx2, idy2, idz2;
    double gamma, e_AA, e_BB, e_AB;
    double D, dt, dtD;
    Domain dom;
};

// Compute chemical potential for local cells in the given index ranges
// (0-based local interior coordinates, half-open).
inline void muRange(const double* __restrict__ c, double* __restrict__ mu,
                    const Params& p, size_t z0, size_t z1, size_t y0, size_t y1,
                    size_t x0, size_t x1) {
    const size_t LX = p.dom.pad[0];
    const size_t plane = p.dom.plane;
    const double idx2 = p.idx2, idy2 = p.idy2, idz2 = p.idz2;
    const double gamma = p.gamma, e_AA = p.e_AA, e_BB = p.e_BB, e_AB = p.e_AB;
    for (size_t z = z0; z < z1; ++z) {
        const size_t pz = z + 1;
        for (size_t y = y0; y < y1; ++y) {
            const size_t py = y + 1;
            const double* __restrict__ row = c + pz * plane + py * LX;
            double* __restrict__ mrow = mu + pz * plane + py * LX;
            for (size_t x = x0; x < x1; ++x) {
                const size_t px = x + 1;
                const double cv = row[px];
                const double lap =
                    (row[px + 1] + row[px - 1] - 2.0 * cv) * idx2 +
                    (row[px + LX] + row[px - LX] - 2.0 * cv) * idy2 +
                    (row[px + plane] + row[px - plane] - 2.0 * cv) * idz2;
                mrow[px] = 4.5 * ((cv + 1.0) * e_AA + (cv - 1.0) * e_BB - 2.0 * cv * e_AB) +
                           3.0 * cv + cv * cv * cv - gamma * lap;
            }
        }
    }
}

// Concentration update for local cells in the given index ranges.
inline void updateRange(const double* __restrict__ cold, const double* __restrict__ mu,
                        double* __restrict__ cnew, const Params& p, size_t z0, size_t z1,
                        size_t y0, size_t y1, size_t x0, size_t x1) {
    const size_t LX = p.dom.pad[0];
    const size_t plane = p.dom.plane;
    const double idx2 = p.idx2, idy2 = p.idy2, idz2 = p.idz2;
    const double dtD = p.dtD;  // == dt*D, precomputed once (identical value)
    for (size_t z = z0; z < z1; ++z) {
        const size_t pz = z + 1;
        for (size_t y = y0; y < y1; ++y) {
            const size_t py = y + 1;
            const double* __restrict__ row = mu + pz * plane + py * LX;
            const double* __restrict__ crow = cold + pz * plane + py * LX;
            double* __restrict__ nrow = cnew + pz * plane + py * LX;
            for (size_t x = x0; x < x1; ++x) {
                const size_t px = x + 1;
                const double mv = row[px];
                const double lap =
                    (row[px + 1] + row[px - 1] - 2.0 * mv) * idx2 +
                    (row[px + LX] + row[px - LX] - 2.0 * mv) * idy2 +
                    (row[px + plane] + row[px - plane] - 2.0 * mv) * idz2;
                nrow[px] = crow[px] + dtD * lap;
            }
        }
    }
}

// Run one pass with communication/computation overlap: first the ghost-free
// inner box, then (after the exchange completes) the remaining shell,
// computed row-by-row as the complement of the inner box.
void muPass(std::vector<double>& c, std::vector<double>& mu, Params& p) {
    Domain& d = p.dom;
    if (d.empty) return;
    d.haloPost(c.data());
    size_t x0, x1, y0, y1, z0, z1;
    d.innerRange(0, x0, x1);
    d.innerRange(1, y0, y1);
    d.innerRange(2, z0, z1);
    muRange(c.data(), mu.data(), p, z0, z1, y0, y1, x0, x1);
    d.haloWait(c.data());
    // Boundary shell: rows outside the inner (y,z) box fully, and the two
    // x-slabs inside it.
    const size_t lx = d.loc[0], ly = d.loc[1], lz = d.loc[2];
    for (size_t z = 0; z < lz; ++z) {
        if (z < z0 || z >= z1) {
            muRange(c.data(), mu.data(), p, z, z + 1, 0, ly, 0, lx);
        } else {
            for (size_t y = 0; y < ly; ++y) {
                if (y < y0 || y >= y1) {
                    muRange(c.data(), mu.data(), p, z, z + 1, y, y + 1, 0, lx);
                } else {
                    muRange(c.data(), mu.data(), p, z, z + 1, y, y + 1, 0, x0);
                    muRange(c.data(), mu.data(), p, z, z + 1, y, y + 1, x1, lx);
                }
            }
        }
    }
}

void updatePass(std::vector<double>& cold, std::vector<double>& mu,
                std::vector<double>& cnew, Params& p) {
    Domain& d = p.dom;
    if (d.empty) return;
    d.haloPost(mu.data());
    size_t x0, x1, y0, y1, z0, z1;
    d.innerRange(0, x0, x1);
    d.innerRange(1, y0, y1);
    d.innerRange(2, z0, z1);
    updateRange(cold.data(), mu.data(), cnew.data(), p, z0, z1, y0, y1, x0, x1);
    d.haloWait(mu.data());
    const size_t lx = d.loc[0], ly = d.loc[1], lz = d.loc[2];
    for (size_t z = 0; z < lz; ++z) {
        if (z < z0 || z >= z1) {
            updateRange(cold.data(), mu.data(), cnew.data(), p, z, z + 1, 0, ly, 0, lx);
        } else {
            for (size_t y = 0; y < ly; ++y) {
                if (y < y0 || y >= y1) {
                    updateRange(cold.data(), mu.data(), cnew.data(), p, z, z + 1, y, y + 1, 0, lx);
                } else {
                    updateRange(cold.data(), mu.data(), cnew.data(), p, z, z + 1, y, y + 1, 0, x0);
                    updateRange(cold.data(), mu.data(), cnew.data(), p, z, z + 1, y, y + 1, x1, lx);
                }
            }
        }
    }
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
    MPI_Init(&argc, &argv);
    int rank = 0, nproc = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nproc);
    const bool isRoot = (rank == 0);

    size_t nx = 64;
    size_t ny = 0;
    size_t nz = 0;
    int iterations = 20;
    bool validate = false;
    bool printResults = false;

    bool badArgs = false;
    const char* badOpt = nullptr;
    bool help = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-x") == 0 && i + 1 < argc) {
            nx = static_cast<size_t>(std::atoi(argv[++i]));
        } else if (strcmp(argv[i], "-y") == 0 && i + 1 < argc) {
            ny = static_cast<size_t>(std::atoi(argv[++i]));
        } else if (strcmp(argv[i], "-z") == 0 && i + 1 < argc) {
            nz = static_cast<size_t>(std::atoi(argv[++i]));
        } else if (strcmp(argv[i], "-i") == 0 && i + 1 < argc) {
            iterations = std::atoi(argv[++i]);
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            printResults = true;
        } else if (strcmp(argv[i], "-h") == 0) {
            help = true;
        } else {
            badArgs = true;
            badOpt = argv[i];
            break;
        }
    }
    if (help) {
        if (isRoot) printUsage(argv[0]);
        MPI_Finalize();
        return 0;
    }
    if (badArgs) {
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
        if (isRoot) printf("Error: grid dimensions must be positive\n");
        MPI_Finalize();
        return 1;
    }

    // --- Domain decomposition -------------------------------------------
    Params p;
    p.dx = 1.0; p.dy = 1.0; p.dz = 1.0;
    p.idx2 = 1.0 / (p.dx * p.dx);
    p.idy2 = 1.0 / (p.dy * p.dy);
    p.idz2 = 1.0 / (p.dz * p.dz);
    p.dt = 0.01;
    p.e_AA = -(2.0 / 9.0);
    p.e_BB = -(2.0 / 9.0);
    p.e_AB = (2.0 / 9.0);
    p.gamma = 0.5;
    p.D = 1.0;
    p.dtD = p.dt * p.D;

    Domain& d = p.dom;
    chooseDecomp(nproc, nx, ny, nz, d.dims);
    int periods[3] = {0, 0, 0};
    MPI_Cart_create(MPI_COMM_WORLD, 3, d.dims, periods, 0, &d.cart);
    MPI_Cart_get(d.cart, 3, d.dims, periods, d.coords);
    const size_t globals[3] = {nx, ny, nz};
    for (int axis = 0; axis < 3; ++axis) {
        size_t start = 0, len = 0;
        chunk(globals[axis], d.dims[axis], d.coords[axis], start, len);
        d.g0[axis] = start;
        d.loc[axis] = len;
        d.pad[axis] = len + 2;
        int src = -1, dst = -1;
        MPI_Cart_shift(d.cart, axis, 1, &src, &dst);
        d.nbrLo[axis] = src;
        d.nbrHi[axis] = dst;
        // A neighbour on a side exists iff that side is not the global
        // boundary (empty chunks sit only at the far end, beyond the last
        // global cell, so they never hide a real neighbour).
        d.hasLo[axis] = start > 0;
        d.hasHi[axis] = (start + len) < globals[axis];
    }
    d.plane = d.pad[0] * d.pad[1];
    d.empty = (d.loc[0] == 0 || d.loc[1] == 0 || d.loc[2] == 0);
    for (int axis = 0; axis < 3; ++axis) {
        const size_t fc = d.empty ? 0 : d.faceCount(axis);
        if (d.hasLo[axis] && !d.empty) {
            d.sendLo[axis].assign(fc, 0.0);
            d.recvLo[axis].assign(fc, 0.0);
        }
        if (d.hasHi[axis] && !d.empty) {
            d.sendHi[axis].assign(fc, 0.0);
            d.recvHi[axis].assign(fc, 0.0);
        }
    }

    if (isRoot) {
        printf("Cahn-Hilliard Phase Separation Benchmark\n");
        printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
        printf("Time steps: %d\n", iterations);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    const size_t gridSize = nx * ny * nz;
    const size_t paddedSize = d.pad[0] * d.pad[1] * d.pad[2];
    std::vector<double> cold(paddedSize), cnew(paddedSize), mu(paddedSize);

    // --- Initialisation (identical values to the serial code) ------------
    if (!d.empty) {
        const size_t vol = gridSize;
        const size_t lx = d.loc[0], ly = d.loc[1], lz = d.loc[2], LX = d.pad[0];
        for (size_t lzloc = 0; lzloc < lz; ++lzloc) {
            const size_t gz = d.g0[2] + lzloc;
            for (size_t lyloc = 0; lyloc < ly; ++lyloc) {
                const size_t gy = d.g0[1] + lyloc;
                double* row = cold.data() + (lzloc + 1) * d.plane + (lyloc + 1) * LX;
                for (size_t lxloc = 0; lxloc < lx; ++lxloc) {
                    const size_t gx = d.g0[0] + lxloc;
                    const size_t linear_id = gz * (nx * ny) + gy * nx + gx;
                    const double pseudo =
                        ((((linear_id + 1) * 1299709) % vol) / static_cast<double>(vol));
                    row[lxloc + 1] = -1.0 + 2.0 * pseudo;
                }
            }
        }
    }

    if (isRoot) printf("Initializing concentration field...\n");
    if (isRoot) printf("Running Cahn-Hilliard simulation...\n");

    MPI_Barrier(d.cart);
    const auto start = std::chrono::high_resolution_clock::now();

    for (int t = 0; t < iterations; ++t) {
        muPass(cold, mu, p);
        updatePass(cold, mu, cnew, p);
        std::swap(cold, cnew);
    }

    MPI_Barrier(d.cart);
    const auto end = std::chrono::high_resolution_clock::now();
    const auto duration =
        std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    const double secs = std::chrono::duration<double>(end - start).count();

    if (isRoot) {
        printf("Computation time: %ld ms\n", static_cast<long>(duration.count()));
        const double cellUpdates = static_cast<double>(gridSize) * iterations;
        const double mcups = (secs > 0.0) ? cellUpdates / secs / 1e6 : 0.0;
        printf("Performance: %.3f MCellUpdates/s\n", mcups);
    }

    // --- Gather the full field on rank 0 (original global order) -------- -
    if (printResults || validate) {
        // Pack this rank's interior contiguously (z, y, x order).
        std::vector<double> packed;
        size_t localCount = 0;
        if (!d.empty) {
            localCount = d.loc[0] * d.loc[1] * d.loc[2];
            packed.reserve(localCount);
            const size_t LX = d.pad[0];
            for (size_t z = 1; z <= d.loc[2]; ++z)
                for (size_t y = 1; y <= d.loc[1]; ++y) {
                    const double* row = cold.data() + z * d.plane + y * LX + 1;
                    packed.insert(packed.end(), row, row + d.loc[0]);
                }
        }
        if (!isRoot && localCount > 0) {
            MPI_Send(packed.data(), static_cast<int>(localCount), MPI_DOUBLE, 0, 77,
                     MPI_COMM_WORLD);
        }

        std::vector<double> full;
        if (isRoot) {
            full.assign(gridSize, 0.0);
            std::vector<double> buf;
            int cartSize = 1;
            MPI_Comm_size(d.cart, &cartSize);
            for (int r = 0; r < cartSize; ++r) {
                int crd[3] = {0, 0, 0};
                MPI_Cart_coords(d.cart, r, 3, crd);
                size_t st[3], ln[3];
                chunk(nx, d.dims[0], crd[0], st[0], ln[0]);
                chunk(ny, d.dims[1], crd[1], st[1], ln[1]);
                chunk(nz, d.dims[2], crd[2], st[2], ln[2]);
                const size_t cnt = ln[0] * ln[1] * ln[2];
                if (cnt == 0) continue;
                const double* src = nullptr;
                if (r == 0) {
                    src = packed.data();
                } else {
                    buf.assign(cnt, 0.0);
                    MPI_Recv(buf.data(), static_cast<int>(cnt), MPI_DOUBLE, r, 77,
                             MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                    src = buf.data();
                }
                size_t k = 0;
                for (size_t z = 0; z < ln[2]; ++z)
                    for (size_t y = 0; y < ln[1]; ++y) {
                        double* dst = &full[(st[2] + z) * (nx * ny) + (st[1] + y) * nx + st[0]];
                        std::memcpy(dst, src + k, ln[0] * sizeof(double));
                        k += ln[0];
                    }
            }
            if (printResults) print_results(full, "Concentration");
        }

        if (validate) {
            // Local statistics over this rank's interior of `cold`
            // (identical values to the gathered field above).
            int localBad = 0;
            double lmin = std::numeric_limits<double>::infinity();
            double lmax = -std::numeric_limits<double>::infinity();
            if (!d.empty) {
                const size_t LX = d.pad[0];
                for (size_t z = 1; z <= d.loc[2]; ++z)
                    for (size_t y = 1; y <= d.loc[1]; ++y) {
                        const double* row = cold.data() + z * d.plane + y * LX + 1;
                        for (size_t x = 0; x < d.loc[0]; ++x) {
                            const double v = row[x];
                            if (std::isnan(v) || std::isinf(v)) localBad = 1;
                            lmin = std::min(lmin, v);
                            lmax = std::max(lmax, v);
                        }
                    }
            }
            int bad = 0;
            double gmin = 0.0, gmax = 0.0;
            MPI_Reduce(&localBad, &bad, 1, MPI_INT, MPI_MAX, 0, MPI_COMM_WORLD);
            MPI_Reduce(&lmin, &gmin, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
            MPI_Reduce(&lmax, &gmax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
            if (isRoot) {
                printf("Validating result...\n");
                bool valid = true;
                if (bad) {
                    printf("Validation failed: found NaN or Inf value\n");
                    valid = false;
                } else {
                    printf("Concentration range: [%.6f, %.6f]\n", gmin, gmax);
                    if (gmax > 10.0 || gmin < -10.0) {
                        printf("Validation failed: values out of expected range\n");
                        valid = false;
                    }
                }
                printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
            }
            int finalBad = 0;
            if (isRoot) {
                finalBad = bad || gmin < -10.0 || gmax > 10.0 ? 1 : 0;
            }
            MPI_Bcast(&finalBad, 1, MPI_INT, 0, MPI_COMM_WORLD);
            MPI_Comm_free(&d.cart);
            MPI_Finalize();
            return finalBad ? 1 : 0;
        }
    }

    MPI_Comm_free(&d.cart);
    MPI_Finalize();
    return 0;
}
