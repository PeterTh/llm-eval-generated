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

// MPI-parallel 3D Cahn-Hilliard benchmark.
//
// Domain decomposition: balanced 3D block decomposition over a (possibly
// non-divisor) process grid. Each rank owns a contiguous sub-block and a
// one-cell halo on each face (the 7-point Laplacian needs only face halos,
// no edges/corners). Per time step two halo exchanges occur
// (concentration -> chemical potential -> concentration update), each using
// non-blocking sends/receives overlapped with the interior ("core") stencil
// evaluation, which does not depend on halo data. Boundary cells are
// evaluated after the exchange completes. Absent neighbours at the global
// boundary replicate the edge value, exactly reproducing the serial
// clamped boundary condition.

namespace {

inline size_t pidx(size_t x, size_t y, size_t z, size_t Lx, size_t Ly) noexcept {
    return (z * Ly + y) * Lx + x;
}

// Balanced 1D partition: first 'rem' parts get one extra element.
inline void part_range(size_t n, int p, int coord, size_t* start, size_t* len) noexcept {
    const size_t base = n / static_cast<size_t>(p);
    const size_t rem = n % static_cast<size_t>(p);
    const size_t c = static_cast<size_t>(coord);
    *len = base + (c < rem ? 1 : 0);
    *start = c * base + std::min(c, rem);
}

struct Decomp {
    int px = 1, py = 1, pz = 1;
    int prod = 1;
    int cx = 0, cy = 0, cz = 0;
    size_t gx0 = 0, gy0 = 0, gz0 = 0;
    size_t lx = 0, ly = 0, lz = 0;
    int neigh[6]; // x-, x+, y-, y+, z-, z+ ; -1 if none
};

// Choose a process grid maximising the number of participating ranks, then
// minimising deviation from an (ideally cubic) local sub-block shape.
Decomp choose_decomp(int nproc, size_t nx, size_t ny, size_t nz, int rank) {
    const double vol = static_cast<double>(nx) * static_cast<double>(ny) * static_cast<double>(nz);
    const double ltgt = std::cbrt(vol / static_cast<double>(std::max(1, nproc)));
    const double tx = std::max(1.0, static_cast<double>(nx) / std::max(ltgt, 1e-300));
    const double ty = std::max(1.0, static_cast<double>(ny) / std::max(ltgt, 1e-300));
    const double tz = std::max(1.0, static_cast<double>(nz) / std::max(ltgt, 1e-300));

    int bpx = 1, bpy = 1, bpz = 1, bprod = 0;
    double bscore = std::numeric_limits<double>::infinity();
    const int maxpx = static_cast<int>(std::min<size_t>(static_cast<size_t>(nproc), nx));
    const int maxpy = static_cast<int>(std::min<size_t>(static_cast<size_t>(nproc), ny));
    for (int px = 1; px <= std::max(1, maxpx); ++px) {
        for (int py = 1; py <= std::max(1, maxpy) && px * py <= nproc; ++py) {
            const int pzmax = static_cast<int>(std::min<size_t>(
                static_cast<size_t>(std::max(1, nproc / (px * py))),
                std::max<size_t>(1, nz)));
            const int pz = std::max(1, pzmax);
            const int prod = px * py * pz;
            const double score = std::pow(std::log(static_cast<double>(px) / tx), 2.0) +
                                 std::pow(std::log(static_cast<double>(py) / ty), 2.0) +
                                 std::pow(std::log(static_cast<double>(pz) / tz), 2.0);
            if (prod > bprod || (prod == bprod && score < bscore)) {
                bprod = prod; bpx = px; bpy = py; bpz = pz; bscore = score;
            }
        }
    }

    Decomp d;
    d.px = bpx; d.py = bpy; d.pz = bpz; d.prod = bprod;
    const bool active = (rank < bprod);
    if (active) {
        d.cx = rank % bpx;
        d.cy = (rank / bpx) % bpy;
        d.cz = rank / (bpx * bpy);
        part_range(nx, bpx, d.cx, &d.gx0, &d.lx);
        part_range(ny, bpy, d.cy, &d.gy0, &d.ly);
        part_range(nz, bpz, d.cz, &d.gz0, &d.lz);
    }
    auto mk = [&](int cx, int cy, int cz) -> int {
        if (cx < 0 || cy < 0 || cz < 0 || cx >= bpx || cy >= bpy || cz >= bpz) return -1;
        return (cz * bpy + cy) * bpx + cx;
    };
    if (active) {
        d.neigh[0] = mk(d.cx - 1, d.cy, d.cz);
        d.neigh[1] = mk(d.cx + 1, d.cy, d.cz);
        d.neigh[2] = mk(d.cx, d.cy - 1, d.cz);
        d.neigh[3] = mk(d.cx, d.cy + 1, d.cz);
        d.neigh[4] = mk(d.cx, d.cy, d.cz - 1);
        d.neigh[5] = mk(d.cx, d.cy, d.cz + 1);
    } else {
        for (int i = 0; i < 6; ++i) d.neigh[i] = -1;
    }
    return d;
}

// Coordinates/start/len for an arbitrary active rank (used by the root when
// gathering the final field).
void rank_block(int r, const Decomp& proto, size_t nx, size_t ny, size_t nz,
                size_t* gx0, size_t* gy0, size_t* gz0, size_t* lx, size_t* ly, size_t* lz) {
    const int cx = r % proto.px;
    const int cy = (r / proto.px) % proto.py;
    const int cz = r / (proto.px * proto.py);
    part_range(nx, proto.px, cx, gx0, lx);
    part_range(ny, proto.py, cy, gy0, ly);
    part_range(nz, proto.pz, cz, gz0, lz);
}

// Halo exchange state for one padded field layout.
struct Halo {
    size_t Lx, Ly, Lz;
    size_t lx, ly, lz;
    std::vector<double> sbuf[6];
    std::vector<double> rbuf[6];
    MPI_Request req[12];
    int nreq = 0;

    Halo(const Decomp& d)
        : Lx(d.lx + 2), Ly(d.ly + 2), Lz(d.lz + 2), lx(d.lx), ly(d.ly), lz(d.lz) {
        const size_t fc[6] = {ly * lz, ly * lz, lx * lz, lx * lz, lx * ly, lx * ly};
        for (int i = 0; i < 6; ++i) {
            sbuf[i].assign(fc[i], 0.0);
            rbuf[i].assign(fc[i], 0.0);
        }
    }

    void pack(const double* __restrict__ f, const Decomp& d) {
        // x- face (pad x = 1), order (z, y)
        if (d.neigh[0] >= 0) {
            double* __restrict__ b = sbuf[0].data();
            size_t k = 0;
            for (size_t z = 1; z <= lz; ++z)
                for (size_t y = 1; y <= ly; ++y) b[k++] = f[pidx(1, y, z, Lx, Ly)];
        }
        // x+ face (pad x = lx)
        if (d.neigh[1] >= 0) {
            double* __restrict__ b = sbuf[1].data();
            size_t k = 0;
            for (size_t z = 1; z <= lz; ++z)
                for (size_t y = 1; y <= ly; ++y) b[k++] = f[pidx(lx, y, z, Lx, Ly)];
        }
        // y- face (pad y = 1), order (z, x)
        if (d.neigh[2] >= 0) {
            double* __restrict__ b = sbuf[2].data();
            size_t k = 0;
            for (size_t z = 1; z <= lz; ++z)
                for (size_t x = 1; x <= lx; ++x) b[k++] = f[pidx(x, 1, z, Lx, Ly)];
        }
        // y+ face (pad y = ly)
        if (d.neigh[3] >= 0) {
            double* __restrict__ b = sbuf[3].data();
            size_t k = 0;
            for (size_t z = 1; z <= lz; ++z)
                for (size_t x = 1; x <= lx; ++x) b[k++] = f[pidx(x, ly, z, Lx, Ly)];
        }
        // z- face (pad z = 1), order (y, x)
        if (d.neigh[4] >= 0) {
            double* __restrict__ b = sbuf[4].data();
            size_t k = 0;
            for (size_t y = 1; y <= ly; ++y)
                for (size_t x = 1; x <= lx; ++x) b[k++] = f[pidx(x, y, 1, Lx, Ly)];
        }
        // z+ face (pad z = lz)
        if (d.neigh[5] >= 0) {
            double* __restrict__ b = sbuf[5].data();
            size_t k = 0;
            for (size_t y = 1; y <= ly; ++y)
                for (size_t x = 1; x <= lx; ++x) b[k++] = f[pidx(x, y, lz, Lx, Ly)];
        }
    }

    void unpack(double* __restrict__ f, const Decomp& d) {
        if (d.neigh[0] >= 0) {
            const double* __restrict__ b = rbuf[0].data();
            size_t k = 0;
            for (size_t z = 1; z <= lz; ++z)
                for (size_t y = 1; y <= ly; ++y) f[pidx(0, y, z, Lx, Ly)] = b[k++];
        }
        if (d.neigh[1] >= 0) {
            const double* __restrict__ b = rbuf[1].data();
            size_t k = 0;
            for (size_t z = 1; z <= lz; ++z)
                for (size_t y = 1; y <= ly; ++y) f[pidx(lx + 1, y, z, Lx, Ly)] = b[k++];
        }
        if (d.neigh[2] >= 0) {
            const double* __restrict__ b = rbuf[2].data();
            size_t k = 0;
            for (size_t z = 1; z <= lz; ++z)
                for (size_t x = 1; x <= lx; ++x) f[pidx(x, 0, z, Lx, Ly)] = b[k++];
        }
        if (d.neigh[3] >= 0) {
            const double* __restrict__ b = rbuf[3].data();
            size_t k = 0;
            for (size_t z = 1; z <= lz; ++z)
                for (size_t x = 1; x <= lx; ++x) f[pidx(x, ly + 1, z, Lx, Ly)] = b[k++];
        }
        if (d.neigh[4] >= 0) {
            const double* __restrict__ b = rbuf[4].data();
            size_t k = 0;
            for (size_t y = 1; y <= ly; ++y)
                for (size_t x = 1; x <= lx; ++x) f[pidx(x, y, 0, Lx, Ly)] = b[k++];
        }
        if (d.neigh[5] >= 0) {
            const double* __restrict__ b = rbuf[5].data();
            size_t k = 0;
            for (size_t y = 1; y <= ly; ++y)
                for (size_t x = 1; x <= lx; ++x) f[pidx(x, y, lz + 1, Lx, Ly)] = b[k++];
        }
    }

    // Replicate edge values into ghost cells on global boundaries
    // (serial clamped condition). Only absent-neighbour faces are touched.
    void replicate_absent(double* __restrict__ f, const Decomp& d) {
        if (d.neigh[0] < 0 && lx > 0)
            for (size_t z = 1; z <= lz; ++z)
                for (size_t y = 1; y <= ly; ++y)
                    f[pidx(0, y, z, Lx, Ly)] = f[pidx(1, y, z, Lx, Ly)];
        if (d.neigh[1] < 0 && lx > 0)
            for (size_t z = 1; z <= lz; ++z)
                for (size_t y = 1; y <= ly; ++y)
                    f[pidx(lx + 1, y, z, Lx, Ly)] = f[pidx(lx, y, z, Lx, Ly)];
        if (d.neigh[2] < 0 && ly > 0)
            for (size_t z = 1; z <= lz; ++z)
                for (size_t x = 1; x <= lx; ++x)
                    f[pidx(x, 0, z, Lx, Ly)] = f[pidx(x, 1, z, Lx, Ly)];
        if (d.neigh[3] < 0 && ly > 0)
            for (size_t z = 1; z <= lz; ++z)
                for (size_t x = 1; x <= lx; ++x)
                    f[pidx(x, ly + 1, z, Lx, Ly)] = f[pidx(x, ly, z, Lx, Ly)];
        if (d.neigh[4] < 0 && lz > 0)
            for (size_t y = 1; y <= ly; ++y)
                for (size_t x = 1; x <= lx; ++x)
                    f[pidx(x, y, 0, Lx, Ly)] = f[pidx(x, y, 1, Lx, Ly)];
        if (d.neigh[5] < 0 && lz > 0)
            for (size_t y = 1; y <= ly; ++y)
                for (size_t x = 1; x <= lx; ++x)
                    f[pidx(x, y, lz + 1, Lx, Ly)] = f[pidx(x, y, lz, Lx, Ly)];
    }

    // Post receives, pack + post sends, replicate global boundary faces.
    // Communication then overlaps with interior computation by the caller.
    void begin(double* __restrict__ f, const Decomp& d) {
        nreq = 0;
        for (int dir = 0; dir < 6; ++dir) {
            if (d.neigh[dir] >= 0 && !rbuf[dir].empty())
                // Neighbour sends with its opposite direction tag (dir^1 pairs 0<->1 etc.).
                MPI_Irecv(rbuf[dir].data(), static_cast<int>(rbuf[dir].size()),
                          MPI_DOUBLE, d.neigh[dir], dir ^ 1, MPI_COMM_WORLD, &req[nreq++]);
        }
        pack(f, d);
        for (int dir = 0; dir < 6; ++dir) {
            if (d.neigh[dir] >= 0 && !sbuf[dir].empty())
                MPI_Isend(sbuf[dir].data(), static_cast<int>(sbuf[dir].size()),
                          MPI_DOUBLE, d.neigh[dir], dir, MPI_COMM_WORLD, &req[nreq++]);
        }
        replicate_absent(f, d);
    }

    void end(double* __restrict__ f, const Decomp& d) {
        if (nreq > 0) MPI_Waitall(nreq, req, MPI_STATUSES_IGNORE);
        unpack(f, d);
    }
};

struct Params {
    double dx, dy, dz, dt, D, gamma, e_AA, e_BB, e_AB;
};

// Kernels: boundaryOnly=false evaluates the interior core (points whose
// neighbours are all local, hence independent of halo data); true evaluates
// exactly the complementary local boundary layer via explicit face slabs.
void compute_mu(const double* __restrict__ c, double* __restrict__ mu,
                size_t lxS, size_t lyS, size_t lzS, size_t Lx, size_t Ly,
                const Params& P, bool boundaryOnly) {
    const int lx = static_cast<int>(lxS), ly = static_cast<int>(lyS), lz = static_cast<int>(lzS);
    const size_t offy = Lx, offz = Lx * Ly;
    const double idx2 = P.dx * P.dx, idy2 = P.dy * P.dy, idz2 = P.dz * P.dz;
    auto point = [&](int x, int y, int z) {
        const size_t i = pidx(static_cast<size_t>(x), static_cast<size_t>(y), static_cast<size_t>(z), Lx, Ly);
        const double cv = c[i];
        const double lap =
            (c[i + 1] + c[i - 1] - 2.0 * cv) / idx2 +
            (c[i + offy] + c[i - offy] - 2.0 * cv) / idy2 +
            (c[i + offz] + c[i - offz] - 2.0 * cv) / idz2;
        mu[i] = 4.5 * ((cv + 1.0) * P.e_AA + (cv - 1.0) * P.e_BB - 2.0 * cv * P.e_AB)
                + 3.0 * cv + cv * cv * cv - P.gamma * lap;
    };
    if (!boundaryOnly) {
        for (int z = 2; z < lz; ++z)
            for (int y = 2; y < ly; ++y)
                for (int x = 2; x < lx; ++x) point(x, y, z);
    } else {
        if (lz >= 1) {
            for (int y = 1; y <= ly; ++y)
                for (int x = 1; x <= lx; ++x) point(x, y, 1);
            if (lz > 1)
                for (int y = 1; y <= ly; ++y)
                    for (int x = 1; x <= lx; ++x) point(x, y, lz);
        }
        for (int z = 2; z < lz; ++z) {
            if (ly >= 1) {
                for (int x = 1; x <= lx; ++x) point(x, 1, z);
                if (ly > 1)
                    for (int x = 1; x <= lx; ++x) point(x, ly, z);
            }
            for (int y = 2; y < ly; ++y) {
                if (lx >= 1) {
                    point(1, y, z);
                    if (lx > 1) point(lx, y, z);
                }
            }
        }
    }
}

void compute_update(const double* __restrict__ cold, const double* __restrict__ mu,
                    double* __restrict__ cnew,
                    size_t lxS, size_t lyS, size_t lzS, size_t Lx, size_t Ly,
                    const Params& P, bool boundaryOnly) {
    const int lx = static_cast<int>(lxS), ly = static_cast<int>(lyS), lz = static_cast<int>(lzS);
    const size_t offy = Lx, offz = Lx * Ly;
    const double idx2 = P.dx * P.dx, idy2 = P.dy * P.dy, idz2 = P.dz * P.dz;
    const double coef = P.dt * P.D;
    auto point = [&](int x, int y, int z) {
        const size_t i = pidx(static_cast<size_t>(x), static_cast<size_t>(y), static_cast<size_t>(z), Lx, Ly);
        const double mv = mu[i];
        const double lap =
            (mu[i + 1] + mu[i - 1] - 2.0 * mv) / idx2 +
            (mu[i + offy] + mu[i - offy] - 2.0 * mv) / idy2 +
            (mu[i + offz] + mu[i - offz] - 2.0 * mv) / idz2;
        cnew[i] = cold[i] + coef * lap;
    };
    if (!boundaryOnly) {
        for (int z = 2; z < lz; ++z)
            for (int y = 2; y < ly; ++y)
                for (int x = 2; x < lx; ++x) point(x, y, z);
    } else {
        if (lz >= 1) {
            for (int y = 1; y <= ly; ++y)
                for (int x = 1; x <= lx; ++x) point(x, y, 1);
            if (lz > 1)
                for (int y = 1; y <= ly; ++y)
                    for (int x = 1; x <= lx; ++x) point(x, y, lz);
        }
        for (int z = 2; z < lz; ++z) {
            if (ly >= 1) {
                for (int x = 1; x <= lx; ++x) point(x, 1, z);
                if (ly > 1)
                    for (int x = 1; x <= lx; ++x) point(x, ly, z);
            }
            for (int y = 2; y < ly; ++y) {
                if (lx >= 1) {
                    point(1, y, z);
                    if (lx > 1) point(lx, y, z);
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

} // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, nproc = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nproc);
    const bool root = (rank == 0);

    size_t nx = 64;
    size_t ny = 0;
    size_t nz = 0;
    int iterations = 20;
    bool validate = false;
    bool printResults = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-x") == 0 && i + 1 < argc) {
            nx = static_cast<size_t>(atoi(argv[++i]));
        } else if (strcmp(argv[i], "-y") == 0 && i + 1 < argc) {
            ny = static_cast<size_t>(atoi(argv[++i]));
        } else if (strcmp(argv[i], "-z") == 0 && i + 1 < argc) {
            nz = static_cast<size_t>(atoi(argv[++i]));
        } else if (strcmp(argv[i], "-i") == 0 && i + 1 < argc) {
            iterations = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            printResults = true;
        } else if (strcmp(argv[i], "-h") == 0) {
            if (root) printUsage(argv[0]);
            MPI_Finalize();
            return 0;
        } else {
            if (root) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 1;
        }
    }

    if (ny == 0) ny = nx;
    if (nz == 0) nz = nx;

    const Decomp d = choose_decomp(nproc, nx, ny, nz, rank);
    const bool active = (rank < d.prod);

    if (root) {
        printf("Cahn-Hilliard Phase Separation Benchmark\n");
        printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
        printf("Time steps: %d\n", iterations);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    Params P;
    P.dx = 1.0; P.dy = 1.0; P.dz = 1.0;
    P.dt = 0.01;
    P.e_AA = -(2.0 / 9.0);
    P.e_BB = -(2.0 / 9.0);
    P.e_AB = (2.0 / 9.0);
    P.gamma = 0.5;
    P.D = 1.0;

    const size_t gridSize = nx * ny * nz;

    MPI_Barrier(MPI_COMM_WORLD); // all ranks (incl. idle) join; timed region starts after init below
    if (active) {
        Halo halo(d);
        const size_t Lx = halo.Lx, Ly = halo.Ly;
        const size_t localVol = d.lx * d.ly * d.lz;
        std::vector<double> cold(localVol > 0 ? (d.lx + 2) * (d.ly + 2) * (d.lz + 2) : 0);
        std::vector<double> cnew(cold.size());
        std::vector<double> mu(cold.size());

        if (root) printf("Initializing concentration field...\n");

        // Initialise exactly as the serial code (global linear id).
        for (size_t kz = 0; kz < d.lz; ++kz) {
            const size_t gz = d.gz0 + kz;
            for (size_t ky = 0; ky < d.ly; ++ky) {
                const size_t gy = d.gy0 + ky;
                for (size_t kx = 0; kx < d.lx; ++kx) {
                    const size_t gx = d.gx0 + kx;
                    const size_t linear_id = gz * (nx * ny) + gy * nx + gx;
                    const double pseudo =
                        ((((linear_id + 1) * 1299709) % gridSize) / static_cast<double>(gridSize));
                    cold[pidx(kx + 1, ky + 1, kz + 1, Lx, Ly)] = -1.0 + 2.0 * pseudo;
                }
            }
        }

        if (root) printf("Running Cahn-Hilliard simulation...\n");
        MPI_Barrier(MPI_COMM_WORLD);
        const auto start = std::chrono::high_resolution_clock::now();

        for (int t = 0; t < iterations; ++t) {
            halo.begin(cold.data(), d);
            compute_mu(cold.data(), mu.data(), d.lx, d.ly, d.lz, Lx, Ly, P, false);
            halo.end(cold.data(), d);
            compute_mu(cold.data(), mu.data(), d.lx, d.ly, d.lz, Lx, Ly, P, true);

            halo.begin(mu.data(), d);
            compute_update(cold.data(), mu.data(), cnew.data(), d.lx, d.ly, d.lz, Lx, Ly, P, false);
            halo.end(mu.data(), d);
            compute_update(cold.data(), mu.data(), cnew.data(), d.lx, d.ly, d.lz, Lx, Ly, P, true);

            std::swap(cold, cnew);
        }

        const auto end = std::chrono::high_resolution_clock::now();
        const long long localMs =
            std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();

        // Global validation statistics (neutral values on idle ranks).
        double lmin = std::numeric_limits<double>::infinity();
        double lmax = -std::numeric_limits<double>::infinity();
        int lbad = 0;
        for (size_t kz = 0; kz < d.lz; ++kz)
            for (size_t ky = 0; ky < d.ly; ++ky)
                for (size_t kx = 0; kx < d.lx; ++kx) {
                    const double v = cold[pidx(kx + 1, ky + 1, kz + 1, Lx, Ly)];
                    if (std::isnan(v) || std::isinf(v)) lbad = 1;
                    lmin = std::min(lmin, v);
                    lmax = std::max(lmax, v);
                }
        double gmin = 0.0, gmax = 0.0;
        int gbad = 0;
        MPI_Allreduce(&lmin, &gmin, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(&lmax, &gmax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&lbad, &gbad, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);

        long long gms = 0;
        MPI_Reduce(&localMs, &gms, 1, MPI_LONG_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

        if (root) {
            printf("Computation time: %lld ms\n", gms);
            const double cellUpdates = static_cast<double>(gridSize) * iterations;
            const double mcups = cellUpdates / (gms / 1000.0) / 1e6;
            printf("Performance: %.3f MCellUpdates/s\n", mcups);
        }

        // Reassemble the full field on the root only when requested.
        std::vector<double> full;
        if (printResults && root) {
            full.assign(gridSize, 0.0);
            for (int r = 0; r < d.prod; ++r) {
                size_t gx0, gy0, gz0, blx, bly, blz;
                rank_block(r, d, nx, ny, nz, &gx0, &gy0, &gz0, &blx, &bly, &blz);
                for (size_t kz = 0; kz < blz; ++kz)
                    for (size_t ky = 0; ky < bly; ++ky) {
                        double* dst = &full[(gz0 + kz) * nx * ny + (gy0 + ky) * nx + gx0];
                        if (r == 0) {
                            const double* src = &cold[pidx(1, ky + 1, kz + 1, Lx, Ly)];
                            std::copy(src, src + blx, dst);
                        } else {
                            MPI_Recv(dst, static_cast<int>(blx), MPI_DOUBLE, r, 777,
                                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                        }
                    }
            }
            print_results(full, "Concentration");
        } else if (printResults && rank != 0) {
            for (size_t kz = 0; kz < d.lz; ++kz)
                for (size_t ky = 0; ky < d.ly; ++ky) {
                    const double* src = &cold[pidx(1, ky + 1, kz + 1, Lx, Ly)];
                    if (d.lx > 0)
                        MPI_Send(src, static_cast<int>(d.lx), MPI_DOUBLE, 0, 777, MPI_COMM_WORLD);
                }
        }

        if (validate && root) {
            printf("Validating result...\n");
            bool valid = true;
            if (gbad > 0) {
                printf("Validation failed: found NaN or Inf value\n");
                valid = false;
            } else {
                if (gridSize == 0) { gmin = 0.0; gmax = 0.0; }
                printf("Concentration range: [%.6f, %.6f]\n", gmin, gmax);
                if (gmax > 10.0 || gmin < -10.0) {
                    printf("Validation failed: values out of expected range\n");
                    valid = false;
                }
            }
            printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
            MPI_Finalize();
            return valid ? 0 : 1;
        }
    } else {
        // Idle rank (more ranks than useful sub-blocks): join collectives
        // in exactly the order used by active ranks.
        MPI_Barrier(MPI_COMM_WORLD);
        double infv = std::numeric_limits<double>::infinity();
        double ninfv = -std::numeric_limits<double>::infinity();
        int zero = 0;
        MPI_Allreduce(&infv, &infv, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(&ninfv, &ninfv, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&zero, &zero, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        long long zeroMs = 0;
        MPI_Reduce(&zeroMs, nullptr, 1, MPI_LONG_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    }

    MPI_Finalize();
    return 0;
}
