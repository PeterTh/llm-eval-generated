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
// Domain decomposition: adaptive 3D Cartesian decomposition (px x py x pz,
// px*py*pz == nprocs) chosen to minimise the halo surface (plus a small
// per-message penalty).  Each rank owns a contiguous-block sub-domain stored
// in a padded array with one ghost layer on every side.
//
// Per time step two halo exchanges are required:
//   1. concentration  c  (needed for the chemical potential mu)
//   2. mu                  (needed for the concentration update)
// Faces are packed into contiguous buffers and exchanged with non-blocking
// MPI_Isend/MPI_Irecv.  Packing / posting happens first, then the interior
// cells (whose stencil does not touch ghost cells) are computed while the
// transfers are in flight, then the boundary layer is computed.  At global
// boundaries the ghost cell replicates the edge value, which reproduces the
// original clamped (Neumann) boundary condition exactly.
//
// The per-cell arithmetic expressions are unchanged from the serial code, so
// results are bit-identical for any number of ranks.
// ---------------------------------------------------------------------------

namespace {

// Partition [0,n) into p parts; return {start,length} for part `coord`.
inline void partition_range(size_t n, size_t p, size_t coord, size_t &start, size_t &len) noexcept {
    const size_t base = n / p;
    const size_t rem = n % p;
    start = coord * base + std::min(coord, rem);
    len = base + (coord < rem ? 1 : 0);
}

// Choose (px,py,pz) with product == nprocs minimising halo area + latency term.
void choose_decomposition(int nprocs, size_t nx, size_t ny, size_t nz,
                            size_t &px, size_t &py, size_t &pz) {
    double best_cost = std::numeric_limits<double>::infinity();
    px = 1; py = 1; pz = static_cast<size_t>(nprocs);
    bool found = false;
    const size_t np = static_cast<size_t>(nprocs);
    for (size_t cand_x = 1; cand_x <= np; ++cand_x) {
        if (np % cand_x != 0 || cand_x > nx) continue;
        for (size_t cand_y = 1; cand_y <= np / cand_x; ++cand_y) {
            if ((np / cand_x) % cand_y != 0 || cand_y > ny) continue;
            const size_t cand_z = np / (cand_x * cand_y);
            if (cand_z > nz) continue;
            const size_t lx = (nx + cand_x - 1) / cand_x;
            const size_t ly = (ny + cand_y - 1) / cand_y;
            const size_t lz = (nz + cand_z - 1) / cand_z;
            double halo = 0.0;
            double faces = 0.0;
            if (cand_x > 1) { halo += 2.0 * static_cast<double>(ly * lz); faces += 2.0; }
            if (cand_y > 1) { halo += 2.0 * static_cast<double>(lx * lz); faces += 2.0; }
            if (cand_z > 1) { halo += 2.0 * static_cast<double>(lx * ly); faces += 2.0; }
            // Penalty per message guards against latency-dominated splits on
            // small grids / small sub-domains; negligible next to halo volume
            // on large problems.
            const double cost = halo + 1024.0 * faces;
            if (cost < best_cost) {
                best_cost = cost;
                px = cand_x; py = cand_y; pz = cand_z;
                found = true;
            }
        }
    }
    if (!found) { px = 1; py = 1; pz = np; } // more ranks than cells in some dims: allow empty chunks along z
}

struct HaloExchange {
    // directions: 0:-x 1:+x 2:-y 3:+y 4:-z 5:+z
    int peer[6];
    size_t count[6];
    size_t offset[6];
    MPI_Comm cart = MPI_COMM_NULL;
    size_t lx = 0, ly = 0, lz = 0;          // local interior sizes
    size_t Sx = 1, Sy = 0, Sz = 0;          // padded strides
    std::vector<double> sendbuf, recvbuf;
    MPI_Request req[12];
    int nreq = 0;
    bool active[6];

    HaloExchange() = default;

    void init(MPI_Comm cart_, const int peers_[6], size_t lx_, size_t ly_, size_t lz_) {
        cart = cart_;
        lx = lx_; ly = ly_; lz = lz_;
        Sx = 1; Sy = lx + 2; Sz = (lx + 2) * (ly + 2);
        const size_t fc[6] = {ly * lz, ly * lz, lx * lz, lx * lz, lx * ly, lx * ly};
        size_t total = 0;
        for (int d = 0; d < 6; ++d) {
            peer[d] = peers_[d];
            active[d] = (peer[d] != MPI_PROC_NULL);
            count[d] = fc[d];
            offset[d] = total;
            if (active[d]) total += fc[d];
        }
        sendbuf.assign(total, 0.0);
        recvbuf.assign(total, 0.0);
    }

    // Copy a source face (dir) of `field` into packed buffer at dst.
    void pack_face(int dir, const double *field, double *dst) const {
        if (dir < 2) {          // x-faces: one element per (y,z) row
            const size_t sx = (dir == 0) ? 1 : lx;
            double *d = dst;
            for (size_t z = 1; z <= lz; ++z)
                for (size_t y = 1; y <= ly; ++y) {
                    *d++ = field[z * Sz + y * Sy + sx];
                }
        } else if (dir < 4) {   // y-faces: rows of length lx
            const size_t sy = (dir == 2) ? 1 : ly;
            double *d = dst;
            for (size_t z = 1; z <= lz; ++z) {
                std::memcpy(d, field + z * Sz + sy * Sy + 1, lx * sizeof(double));
                d += lx;
            }
        } else {                // z-faces: rows of length lx (padded rows)
            const size_t sz = (dir == 4) ? 1 : lz;
            double *d = dst;
            for (size_t y = 1; y <= ly; ++y) {
                std::memcpy(d, field + sz * Sz + y * Sy + 1, lx * sizeof(double));
                d += lx;
            }
        }
    }

    // Copy packed buffer src into the ghost face (dir) of `field`.
    void unpack_face(int dir, const double *src, double *field) const {
        if (dir < 2) {
            const size_t sx = (dir == 0) ? 0 : lx + 1;
            const double *s = src;
            for (size_t z = 1; z <= lz; ++z)
                for (size_t y = 1; y <= ly; ++y) {
                    field[z * Sz + y * Sy + sx] = *s++;
                }
        } else if (dir < 4) {
            const size_t sy = (dir == 2) ? 0 : ly + 1;
            const double *s = src;
            for (size_t z = 1; z <= lz; ++z) {
                std::memcpy(field + z * Sz + sy * Sy + 1, s, lx * sizeof(double));
                s += lx;
            }
        } else {
            const size_t sz = (dir == 4) ? 0 : lz + 1;
            const double *s = src;
            for (size_t y = 1; y <= ly; ++y) {
                std::memcpy(field + sz * Sz + y * Sy + 1, s, lx * sizeof(double));
                s += lx;
            }
        }
    }

    // Replicate edge into ghost face (global boundary, clamped BC).
    void replicate_face(int dir, double *field) const {
        // pack the edge plane into recvbuf scratch then unpack into ghost:
        // cheaper to memcpy directly with the same row loops.
        if (dir < 2) {
            const size_t sx_src = (dir == 0) ? 1 : lx;
            const size_t sx_dst = (dir == 0) ? 0 : lx + 1;
            for (size_t z = 1; z <= lz; ++z)
                for (size_t y = 1; y <= ly; ++y)
                    field[z * Sz + y * Sy + sx_dst] = field[z * Sz + y * Sy + sx_src];
        } else if (dir < 4) {
            const size_t sy_src = (dir == 2) ? 1 : ly;
            const size_t sy_dst = (dir == 2) ? 0 : ly + 1;
            for (size_t z = 1; z <= lz; ++z)
                std::memcpy(field + z * Sz + sy_dst * Sy + 1,
                            field + z * Sz + sy_src * Sy + 1, lx * sizeof(double));
        } else {
            const size_t sz_src = (dir == 4) ? 1 : lz;
            const size_t sz_dst = (dir == 4) ? 0 : lz + 1;
            for (size_t y = 1; y <= ly; ++y)
                std::memcpy(field + sz_dst * Sz + y * Sy + 1,
                            field + sz_src * Sz + y * Sy + 1, lx * sizeof(double));
        }
    }

    void start(const double *field) {
        nreq = 0;
        for (int d = 0; d < 6; ++d) {
            if (!active[d] || count[d] == 0) continue;
            pack_face(d, field, sendbuf.data() + offset[d]);
            const int tag = d / 2;
            const int cnt = static_cast<int>(count[d]);
            MPI_Irecv(recvbuf.data() + offset[d], cnt, MPI_DOUBLE, peer[d], tag, cart, &req[nreq++]);
            MPI_Isend(sendbuf.data() + offset[d], cnt, MPI_DOUBLE, peer[d], tag, cart, &req[nreq++]);
        }
    }

    void finish(double *field) {
        if (nreq > 0) MPI_Waitall(nreq, req, MPI_STATUSES_IGNORE);
        for (int d = 0; d < 6; ++d) {
            if (active[d]) {
                if (count[d] > 0) unpack_face(d, recvbuf.data() + offset[d], field);
            } else {
                replicate_face(d, field);
            }
        }
    }

    void exchange(double *field) { start(field); finish(field); }
};

// --- kernels over a padded range [x0,x1) x [y0,y1) x [z0,z1) (pad coords) --

inline void compute_mu_range(const double *__restrict__ c, double *__restrict__ mu,
                             size_t Sy, size_t Sz,
                             size_t x0, size_t x1, size_t y0, size_t y1, size_t z0, size_t z1,
                             double dx, double dy, double dz,
                             double gamma, double e_AA, double e_BB, double e_AB) {
    const double idx2 = dx * dx, idy2 = dy * dy, idz2 = dz * dz;
    for (size_t z = z0; z < z1; ++z) {
        for (size_t y = y0; y < y1; ++y) {
            const size_t base = z * Sz + y * Sy;
            for (size_t x = x0; x < x1; ++x) {
                const size_t idx = base + x;
                const double cv = c[idx];
                const double cxx = (c[idx + 1] + c[idx - 1] - 2.0 * cv) / idx2;
                const double cyy = (c[idx + Sy] + c[idx - Sy] - 2.0 * cv) / idy2;
                const double czz = (c[idx + Sz] + c[idx - Sz] - 2.0 * cv) / idz2;
                const double lap = cxx + cyy + czz;
                mu[idx] = 4.5 * ((cv + 1.0) * e_AA + (cv - 1.0) * e_BB - 2.0 * cv * e_AB)
                        + 3.0 * cv + cv * cv * cv - gamma * lap;
            }
        }
    }
}

inline void compute_update_range(const double *__restrict__ cold, const double *__restrict__ mu,
                                 double *__restrict__ cnew,
                                 size_t Sy, size_t Sz,
                                 size_t x0, size_t x1, size_t y0, size_t y1, size_t z0, size_t z1,
                                 double D, double dt, double dx, double dy, double dz) {
    const double idx2 = dx * dx, idy2 = dy * dy, idz2 = dz * dz;
    const double coef = dt * D;
    for (size_t z = z0; z < z1; ++z) {
        for (size_t y = y0; y < y1; ++y) {
            const size_t base = z * Sz + y * Sy;
            for (size_t x = x0; x < x1; ++x) {
                const size_t idx = base + x;
                const double mv = mu[idx];
                const double cxx = (mu[idx + 1] + mu[idx - 1] - 2.0 * mv) / idx2;
                const double cyy = (mu[idx + Sy] + mu[idx - Sy] - 2.0 * mv) / idy2;
                const double czz = (mu[idx + Sz] + mu[idx - Sz] - 2.0 * mv) / idz2;
                const double lap = cxx + cyy + czz;
                cnew[idx] = cold[idx] + coef * lap;
            }
        }
    }
}

// Boundary complement of the interior box [2,lx)x[2,ly)x[2,lz) (pad coords),
// as disjoint slabs.  Requires lx,ly,lz >= 2.
template <typename F>
inline void boundary_slabs(size_t lx, size_t ly, size_t lz, F &&f) {
    f(1, lx + 1, 1, ly + 1, 1, 2);                 // z = 1
    f(1, lx + 1, 1, ly + 1, lz, lz + 1);           // z = lz
    if (lz > 2) {
        f(1, lx + 1, 1, 2, 2, lz);                 // y = 1
        f(1, lx + 1, ly, ly + 1, 2, lz);           // y = ly
        if (ly > 2) {
            f(1, 2, 2, ly, 2, lz);                 // x = 1
            f(lx, lx + 1, 2, ly, 2, lz);           // x = lx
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
    int rank = 0, nprocs = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
    const bool is_root = (rank == 0);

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
            if (is_root) printUsage(argv[0]);
            MPI_Finalize();
            return 0;
        } else {
            if (is_root) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 1;
        }
    }

    if (ny == 0) ny = nx;
    if (nz == 0) nz = nx;

    if (is_root) {
        printf("Cahn-Hilliard Phase Separation Benchmark\n");
        printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
        printf("Time steps: %d\n", iterations);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    const double dx = 1.0;
    const double dy = 1.0;
    const double dz = 1.0;
    const double dt = 0.01;
    const double e_AA = -(2.0 / 9.0);
    const double e_BB = -(2.0 / 9.0);
    const double e_AB = (2.0 / 9.0);
    const double gamma = 0.5;
    const double D = 1.0;

    // --- decomposition ------------------------------------------------------
    size_t px, py, pz;
    choose_decomposition(nprocs, nx, ny, nz, px, py, pz);
    const int dims[3] = {static_cast<int>(px), static_cast<int>(py), static_cast<int>(pz)};
    const int periods[3] = {0, 0, 0};
    MPI_Comm cart;
    MPI_Cart_create(MPI_COMM_WORLD, 3, dims, periods, 0, &cart);
    int coords[3] = {0, 0, 0};
    MPI_Cart_coords(cart, rank, 3, coords);

    size_t gx0 = 0, gy0 = 0, gz0 = 0, lx = 0, ly = 0, lz = 0;
    partition_range(nx, px, static_cast<size_t>(coords[0]), gx0, lx);
    partition_range(ny, py, static_cast<size_t>(coords[1]), gy0, ly);
    partition_range(nz, pz, static_cast<size_t>(coords[2]), gz0, lz);

    int peers[6] = {MPI_PROC_NULL, MPI_PROC_NULL, MPI_PROC_NULL,
                    MPI_PROC_NULL, MPI_PROC_NULL, MPI_PROC_NULL};
    for (int a = 0; a < 3; ++a) {
        int minus = MPI_PROC_NULL, plus = MPI_PROC_NULL;
        MPI_Cart_shift(cart, a, 1, &minus, &plus);
        peers[2 * a] = minus;
        peers[2 * a + 1] = plus;
        // Empty chunks (only possible when nprocs exceeds the cell count
        // along an axis) have no face cells to exchange: treat such a
        // neighbour as a global boundary on both sides.
        const size_t axis_len[3] = {lx, ly, lz};
        const size_t axis_n[3] = {nx, ny, nz};
        const size_t axis_p[3] = {px, py, pz};
        if (axis_len[a] == 0) {
            peers[2 * a] = MPI_PROC_NULL;
            peers[2 * a + 1] = MPI_PROC_NULL;
        } else {
            for (int s = 0; s < 2; ++s) {
                const int nc = coords[a] + (s == 0 ? -1 : 1);
                if (nc < 0 || nc >= static_cast<int>(axis_p[a])) continue;
                size_t nstart = 0, nlen = 0;
                partition_range(axis_n[a], axis_p[a], static_cast<size_t>(nc), nstart, nlen);
                if (nlen == 0) peers[2 * a + s] = MPI_PROC_NULL;
            }
        }
    }

    HaloExchange halo;
    halo.init(cart, peers, lx, ly, lz);
    const size_t Sy = halo.Sy, Sz = halo.Sz;
    const size_t padded = Sz * (lz + 2);
    const size_t localVol = lx * ly * lz;

    std::vector<double> cold(padded, 0.0), cnew(padded, 0.0), mu(padded, 0.0);

    // --- initialisation (global pseudo-random formula, per-cell identical) --
    if (is_root) printf("Initializing concentration field...\n");
    {
        const size_t vol = nx * ny * nz;
        for (size_t iz = 0; iz < lz; ++iz) {
            const size_t gz = gz0 + iz;
            for (size_t iy = 0; iy < ly; ++iy) {
                const size_t gy = gy0 + iy;
                double *row = cold.data() + (iz + 1) * Sz + (iy + 1) * Sy + 1;
                for (size_t ix = 0; ix < lx; ++ix) {
                    const size_t gx = gx0 + ix;
                    const size_t linear_id = gz * (nx * ny) + gy * nx + gx;
                    const double pseudo = ((((linear_id + 1) * 1299709) % vol) / static_cast<double>(vol));
                    row[ix] = -1.0 + 2.0 * pseudo;
                }
            }
        }
    }

    if (is_root) printf("Running Cahn-Hilliard simulation...\n");

    const bool overlap = (lx >= 2 && ly >= 2 && lz >= 2);

    MPI_Barrier(MPI_COMM_WORLD);
    const double t_start = MPI_Wtime();

    for (int t = 0; t < iterations; ++t) {
        // 1) exchange c, compute mu interior, then mu boundary
        halo.start(cold.data());
        if (overlap) {
            compute_mu_range(cold.data(), mu.data(), Sy, Sz,
                             2, lx, 2, ly, 2, lz, dx, dy, dz, gamma, e_AA, e_BB, e_AB);
        }
        halo.finish(cold.data());
        if (overlap) {
            boundary_slabs(lx, ly, lz, [&](size_t x0, size_t x1, size_t y0, size_t y1, size_t z0, size_t z1) {
                compute_mu_range(cold.data(), mu.data(), Sy, Sz, x0, x1, y0, y1, z0, z1,
                                 dx, dy, dz, gamma, e_AA, e_BB, e_AB);
            });
        } else {
            compute_mu_range(cold.data(), mu.data(), Sy, Sz,
                             1, lx + 1, 1, ly + 1, 1, lz + 1, dx, dy, dz, gamma, e_AA, e_BB, e_AB);
        }

        // 2) exchange mu, compute cnew interior, then cnew boundary
        halo.start(mu.data());
        if (overlap) {
            compute_update_range(cold.data(), mu.data(), cnew.data(), Sy, Sz,
                                 2, lx, 2, ly, 2, lz, D, dt, dx, dy, dz);
        }
        halo.finish(mu.data());
        if (overlap) {
            boundary_slabs(lx, ly, lz, [&](size_t x0, size_t x1, size_t y0, size_t y1, size_t z0, size_t z1) {
                compute_update_range(cold.data(), mu.data(), cnew.data(), Sy, Sz,
                                     x0, x1, y0, y1, z0, z1, D, dt, dx, dy, dz);
            });
        } else {
            compute_update_range(cold.data(), mu.data(), cnew.data(), Sy, Sz,
                                 1, lx + 1, 1, ly + 1, 1, lz + 1, D, dt, dx, dy, dz);
        }

        std::swap(cold, cnew);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    const double t_end = MPI_Wtime();
    (void)localVol;

    const double local_elapsed = t_end - t_start;
    double elapsed = 0.0;
    MPI_Reduce(&local_elapsed, &elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (is_root) {
        const long ms = static_cast<long>(elapsed * 1000.0);
        printf("Computation time: %ld ms\n", ms);
        double cellUpdates = static_cast<double>(nx * ny * nz) * iterations;
        double mcups = cellUpdates / elapsed / 1e6;
        printf("Performance: %.3f MCellUpdates/s\n", mcups);
    }

    // --- gather global field on root (only when needed) ---------------------
    std::vector<double> global;
    if (printResults) {
        // Pack local interior in global (z,y,x) order and send to root.
        std::vector<double> packed;
        packed.resize(lx * ly * lz);
        {
            double *dst = packed.data();
            for (size_t iz = 0; iz < lz; ++iz)
                for (size_t iy = 0; iy < ly; ++iy) {
                    std::memcpy(dst, cold.data() + (iz + 1) * Sz + (iy + 1) * Sy + 1,
                                lx * sizeof(double));
                    dst += lx;
                }
        }
        if (!is_root) {
            if (!packed.empty())
                MPI_Send(packed.data(), static_cast<int>(packed.size()), MPI_DOUBLE, 0, 777, MPI_COMM_WORLD);
        } else {
            global.assign(nx * ny * nz, 0.0);
            std::vector<double> buf;
            for (int r = 0; r < nprocs; ++r) {
                int rc[3] = {0, 0, 0};
                MPI_Cart_coords(cart, r, 3, rc);
                size_t rgx0, rgy0, rgz0, rlx, rly, rlz;
                partition_range(nx, px, static_cast<size_t>(rc[0]), rgx0, rlx);
                partition_range(ny, py, static_cast<size_t>(rc[1]), rgy0, rly);
                partition_range(nz, pz, static_cast<size_t>(rc[2]), rgz0, rlz);
                const size_t cnt = rlx * rly * rlz;
                if (cnt == 0) continue;
                const double *src = nullptr;
                if (r == 0) {
                    src = packed.data();
                } else {
                    buf.assign(cnt, 0.0);
                    MPI_Recv(buf.data(), static_cast<int>(cnt), MPI_DOUBLE, r, 777,
                             MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                    src = buf.data();
                }
                const double *s = src;
                for (size_t iz = 0; iz < rlz; ++iz)
                    for (size_t iy = 0; iy < rly; ++iy) {
                        double *dst = global.data() + (rgz0 + iz) * (nx * ny) + (rgy0 + iy) * nx + rgx0;
                        std::memcpy(dst, s, rlx * sizeof(double));
                        s += rlx;
                    }
            }
        }
        if (is_root) print_results(global, "Concentration");
    }

    // --- validation (global reductions; identical outcome to serial scan) ---
    int exit_code = 0;
    if (validate) {
        double lmin = std::numeric_limits<double>::infinity();
        double lmax = -std::numeric_limits<double>::infinity();
        int lbad = 0;
        for (size_t iz = 0; iz < lz; ++iz)
            for (size_t iy = 0; iy < ly; ++iy) {
                const double *row = cold.data() + (iz + 1) * Sz + (iy + 1) * Sy + 1;
                for (size_t ix = 0; ix < lx; ++ix) {
                    const double v = row[ix];
                    if (std::isnan(v) || std::isinf(v)) lbad = 1;
                    else { lmin = std::min(lmin, v); lmax = std::max(lmax, v); }
                }
            }
        double gmin = 0.0, gmax = 0.0;
        int gbad = 0;
        MPI_Allreduce(&lmin, &gmin, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(&lmax, &gmax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&lbad, &gbad, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);

        bool valid = true;
        if (is_root) printf("Validating result...\n");
        if (gbad) {
            if (is_root) printf("Validation failed: found NaN or Inf value\n");
            valid = false;
        } else {
            if (is_root) printf("Concentration range: [%.6f, %.6f]\n", gmin, gmax);
            if (gmax > 10.0 || gmin < -10.0) {
                if (is_root) printf("Validation failed: values out of expected range\n");
                valid = false;
            }
        }
        if (is_root) printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
        exit_code = valid ? 0 : 1;
    }

    MPI_Comm_free(&cart);
    MPI_Finalize();
    return exit_code;
}
