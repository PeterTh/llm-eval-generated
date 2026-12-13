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

// MPI-parallel Cahn-Hilliard.
//
// Decomposition: 2D Cartesian block decomposition over (y,z); x is kept
// whole on every rank so that rows are contiguous and the x-direction
// (clamped) stencil needs no communication.  The (py,pz) factorisation of
// the rank count is chosen to minimise the halo surface area for the
// actual grid shape, which keeps communication volume low for any rank
// count / grid geometry (including prime rank counts, which degrade to a
// 1D slab decomposition along the cheaper axis).
//
// Each rank stores its block with a one-cell halo in y and z
// (padded layout, halo cells never computed for).  Per time step there
// are two halo exchanges:
//   1. concentration halo  -> compute chemical potential mu on owned cells
//   2. mu halo             -> update concentration on owned cells
// because the stencil is face-neighbour only, only face halos are needed
// (no corner/edge halo), exactly reproducing the serial stencil.
// Both exchanges are non-blocking: the interior cells (whose stencil does
// not touch the halo) are computed while data is in flight, then the
// boundary frame is computed after MPI_Waitall.  z-faces are contiguous
// planes sent in place; y-faces are packed (one contiguous x-row per
// local z-plane) into a single contiguous buffer per neighbour.
// At global boundaries the halo is filled by replicating the edge
// plane/row, which is exactly the serial clamped (Neumann) condition.
// Arithmetic per cell (operand order and expressions) is identical to
// the serial code, so results are bitwise identical for any rank count.

namespace {

// Start offset and size of block `coord` when splitting `n` over `p` ranks.
inline void block_range(const size_t n, const int p, const int coord,
                        size_t &start, size_t &size) {
    const size_t base = n / (size_t)p;
    const size_t rem = n % (size_t)p;
    const size_t c = (size_t)coord;
    if (c < rem) {
        size = base + 1;
        start = c * (base + 1);
    } else {
        size = base;
        start = c * base + rem;
    }
}

} // namespace

void printUsage(const char *progName) {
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

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);

    int rank = 0, nprocs = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
    const bool isRoot = (rank == 0);

    size_t nx = 64;
    size_t ny = 0;
    size_t nz = 0;
    int iterations = 20;
    bool validate = false;
    bool printResults = false;
    bool badOption = false;
    const char *badArg = nullptr;

    for (int i = 1; i < argc; ++i) {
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
            if (isRoot) printUsage(argv[0]);
            MPI_Finalize();
            return 0;
        } else {
            badOption = true;
            badArg = argv[i];
            break;
        }
    }
    if (badOption) {
        if (isRoot) {
            printf("Unknown option: %s\n", badArg);
            printUsage(argv[0]);
        }
        MPI_Finalize();
        return 1;
    }

    if (ny == 0) ny = nx;
    if (nz == 0) nz = nx;

    // ---- Choose 2D (py x pz) factorisation minimising halo area ----
    int py = 1, pz = nprocs;
    bool replicated = false; // degenerate fallback: no valid factorisation
    {
        double bestScore = std::numeric_limits<double>::infinity();
        double bestAspect = std::numeric_limits<double>::infinity();
        bool found = false;
        for (int candPy = 1; candPy <= nprocs; ++candPy) {
            if (nprocs % candPy != 0) continue;
            const int candPz = nprocs / candPy;
            if ((size_t)candPy > ny || (size_t)candPz > nz) continue;
            const size_t nyMax = ny / (size_t)candPy + (ny % (size_t)candPy ? 1 : 0);
            const size_t nzMax = nz / (size_t)candPz + (nz % (size_t)candPz ? 1 : 0);
            double score = 0.0;
            if (candPy > 1) score += (double)nx * (double)nzMax;
            if (candPz > 1) score += (double)nx * (double)nyMax;
            const double aspect = std::fabs(std::log((double)nyMax / (double)nzMax));
            if (!found || score < bestScore - 1e-12 ||
                (std::fabs(score - bestScore) <= 1e-12 && aspect < bestAspect)) {
                found = true;
                bestScore = score;
                bestAspect = aspect;
                py = candPy;
                pz = candPz;
            }
        }
        if (!found) {
            // No Cartesian factorisation gives every rank a non-empty
            // block (e.g. a prime rank count larger than both ny and nz).
            // Each rank then redundantly computes the full field; this
            // only occurs on tiny grids and avoids empty blocks.
            py = 1;
            pz = nprocs;
            replicated = true;
        }
    }

    int dims[2] = {py, pz};       // dim 0 = y, dim 1 = z
    int periods[2] = {0, 0};
    MPI_Comm cart = MPI_COMM_NULL;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 1, &cart);

    int coords[2] = {0, 0};
    MPI_Cart_coords(cart, rank, 2, coords);
    const int cy = coords[0], cz = coords[1];

    int yMinus = MPI_PROC_NULL, yPlus = MPI_PROC_NULL;
    int zMinus = MPI_PROC_NULL, zPlus = MPI_PROC_NULL;
    MPI_Cart_shift(cart, 0, 1, &yMinus, &yPlus);
    MPI_Cart_shift(cart, 1, 1, &zMinus, &zPlus);

    size_t yStart = 0, ny_l = 0, zStart = 0, nz_l = 0;
    block_range(ny, py, cy, yStart, ny_l);
    block_range(nz, pz, cz, zStart, nz_l);
    if (replicated) {
        yStart = 0; ny_l = ny;
        zStart = 0; nz_l = nz;
    }

    if (isRoot) {
        printf("Cahn-Hilliard Phase Separation Benchmark\n");
        printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
        printf("Time steps: %d\n", iterations);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // Physical parameters (identical to serial code)
    constexpr double dx = 1.0;
    constexpr double dy = 1.0;
    constexpr double dz = 1.0;
    constexpr double dt = 0.01;
    constexpr double e_AA = -(2.0 / 9.0);
    constexpr double e_BB = -(2.0 / 9.0);
    constexpr double e_AB = (2.0 / 9.0);
    constexpr double gamma = 0.5;
    constexpr double D = 1.0;

    const size_t gridSize = nx * ny * nz;

    // Padded local layout: (nz_l+2) planes x (ny_l+2) rows x nx.
    const size_t PLY = ny_l + 2;
    const size_t planeStride = nx * PLY;
    const size_t localPadded = planeStride * (nz_l + 2);

    std::vector<double> cold(localPadded, 0.0);
    std::vector<double> cnew(localPadded, 0.0);
    std::vector<double> mu(localPadded, 0.0);

    auto ptrAt = [&](std::vector<double> &f, long lz, long ly) -> double * {
        return f.data() + ((size_t)(lz + 1) * PLY + (size_t)(ly + 1)) * nx;
    };

    // Initialize owned concentration field (identical pseudo-random
    // sequence as serial code, based on the global linear index).
    if (isRoot) printf("Initializing concentration field...\n");
    {
        const size_t vol = gridSize;
        for (size_t lz = 0; lz < nz_l; ++lz) {
            const size_t gz = zStart + lz;
            for (size_t ly = 0; ly < ny_l; ++ly) {
                const size_t gy = yStart + ly;
                double *row = ptrAt(cold, (long)lz, (long)ly);
                for (size_t x = 0; x < nx; ++x) {
                    const size_t linear_id = gz * (nx * ny) + gy * nx + x;
                    const size_t pseudoNum = ((linear_id + 1) * (size_t)1299709) % vol;
                    const double pseudo = (pseudoNum / static_cast<double>(vol));
                    row[x] = -1.0 + 2.0 * pseudo;
                }
            }
        }
    }

    // Packed buffers for y-faces (one contiguous x-row per local z-plane,
    // packed into a single contiguous buffer for efficient transfer).
    std::vector<double> packSendYLo, packSendYHi, packRecvYLo, packRecvYHi;
    if (py > 1 && !replicated && nz_l > 0) {
        const size_t yFaceCount = nx * nz_l;
        packSendYLo.assign(yFaceCount, 0.0);
        packSendYHi.assign(yFaceCount, 0.0);
        packRecvYLo.assign(yFaceCount, 0.0);
        packRecvYHi.assign(yFaceCount, 0.0);
    }
    double *pendingUnpack = nullptr; // field whose y-halo must be unpacked after Waitall

    // Post halo exchange for field f.  Tags: sends in +y/+z direction use
    // tagBase+1 (z) / tagBase+11 (y); sends in -y/-z use the partner's
    // corresponding receive tag, so matching is unambiguous per phase.
    std::vector<MPI_Request> reqs;
    reqs.reserve(8);
    auto postExchange = [&](std::vector<double> &f, const int tagBase) {
        reqs.clear();
        double *const base = f.data();
        if (nz_l == 0 || ny_l == 0 || nx == 0) return;
        // --- z faces (contiguous planes) ---
        // Padded offset of (lz,ly=0): ((lz+1)*PLY + 1) * nx
        double *const ghostBottom = base + (size_t)nx;                    // lz=-1
        double *const planeFirst = base + (PLY + 1) * nx;                 // lz=0
        double *const planeLast = planeFirst + (nz_l - 1) * planeStride;
        double *const ghostTop = planeLast + planeStride;                 // lz=nz_l
        if (pz > 1 && !replicated) {
            const int planeCount = (int)(nx * ny_l);
            if (cz > 0) {
                MPI_Irecv(ghostBottom, planeCount, MPI_DOUBLE, zMinus, tagBase + 1, cart, &reqs.emplace_back());
                MPI_Isend(planeFirst, planeCount, MPI_DOUBLE, zMinus, tagBase + 0, cart, &reqs.emplace_back());
            } else {
                std::memcpy(ghostBottom, planeFirst, nx * ny_l * sizeof(double));
            }
            if (cz < pz - 1) {
                MPI_Irecv(ghostTop, planeCount, MPI_DOUBLE, zPlus, tagBase + 0, cart, &reqs.emplace_back());
                MPI_Isend(planeLast, planeCount, MPI_DOUBLE, zPlus, tagBase + 1, cart, &reqs.emplace_back());
            } else {
                std::memcpy(ghostTop, planeLast, nx * ny_l * sizeof(double));
            }
        } else {
            std::memcpy(ghostBottom, planeFirst, nx * ny_l * sizeof(double));
            std::memcpy(ghostTop, planeLast, nx * ny_l * sizeof(double));
        }
        // --- y faces (packed contiguous buffers) ---
        if (py > 1 && !replicated) {
            const int yCount = (int)(nx * nz_l);
            if (cy > 0) {
                for (size_t lz = 0; lz < nz_l; ++lz) {
                    std::memcpy(packSendYLo.data() + lz * nx,
                                base + (((lz + 1) * PLY) + 1) * nx,
                                nx * sizeof(double));
                }
                MPI_Irecv(packRecvYLo.data(), yCount, MPI_DOUBLE, yMinus, tagBase + 11, cart, &reqs.emplace_back());
                MPI_Isend(packSendYLo.data(), yCount, MPI_DOUBLE, yMinus, tagBase + 10, cart, &reqs.emplace_back());
            }
            if (cy < py - 1) {
                for (size_t lz = 0; lz < nz_l; ++lz) {
                    std::memcpy(packSendYHi.data() + lz * nx,
                                base + (((lz + 1) * PLY) + (size_t)ny_l) * nx,
                                nx * sizeof(double));
                }
                MPI_Irecv(packRecvYHi.data(), yCount, MPI_DOUBLE, yPlus, tagBase + 10, cart, &reqs.emplace_back());
                MPI_Isend(packSendYHi.data(), yCount, MPI_DOUBLE, yPlus, tagBase + 11, cart, &reqs.emplace_back());
            }
            // Global y-boundaries: clamped condition = replicate edge row.
            if (cy == 0) {
                for (size_t lz = 0; lz < nz_l; ++lz) {
                    double *const rowFirst = base + (((lz + 1) * PLY) + 1) * nx;
                    std::memcpy(rowFirst - nx, rowFirst, nx * sizeof(double));
                }
            }
            if (cy == py - 1) {
                for (size_t lz = 0; lz < nz_l; ++lz) {
                    double *const rowLast = base + (((lz + 1) * PLY) + (size_t)ny_l) * nx;
                    std::memcpy(rowLast + nx, rowLast, nx * sizeof(double));
                }
            }
            pendingUnpack = base;
        } else {
            for (size_t lz = 0; lz < nz_l; ++lz) {
                double *const rowFirst = base + (((lz + 1) * PLY) + 1) * nx;
                double *const rowLast = rowFirst + (ny_l - 1) * nx;
                std::memcpy(rowFirst - nx, rowFirst, nx * sizeof(double));
                std::memcpy(rowLast + nx, rowLast, nx * sizeof(double));
            }
        }
    };

    auto waitAll = [&]() {
        if (!reqs.empty()) {
            MPI_Waitall((int)reqs.size(), reqs.data(), MPI_STATUSES_IGNORE);
            reqs.clear();
        }
        if (pendingUnpack != nullptr) {
            double *const base = pendingUnpack;
            pendingUnpack = nullptr;
            if (cy > 0) {
                for (size_t lz = 0; lz < nz_l; ++lz) {
                    std::memcpy(base + (((lz + 1) * PLY)) * nx,
                                packRecvYLo.data() + lz * nx,
                                nx * sizeof(double));
                }
            }
            if (cy < py - 1) {
                for (size_t lz = 0; lz < nz_l; ++lz) {
                    std::memcpy(base + (((lz + 1) * PLY) + (size_t)(ny_l + 1)) * nx,
                                packRecvYHi.data() + lz * nx,
                                nx * sizeof(double));
                }
            }
        }
    };

    // Per-cell arithmetic identical to the serial code.
    auto muValue = [&](double cv, double xm, double xp, double ym, double yn,
                       double zm, double zn) -> double {
        const double cxx = (xp + xm - 2.0 * cv) / (dx * dx);
        const double cyy = (yn + ym - 2.0 * cv) / (dy * dy);
        const double czz = (zn + zm - 2.0 * cv) / (dz * dz);
        const double lap = cxx + cyy + czz;
        return 4.5 * ((cv + 1.0) * e_AA + (cv - 1.0) * e_BB - 2.0 * cv * e_AB)
             + 3.0 * cv + cv * cv * cv - gamma * lap;
    };
    auto lapValue = [&](double cv, double xm, double xp, double ym, double yn,
                        double zm, double zn) -> double {
        const double cxx = (xp + xm - 2.0 * cv) / (dx * dx);
        const double cyy = (yn + ym - 2.0 * cv) / (dy * dy);
        const double czz = (zn + zm - 2.0 * cv) / (dz * dz);
        return cxx + cyy + czz;
    };

    // Compute mu on local rectangle [z0,z1) x [y0,y1) from cold.
    auto computeMuRect = [&](long z0, long z1, long y0, long y1) {
        const double *const cbase = cold.data();
        double *const mbase = mu.data();
        for (long lz = z0; lz < z1; ++lz) {
            for (long ly = y0; ly < y1; ++ly) {
                const size_t off = ((size_t)(lz + 1) * PLY + (size_t)(ly + 1)) * nx;
                const double *__restrict__ p = cbase + off;
                double *__restrict__ mp = mbase + off;
                const long ps = (long)planeStride;
                const long nxd = (long)nx;
                if (nx == 1) {
                    mp[0] = muValue(p[0], p[0], p[0], p[-nxd], p[nxd], p[-ps], p[ps]);
                } else {
                    mp[0] = muValue(p[0], p[0], p[1], p[-nxd], p[nxd], p[-ps], p[ps]);
                    const double *q = p + 1;
                    double *mq = mp + 1;
                    for (size_t x = 1; x + 1 < nx; ++x, ++q, ++mq) {
                        *mq = muValue(*q, q[-1], q[1], q[-nxd], q[nxd], q[-ps], q[ps]);
                    }
                    const size_t xl = nx - 1;
                    mp[xl] = muValue(p[xl], p[xl - 1], p[xl],
                                     p[xl - nxd], p[xl + nxd], p[xl - ps], p[xl + ps]);
                }
            }
        }
    };

    // Compute cnew on local rectangle from mu and cold.
    auto computeCnewRect = [&](long z0, long z1, long y0, long y1) {
        const double *const cbase = cold.data();
        const double *const mbase = mu.data();
        double *const nbase = cnew.data();
        for (long lz = z0; lz < z1; ++lz) {
            for (long ly = y0; ly < y1; ++ly) {
                const size_t off = ((size_t)(lz + 1) * PLY + (size_t)(ly + 1)) * nx;
                const double *__restrict__ p = mbase + off;
                double *__restrict__ np = nbase + off;
                const double *__restrict__ cp = cbase + off;
                const long ps = (long)planeStride;
                const long nxd = (long)nx;
                if (nx == 1) {
                    np[0] = cp[0] + dt * D * lapValue(p[0], p[0], p[0], p[-nxd], p[nxd], p[-ps], p[ps]);
                } else {
                    np[0] = cp[0] + dt * D * lapValue(p[0], p[0], p[1], p[-nxd], p[nxd], p[-ps], p[ps]);
                    const double *q = p + 1;
                    double *mq = np + 1;
                    const double *cq = cp + 1;
                    for (size_t x = 1; x + 1 < nx; ++x, ++q, ++mq, ++cq) {
                        *mq = *cq + dt * D * lapValue(*q, q[-1], q[1], q[-nxd], q[nxd], q[-ps], q[ps]);
                    }
                    const size_t xl = nx - 1;
                    np[xl] = cp[xl] + dt * D * lapValue(p[xl], p[xl - 1], p[xl],
                                                        p[xl - nxd], p[xl + nxd], p[xl - ps], p[xl + ps]);
                }
            }
        }
    };

    // Interior rectangle (stencil touches only owned cells) and the
    // complementary boundary frame.
    const long iZ0 = 1, iZ1 = (long)nz_l - 1;
    const long iY0 = 1, iY1 = (long)ny_l - 1;
    auto computeMuBoundary = [&]() {
        if (nz_l == 0 || ny_l == 0) return;
        computeMuRect(0, 1, 0, (long)ny_l);
        if (nz_l > 1) computeMuRect((long)nz_l - 1, (long)nz_l, 0, (long)ny_l);
        if (nz_l > 2) {
            computeMuRect(1, (long)nz_l - 1, 0, 1);
            if (ny_l > 1) computeMuRect(1, (long)nz_l - 1, (long)ny_l - 1, (long)ny_l);
        }
    };
    auto computeCnewBoundary = [&]() {
        if (nz_l == 0 || ny_l == 0) return;
        computeCnewRect(0, 1, 0, (long)ny_l);
        if (nz_l > 1) computeCnewRect((long)nz_l - 1, (long)nz_l, 0, (long)ny_l);
        if (nz_l > 2) {
            computeCnewRect(1, (long)nz_l - 1, 0, 1);
            if (ny_l > 1) computeCnewRect(1, (long)nz_l - 1, (long)ny_l - 1, (long)ny_l);
        }
    };

    if (isRoot) printf("Running Cahn-Hilliard simulation...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    const auto start = std::chrono::high_resolution_clock::now();

    for (int t = 0; t < iterations; ++t) {
        // 1) concentration halo, mu interior overlapped with transfer
        postExchange(cold, 100);
        if (nz_l > 2 && ny_l > 2) computeMuRect(iZ0, iZ1, iY0, iY1);
        waitAll();
        computeMuBoundary();

        // 2) mu halo, concentration interior overlapped with transfer
        postExchange(mu, 200);
        if (nz_l > 2 && ny_l > 2) computeCnewRect(iZ0, iZ1, iY0, iY1);
        waitAll();
        computeCnewBoundary();

        std::swap(cold, cnew);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    const auto end = std::chrono::high_resolution_clock::now();
    const double localSeconds = std::chrono::duration<double>(end - start).count();
    double seconds = 0.0;
    MPI_Reduce(&localSeconds, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    const auto durationMs = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::duration<double>(seconds)).count();

    if (isRoot) {
        printf("Computation time: %lld ms\n", (long long)durationMs);
        double cellUpdates = (double)gridSize * (double)iterations;
        double mcups = (seconds > 0.0) ? cellUpdates / seconds / 1e6 : 0.0;
        printf("Performance: %.3f MCellUpdates/s\n", mcups);
    }

    // ---- Print results: assemble the global field on rank 0 in ----
    // ---- global (z,y,x) order so the hash/samples are identical ----
    if (printResults) {
        if (replicated) {
            if (isRoot) {
                std::vector<double> global(gridSize, 0.0);
                for (size_t lz = 0; lz < nz_l; ++lz) {
                    std::memcpy(global.data() + lz * nx * ny_l,
                                ptrAt(cold, (long)lz, 0),
                                nx * ny_l * sizeof(double));
                }
                print_results(global, "Concentration");
            }
        } else if (isRoot) {
            std::vector<double> global(gridSize, 0.0);
            std::vector<double> planeBuf;
            for (int czq = 0; czq < pz; ++czq) {
                size_t gz0 = 0, gnz = 0;
                block_range(nz, pz, czq, gz0, gnz);
                for (int cyq = 0; cyq < py; ++cyq) {
                    size_t gy0 = 0, gny = 0;
                    block_range(ny, py, cyq, gy0, gny);
                    if (gnz == 0 || gny == 0 || nx == 0) continue;
                    int scoords[2] = {cyq, czq};
                    int src = -1;
                    MPI_Cart_rank(cart, scoords, &src);
                    const int planeCount = (int)(nx * gny);
                    planeBuf.assign((size_t)planeCount, 0.0);
                    for (size_t lz = 0; lz < gnz; ++lz) {
                        if (src != rank) {
                            MPI_Recv(planeBuf.data(), planeCount, MPI_DOUBLE, src, 300,
                                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                        } else {
                            std::memcpy(planeBuf.data(), ptrAt(cold, (long)lz, 0),
                                        (size_t)planeCount * sizeof(double));
                        }
                        for (size_t ly = 0; ly < gny; ++ly) {
                            const size_t goff = ((gz0 + lz) * ny + (gy0 + ly)) * nx;
                            std::memcpy(global.data() + goff,
                                        planeBuf.data() + ly * nx,
                                        nx * sizeof(double));
                        }
                    }
                }
            }
            print_results(global, "Concentration");
        } else {
            const int planeCount = (int)(nx * ny_l);
            for (size_t lz = 0; lz < nz_l; ++lz) {
                MPI_Send(ptrAt(cold, (long)lz, 0), planeCount, MPI_DOUBLE, 0, 300,
                         MPI_COMM_WORLD);
            }
        }
    }

    int exitCode = 0;
    if (validate) {
        if (isRoot) printf("Validating result...\n");
        int localBad = 0;
        double localMin = std::numeric_limits<double>::infinity();
        double localMax = -std::numeric_limits<double>::infinity();
        for (size_t lz = 0; lz < nz_l; ++lz) {
            const double *row = ptrAt(cold, (long)lz, 0);
            const size_t cnt = nx * ny_l;
            for (size_t i = 0; i < cnt; ++i) {
                const double v = row[i];
                if (std::isnan(v) || std::isinf(v)) localBad = 1;
                localMin = std::min(localMin, v);
                localMax = std::max(localMax, v);
            }
        }
        int globalBad = 0;
        double globalMin = localMin, globalMax = localMax;
        MPI_Allreduce(&localBad, &globalBad, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&localMin, &globalMin, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(&localMax, &globalMax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

        bool valid = true;
        if (globalBad) {
            if (isRoot) printf("Validation failed: found NaN or Inf value\n");
            valid = false;
        } else {
            if (isRoot) printf("Concentration range: [%.6f, %.6f]\n", globalMin, globalMax);
            if (globalMax > 10.0 || globalMin < -10.0) {
                if (isRoot) printf("Validation failed: values out of expected range\n");
                valid = false;
            }
        }
        if (isRoot) printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
        exitCode = valid ? 0 : 1;
    }

    MPI_Comm_free(&cart);
    MPI_Finalize();
    return exitCode;
}
