#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include <mpi.h>

#include "../common/results_output.hpp"

// 3D index calculation
inline constexpr size_t idx3(const size_t x, const size_t y, const size_t z, const size_t nx, const size_t ny) noexcept {
    return z * (nx * ny) + y * nx + x;
}

struct LocalDomain {
    size_t nx = 0, ny = 0, nz = 0;
    size_t lx = 0, ly = 0, lz = 0;
    size_t x0 = 0, y0 = 0, z0 = 0;
    size_t sx = 0, sy = 0, sz = 0;
    size_t total = 0;
    int rank = 0;
    int size = 1;
    int dims[3] = {1, 1, 1};
    int coords[3] = {0, 0, 0};
    int neighbors[6] = {MPI_PROC_NULL, MPI_PROC_NULL, MPI_PROC_NULL,
                        MPI_PROC_NULL, MPI_PROC_NULL, MPI_PROC_NULL};
    MPI_Comm cart = MPI_COMM_NULL;

    inline size_t gidx(const size_t x, const size_t y, const size_t z) const noexcept {
        return (z + 1) * sz + (y + 1) * sy + (x + 1);
    }
};

struct HaloBuffers {
    std::array<std::vector<double>, 6> send;
    std::array<std::vector<double>, 6> recv;

    explicit HaloBuffers(const LocalDomain& d) {
        const size_t xy = d.lx * d.ly;
        const size_t xz = d.lx * d.lz;
        const size_t yz = d.ly * d.lz;
        send[0].resize(yz); send[1].resize(yz);
        send[2].resize(xz); send[3].resize(xz);
        send[4].resize(xy); send[5].resize(xy);
        recv[0].resize(yz); recv[1].resize(yz);
        recv[2].resize(xz); recv[3].resize(xz);
        recv[4].resize(xy); recv[5].resize(xy);
    }
};

static void choose_dims(int size, size_t nx, size_t ny, size_t nz, int dims[3]) {
    double bestCost = std::numeric_limits<double>::infinity();
    int best[3] = {1, 1, 1};
    bool found = false;

    for (int dx = 1; dx <= size && static_cast<size_t>(dx) <= nx; ++dx) {
        if (size % dx != 0) continue;
        const int rem1 = size / dx;
        for (int dy = 1; dy <= rem1 && static_cast<size_t>(dy) <= ny; ++dy) {
            if (rem1 % dy != 0) continue;
            const int dz = rem1 / dy;
            if (static_cast<size_t>(dz) > nz) continue;

            const double rx = static_cast<double>(nx) / dx;
            const double ry = static_cast<double>(ny) / dy;
            const double rz = static_cast<double>(nz) / dz;
            const double cost = std::max({rx, ry, rz}) + 1e-9 * (rx + ry + rz);
            if (cost < bestCost) {
                bestCost = cost;
                best[0] = dx;
                best[1] = dy;
                best[2] = dz;
                found = true;
            }
        }
    }

    if (!found) {
        // Degenerate case: more ranks than cells along available dimensions.
        // Place as many partitions as possible along z.
        best[0] = 1;
        best[1] = 1;
        best[2] = std::max(1, size);
    }

    dims[0] = best[0];
    dims[1] = best[1];
    dims[2] = best[2];
}

static LocalDomain setupDomain(size_t nx, size_t ny, size_t nz) {
    LocalDomain d;
    d.nx = nx;
    d.ny = ny;
    d.nz = nz;
    MPI_Comm_rank(MPI_COMM_WORLD, &d.rank);
    MPI_Comm_size(MPI_COMM_WORLD, &d.size);

    choose_dims(d.size, nx, ny, nz, d.dims);
    const int periods[3] = {0, 0, 0};
    MPI_Cart_create(MPI_COMM_WORLD, 3, d.dims, periods, 0, &d.cart);
    MPI_Comm_rank(d.cart, &d.rank);
    MPI_Cart_coords(d.cart, d.rank, 3, d.coords);

    const size_t start[3] = {
        (nx * static_cast<size_t>(d.coords[0])) / static_cast<size_t>(d.dims[0]),
        (ny * static_cast<size_t>(d.coords[1])) / static_cast<size_t>(d.dims[1]),
        (nz * static_cast<size_t>(d.coords[2])) / static_cast<size_t>(d.dims[2])
    };
    const size_t end[3] = {
        (nx * static_cast<size_t>(d.coords[0] + 1)) / static_cast<size_t>(d.dims[0]),
        (ny * static_cast<size_t>(d.coords[1] + 1)) / static_cast<size_t>(d.dims[1]),
        (nz * static_cast<size_t>(d.coords[2] + 1)) / static_cast<size_t>(d.dims[2])
    };

    d.x0 = start[0]; d.y0 = start[1]; d.z0 = start[2];
    d.lx = end[0] - start[0];
    d.ly = end[1] - start[1];
    d.lz = end[2] - start[2];
    d.sx = d.lx + 2;
    d.sy = d.lx + 2;
    d.sz = d.sy * (d.ly + 2);
    d.total = d.sz * (d.lz + 2);

    int src = MPI_PROC_NULL, dst = MPI_PROC_NULL;
    MPI_Cart_shift(d.cart, 0, 1, &src, &dst);
    d.neighbors[0] = src; d.neighbors[1] = dst;
    MPI_Cart_shift(d.cart, 1, 1, &src, &dst);
    d.neighbors[2] = src; d.neighbors[3] = dst;
    MPI_Cart_shift(d.cart, 2, 1, &src, &dst);
    d.neighbors[4] = src; d.neighbors[5] = dst;

    return d;
}

static void exchangeHalo(std::vector<double>& f, const LocalDomain& d, HaloBuffers& b) {
    MPI_Request reqs[12];
    int nreq = 0;
    // Pack the six interior boundary faces.
    const size_t lx = d.lx, ly = d.ly, lz = d.lz;
    // x faces: k = z * ly + y
    for (size_t z = 0; z < lz; ++z) {
        const size_t baseLo = (z + 1) * d.sz + 1 * d.sy + 1;
        const size_t baseHi = (z + 1) * d.sz + 1 * d.sy + lx;
        for (size_t y = 0; y < ly; ++y) {
            const size_t k = z * ly + y;
            b.send[0][k] = f[baseLo + y * d.sy];
            b.send[1][k] = f[baseHi + y * d.sy];
        }
    }
    // y faces: k = z * lx + x
    for (size_t z = 0; z < lz; ++z) {
        const size_t row0 = (z + 1) * d.sz + 1 * d.sy + 1;
        const size_t row1 = (z + 1) * d.sz + ly * d.sy + 1;
        for (size_t x = 0; x < lx; ++x) {
            const size_t k = z * lx + x;
            b.send[2][k] = f[row0 + x];
            b.send[3][k] = f[row1 + x];
        }
    }
    // z faces: k = y * lx + x
    {
        const size_t planeLo = 1 * d.sz + 1 * d.sy + 1;
        const size_t planeHi = lz * d.sz + 1 * d.sy + 1;
        for (size_t y = 0; y < ly; ++y) {
            const size_t kbase = y * lx;
            for (size_t x = 0; x < lx; ++x) {
                b.send[4][kbase + x] = f[planeLo + y * d.sy + x];
                b.send[5][kbase + x] = f[planeHi + y * d.sy + x];
            }
        }
    }

    for (int dim = 0; dim < 3; ++dim) {
        const int lo = d.neighbors[2 * dim];
        const int hi = d.neighbors[2 * dim + 1];
        const int tagLo = 2 * dim;
        const int tagHi = 2 * dim + 1;
        const int n = static_cast<int>(b.send[2 * dim].size());

        // Receive lower ghost from lower neighbor (which sends its upper face).
        if (lo != MPI_PROC_NULL) {
            MPI_Irecv(b.recv[2 * dim].data(), n, MPI_DOUBLE, lo, tagHi, d.cart, &reqs[nreq++]);
        }
        // Receive upper ghost from upper neighbor (which sends its lower face).
        if (hi != MPI_PROC_NULL) {
            MPI_Irecv(b.recv[2 * dim + 1].data(), n, MPI_DOUBLE, hi, tagLo, d.cart, &reqs[nreq++]);
        }
        // Send lower face to lower neighbor.
        if (lo != MPI_PROC_NULL) {
            MPI_Isend(b.send[2 * dim].data(), n, MPI_DOUBLE, lo, tagLo, d.cart, &reqs[nreq++]);
        }
        // Send upper face to upper neighbor.
        if (hi != MPI_PROC_NULL) {
            MPI_Isend(b.send[2 * dim + 1].data(), n, MPI_DOUBLE, hi, tagHi, d.cart, &reqs[nreq++]);
        }
    }

    if (nreq > 0) {
        MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE);
    }

    // Unpack received ghosts and clamp global boundaries.
    // X direction
    {
        const int lo = d.neighbors[0];
        const int hi = d.neighbors[1];
        for (size_t z = 0; z < lz; ++z) {
            const size_t ghostLo = (z + 1) * d.sz + 1 * d.sy + 0;
            const size_t innerLo = ghostLo + 1;
            const size_t innerHi = (z + 1) * d.sz + 1 * d.sy + lx;
            const size_t ghostHi = innerHi + 1;
            if (lo == MPI_PROC_NULL) {
                for (size_t y = 0; y < ly; ++y) {
                    f[ghostLo + y * d.sy] = f[innerLo + y * d.sy];
                }
            } else {
                for (size_t y = 0; y < ly; ++y) {
                    const size_t k = z * ly + y;
                    f[ghostLo + y * d.sy] = b.recv[0][k];
                }
            }
            if (hi == MPI_PROC_NULL) {
                for (size_t y = 0; y < ly; ++y) {
                    f[ghostHi + y * d.sy] = f[innerHi + y * d.sy];
                }
            } else {
                for (size_t y = 0; y < ly; ++y) {
                    const size_t k = z * ly + y;
                    f[ghostHi + y * d.sy] = b.recv[1][k];
                }
            }
        }
    }
    // Y direction
    {
        const int lo = d.neighbors[2];
        const int hi = d.neighbors[3];
        for (size_t z = 0; z < lz; ++z) {
            const size_t ghostLo = (z + 1) * d.sz + 0 * d.sy + 1;
            const size_t innerLo = ghostLo + d.sy;
            const size_t innerHi = (z + 1) * d.sz + ly * d.sy + 1;
            const size_t ghostHi = innerHi + d.sy;
            if (lo == MPI_PROC_NULL) {
                for (size_t x = 0; x < lx; ++x) f[ghostLo + x] = f[innerLo + x];
            } else {
                for (size_t x = 0; x < lx; ++x) f[ghostLo + x] = b.recv[2][z * lx + x];
            }
            if (hi == MPI_PROC_NULL) {
                for (size_t x = 0; x < lx; ++x) f[ghostHi + x] = f[innerHi + x];
            } else {
                for (size_t x = 0; x < lx; ++x) f[ghostHi + x] = b.recv[3][z * lx + x];
            }
        }
    }
    // Z direction
    {
        const int lo = d.neighbors[4];
        const int hi = d.neighbors[5];
        const size_t planeLo = 0 * d.sz + 1 * d.sy + 1;
        const size_t innerLo = 1 * d.sz + 1 * d.sy + 1;
        const size_t innerHi = lz * d.sz + 1 * d.sy + 1;
        const size_t planeHi = (lz + 1) * d.sz + 1 * d.sy + 1;
        for (size_t y = 0; y < ly; ++y) {
            const size_t kbase = y * lx;
            const size_t rowoff = y * d.sy;
            if (lo == MPI_PROC_NULL) {
                for (size_t x = 0; x < lx; ++x)
                    f[planeLo + rowoff + x] = f[innerLo + rowoff + x];
            } else {
                for (size_t x = 0; x < lx; ++x)
                    f[planeLo + rowoff + x] = b.recv[4][kbase + x];
            }
            if (hi == MPI_PROC_NULL) {
                for (size_t x = 0; x < lx; ++x)
                    f[planeHi + rowoff + x] = f[innerHi + rowoff + x];
            } else {
                for (size_t x = 0; x < lx; ++x)
                    f[planeHi + rowoff + x] = b.recv[5][kbase + x];
            }
        }
    }
}

// Compute chemical potential on local interior
static void computeChemicalPotential(std::vector<double>& mu, const std::vector<double>& c,
                                     const LocalDomain& d,
                                     const double dx, const double dy, const double dz,
                                     const double gamma, const double e_AA, const double e_BB, const double e_AB) {
    const size_t lx = d.lx, ly = d.ly, lz = d.lz;
    const double invdx2 = 1.0 / (dx * dx);
    const double invdy2 = 1.0 / (dy * dy);
    const double invdz2 = 1.0 / (dz * dz);

    for (size_t z = 0; z < lz; ++z) {
        for (size_t y = 0; y < ly; ++y) {
            const size_t row = (z + 1) * d.sz + (y + 1) * d.sy + 1;
            for (size_t x = 0; x < lx; ++x) {
                const size_t p = row + x;
                const double cv = c[p];
                const double lap =
                    ((c[p - 1] + c[p + 1] - 2.0 * c[p]) * invdx2) +
                    ((c[p - d.sy] + c[p + d.sy] - 2.0 * c[p]) * invdy2) +
                    ((c[p - d.sz] + c[p + d.sz] - 2.0 * c[p]) * invdz2);

                mu[p] = 4.5 * ((cv + 1.0) * e_AA + (cv - 1.0) * e_BB - 2.0 * cv * e_AB)
                      + 3.0 * cv + cv * cv * cv
                      - gamma * lap;
            }
        }
    }
}

// Cahn-Hilliard update step on local interior
static void cahnHilliardUpdate(std::vector<double>& cnew, const std::vector<double>& cold,
                               const std::vector<double>& mu, const LocalDomain& d,
                               const double D, const double dt, const double dx, const double dy, const double dz) {
    const size_t lx = d.lx, ly = d.ly, lz = d.lz;
    const double invdx2 = 1.0 / (dx * dx);
    const double invdy2 = 1.0 / (dy * dy);
    const double invdz2 = 1.0 / (dz * dz);

    for (size_t z = 0; z < lz; ++z) {
        for (size_t y = 0; y < ly; ++y) {
            const size_t row = (z + 1) * d.sz + (y + 1) * d.sy + 1;
            for (size_t x = 0; x < lx; ++x) {
                const size_t p = row + x;
                const double lap =
                    ((mu[p - 1] + mu[p + 1] - 2.0 * mu[p]) * invdx2) +
                    ((mu[p - d.sy] + mu[p + d.sy] - 2.0 * mu[p]) * invdy2) +
                    ((mu[p - d.sz] + mu[p + d.sz] - 2.0 * mu[p]) * invdz2);
                cnew[p] = cold[p] + dt * D * lap;
            }
        }
    }
}

// Initialize concentration field on local interior
static void initializeConcentration(std::vector<double>& c, const LocalDomain& d) {
    const size_t vol = d.nx * d.ny * d.nz;

    for (size_t z = 0; z < d.lz; ++z) {
        for (size_t y = 0; y < d.ly; ++y) {
            const size_t row = (z + 1) * d.sz + (y + 1) * d.sy + 1;
            for (size_t x = 0; x < d.lx; ++x) {
                const size_t gx = d.x0 + x;
                const size_t gy = d.y0 + y;
                const size_t gz = d.z0 + z;
                const size_t linear_id = idx3(gx, gy, gz, d.nx, d.ny);
                const double pseudo = ((((linear_id + 1) * 1299709) % vol) / static_cast<double>(vol));
                c[row + x] = -1.0 + 2.0 * pseudo;
            }
        }
    }
}

static bool validateResult(const std::vector<double>& c, const LocalDomain& d) {
    const size_t lx = d.lx, ly = d.ly, lz = d.lz;
    bool localBad = false;
    double minVal = std::numeric_limits<double>::infinity();
    double maxVal = -std::numeric_limits<double>::infinity();

    for (size_t z = 0; z < lz; ++z) {
        for (size_t y = 0; y < ly; ++y) {
            const size_t row = (z + 1) * d.sz + (y + 1) * d.sy + 1;
            for (size_t x = 0; x < lx; ++x) {
                const double val = c[row + x];
                if (std::isnan(val) || std::isinf(val)) {
                    localBad = true;
                }
                minVal = std::min(minVal, val);
                maxVal = std::max(maxVal, val);
            }
        }
    }

    int localBadInt = localBad ? 1 : 0;
    int globalBad = 0;
    MPI_Allreduce(&localBadInt, &globalBad, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (globalBad) {
        if (d.rank == 0) printf("Validation failed: found NaN or Inf value\n");
        return false;
    }

    double globalMin = 0.0, globalMax = 0.0;
    MPI_Allreduce(&minVal, &globalMin, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&maxVal, &globalMax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    if (d.rank == 0) {
        printf("Concentration range: [%.6f, %.6f]\n", globalMin, globalMax);
        if (globalMax > 10.0 || globalMin < -10.0) {
            printf("Validation failed: values out of expected range\n");
        }
    }
    int localOk = (globalMax > 10.0 || globalMin < -10.0) ? 0 : 1;
    int globalOk = 0;
    MPI_Allreduce(&localOk, &globalOk, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    return globalOk != 0;
}

static void printGlobalResults(const std::vector<double>& local, const LocalDomain& d) {
    int meta[6];
    meta[0] = static_cast<int>(d.lx);
    meta[1] = static_cast<int>(d.ly);
    meta[2] = static_cast<int>(d.lz);
    meta[3] = static_cast<int>(d.x0);
    meta[4] = static_cast<int>(d.y0);
    meta[5] = static_cast<int>(d.z0);

    std::vector<int> allMeta;
    if (d.rank == 0) allMeta.resize(static_cast<size_t>(d.size) * 6);
    MPI_Gather(meta, 6, MPI_INT, d.rank == 0 ? allMeta.data() : nullptr, 6, MPI_INT, 0, MPI_COMM_WORLD);

    const size_t localN = d.lx * d.ly * d.lz;
    std::vector<double> packed(localN);
    size_t k = 0;
    for (size_t z = 0; z < d.lz; ++z) {
        for (size_t y = 0; y < d.ly; ++y) {
            const size_t row = (z + 1) * d.sz + (y + 1) * d.sy + 1;
            for (size_t x = 0; x < d.lx; ++x) packed[k++] = local[row + x];
        }
    }

    std::vector<int> counts, displs;
    if (d.rank == 0) {
        counts.resize(d.size);
        displs.resize(d.size);
        int offset = 0;
        for (int r = 0; r < d.size; ++r) {
            counts[r] = allMeta[6 * r + 0] * allMeta[6 * r + 1] * allMeta[6 * r + 2];
            displs[r] = offset;
            offset += counts[r];
        }
    }

    std::vector<double> gathered;
    if (d.rank == 0) gathered.resize(d.nx * d.ny * d.nz);
    MPI_Gatherv(packed.data(), static_cast<int>(localN), MPI_DOUBLE,
                d.rank == 0 ? gathered.data() : nullptr,
                d.rank == 0 ? counts.data() : nullptr,
                d.rank == 0 ? displs.data() : nullptr,
                MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (d.rank == 0) {
        std::vector<double> global(d.nx * d.ny * d.nz);
        for (int r = 0; r < d.size; ++r) {
            const size_t lx = static_cast<size_t>(allMeta[6 * r + 0]);
            const size_t ly = static_cast<size_t>(allMeta[6 * r + 1]);
            const size_t lz = static_cast<size_t>(allMeta[6 * r + 2]);
            const size_t x0 = static_cast<size_t>(allMeta[6 * r + 3]);
            const size_t y0 = static_cast<size_t>(allMeta[6 * r + 4]);
            const size_t z0 = static_cast<size_t>(allMeta[6 * r + 5]);
            size_t src = 0;
            for (size_t z = 0; z < lz; ++z) {
                for (size_t y = 0; y < ly; ++y) {
                    const size_t base = idx3(x0, y0 + y, z0 + z, d.nx, d.ny);
                    for (size_t x = 0; x < lx; ++x) {
                        global[base + x] = gathered[static_cast<size_t>(displs[r]) + src++];
                    }
                }
            }
        }
        print_results(global, "Concentration");
    }
}

static void printUsage(const char* progName) {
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

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int worldRank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &worldRank);

    size_t nx = 64;
    size_t ny = 0;
    size_t nz = 0;
    int iterations = 20;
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

    LocalDomain d = setupDomain(nx, ny, nz);

    if (d.rank == 0) {
        printf("Cahn-Hilliard Phase Separation Benchmark\n");
        printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
        printf("Time steps: %d\n", iterations);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // Physical parameters
    const double dx = 1.0;
    const double dy = 1.0;
    const double dz = 1.0;
    const double dt = 0.01;
    const double e_AA = -(2.0 / 9.0);
    const double e_BB = -(2.0 / 9.0);
    const double e_AB = (2.0 / 9.0);
    const double gamma = 0.5;
    const double D = 1.0;

    const size_t gridSize = nx * ny * nz;

    // Allocate local arrays with halo ghost layers
    std::vector<double> cold(d.total, 0.0);
    std::vector<double> cnew(d.total, 0.0);
    std::vector<double> mu(d.total, 0.0);
    HaloBuffers halo(d);

    // Initialize concentration field
    if (d.rank == 0) printf("Initializing concentration field...\n");
    initializeConcentration(cold, d);

    // Run simulation
    if (d.rank == 0) printf("Running Cahn-Hilliard simulation...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    for (int t = 0; t < iterations; ++t) {
        exchangeHalo(cold, d, halo);
        computeChemicalPotential(mu, cold, d, dx, dy, dz, gamma, e_AA, e_BB, e_AB);
        exchangeHalo(mu, d, halo);
        cahnHilliardUpdate(cnew, cold, mu, d, D, dt, dx, dy, dz);
        std::swap(cold, cnew);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();
    long localDuration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    long duration = 0;
    MPI_Reduce(&localDuration, &duration, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

    if (d.rank == 0) {
        printf("Computation time: %ld ms\n", duration);
        double cellUpdates = (double)gridSize * iterations;
        double mcups = cellUpdates / (duration / 1000.0) / 1e6;
        printf("Performance: %.3f MCellUpdates/s\n", mcups);
    }

    // Print results for external validation
    if (printResults) {
        printGlobalResults(cold, d);
    }

    // Validation
    if (validate) {
        if (d.rank == 0) printf("Validating result...\n");
        bool valid = validateResult(cold, d);
        if (d.rank == 0) {
            if (valid) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
            }
        }
        MPI_Finalize();
        return valid ? 0 : 1;
    }

    MPI_Finalize();
    return 0;
}
