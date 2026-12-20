#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>
#include <mpi.h>

#include "../common/results_output.hpp"

struct Grid {
    int py = 1, pz = 1;

    // Prefer full utilization, then minimize exchanged rows. Z faces
    // are contiguous, whereas Y faces require strided transfers.
    Grid(size_t ny, size_t nz, int ranks) {
        double best = std::numeric_limits<double>::infinity();
        for (int y = 1; y <= ranks && size_t(y) <= ny; ++y) {
            int z = std::min<size_t>(nz, ranks / y);
            double cost = (z - 1) * double(ny) + 1.25 * (y - 1) * nz;
            if (y * z > py * pz || (y * z == py * pz && cost < best)) {
                py = y;
                pz = z;
                best = cost;
            }
        }
    }
};

struct Block {
    size_t y0, z0, h, d;

    Block(Grid grid, int rank, size_t ny, size_t nz) {
        int y = rank % grid.py, z = rank / grid.py;
        y0 = ny * y / grid.py;
        z0 = nz * z / grid.pz;
        h = ny * (y + 1) / grid.py - y0;
        d = nz * (z + 1) / grid.pz - z0;
    }
};

// One ghost row on each Y side and one ghost plane on each Z side.
// The seven-point stencil never accesses the corners of these halos.
struct Halo {
    MPI_Request requests[8];
    int count = 0;

    Halo(double* data, size_t nx, Block b, Grid grid, int rank) {
        const size_t plane = nx * (b.h + 2);
        double* first = data + plane + nx;
        auto face = [&](int peer, double* send, double* recv, int n, MPI_Datatype type) {
            MPI_Recv_init(recv, n, type, peer, 0, MPI_COMM_WORLD, &requests[count++]);
            MPI_Send_init(send, n, type, peer, 0, MPI_COMM_WORLD, &requests[count++]);
        };
        if (grid.py > 1) {
            MPI_Datatype rows;
            MPI_Type_create_hvector(b.d, nx, plane * sizeof(double), MPI_DOUBLE, &rows);
            MPI_Type_commit(&rows);
            if (b.y0) face(rank - 1, first, first - nx, 1, rows);
            if (rank % grid.py + 1 < grid.py)
                face(rank + 1, first + (b.h - 1) * nx, first + b.h * nx, 1, rows);
            MPI_Type_free(&rows);
        }
        if (b.z0) face(rank - grid.py, first, first - plane, nx * b.h, MPI_DOUBLE);
        if (rank / grid.py + 1 < grid.pz)
            face(rank + grid.py, first + (b.d - 1) * plane, first + b.d * plane, nx * b.h, MPI_DOUBLE);
    }

    ~Halo() {
        for (int i = 0; i < count; ++i) MPI_Request_free(&requests[i]);
    }
};

// All spacings and the diffusion coefficient are one. Once mu is
// complete the update only needs the old concentration at its own cell.
template<bool potential>
inline void stencilRow(const double* __restrict__ src, double* __restrict__ dst,
                       size_t nx, size_t ym, size_t yp, size_t zm, size_t zp) {
    const double *south = src - ym, *north = src + yp;
    const double *below = src - zm, *above = src + zp;
    auto cell = [&](size_t x, size_t xm, size_t xp) {
        const double v = src[x];
        const double lap = (src[xp] + src[xm] - 2.0 * v)
                         + (north[x] + south[x] - 2.0 * v)
                         + (above[x] + below[x] - 2.0 * v);
        if constexpr (potential) {
            constexpr double e_AA = -2.0 / 9.0, e_BB = -2.0 / 9.0, e_AB = 2.0 / 9.0;
            dst[x] = 4.5 * ((v + 1.0) * e_AA + (v - 1.0) * e_BB - 2.0 * v * e_AB)
                   + 3.0 * v + v * v * v - 0.5 * lap;
        } else {
            dst[x] += 0.01 * lap;
        }
    };
    cell(0, 0, nx > 1);
    for (size_t x = 1; x < nx - 1; ++x) cell(x, x - 1, x + 1);
    if (nx > 1) cell(nx - 1, nx - 2, nx - 1);
}

template<bool potential>
void sweep(const double* src, double* dst, Halo& halo, Block b, size_t nx, size_t ny, size_t nz) {
    const size_t plane = (b.h + 2) * nx;
    auto rows = [&](size_t z, size_t begin, size_t end) {
        const size_t zm = b.z0 + z == 1 ? 0 : plane;
        const size_t zp = b.z0 + z == nz ? 0 : plane;
        for (size_t y = begin; y < end; ++y) {
            const size_t i = z * plane + y * nx;
            stencilRow<potential>(src + i, dst + i, nx, b.y0 + y == 1 ? 0 : nx,
                                  b.y0 + y == ny ? 0 : nx, zm, zp);
        }
    };

    // Only defer faces that actually need data from another rank.
    const size_t y1 = 1 + (b.y0 != 0), z1 = 1 + (b.z0 != 0);
    const size_t y2 = std::max(y1, b.h + (b.y0 + b.h == ny));
    const size_t z2 = std::max(z1, b.d + (b.z0 + b.d == nz));
    if (halo.count) MPI_Startall(halo.count, halo.requests);
    for (size_t z = z1; z < z2; ++z) rows(z, y1, y2);
    if (!halo.count) return;
    MPI_Waitall(halo.count, halo.requests, MPI_STATUSES_IGNORE);
    for (size_t z = 1; z < z1; ++z) rows(z, 1, b.h + 1);
    if (y1 != 1 || y2 != b.h + 1) {
        for (size_t z = z1; z < z2; ++z) {
            rows(z, 1, y1);
            rows(z, y2, b.h + 1);
        }
    }
    for (size_t z = z2; z <= b.d; ++z) rows(z, 1, b.h + 1);
}

// Transfer only owned rows, placing them in global order for the
// order-sensitive Kahan sum, samples and hash used by print_results.
void report(const double* first, Grid grid, int rank, size_t nx, size_t ny, size_t nz) {
    Block b(grid, rank, ny, nz);
    if (rank != 0) {
        MPI_Datatype owned;
        MPI_Type_create_hvector(b.d, b.h * nx, (b.h + 2) * nx * sizeof(double), MPI_DOUBLE, &owned);
        MPI_Type_commit(&owned);
        MPI_Send(first, 1, owned, 0, 1, MPI_COMM_WORLD);
        MPI_Type_free(&owned);
        return;
    }
    std::vector<double> global(nx * ny * nz);
    for (size_t z = 0; z < b.d; ++z)
        std::copy_n(first + z * (b.h + 2) * nx, b.h * nx, global.data() + z * ny * nx);
    for (int peer = 1; peer < grid.py * grid.pz; ++peer) {
        Block other(grid, peer, ny, nz);
        MPI_Datatype target;
        MPI_Type_create_hvector(other.d, other.h * nx, ny * nx * sizeof(double), MPI_DOUBLE, &target);
        MPI_Type_commit(&target);
        MPI_Recv(global.data() + (other.z0 * ny + other.y0) * nx, 1, target,
                 peer, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Type_free(&target);
    }
    print_results(global, "Concentration");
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

int run(int argc, char** argv, int rank, int ranks) {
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
            if (rank == 0) printUsage(argv[0]);
            return 0;
        } else {
            if (rank == 0) printf("Unknown option: %s\n", argv[i]);
            if (rank == 0) printUsage(argv[0]);
            return 1;
        }
    }
    
    if (ny == 0) ny = nx;
    if (nz == 0) nz = nx;
    
    const Grid grid(ny, nz, ranks);
    const bool active = rank < grid.py * grid.pz;
    const Block b(grid, active ? rank : 0, ny, nz);
    const size_t volume = nx * ny * nz;
    const size_t plane = (b.h + 2) * nx;
    if (!nx || nx > INT_MAX || ny > INT_MAX || nz > INT_MAX ||
        nx * ((ny + grid.py - 1) / grid.py) > INT_MAX) {
        if (rank == 0) fprintf(stderr, "Invalid grid size or MPI face count too large\n");
        return 1;
    }
    if (rank == 0) {
        printf("Cahn-Hilliard Phase Separation Benchmark\n");
        printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
        printf("Time steps: %d\n", iterations);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing concentration field...\n");
    }

    std::vector<double> c(active ? (b.d + 2) * plane : 0), mu(c.size());
    if (active) {
        for (size_t z = 0; z < b.d; ++z) {
            double* local = c.data() + (z + 1) * plane + nx;
            const size_t offset = ((b.z0 + z) * ny + b.y0) * nx;
            for (size_t i = 0; i < nx * b.h; ++i) {
                const double pseudo = ((offset + i + 1) * 1299709 % volume) / double(volume);
                local[i] = -1.0 + 2.0 * pseudo;
            }
        }
    }

    if (rank == 0) printf("Running Cahn-Hilliard simulation...\n");
    double elapsed = 0;
    if (active) {
        Halo concentration(c.data(), nx, b, grid, rank);
        Halo potential(mu.data(), nx, b, grid, rank);
        MPI_Barrier(MPI_COMM_WORLD);
        const double start = MPI_Wtime();
        for (int t = 0; t < iterations; ++t) {
            sweep<true>(c.data(), mu.data(), concentration, b, nx, ny, nz);
            sweep<false>(mu.data(), c.data(), potential, b, nx, ny, nz);
        }
        elapsed = MPI_Wtime() - start;
    } else {
        MPI_Barrier(MPI_COMM_WORLD);
    }
    double duration;
    MPI_Reduce(&elapsed, &duration, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        printf("Computation time: %ld ms\n", long(duration * 1000));
        printf("Performance: %.3f MCellUpdates/s\n", double(volume) * iterations / duration / 1e6);
    }

    if (printResults && active) report(c.data() + plane + nx, grid, rank, nx, ny, nz);
    if (validate) {
        if (rank == 0) printf("Validating result...\n");
        // Reduce -min, max and a nonfinite flag in one collective.
        double local[3] = {-INFINITY, -INFINITY, 0};
        for (size_t z = 1; active && z <= b.d; ++z) {
            const double* values = c.data() + z * plane + nx;
            for (size_t i = 0; i < nx * b.h; ++i) {
                const double v = values[i];
                local[0] = std::max(local[0], -v);
                local[1] = std::max(local[1], v);
                if (!std::isfinite(v)) local[2] = 1;
            }
        }
        double stats[3];
        MPI_Allreduce(local, stats, 3, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        const bool valid = !stats[2] && stats[0] <= 10 && stats[1] <= 10;
        if (rank == 0) {
            if (stats[2]) {
                printf("Validation failed: found NaN or Inf value\n");
            } else {
                printf("Concentration range: [%.6f, %.6f]\n", -stats[0], stats[1]);
                if (!valid) printf("Validation failed: values out of expected range\n");
            }
            printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
        }
        return valid ? 0 : 1;
    }
    return 0;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, ranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    const int status = run(argc, argv, rank, ranks);
    MPI_Finalize();
    return status;
}
