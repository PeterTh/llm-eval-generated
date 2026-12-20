#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#define OMPI_SKIP_MPICXX 1
#include <mpi.h>

#include "../common/results_output.hpp"

struct Block {
    size_t y0, z0, ny, nz;
};

struct Grid {
    size_t nx, ny, nz;
    int py = 1, pz = 1;
    MPI_Comm comm = MPI_COMM_WORLD;

    // Maximize occupied ranks, then minimize the total area of internal faces.
    void partition(int ranks) {
        size_t best = std::numeric_limits<size_t>::max();
        for (int y = 1; y <= ranks && size_t(y) <= ny; ++y) {
            int z = std::min<size_t>(nz, ranks / y);
            size_t area = (y - 1) * nz + (z - 1) * ny;
            if (y * z > py * pz || (y * z == py * pz && area < best)) {
                py = y;
                pz = z;
                best = area;
            }
        }
    }

    Block block(int rank) const {
        size_t y = rank % py, z = rank / py;
        return {y * (ny / py) + std::min(y, ny % py),
                z * (nz / pz) + std::min(z, nz % pz),
                ny / py + (y < ny % py), nz / pz + (z < nz % pz)};
    }
};

// A stack of contiguous rows separated by a plane stride in doubles.
MPI_Datatype planes(int count, int width, size_t stride, MPI_Datatype element = MPI_DOUBLE) {
    MPI_Datatype type;
    MPI_Type_create_hvector(count, width, stride * sizeof(double), element, &type);
    MPI_Type_commit(&type);
    return type;
}

struct Domain {
    size_t nx, ny, nz, stride;
    MPI_Comm comm;
    struct Face {
        int peer;
        size_t send, recv;
        MPI_Datatype type;
    };
    Face faces[4];
    MPI_Datatype yFace, zFace;

    Domain(const Grid& g, Block b, int rank)
        : nx(g.nx), ny(b.ny), nz(b.nz), stride(nx * (ny + 2)), comm(g.comm),
          yFace(planes(nz, nx, stride)), zFace(planes(ny, nx, nx)) {
        faces[0] = {b.y0 ? rank - 1 : MPI_PROC_NULL, stride + nx, stride, yFace};
        faces[1] = {b.y0 + ny < g.ny ? rank + 1 : MPI_PROC_NULL,
                    stride + ny * nx, stride + (ny + 1) * nx, yFace};
        faces[2] = {b.z0 ? rank - g.py : MPI_PROC_NULL, stride + nx, nx, zFace};
        faces[3] = {b.z0 + nz < g.nz ? rank + g.py : MPI_PROC_NULL,
                    nz * stride + nx, (nz + 1) * stride + nx, zFace};
    }

    ~Domain() {
        MPI_Type_free(&yFace);
        MPI_Type_free(&zFace);
    }

    // Both stencils have unit spacing. Clamp only at physical boundaries.
    template<bool potential>
    void row(const double* __restrict__ src, double* __restrict__ dst,
             size_t y, size_t z) const {
        size_t i = z * stride + y * nx;
        const double* c = src + i;
        double* out = dst + i;
        const double* ym = y == 1 && faces[0].peer == MPI_PROC_NULL ? c : c - nx;
        const double* yp = y == ny && faces[1].peer == MPI_PROC_NULL ? c : c + nx;
        const double* zm = z == 1 && faces[2].peer == MPI_PROC_NULL ? c : c - stride;
        const double* zp = z == nz && faces[3].peer == MPI_PROC_NULL ? c : c + stride;
        auto update = [=](size_t x, size_t xm, size_t xp) {
            double v = c[x];
            double lap = (c[xp] + c[xm] - 2.0 * v)
                       + (yp[x] + ym[x] - 2.0 * v)
                       + (zp[x] + zm[x] - 2.0 * v);
            if constexpr (potential) {
                constexpr double e_AA = -2.0 / 9.0, e_BB = -2.0 / 9.0, e_AB = 2.0 / 9.0;
                constexpr double gamma = 0.5;
                out[x] = 4.5 * ((v + 1.0) * e_AA + (v - 1.0) * e_BB - 2.0 * v * e_AB)
                       + 3.0 * v + v * v * v - gamma * lap;
            } else {
                constexpr double dt = 0.01, D = 1.0;
                out[x] += dt * D * lap;
            }
        };
        update(0, 0, nx > 1);
        for (size_t x = 1; x < nx - 1; ++x) update(x, x - 1, x + 1);
        if (nx > 1) update(nx - 1, nx - 2, nx - 1);
    }

    template<bool potential>
    void sweep(double* src, double* dst) const {
        MPI_Request requests[8];
        int n = 0;
        for (const auto& f : faces) {
            if (f.peer == MPI_PROC_NULL) continue;
            MPI_Irecv(src + f.recv, 1, f.type, f.peer, 0, comm, &requests[n++]);
            MPI_Isend(src + f.send, 1, f.type, f.peer, 0, comm, &requests[n++]);
        }

        for (size_t z = 2; z < nz; ++z)
            for (size_t y = 2; y < ny; ++y)
                row<potential>(src, dst, y, z);

        if (n) MPI_Waitall(n, requests, MPI_STATUSES_IGNORE);
        // Visit each boundary row once, even for one-cell-wide blocks.
        for (size_t z = 1; z <= nz; ++z) {
            row<potential>(src, dst, 1, z);
            if (z == 1 || z == nz)
                for (size_t y = 2; y < ny; ++y) row<potential>(src, dst, y, z);
            if (ny > 1) row<potential>(src, dst, ny, z);
        }
    }
};

// Place each block directly in global order for the ordered sum and hash.
void output(const Grid& g, const Domain& d, const double* c, int rank) {
    MPI_Datatype local = planes(d.nz, 1, d.stride, d.zFace);
    MPI_Request send;
    MPI_Isend(c + d.stride + d.nx, 1, local, 0, 1, g.comm, &send);
    if (rank == 0) {
        std::vector<double> global(g.nx * g.ny * g.nz);
        for (int r = 0; r < g.py * g.pz; ++r) {
            Block b = g.block(r);
            MPI_Datatype plane = planes(b.ny, g.nx, g.nx);
            MPI_Datatype region = planes(b.nz, 1, g.nx * g.ny, plane);
            MPI_Type_free(&plane);
            MPI_Recv(global.data() + (b.z0 * g.ny + b.y0) * g.nx, 1, region,
                     r, 1, g.comm, MPI_STATUS_IGNORE);
            MPI_Type_free(&region);
        }
        print_results(global, "Concentration");
    }
    MPI_Wait(&send, MPI_STATUS_IGNORE);
    MPI_Type_free(&local);
}

bool validateResult(const Domain& d, const double* c, int rank) {
    double bounds[] = {std::numeric_limits<double>::lowest(),
                       std::numeric_limits<double>::lowest(), 0.0};
    for (size_t z = 1; z <= d.nz; ++z) {
        const double* plane = c + z * d.stride + d.nx;
        for (size_t i = 0; i < d.nx * d.ny; ++i) {
            bounds[0] = std::max(bounds[0], -plane[i]);
            bounds[1] = std::max(bounds[1], plane[i]);
            if (!std::isfinite(plane[i])) bounds[2] = 1.0;
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, bounds, 3, MPI_DOUBLE, MPI_MAX, d.comm);
    if (bounds[2]) {
        if (!rank) printf("Validation failed: found NaN or Inf value\n");
        return false;
    }
    if (!rank) printf("Concentration range: [%.6f, %.6f]\n", -bounds[0], bounds[1]);
    if (bounds[0] > 10.0 || bounds[1] > 10.0) {
        if (!rank) printf("Validation failed: values out of expected range\n");
        return false;
    }
    return true;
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

    if (!nx || nx > INT_MAX || ny > INT_MAX || nz > INT_MAX ||
        nx * ny > std::numeric_limits<size_t>::max() / nz / sizeof(double)) {
        if (!rank) fprintf(stderr, "Invalid grid size\n");
        return 1;
    }
    Grid grid{nx, ny, nz};
    grid.partition(ranks);
    const int active = grid.py * grid.pz;
    MPI_Comm& comm = grid.comm;
    if (active < ranks) {
        MPI_Comm_split(MPI_COMM_WORLD, rank < active ? 0 : MPI_UNDEFINED, rank, &comm);
        if (rank >= active) return 0;
    }
    if (!rank) {
        printf("Cahn-Hilliard Phase Separation Benchmark\n");
        printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
        printf("Time steps: %d\n", iterations);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing concentration field...\n");
    }

    Block b = grid.block(rank);
    Domain d(grid, b, rank);
    std::vector<double> c((d.nz + 2) * d.stride), mu(c.size());
    size_t volume = nx * ny * nz;
    for (size_t z = 0; z < b.nz; ++z) {
        size_t start = ((b.z0 + z) * ny + b.y0) * nx;
        double* plane = c.data() + (z + 1) * d.stride + nx;
        for (size_t i = 0; i < b.ny * nx; ++i) {
            double pseudo = ((start + i + 1) * 1299709 % volume) / static_cast<double>(volume);
            plane[i] = -1.0 + 2.0 * pseudo;
        }
    }

    if (!rank) printf("Running Cahn-Hilliard simulation...\n");
    MPI_Barrier(comm);
    double start = MPI_Wtime();
    for (int t = 0; t < iterations; ++t) {
        d.sweep<true>(c.data(), mu.data());
        // Once mu is complete, the update reads only its own old concentration.
        d.sweep<false>(mu.data(), c.data());
    }
    double elapsed = MPI_Wtime() - start, duration;
    MPI_Reduce(&elapsed, &duration, 1, MPI_DOUBLE, MPI_MAX, 0, comm);
    if (!rank) {
        printf("Computation time: %ld ms\n", static_cast<long>(duration * 1000));
        printf("Performance: %.3f MCellUpdates/s\n", double(volume) * iterations / duration / 1e6);
    }
    if (printResults) output(grid, d, c.data(), rank);
    bool valid = true;
    if (validate) {
        if (!rank) printf("Validating result...\n");
        valid = validateResult(d, c.data(), rank);
        if (!rank) printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
    }
    if (active < ranks) MPI_Comm_free(&comm);
    return valid ? 0 : 1;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, ranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    int status = run(argc, argv, rank, ranks);
    MPI_Finalize();
    return status;
}
