#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#define OMPI_SKIP_MPICXX 1
#define MPICH_SKIP_MPICXX 1
#include <mpi.h>

#include "../common/results_output.hpp"

struct Block {
    size_t y0, z0, rows, planes;
};

struct Grid {
    size_t nx, ny, nz;
    int py = 1, pz = 1;

    // Keep X contiguous for SIMD. Minimize total internal face area among
    // factorizations using the largest possible number of nonempty blocks.
    Grid(size_t x, size_t y, size_t z, int ranks) : nx(x), ny(y), nz(z) {
        double best = std::numeric_limits<double>::infinity();
        for (int a = 1; a <= ranks && size_t(a) <= ny; ++a) {
            int b = std::min(nz, size_t(ranks / a));
            // Prefer contiguous Z faces over strided Y faces on ties.
            double cost = 1.1 * (a - 1) * nz + double(b - 1) * ny;
            if (a * b > py * pz || (a * b == py * pz && cost < best)) {
                py = a;
                pz = b;
                best = cost;
            }
        }
    }

    Block block(int rank) const {
        size_t y = rank / pz, z = rank % pz;
        return {y * (ny / py) + std::min(y, ny % py),
                z * (nz / pz) + std::min(z, nz % pz),
                ny / py + (y < ny % py), nz / pz + (z < nz % pz)};
    }
};

// The two stages share these receive buffers. Only face neighbors enter
// the seven-point Laplacian, so there is no edge or corner traffic.
struct Halo {
    size_t nx, rows, planes, stride;
    enum Side { LowerY, UpperY, LowerZ, UpperZ };
    int neighbor[4];
    std::vector<double> face[4];
    MPI_Datatype yFace = MPI_DATATYPE_NULL;

    Halo(const Grid& g, Block b, int rank)
        : nx(g.nx), rows(b.rows), planes(b.planes), stride(nx * rows),
          neighbor{b.y0 ? rank - g.pz : MPI_PROC_NULL,
                   b.y0 + rows < g.ny ? rank + g.pz : MPI_PROC_NULL,
                   b.z0 ? rank - 1 : MPI_PROC_NULL,
                   b.z0 + planes < g.nz ? rank + 1 : MPI_PROC_NULL} {
        if (!planes) return;
        for (int i = 0; i < 4; ++i)
            if (neighbor[i] != MPI_PROC_NULL)
                face[i].resize(i < 2 ? planes * nx : stride);
        if (g.py > 1) {
            MPI_Type_vector(planes, nx, stride, MPI_DOUBLE, &yFace);
            MPI_Type_commit(&yFace);
        }
    }

    ~Halo() {
        if (yFace != MPI_DATATYPE_NULL) MPI_Type_free(&yFace);
    }

    template<bool potential>
    void stage(const double* src, double* dst) {
        MPI_Request requests[8];
        int n = 0;
        for (int i = 0; i < 4; ++i)
            if (!face[i].empty())
                MPI_Irecv(face[i].data(), face[i].size(), MPI_DOUBLE, neighbor[i],
                          0, MPI_COMM_WORLD, &requests[n++]);
        const size_t offset[] = {0, stride - nx, 0, (planes - 1) * stride};
        for (int i = 0; i < 4; ++i)
            if (!face[i].empty())
                MPI_Isend(src + offset[i], i < 2 ? 1 : stride,
                          i < 2 ? yFace : MPI_DOUBLE, neighbor[i], 0,
                          MPI_COMM_WORLD, &requests[n++]);

        // Physical boundaries clamp to the current row. Defer only rows
        // needing remote values, including blocks just one row/plane wide.
        const size_t y0 = !face[LowerY].empty(), z0 = !face[LowerZ].empty();
        const size_t y1 = rows - !face[UpperY].empty();
        const size_t z1 = planes - !face[UpperZ].empty();
        auto row = [&](size_t y, size_t z) {
            size_t pos = z * stride + y * nx;
            const double* r = src + pos;
            const double* ym = y ? r - nx : (y0 ? face[LowerY].data() + z * nx : r);
            const double* yp = y + 1 < rows ? r + nx : (y1 < rows ? face[UpperY].data() + z * nx : r);
            const double* zm = z ? r - stride : (z0 ? face[LowerZ].data() + y * nx : r);
            const double* zp = z + 1 < planes ? r + stride : (z1 < planes ? face[UpperZ].data() + y * nx : r);
            updateRow<potential>(nx, r, ym, yp, zm, zp, dst + pos);
        };
        for (size_t z = z0; z < z1; ++z)
            for (size_t y = y0; y < y1; ++y)
                row(y, z);

        if (!n) return;
        MPI_Waitall(n, requests, MPI_STATUSES_IGNORE);
        for (size_t z = 0; z < planes; ++z) {
            if (z < z0 || z >= z1) {
                for (size_t y = 0; y < rows; ++y) row(y, z);
            } else {
                if (y0) row(0, z);
                if (y1 < rows && y1 >= y0) row(y1, z);
            }
        }
    }

    template<bool potential>
    static void updateRow(size_t n, const double* r, const double* ym, const double* yp,
                          const double* zm, const double* zp, double* __restrict__ out) {
        constexpr double e_AA = -2.0 / 9.0, e_BB = -2.0 / 9.0, e_AB = 2.0 / 9.0;
        constexpr double gamma = 0.5, dt = 0.01, D = 1.0;
        auto cell = [&](size_t x, size_t xm, size_t xp) {
            double v = r[x];
            // All three grid spacings are one.
            double lap = (r[xp] + r[xm] - 2.0 * v)
                       + (yp[x] + ym[x] - 2.0 * v)
                       + (zp[x] + zm[x] - 2.0 * v);
            if constexpr (potential)
                out[x] = 4.5 * ((v + 1.0) * e_AA + (v - 1.0) * e_BB - 2.0 * v * e_AB)
                       + 3.0 * v + v * v * v - gamma * lap;
            else
                out[x] += dt * D * lap;
        };
        cell(0, 0, n > 1);
        for (size_t x = 1; x + 1 < n; ++x) cell(x, x - 1, x + 1);
        if (n > 1) cell(n - 1, n - 2, n - 1);
    }
};

// Preserve the original linear order for Kahan summation and the byte hash.
void report(const Grid& g, int rank, const std::vector<double>& c) {
    if (g.py * g.pz == 1) {
        print_results(c, "Concentration");
        return;
    }
    if (rank != 0) {
        // Count planes instead of cells so the local volume can exceed INT_MAX.
        Block b = g.block(rank);
        MPI_Datatype plane;
        MPI_Type_contiguous(b.rows * g.nx, MPI_DOUBLE, &plane);
        MPI_Type_commit(&plane);
        MPI_Send(c.data(), b.planes, plane, 0, 1, MPI_COMM_WORLD);
        MPI_Type_free(&plane);
        return;
    }
    std::vector<double> global(g.nx * g.ny * g.nz);
    for (int i = 0; i < g.py * g.pz; ++i) {
        Block b = g.block(i);
        double* start = global.data() + (b.z0 * g.ny + b.y0) * g.nx;
        if (i == 0) {
            for (size_t z = 0; z < b.planes; ++z)
                std::copy_n(c.data() + z * b.rows * g.nx, b.rows * g.nx,
                            start + z * g.ny * g.nx);
        } else {
            MPI_Datatype block;
            MPI_Type_create_hvector(b.planes, b.rows * g.nx, g.ny * g.nx * sizeof(double),
                                    MPI_DOUBLE, &block);
            MPI_Type_commit(&block);
            MPI_Recv(start, 1, block, i, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Type_free(&block);
        }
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

    if (nx == 0) {
        if (rank == 0) printf("Grid dimensions must be positive\n");
        return 1;
    }
    const Grid grid(nx, ny, nz, ranks);
    const size_t volume = nx * ny * nz;
    if (rank == 0) {
        printf("Cahn-Hilliard Phase Separation Benchmark\n");
        printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
        printf("Time steps: %d\n", iterations);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing concentration field...\n");
    }

    // Surplus ranks on very small grids still participate in collectives.
    const bool active = rank < grid.py * grid.pz;
    const Block b = active ? grid.block(rank) : Block{};
    std::vector<double> c(nx * b.rows * b.planes);
    std::vector<double> mu(c.size());
    for (size_t z = 0; z < b.planes; ++z) {
        size_t base = ((z + b.z0) * ny + b.y0) * nx;
        for (size_t i = 0; i < nx * b.rows; ++i) {
            double pseudo = ((base + i + 1) * 1299709 % volume) / double(volume);
            c[z * b.rows * nx + i] = -1.0 + 2.0 * pseudo;
        }
    }

    Halo halo(grid, b, rank);
    if (rank == 0) printf("Running Cahn-Hilliard simulation...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    if (active) {
        for (int t = 0; t < iterations; ++t) {
            halo.stage<true>(c.data(), mu.data());
            // Only mu is read at neighboring cells, so c can update in place.
            halo.stage<false>(mu.data(), c.data());
        }
    }
    double elapsed = MPI_Wtime() - start, duration = 0;
    MPI_Reduce(&elapsed, &duration, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        printf("Computation time: %ld ms\n", long(duration * 1000));
        printf("Performance: %.3f MCellUpdates/s\n", double(volume) * iterations / duration / 1e6);
    }
    if (printResults && active) report(grid, rank, c);
    if (!validate) return 0;

    if (rank == 0) printf("Validating result...\n");
    double local[] = {-std::numeric_limits<double>::infinity(),
                      -std::numeric_limits<double>::infinity(), 0.0};
    for (double v : c) {
        local[0] = std::max(local[0], -v);
        local[1] = std::max(local[1], v);
        if (!std::isfinite(v)) local[2] = 1.0;
    }
    double stats[3];
    MPI_Allreduce(local, stats, 3, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    bool valid = !stats[2] && stats[0] <= 10.0 && stats[1] <= 10.0;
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

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, ranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    int status = run(argc, argv, rank, ranks);
    MPI_Finalize();
    return status;
}
