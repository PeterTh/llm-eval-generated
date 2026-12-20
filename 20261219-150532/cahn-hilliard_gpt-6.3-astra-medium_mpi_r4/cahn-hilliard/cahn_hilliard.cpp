#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include <mpi.h>
#include "../common/results_output.hpp"

struct Partition {
    size_t start, count;

    Partition(size_t n, int parts, int coordinate) {
        const size_t base = n / parts, extra = n % parts;
        start = coordinate * base + std::min<size_t>(coordinate, extra);
        count = base + (static_cast<size_t>(coordinate) < extra);
    }
};

struct ProcessGrid {
    int py = 1, pz = 1;

    ProcessGrid(size_t ny, size_t nz, int ranks) {
        // Maximize active ranks, then minimize cut area. Prefer contiguous
        // Z faces when two layouts have the same communication volume.
        double best = std::numeric_limits<double>::infinity();
        for (int y = 1; y <= ranks && size_t(y) <= ny; ++y) {
            const int z = std::min<size_t>(nz, ranks / y);
            const double area = double(y - 1) * nz + double(z - 1) * ny;
            if (y * z > py * pz || (y * z == py * pz && area < best)) {
                py = y;
                pz = z;
                best = area;
            }
        }
    }
};

struct Domain {
    size_t nx;
    Partition y, z;
    size_t stride, offset;
    int lowerY, upperY, lowerZ, upperZ;
    MPI_Datatype yFace = MPI_DATATYPE_NULL;

    Domain(size_t nx, size_t ny, size_t nz, ProcessGrid grid, int rank)
        : nx(nx), y(ny, grid.py, rank % grid.py), z(nz, grid.pz, rank / grid.py),
          stride(nx * (y.count + 2)), offset(stride + nx),
          lowerY(y.start ? rank - 1 : MPI_PROC_NULL),
          upperY(y.start + y.count < ny ? rank + 1 : MPI_PROC_NULL),
          lowerZ(z.start ? rank - grid.py : MPI_PROC_NULL),
          upperZ(z.start + z.count < nz ? rank + grid.py : MPI_PROC_NULL) {
        if (grid.py > 1) {
            MPI_Type_create_hvector(z.count, nx, stride * sizeof(double), MPI_DOUBLE, &yFace);
            MPI_Type_commit(&yFace);
        }
    }

    ~Domain() {
        if (yFace != MPI_DATATYPE_NULL) MPI_Type_free(&yFace);
    }

    // Only the six axial neighbors enter the stencil, so no corners
    // need to be exchanged. Physical boundaries clamp to the center.
    template<bool chemical>
    void sweep(double* __restrict__ src, double* __restrict__ dst, MPI_Comm comm) const {
        MPI_Request requests[8];
        int n = 0;
        auto exchange = [&](int peer, double* face, double* ghost, int count, MPI_Datatype type) {
            if (peer == MPI_PROC_NULL) return;
            MPI_Irecv(ghost, count, type, peer, 0, comm, &requests[n++]);
            MPI_Isend(face, count, type, peer, 0, comm, &requests[n++]);
        };
        double* lastZ = src + (z.count - 1) * stride;
        double* lastY = src + (y.count - 1) * nx;
        exchange(lowerZ, src, src - stride, nx * y.count, MPI_DOUBLE);
        exchange(upperZ, lastZ, lastZ + stride, nx * y.count, MPI_DOUBLE);
        exchange(lowerY, src, src - nx, 1, yFace);
        exchange(upperY, lastY, lastY + nx, 1, yFace);

        auto rows = [&](size_t k, size_t begin, size_t end) {
            const size_t zm = (k || lowerZ != MPI_PROC_NULL) ? stride : 0;
            const size_t zp = (k + 1 < z.count || upperZ != MPI_PROC_NULL) ? stride : 0;
            for (size_t j = begin; j < end; ++j) {
                const size_t ym = (j || lowerY != MPI_PROC_NULL) ? nx : 0;
                const size_t yp = (j + 1 < y.count || upperY != MPI_PROC_NULL) ? nx : 0;
                const size_t base = k * stride + j * nx;
                const double* row = src + base;
                double* out = dst + base;
                auto cell = [&](size_t x, size_t xm, size_t xp) {
                    const double v = row[x];
                    const double xx = row[xp] + row[xm] - 2.0 * v;
                    const double yy = (row + yp)[x] + (row - ym)[x] - 2.0 * v;
                    const double zz = (row + zp)[x] + (row - zm)[x] - 2.0 * v;
                    const double lap = xx + yy + zz; // unit grid spacing
                    if constexpr (chemical) {
                        constexpr double eAA = -2.0 / 9.0, eBB = eAA, eAB = 2.0 / 9.0;
                        out[x] = 4.5 * ((v + 1.0) * eAA + (v - 1.0) * eBB - 2.0 * v * eAB)
                               + 3.0 * v + v * v * v - 0.5 * lap;
                    } else {
                        // Only the center concentration is needed after mu is complete.
                        out[x] += 0.01 * lap;
                    }
                };
                cell(0, 0, nx > 1);
                for (size_t x = 1; x < nx - 1; ++x) cell(x, x - 1, x + 1);
                if (nx > 1) cell(nx - 1, nx - 2, nx - 1);
            }
        };

        const size_t y0 = lowerY != MPI_PROC_NULL, z0 = lowerZ != MPI_PROC_NULL;
        const size_t y1 = std::max(y0, y.count - (upperY != MPI_PROC_NULL));
        const size_t z1 = std::max(z0, z.count - (upperZ != MPI_PROC_NULL));
        for (size_t k = z0; k < z1; ++k) rows(k, y0, y1);
        if (!n) return;
        MPI_Waitall(n, requests, MPI_STATUSES_IGNORE);
        for (size_t k = 0; k < z0; ++k) rows(k, 0, y.count);
        for (size_t k = z0; k < z1; ++k) {
            rows(k, 0, y0);
            rows(k, y1, y.count);
        }
        for (size_t k = z1; k < z.count; ++k) rows(k, 0, y.count);
    }
};

// The Kahan sum and byte hash depend on global traversal order. Receive
// each block directly into its final position only for external validation.
void report(const Domain& d, const double* c, size_t ny, size_t nz,
            ProcessGrid grid, int rank, MPI_Comm comm) {
    if (rank != 0) {
        MPI_Datatype block;
        MPI_Type_create_hvector(d.z.count, d.nx * d.y.count, d.stride * sizeof(double), MPI_DOUBLE, &block);
        MPI_Type_commit(&block);
        MPI_Send(c, 1, block, 0, 1, comm);
        MPI_Type_free(&block);
        return;
    }
    std::vector<double> global(d.nx * ny * nz);
    for (size_t k = 0; k < d.z.count; ++k)
        std::copy_n(c + k * d.stride, d.nx * d.y.count, global.data() + k * ny * d.nx);
    for (int peer = 1; peer < grid.py * grid.pz; ++peer) {
        Partition y(ny, grid.py, peer % grid.py), z(nz, grid.pz, peer / grid.py);
        MPI_Datatype block;
        MPI_Type_create_hvector(z.count, d.nx * y.count, ny * d.nx * sizeof(double), MPI_DOUBLE, &block);
        MPI_Type_commit(&block);
        MPI_Recv(global.data() + (z.start * ny + y.start) * d.nx, 1, block, peer, 1, comm, MPI_STATUS_IGNORE);
        MPI_Type_free(&block);
    }
    print_results(global, "Concentration");
}

bool validateResult(const Domain& d, const double* c, int rank, MPI_Comm comm) {
    // Negate the minimum to combine both extrema and the error flag in one reduction.
    double local[3] = {-c[0], c[0], 0.0}, global[3];
    for (size_t k = 0; k < d.z.count; ++k) {
        for (size_t i = 0; i < d.nx * d.y.count; ++i) {
            const double v = c[k * d.stride + i];
            local[0] = std::max(local[0], -v);
            local[1] = std::max(local[1], v);
            if (!std::isfinite(v)) local[2] = 1.0;
        }
    }
    MPI_Allreduce(local, global, 3, MPI_DOUBLE, MPI_MAX, comm);
    if (global[2]) {
        if (!rank) printf("Validation failed: found NaN or Inf value\n");
        return false;
    }
    if (!rank) printf("Concentration range: [%.6f, %.6f]\n", -global[0], global[1]);
    if (global[0] > 10.0 || global[1] > 10.0) {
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
    
    if (!nx) {
        if (!rank) fprintf(stderr, "Grid dimensions must be positive\n");
        return 1;
    }
    const ProcessGrid grid(ny, nz, ranks);
    MPI_Comm comm;
    MPI_Comm_split(MPI_COMM_WORLD, rank < grid.py * grid.pz ? 0 : MPI_UNDEFINED, rank, &comm);
    if (comm == MPI_COMM_NULL) return 0;

    if (!rank) {
        printf("Cahn-Hilliard Phase Separation Benchmark\n");
        printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
        printf("Time steps: %d\n", iterations);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing concentration field...\n");
    }
    const Domain d(nx, ny, nz, grid, rank);
    const size_t volume = nx * ny * nz;
    std::vector<double> concentration((d.z.count + 2) * d.stride);
    std::vector<double> potential(concentration.size());
    double* c = concentration.data() + d.offset;
    double* mu = potential.data() + d.offset;
    for (size_t k = 0; k < d.z.count; ++k) {
        const size_t start = ((d.z.start + k) * ny + d.y.start) * nx;
        for (size_t i = 0; i < d.y.count * nx; ++i) {
            const double pseudo = ((start + i + 1) * 1299709 % volume) / double(volume);
            c[k * d.stride + i] = -1.0 + 2.0 * pseudo;
        }
    }

    if (!rank) printf("Running Cahn-Hilliard simulation...\n");
    MPI_Barrier(comm);
    const double start = MPI_Wtime();
    for (int t = 0; t < iterations; ++t) {
        d.sweep<true>(c, mu, comm);
        d.sweep<false>(mu, c, comm);
    }
    const double elapsed = MPI_Wtime() - start;
    double duration;
    MPI_Reduce(&elapsed, &duration, 1, MPI_DOUBLE, MPI_MAX, 0, comm);
    if (!rank) {
        printf("Computation time: %ld ms\n", static_cast<long>(duration * 1000));
        printf("Performance: %.3f MCellUpdates/s\n", double(volume) * iterations / duration / 1e6);
    }
    if (printResults) report(d, c, ny, nz, grid, rank, comm);
    bool valid = true;
    if (validate) {
        if (!rank) printf("Validating result...\n");
        valid = validateResult(d, c, rank, comm);
        if (!rank) printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
    }
    MPI_Comm_free(&comm);
    return valid ? 0 : 1;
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
