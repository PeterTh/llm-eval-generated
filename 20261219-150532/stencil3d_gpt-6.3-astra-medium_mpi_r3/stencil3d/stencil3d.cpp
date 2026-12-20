#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#define OMPI_SKIP_MPICXX 1
#include <mpi.h>

#include "../common/results_output.hpp"

using Real = double;

size_t interior(size_t n) {
    return n > 2 ? n - 2 : 0;
}

// Divide the interior evenly. Physical boundaries serve as the outermost
// halos and belong to the first and last partitions for reporting.
struct Axis {
    size_t start, length;  // global offset and local extent including halos
    size_t first, count;   // owned interval in local coordinates

    Axis(size_t n, int parts, int coord) {
        const size_t base = interior(n) / parts;
        const size_t extra = interior(n) % parts;
        start = coord * base + std::min<size_t>(coord, extra);
        length = parts == 1 ? n : base + (size_t(coord) < extra) + 2;
        first = coord != 0;
        count = length - first - (coord + 1 < parts);
    }
};

struct Layout {
    size_t nx, ny, nz;
    int py = 1, pz = 1;

    // Keep x contiguous for SIMD. Among factorizations using the most
    // ranks, minimize the total area of internal y and z faces.
    void partition(int ranks) {
        size_t best = std::numeric_limits<size_t>::max();
        for (int y = 1; y <= ranks && size_t(y) <= std::max<size_t>(1, interior(ny)); ++y) {
            const int z = std::min<size_t>(ranks / y, std::max<size_t>(1, interior(nz)));
            const size_t area = (y - 1) * nz + (z - 1) * ny;
            if (y * z > py * pz || (y * z == py * pz && area < best)) {
                py = y;
                pz = z;
                best = area;
            }
        }
    }

    Axis rows(int rank) const { return Axis(ny, py, rank % py); }
    Axis planes(int rank) const { return Axis(nz, pz, rank / py); }
};

void update(const Real* __restrict__ in, Real* __restrict__ out,
            size_t nx, size_t stride, size_t z0, size_t z1, size_t y0, size_t y1) {
    for (size_t z = z0; z < z1; ++z) {
        for (size_t y = y0; y < y1; ++y) {
            const size_t row = z * stride + y * nx;
            for (size_t i = row + 1; i < row + nx - 1; ++i) {
                out[i] = (in[i] + in[i-1] + in[i+1] + in[i-nx] + in[i+nx]
                          + in[i-stride] + in[i+stride]) / 7.0;
            }
        }
    }
}

MPI_Datatype vectorType(size_t count, size_t width, size_t stride) {
    MPI_Datatype type;
    MPI_Type_vector(count, width, stride, MPI_DOUBLE, &type);
    MPI_Type_commit(&type);
    return type;
}

void compute(const Layout& layout, int rank, int iterations,
             std::vector<Real>& grid, std::vector<Real>& next) {
    const size_t nx = layout.nx;
    const size_t ny = layout.rows(rank).length;
    const size_t nz = layout.planes(rank).length;
    if (nx < 3 || ny < 3 || nz < 3 || iterations <= 0) return;

    const size_t stride = nx * ny;
    const bool front = rank % layout.py != 0, back = rank % layout.py + 1 < layout.py;
    const bool lower = rank >= layout.py, upper = rank + layout.py < layout.py * layout.pz;
    MPI_Datatype rowFace = MPI_DATATYPE_NULL;
    if (layout.py > 1) rowFace = vectorType(nz - 2, nx, stride);

    // All initial halos are known. Produce outgoing faces first so their
    // transfer can overlap the rest of the sweep. Corners need no exchange.
    for (int step = 0; step < iterations; ++step) {
        auto sweep = [&](size_t z0, size_t z1, size_t y0, size_t y1) {
            update(grid.data(), next.data(), nx, stride, z0, z1, y0, y1);
        };
        if (step + 1 == iterations || layout.py * layout.pz == 1) {
            sweep(1, nz - 1, 1, ny - 1);
            grid.swap(next);
            continue;
        }

        size_t z0 = 1, z1 = nz - 1, y0 = 1, y1 = ny - 1;
        if (lower) { sweep(z0, z0 + 1, y0, y1); ++z0; }
        if (upper && z0 < z1) { sweep(z1 - 1, z1, y0, y1); --z1; }
        if (front) { sweep(z0, z1, y0, y0 + 1); ++y0; }
        if (back && y0 < y1) { sweep(z0, z1, y1 - 1, y1); --y1; }

        MPI_Request requests[8];
        int n = 0;
        auto exchange = [&](int peer, size_t send, size_t recv, int count, MPI_Datatype type) {
            MPI_Irecv(next.data() + recv, count, type, peer, 0, MPI_COMM_WORLD, &requests[n++]);
            MPI_Isend(next.data() + send, count, type, peer, 0, MPI_COMM_WORLD, &requests[n++]);
        };
        const size_t face = (ny - 2) * nx;
        if (lower) exchange(rank - layout.py, stride + nx, nx, face, MPI_DOUBLE);
        if (upper) exchange(rank + layout.py, (nz-2)*stride + nx, (nz-1)*stride + nx, face, MPI_DOUBLE);
        if (front) exchange(rank - 1, stride + nx, stride, 1, rowFace);
        if (back) exchange(rank + 1, stride + (ny-2)*nx, stride + (ny-1)*nx, 1, rowFace);

        sweep(z0, z1, y0, y1);
        MPI_Waitall(n, requests, MPI_STATUSES_IGNORE);
        grid.swap(next);
    }
    if (rowFace != MPI_DATATYPE_NULL) MPI_Type_free(&rowFace);
}

// Only -r needs the complete grid, in the original order for Kahan sum and hash.
void report(const Layout& layout, int rank, const std::vector<Real>& grid) {
    const size_t nx = layout.nx;
    const int active = layout.py * layout.pz;
    if (active == 1) {
        print_results(grid, "Grid");
        return;
    }
    const Axis y = layout.rows(rank), z = layout.planes(rank);
    const Real* data = grid.data() + (z.first * y.length + y.first) * nx;
    if (rank != 0) {
        auto block = vectorType(z.count, y.count * nx, y.length * nx);
        MPI_Send(data, 1, block, 0, 1, MPI_COMM_WORLD);
        MPI_Type_free(&block);
        return;
    }

    std::vector<Real> result(nx * layout.ny * layout.nz);
    for (size_t k = 0; k < z.count; ++k)
        std::copy_n(data + k * y.length * nx, y.count * nx, result.data() + k * layout.ny * nx);
    for (int peer = 1; peer < active; ++peer) {
        const Axis rows = layout.rows(peer), planes = layout.planes(peer);
        const size_t offset = ((planes.start + planes.first) * layout.ny + rows.start + rows.first) * nx;
        auto block = vectorType(planes.count, rows.count * nx, layout.ny * nx);
        MPI_Recv(result.data() + offset, 1, block, peer, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Type_free(&block);
    }
    print_results(result, "Grid");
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

int run(int argc, char** argv, int rank, int ranks) {
    size_t nx = 128;
    size_t ny = 0;  // Will be set to nx if not specified
    size_t nz = 0;  // Will be set to nx if not specified
    int iterations = 10;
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
        if (rank == 0) fprintf(stderr, "Grid dimensions must be positive\n");
        return 1;
    }

    if (rank == 0) {
        printf("3D Stencil Benchmark\n");
        printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
        printf("Iterations: %d\n", iterations);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing grid...\n");
    }

    Layout layout{nx, ny, nz};
    layout.partition(ranks);
    const bool active = rank < layout.py * layout.pz;
    const Axis y = layout.rows(active ? rank : 0), z = layout.planes(active ? rank : 0);
    std::vector<Real> grid(active ? nx * y.length * z.length : 0);
    if (active) {
        for (size_t k = 0; k < z.length; ++k) {
            const size_t offset = ((k + z.start) * ny + y.start) * nx;
            for (size_t i = 0; i < nx * y.length; ++i)
                grid[k * nx * y.length + i] = (offset + i) % 19;
        }
    }
    // Both buffers retain the fixed physical boundaries for every sweep.
    std::vector<Real> next = grid;

    if (rank == 0) printf("Running stencil computation...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    if (active) compute(layout, rank, iterations, grid, next);
    const double localTime = MPI_Wtime() - start;
    double elapsed;
    MPI_Reduce(&localTime, &elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        const double updates = double(interior(nx)) * interior(ny) * interior(nz) * iterations;
        printf("Computation time: %ld ms\n", static_cast<long>(elapsed * 1000));
        printf("Performance: %.3f MCellUpdates/s\n", elapsed > 0 ? updates / elapsed / 1e6 : 0);
    }

    if (printResults && active) {
        std::vector<Real>().swap(next);
        report(layout, rank, grid);
    }

    if (validate) {
        if (rank == 0) printf("Validating result...\n");
        // Negate the maximum to combine both extrema and the finite check
        // in one reduction. Exclude stale halos after the last sweep.
        const Real inf = std::numeric_limits<Real>::infinity();
        Real local[] = {inf, inf, 0};
        if (active) {
            for (size_t k = z.first; k < z.first + z.count; ++k) {
                const Real* data = grid.data() + (k * y.length + y.first) * nx;
                for (size_t i = 0; i < nx * y.count; ++i) {
                    local[0] = std::min(local[0], data[i]);
                    local[1] = std::min(local[1], -data[i]);
                    if (!std::isfinite(data[i])) local[2] = -1;
                }
            }
        }
        Real global[3];
        MPI_Allreduce(local, global, 3, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
        const bool valid = global[2] == 0 && global[0] >= -1e6 && global[1] >= -1e6;
        if (rank == 0) {
            if (global[2] != 0) {
                printf("Validation failed: found NaN or Inf value\n");
            } else {
                printf("Value range: [%.6f, %.6f]\n", global[0], -global[1]);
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
