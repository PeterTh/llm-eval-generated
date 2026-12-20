#include <algorithm>
#include <cmath>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include <mpi.h>

#include "../common/results_output.hpp"

using Real = double;

struct Layout {
    int py = 1, pz = 1;

    Layout(size_t ny, size_t nz, int ranks) {
        // Minimize total interface area, favoring contiguous Z faces.
        double best = std::numeric_limits<double>::infinity();
        for (int y = 1; y <= ranks && size_t(y) <= ny; ++y) {
            int z = std::min(size_t(ranks / y), nz);
            if (y * z < py * pz) continue;
            double cost = 1.5 * (y - 1) * nz + double(z - 1) * ny;
            if (y * z > py * pz || cost < best) {
                py = y;
                pz = z;
                best = cost;
            }
        }
    }
};

// Divide interior indices evenly. Each end holds either a physical
// boundary or one ghost layer from the adjacent rank.
struct Axis {
    size_t offset, size;
    int lower, upper;

    Axis(size_t n, int parts, int rank, int stride) {
        size_t pos = (rank / stride) % parts;
        size_t interior = n > 2 ? n - 2 : 0;
        size_t base = interior / parts, extra = interior % parts;
        offset = pos * base + std::min(pos, extra);
        size = std::min(n, base + (pos < extra) + 2);
        lower = pos == 0 ? MPI_PROC_NULL : rank - stride;
        upper = pos + 1 == size_t(parts) ? MPI_PROC_NULL : rank + stride;
    }

    size_t first() const { return lower != MPI_PROC_NULL; }
    size_t end() const { return size - (upper != MPI_PROC_NULL); }
};

struct Block {
    Axis y, z;
    Block(size_t ny, size_t nz, Layout layout, int rank)
        : y(ny, layout.py, rank, layout.pz), z(nz, layout.pz, rank, 1) {}
};

void update(const Real* __restrict__ in, Real* __restrict__ out,
            size_t nx, size_t plane, size_t y0, size_t y1, size_t z0, size_t z1) {
    for (size_t z = z0; z < z1; ++z) {
        for (size_t y = y0; y < y1; ++y) {
            size_t row = z * plane + y * nx;
            for (size_t i = row + 1; i < row + nx - 1; ++i) {
                out[i] = (in[i] + in[i-1] + in[i+1] + in[i-nx] + in[i+nx]
                          + in[i-plane] + in[i+plane]) / 7.0;
            }
        }
    }
}

void iterate(Real* in, Real* out, size_t nx, const Block& b,
             MPI_Datatype yFace, MPI_Datatype zFace) {
    const size_t plane = b.y.size * nx;
    const size_t yEnd = b.y.size - 1, zEnd = b.z.size - 1;
    MPI_Request requests[8];
    int count = 0;
    auto exchange = [&](int peer, size_t ghost, size_t edge, MPI_Datatype type) {
        if (peer == MPI_PROC_NULL) return;
        MPI_Irecv(in + ghost, 1, type, peer, 0, MPI_COMM_WORLD, &requests[count++]);
        MPI_Isend(in + edge, 1, type, peer, 0, MPI_COMM_WORLD, &requests[count++]);
    };
    // Omit corners. The seven-point stencil never reads diagonal neighbors.
    exchange(b.z.lower, nx, plane + nx, zFace);
    exchange(b.z.upper, zEnd * plane + nx, (zEnd - 1) * plane + nx, zFace);
    exchange(b.y.lower, plane, plane + nx, yFace);
    exchange(b.y.upper, plane + yEnd * nx, plane + (yEnd - 1) * nx, yFace);

    // Compute independent rows while messages are in flight. Clamp the
    // ranges so a one-row or one-plane block updates each cell just once.
    size_t y0 = 1 + b.y.first(), y1 = std::max(y0, b.y.end() - 1);
    size_t z0 = 1 + b.z.first(), z1 = std::max(z0, b.z.end() - 1);
    update(in, out, nx, plane, y0, y1, z0, z1);
    MPI_Waitall(count, requests, MPI_STATUSES_IGNORE);
    update(in, out, nx, plane, 1, yEnd, 1, z0);
    update(in, out, nx, plane, 1, yEnd, z1, zEnd);
    if (y0 > 1) update(in, out, nx, plane, 1, y0, z0, z1);
    if (y1 < yEnd) update(in, out, nx, plane, y1, yEnd, z0, z1);
}

// Only -r needs global row order for the Kahan sum and bytewise hash.
void report(const std::vector<Real>& grid, size_t nx, size_t ny, size_t nz,
            Layout layout, int rank) {
    int active = layout.py * layout.pz;
    if (active == 1) {
        print_results(grid, "Grid");
        return;
    }
    auto region = [&](const Block& b, bool global) {
        int sizes[] = {int(global ? nz : b.z.size), int(global ? ny : b.y.size), int(nx)};
        int counts[] = {int(b.z.end() - b.z.first()), int(b.y.end() - b.y.first()), int(nx)};
        int starts[] = {int(b.z.first() + (global ? b.z.offset : 0)),
                        int(b.y.first() + (global ? b.y.offset : 0)), 0};
        MPI_Datatype type;
        MPI_Type_create_subarray(3, sizes, counts, starts, MPI_ORDER_C, MPI_DOUBLE, &type);
        MPI_Type_commit(&type);
        return type;
    };
    if (rank != 0) {
        MPI_Datatype type = region(Block(ny, nz, layout, rank), false);
        MPI_Send(grid.data(), 1, type, 0, 1, MPI_COMM_WORLD);
        MPI_Type_free(&type);
        return;
    }

    std::vector<Real> global(nx * ny * nz);
    Block root(ny, nz, layout, 0);
    for (size_t z = 0; z < root.z.end(); ++z)
        std::copy_n(grid.data() + z * root.y.size * nx, root.y.end() * nx,
                    global.data() + z * ny * nx);
    for (int src = 1; src < active; ++src) {
        MPI_Datatype type = region(Block(ny, nz, layout, src), true);
        MPI_Recv(global.data(), 1, type, src, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Type_free(&type);
    }
    print_results(global, "Grid");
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

    if (nx == 0 || nx > INT_MAX || ny > INT_MAX || nz > INT_MAX ||
        nx > std::vector<Real>().max_size() / ny / nz) {
        if (rank == 0) printf("Invalid grid dimensions\n");
        return 1;
    }
    if (rank == 0) {
        printf("3D Stencil Benchmark\n");
        printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
        printf("Iterations: %d\n", iterations);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing grid...\n");
    }

    bool hasInterior = nx > 2 && ny > 2 && nz > 2;
    Layout layout(hasInterior ? ny - 2 : 1, hasInterior ? nz - 2 : 1, ranks);
    bool active = rank < layout.py * layout.pz;
    Block b(ny, nz, layout, rank);
    size_t plane = nx * b.y.size;
    std::vector<Real> grid(active ? plane * b.z.size : 0);
    MPI_Datatype yFace = MPI_DATATYPE_NULL, zFace = MPI_DATATYPE_NULL;
    if (active) {
        // Initialize halos directly from global indices, avoiding an initial exchange.
        for (size_t z = 0; z < b.z.size; ++z) {
            size_t start = ((z + b.z.offset) * ny + b.y.offset) * nx;
            for (size_t i = 0; i < plane; ++i)
                grid[z * plane + i] = (start + i) % 19;
        }
        if (layout.pz > 1) {
            // Describe the plane as rows so the element count need not fit in an int.
            MPI_Type_vector(b.y.size - 2, nx, nx, MPI_DOUBLE, &zFace);
            MPI_Type_commit(&zFace);
        }
        if (layout.py > 1) {
            MPI_Type_create_hvector(b.z.size - 2, nx, plane * sizeof(Real), MPI_DOUBLE, &yFace);
            MPI_Type_commit(&yFace);
        }
    }
    // Both buffers retain the fixed physical boundaries for all iterations.
    std::vector<Real> next = grid;
    if (rank == 0) printf("Running stencil computation...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    if (active && hasInterior) {
        for (int iter = 0; iter < iterations; ++iter) {
            if (iter == 0 || layout.py * layout.pz == 1)
                update(grid.data(), next.data(), nx, plane, 1, b.y.size - 1, 1, b.z.size - 1);
            else
                iterate(grid.data(), next.data(), nx, b, yFace, zFace);
            grid.swap(next);
        }
    }
    double elapsed = MPI_Wtime() - start, duration = 0;
    MPI_Reduce(&elapsed, &duration, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (zFace != MPI_DATATYPE_NULL) MPI_Type_free(&zFace);
    if (yFace != MPI_DATATYPE_NULL) MPI_Type_free(&yFace);
    if (rank == 0) {
        double updates = hasInterior ? double(nx - 2) * (ny - 2) * (nz - 2) * iterations : 0;
        printf("Computation time: %ld ms\n", static_cast<long>(duration * 1000));
        printf("Performance: %.3f MCellUpdates/s\n", duration > 0 ? updates / duration / 1e6 : 0);
    }
    if (printResults && active) {
        std::vector<Real>().swap(next);
        report(grid, nx, ny, nz, layout, rank);
    }
    if (validate) {
        // Negate the minimum so a single collective combines all checks.
        double stats[] = {-INFINITY, -INFINITY, 0};
        if (active) {
            for (size_t z = b.z.first(); z < b.z.end(); ++z) {
                for (size_t i = z * plane + b.y.first() * nx; i < z * plane + b.y.end() * nx; ++i) {
                    stats[0] = std::max(stats[0], -grid[i]);
                    stats[1] = std::max(stats[1], grid[i]);
                    if (!std::isfinite(grid[i])) stats[2] = 1;
                }
            }
        }
        MPI_Allreduce(MPI_IN_PLACE, stats, 3, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        bool valid = !stats[2] && stats[0] <= 1e6 && stats[1] <= 1e6;
        if (rank == 0) {
            printf("Validating result...\n");
            if (stats[2]) {
                printf("Validation failed: found NaN or Inf value\n");
            } else {
                printf("Value range: [%.6f, %.6f]\n", -stats[0], stats[1]);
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
    int status = run(argc, argv, rank, ranks);
    MPI_Finalize();
    return status;
}
