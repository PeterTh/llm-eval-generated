#include <algorithm>
#include <mpi.h>
#include <limits>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../common/results_output.hpp"

using Real = double;

// Partition interior rows and planes. Each local axis includes one extra
// cell on either side, holding either a fixed boundary or a neighbor's halo.
struct Axis {
    size_t offset, length;
    int lower, upper;

    size_t begin() const { return lower == MPI_PROC_NULL ? 0 : 1; }
    size_t end() const { return length - (upper != MPI_PROC_NULL); }
};

Axis partition(size_t n, int parts, int rank, int stride) {
    if (parts == 1) return {0, n, MPI_PROC_NULL, MPI_PROC_NULL};
    const size_t coord = (rank / stride) % parts;
    const size_t width = (n - 2) / parts, extra = (n - 2) % parts;
    return {coord * width + std::min(coord, extra), width + (coord < extra) + 2,
            coord == 0 ? MPI_PROC_NULL : rank - stride,
            coord + 1 == size_t(parts) ? MPI_PROC_NULL : rank + stride};
}

struct Layout {
    int py = 1, pz = 1;

    Layout(size_t ny, size_t nz, int ranks) {
        // Maximize active ranks, then minimize exchanged rows. Favor contiguous
        // Z faces over strided Y faces when communication volumes are similar.
        double best = std::numeric_limits<double>::infinity();
        for (int y = 1; y <= ranks && size_t(y) <= (ny > 2 ? ny - 2 : 1); ++y) {
            const int z = std::min<size_t>(ranks / y, nz > 2 ? nz - 2 : 1);
            const double cost = 1.25 * (y - 1) * nz + double(z - 1) * ny;
            if (y * z > py * pz || (y * z == py * pz && cost < best)) {
                py = y;
                pz = z;
                best = cost;
            }
        }
    }

    Axis rows(size_t ny, int rank) const { return partition(ny, py, rank, 1); }
    Axis planes(size_t nz, int rank) const { return partition(nz, pz, rank, py); }
};

void update(const Real* __restrict input, Real* __restrict output,
            size_t nx, size_t plane, size_t y0, size_t y1, size_t z0, size_t z1) {
    for (size_t z = z0; z < z1; ++z) {
        for (size_t y = y0; y < y1; ++y) {
            const size_t row = z * plane + y * nx;
            for (size_t x = 1; x < nx - 1; ++x) {
                const size_t i = row + x;
                output[i] = (input[i] + input[i-1] + input[i+1] + input[i-nx]
                             + input[i+nx] + input[i-plane] + input[i+plane]) / 7.0;
            }
        }
    }
}

void compute(std::vector<Real>& grid, std::vector<Real>& next, size_t nx,
             Axis y, Axis z, int iterations) {
    const size_t plane = nx * y.length;
    const size_t ye = y.length - 1, ze = z.length - 1;
    MPI_Datatype rowFace, planeFace;
    MPI_Type_create_hvector(ze - 1, nx, plane * sizeof(Real), MPI_DOUBLE, &rowFace);
    MPI_Type_commit(&rowFace);
    MPI_Type_contiguous(ye - 1, MPI_DOUBLE, &planeFace);
    MPI_Type_commit(&planeFace);

    for (int iter = 0; iter < iterations; ++iter) {
        Real* in = grid.data();
        Real* out = next.data();
        // Initialization already populated the first iteration's halos.
        MPI_Request requests[8];
        int count = 0;
        auto exchange = [&](int peer, size_t recv, size_t send, int n, MPI_Datatype type) {
            if (peer == MPI_PROC_NULL) return;
            MPI_Irecv(in + recv, n, type, peer, 0, MPI_COMM_WORLD, &requests[count++]);
            MPI_Isend(in + send, n, type, peer, 0, MPI_COMM_WORLD, &requests[count++]);
        };
        if (iter > 0) {
            exchange(z.lower, nx, plane + nx, nx, planeFace);
            exchange(z.upper, ze * plane + nx, (ze - 1) * plane + nx, nx, planeFace);
            exchange(y.lower, plane, plane + nx, 1, rowFace);
            exchange(y.upper, plane + ye * nx, plane + (ye - 1) * nx, 1, rowFace);
        }
        if (count == 0) {
            update(in, out, nx, plane, 1, ye, 1, ze);
        } else {
            // Exclude only the faces that need incoming data. Clamp the ranges
            // so that a one-cell-wide partition is updated exactly once.
            const size_t y0 = 1 + (y.lower != MPI_PROC_NULL);
            const size_t y1 = std::max(y0, ye - (y.upper != MPI_PROC_NULL));
            const size_t z0 = 1 + (z.lower != MPI_PROC_NULL);
            const size_t z1 = std::max(z0, ze - (z.upper != MPI_PROC_NULL));
            update(in, out, nx, plane, y0, y1, z0, z1);
            MPI_Waitall(count, requests, MPI_STATUSES_IGNORE);
            update(in, out, nx, plane, 1, ye, 1, z0);
            update(in, out, nx, plane, 1, ye, z1, ze);
            update(in, out, nx, plane, 1, y0, z0, z1);
            update(in, out, nx, plane, y1, ye, z0, z1);
        }
        grid.swap(next);
    }
    MPI_Type_free(&rowFace);
    MPI_Type_free(&planeFace);
}

// Describe the owned rectangle (including physical boundaries, excluding
// halos) in either the local buffer or the global result buffer.
MPI_Datatype blockType(size_t nx, size_t ny, size_t nz, Axis y, Axis z, bool global) {
    const int sizes[] = {int(nz), int(ny), int(nx)};
    const int counts[] = {int(z.end() - z.begin()), int(y.end() - y.begin()), int(nx)};
    const int starts[] = {int(z.begin() + (global ? z.offset : 0)),
                          int(y.begin() + (global ? y.offset : 0)), 0};
    MPI_Datatype type;
    MPI_Type_create_subarray(3, sizes, counts, starts, MPI_ORDER_C, MPI_DOUBLE, &type);
    MPI_Type_commit(&type);
    return type;
}

void report(const std::vector<Real>& grid, size_t nx, size_t ny, size_t nz,
            Layout layout, int rank) {
    const int active = layout.py * layout.pz;
    if (active == 1) {
        print_results(grid, "Grid");
        return;
    }
    const Axis y = layout.rows(ny, rank), z = layout.planes(nz, rank);
    if (rank != 0) {
        MPI_Datatype type = blockType(nx, y.length, z.length, y, z, false);
        MPI_Send(grid.data(), 1, type, 0, 1, MPI_COMM_WORLD);
        MPI_Type_free(&type);
        return;
    }
    std::vector<Real> result(nx * ny * nz);
    for (size_t k = 0; k < z.end(); ++k)
        std::copy_n(grid.data() + k * y.length * nx, y.end() * nx, result.data() + k * ny * nx);
    for (int r = 1; r < active; ++r) {
        MPI_Datatype type = blockType(nx, ny, nz, layout.rows(ny, r), layout.planes(nz, r), true);
        MPI_Recv(result.data(), 1, type, r, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Type_free(&type);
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
    
    if (nx == 0 || nx > INT_MAX || ny > INT_MAX || nz > INT_MAX) {
        if (rank == 0) fprintf(stderr, "Grid dimensions must be positive integers.\n");
        return 1;
    }
    if (rank == 0) {
        printf("3D Stencil Benchmark\n");
        printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
        printf("Iterations: %d\n", iterations);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing grid...\n");
    }

    const Layout layout(ny, nz, ranks);
    const bool active = rank < layout.py * layout.pz;
    const Axis y = layout.rows(ny, rank), z = layout.planes(nz, rank);
    std::vector<Real> grid(active ? nx * y.length * z.length : 0);
    if (active) {
        for (size_t k = 0; k < z.length; ++k) {
            const size_t start = ((z.offset + k) * ny + y.offset) * nx;
            for (size_t i = 0; i < nx * y.length; ++i)
                grid[k * nx * y.length + i] = (start + i) % 19;
        }
    }
    // Both buffers retain their fixed physical boundaries across swaps.
    std::vector<Real> next = grid;
    if (rank == 0) printf("Running stencil computation...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    const bool interior = nx > 2 && ny > 2 && nz > 2;
    if (active && interior && iterations > 0)
        compute(grid, next, nx, y, z, iterations);
    const double elapsed = MPI_Wtime() - start;
    double seconds;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        const double updates = interior ? double(nx-2) * (ny-2) * (nz-2) * iterations : 0;
        printf("Computation time: %ld ms\n", long(seconds * 1000));
        printf("Performance: %.3f MCellUpdates/s\n", seconds > 0 ? updates / seconds / 1e6 : 0);
    }
    if (printResults && active) report(grid, nx, ny, nz, layout, rank);
    if (validate) {
        if (rank == 0) printf("Validating result...\n");
        Real local[3] = {-std::numeric_limits<Real>::infinity(),
                         -std::numeric_limits<Real>::infinity(), 0};
        if (active) {
            for (size_t k = z.begin(); k < z.end(); ++k) {
                const Real* plane = grid.data() + k * nx * y.length;
                for (size_t i = y.begin() * nx; i < y.end() * nx; ++i) {
                    local[0] = std::max(local[0], -plane[i]);
                    local[1] = std::max(local[1], plane[i]);
                    if (!std::isfinite(plane[i])) local[2] = 1;
                }
            }
        }
        Real global[3];
        MPI_Allreduce(local, global, 3, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        const bool valid = !global[2] && global[0] <= 1e6 && global[1] <= 1e6;
        if (rank == 0) {
            if (global[2]) printf("Validation failed: found NaN or Inf value\n");
            else {
                printf("Value range: [%.6f, %.6f]\n", -global[0], global[1]);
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
