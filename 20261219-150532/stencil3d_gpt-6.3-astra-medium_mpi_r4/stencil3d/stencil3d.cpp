#include <algorithm>
#include <cmath>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#include <mpi.h>
#include "../common/results_output.hpp"

using Real = double;

struct Block {
    size_t start, count;
};

Block partition(size_t n, int parts, int index) {
    const size_t base = n / parts, extra = n % parts;
    const size_t i = index;
    return {i * base + std::min(i, extra), base + (i < extra)};
}

// Minimize the area of internal faces, preferring contiguous Z transfers
// when two layouts have similar costs. Keep X contiguous for SIMD.
struct Layout {
    int py, pz;
};

Layout chooseLayout(int ranks, size_t ny, size_t nz) {
    Layout best{1, 1};
    double cost = std::numeric_limits<double>::infinity();
    for (int py = 1; py <= ranks && size_t(py) <= ny; ++py) {
        const int pz = std::min<size_t>(ranks / py, nz);
        const double area = 1.2 * (py - 1) * nz + double(pz - 1) * ny;
        if (py * pz > best.py * best.pz ||
            (py * pz == best.py * best.pz && area < cost)) {
            best = {py, pz};
            cost = area;
        }
    }
    return best;
}

// Half-open bounds exclude physical boundaries and any outstanding halos.
void update(const Real* __restrict__ in, Real* __restrict__ out,
            size_t nx, size_t pitch, size_t y0, size_t y1, size_t z0, size_t z1) {
    // Limit the working set of three adjacent planes for large grids.
    const size_t rows = std::max<size_t>(1, 32768 / nx);
    for (size_t first = y0; first < y1; first += rows) {
        const size_t last = std::min(first + rows, y1);
        for (size_t z = z0; z < z1; ++z) {
            for (size_t y = first; y < last; ++y) {
                const size_t offset = z * pitch + y * nx;
                const Real* row = in + offset;
                Real* dest = out + offset;
                for (size_t x = 1; x < nx - 1; ++x) {
                    dest[x] = (row[x] + row[x-1] + row[x+1] +
                               (row - nx)[x] + row[x+nx] +
                               (row - pitch)[x] + row[x+pitch]) / 7.0;
                }
            }
        }
    }
}

// Count whole X rows so a plane can exceed INT_MAX individual values.
MPI_Datatype rowsType(MPI_Datatype row, size_t planes, size_t rows, size_t pitch) {
    MPI_Datatype type;
    MPI_Type_create_hvector(planes, rows, pitch * sizeof(Real), row, &type);
    MPI_Type_commit(&type);
    return type;
}

void report(const Real* data, size_t nx, size_t ny, size_t nz, Layout layout,
            int rank, MPI_Comm comm, MPI_Datatype row) {
    const Block localY = partition(ny, layout.py, rank % layout.py);
    const Block localZ = partition(nz, layout.pz, rank / layout.py);
    const size_t pitch = (localY.count + 2) * nx;
    const Real* first = data + pitch + nx;
    if (rank != 0) {
        MPI_Datatype type = rowsType(row, localZ.count, localY.count, pitch);
        MPI_Send(first, 1, type, 0, 0, comm);
        MPI_Type_free(&type);
        return;
    }

    // Receive directly into global row-major order for the ordered sum and hash.
    std::vector<Real> grid(nx * ny * nz);
    for (size_t k = 0; k < localZ.count; ++k)
        std::copy_n(first + k * pitch, localY.count * nx, grid.data() + k * ny * nx);
    for (int src = 1; src < layout.py * layout.pz; ++src) {
        const Block y = partition(ny, layout.py, src % layout.py);
        const Block z = partition(nz, layout.pz, src / layout.py);
        Real* dest = grid.data() + (z.start * ny + y.start) * nx;
        MPI_Datatype type = rowsType(row, z.count, y.count, ny * nx);
        MPI_Recv(dest, 1, type, src, 0, comm, MPI_STATUS_IGNORE);
        MPI_Type_free(&type);
    }
    print_results(grid, "Grid");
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

int run(int argc, char** argv) {
    int rank, ranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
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
        if (rank == 0) printf("Grid dimensions must be positive integers.\n");
        return 1;
    }
    const Layout layout = chooseLayout(ranks, ny, nz);
    MPI_Comm comm;
    MPI_Comm_split(MPI_COMM_WORLD, rank < layout.py * layout.pz ? 0 : MPI_UNDEFINED,
                   rank, &comm);
    if (comm == MPI_COMM_NULL) return 0;

    if (rank == 0) {
        printf("3D Stencil Benchmark\n");
        printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
        printf("Iterations: %d\n", iterations);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing grid...\n");
    }

    const Block y = partition(ny, layout.py, rank % layout.py);
    const Block z = partition(nz, layout.pz, rank / layout.py);
    const size_t pitch = (y.count + 2) * nx;
    const size_t size = (z.count + 2) * pitch;
    auto input = std::make_unique_for_overwrite<Real[]>(size);
    auto output = std::make_unique_for_overwrite<Real[]>(size);
    const int front = y.start ? rank - 1 : MPI_PROC_NULL;
    const int back = y.start + y.count < ny ? rank + 1 : MPI_PROC_NULL;
    const int bottom = z.start ? rank - layout.py : MPI_PROC_NULL;
    const int top = z.start + z.count < nz ? rank + layout.py : MPI_PROC_NULL;

    // Initialize the first halos locally. Fixed boundaries persist in both buffers.
    const size_t y0 = 1 + (front == MPI_PROC_NULL);
    const size_t y1 = y.count + (back != MPI_PROC_NULL);
    const size_t z0 = 1 + (bottom == MPI_PROC_NULL);
    const size_t z1 = z.count + (top != MPI_PROC_NULL);
    for (size_t k = z0 - 1; k <= z1; ++k) {
        for (size_t j = y0 - 1; j <= y1; ++j) {
            const size_t global = ((z.start + k - 1) * ny + y.start + j - 1) * nx;
            Real* row = input.get() + k * pitch + j * nx;
            Real* other = output.get() + k * pitch + j * nx;
            for (size_t x = 0; x < nx; ++x) row[x] = (global + x) % 19;
            if (j < y0 || j >= y1 || k < z0 || k >= z1)
                std::copy_n(row, nx, other);
            else {
                other[0] = row[0];
                other[nx-1] = row[nx-1];
            }
        }
    }

    MPI_Datatype xRow;
    MPI_Type_contiguous(nx, MPI_DOUBLE, &xRow);
    MPI_Type_commit(&xRow);
    MPI_Datatype yFace = rowsType(xRow, z.count, 1, pitch);
    if (rank == 0) printf("Running stencil computation...\n");
    MPI_Barrier(comm);
    const double start = MPI_Wtime();
    if (nx > 2 && ny > 2 && nz > 2) {
        for (int iter = 0; iter < iterations; ++iter) {
            Real* in = input.get();
            Real* out = output.get();
            if (iter == 0 || ranks == 1) {
                update(in, out, nx, pitch, y0, y1, z0, z1);
            } else {
                MPI_Request requests[8];
                int n = 0;
                auto exchange = [&](int peer, size_t send, size_t recv,
                                    int count, MPI_Datatype type) {
                    if (peer == MPI_PROC_NULL) return;
                    MPI_Irecv(in + recv, count, type, peer, 0, comm, &requests[n++]);
                    MPI_Isend(in + send, count, type, peer, 0, comm, &requests[n++]);
                };
                const size_t first = pitch + nx;
                const size_t lastY = pitch + y.count * nx;
                const size_t lastZ = z.count * pitch + nx;
                exchange(bottom, first, first - pitch, y.count, xRow);
                exchange(top, lastZ, lastZ + pitch, y.count, xRow);
                exchange(front, first, first - nx, 1, yFace);
                exchange(back, lastY, lastY + nx, 1, yFace);

                // Only local indices 2..count-1 are independent of remote faces.
                const size_t ym = std::min<size_t>(2, y1);
                const size_t yn = std::max(ym, y.count);
                const size_t zm = std::min<size_t>(2, z1);
                const size_t zn = std::max(zm, z.count);
                update(in, out, nx, pitch, ym, yn, zm, zn);
                MPI_Waitall(n, requests, MPI_STATUSES_IGNORE);
                update(in, out, nx, pitch, y0, y1, z0, zm);
                update(in, out, nx, pitch, y0, y1, zn, z1);
                update(in, out, nx, pitch, y0, ym, zm, zn);
                update(in, out, nx, pitch, yn, y1, zm, zn);
            }
            input.swap(output);
        }
    }
    const double elapsed = MPI_Wtime() - start;
    double seconds;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, comm);
    MPI_Type_free(&yFace);
    if (rank == 0) {
        const double updates = nx > 2 && ny > 2 && nz > 2
            ? double(nx-2) * (ny-2) * (nz-2) * iterations : 0;
        printf("Computation time: %ld ms\n", long(seconds * 1000));
        printf("Performance: %.3f MCellUpdates/s\n", seconds ? updates / seconds / 1e6 : 0);
    }

    output.reset();
    if (printResults) report(input.get(), nx, ny, nz, layout, rank, comm, xRow);
    MPI_Type_free(&xRow);
    bool valid = true;
    if (validate) {
        // Reduce -min, max and the non-finite flag together, excluding halos.
        Real stats[3] = {-std::numeric_limits<Real>::infinity(),
                         -std::numeric_limits<Real>::infinity(), 0};
        for (size_t k = 1; k <= z.count; ++k) {
            const Real* slab = input.get() + k * pitch + nx;
            for (size_t i = 0; i < nx * y.count; ++i) {
                stats[0] = std::max(stats[0], -slab[i]);
                stats[1] = std::max(stats[1], slab[i]);
                if (!std::isfinite(slab[i])) stats[2] = 1;
            }
        }
        MPI_Allreduce(MPI_IN_PLACE, stats, 3, MPI_DOUBLE, MPI_MAX, comm);
        valid = !stats[2] && stats[0] <= 1e6 && stats[1] <= 1e6;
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
    }
    MPI_Comm_free(&comm);
    return valid ? 0 : 1;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    const int status = run(argc, argv);
    MPI_Finalize();
    return status;
}
