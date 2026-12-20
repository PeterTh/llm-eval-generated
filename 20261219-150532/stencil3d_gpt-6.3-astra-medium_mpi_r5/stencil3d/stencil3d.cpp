#define OMPI_SKIP_MPICXX 1
#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include "../common/results_output.hpp"

using Real = double;

struct Layout {
    int py = 1, pz = 1;
};

// Keep X contiguous. Prefer contiguous Z faces over strided Y faces when
// the two decompositions have comparable communication volume.
Layout chooseLayout(int ny, int nz, int ranks) {
    const int iy = std::max(1, ny - 2), iz = std::max(1, nz - 2);
    Layout best;
    double cost = std::numeric_limits<double>::infinity();
    for (int py = 1; py <= std::min(ranks, iy); ++py) {
        const int pz = std::min(ranks / py, iz);
        const double traffic = 1.25 * (py - 1) * iz + double(pz - 1) * iy;
        if (py * pz > best.py * best.pz ||
            (py * pz == best.py * best.pz && traffic < cost)) {
            best = {py, pz};
            cost = traffic;
        }
    }
    return best;
}

struct Axis {
    int offset, size;  // Local extent includes one neighbor or physical boundary per side.
    int low, high;

    int begin() const { return low == MPI_PROC_NULL ? 0 : 1; }
    int end() const { return size - (high == MPI_PROC_NULL ? 0 : 1); }
};

Axis partition(int n, int parts, int rank, int stride) {
    const int pos = (rank / stride) % parts;
    const int count = (n - 2) / parts, extra = (n - 2) % parts;
    return {pos * count + std::min(pos, extra), count + (pos < extra) + 2,
            pos == 0 ? MPI_PROC_NULL : rank - stride,
            pos + 1 == parts ? MPI_PROC_NULL : rank + stride};
}

struct Block {
    int nx;
    Axis y, z;

    Block(int nx, int ny, int nz, Layout layout, int rank)
        : nx(nx), y(partition(ny, layout.py, rank, 1)),
          z(partition(nz, layout.pz, rank, layout.py)) {}

    size_t index(int j, int k) const { return (size_t(k) * y.size + j) * nx; }
};

void update(const Real* __restrict__ input, Real* __restrict__ output,
            const Block& b, int y0, int y1, int z0, int z1) {
    const int nx = b.nx;
    const size_t plane = size_t(nx) * b.y.size;
    // Keep corresponding strips of three input planes in cache.
    const int rows = std::max(1, 32768 / nx);
    for (int first = y0; first < y1; first += rows) {
        const int last = std::min(first + rows, y1);
        for (int z = z0; z < z1; ++z) {
            for (int y = first; y < last; ++y) {
                const size_t base = b.index(y, z);
                const Real* row = input + base;
                const Real* bottom = row - plane;
                const Real* top = row + plane;
                for (int x = 1; x < nx - 1; ++x) {
                    output[base + x] = (row[x] + row[x-1] + row[x+1] +
                                        (row - nx)[x] + (row + nx)[x] + bottom[x] + top[x]) / 7.0;
                }
            }
        }
    }
}

// Count rows instead of doubles so even large plane strides fit MPI's int arguments.
MPI_Datatype rowType(int nx) {
    MPI_Datatype type;
    MPI_Type_contiguous(nx, MPI_DOUBLE, &type);
    MPI_Type_commit(&type);
    return type;
}

void iterate(std::vector<Real>& grid, std::vector<Real>& next, const Block& b, int iterations) {
    const auto& [nx, y, z] = b;
    if (nx <= 2 || y.size <= 2 || z.size <= 2 || iterations <= 0) return;

    MPI_Datatype row = rowType(nx);
    MPI_Datatype yFace = MPI_DATATYPE_NULL;
    if (y.low != MPI_PROC_NULL || y.high != MPI_PROC_NULL) {
        MPI_Type_vector(z.size - 2, 1, y.size, row, &yFace);
        MPI_Type_commit(&yFace);
    }

    // The initial halos are known analytically. Produce outgoing faces first
    // and transfer them while computing the remainder of the same iteration.
    for (int step = 0; step < iterations; ++step) {
        int y0 = 1, y1 = y.size - 1, z0 = 1, z1 = z.size - 1;
        MPI_Request requests[8];
        int pending = 0;
        auto exchange = [&](int peer, size_t send, size_t recv, int count, MPI_Datatype type) {
            MPI_Irecv(next.data() + recv, count, type, peer, 0, MPI_COMM_WORLD, &requests[pending++]);
            MPI_Isend(next.data() + send, count, type, peer, 0, MPI_COMM_WORLD, &requests[pending++]);
        };
        auto compute = [&](int firstY, int lastY, int firstZ, int lastZ) {
            update(grid.data(), next.data(), b, firstY, lastY, firstZ, lastZ);
        };
        if (step + 1 < iterations) {
            if (z.low != MPI_PROC_NULL) {
                compute(y0, y1, z0, z0 + 1);
                exchange(z.low, b.index(1, 1), b.index(1, 0), y.size - 2, row);
                ++z0;
            }
            if (z.high != MPI_PROC_NULL) {
                if (z0 < z1) compute(y0, y1, z1 - 1, z1);
                exchange(z.high, b.index(1, z1 - 1), b.index(1, z1), y.size - 2, row);
                --z1;
            }
            if (y.low != MPI_PROC_NULL) {
                compute(y0, y0 + 1, z0, z1);
                exchange(y.low, b.index(1, 1), b.index(0, 1), 1, yFace);
                ++y0;
            }
            if (y.high != MPI_PROC_NULL) {
                if (y0 < y1) compute(y1 - 1, y1, z0, z1);
                exchange(y.high, b.index(y1 - 1, 1), b.index(y1, 1), 1, yFace);
                --y1;
            }
        }
        compute(y0, y1, z0, z1);
        if (pending) MPI_Waitall(pending, requests, MPI_STATUSES_IGNORE);
        grid.swap(next);
    }
    if (yFace != MPI_DATATYPE_NULL) MPI_Type_free(&yFace);
    MPI_Type_free(&row);
}

// Exclude internal halos and preserve global row order for the hash and Kahan sum.
MPI_Datatype ownedType(const Block& b, int pitch) {
    MPI_Datatype type;
    MPI_Datatype row = rowType(b.nx);
    MPI_Type_vector(b.z.end() - b.z.begin(), b.y.end() - b.y.begin(), pitch, row, &type);
    MPI_Type_free(&row);
    MPI_Type_commit(&type);
    return type;
}

void report(const std::vector<Real>& grid, const Block& b, int ny, int nz, Layout layout, int rank) {
    const int ranks = layout.py * layout.pz;
    if (ranks == 1) {
        print_results(grid, "Grid");
    } else if (rank == 0) {
        std::vector<Real> result(size_t(b.nx) * ny * nz);
        for (int k = 0; k < b.z.end(); ++k)
            std::copy_n(grid.data() + b.index(0, k), size_t(b.y.end()) * b.nx,
                        result.data() + size_t(k) * ny * b.nx);
        for (int src = 1; src < ranks; ++src) {
            Block other(b.nx, ny, nz, layout, src);
            const size_t start = (size_t(other.z.offset + other.z.begin()) * ny +
                                  other.y.offset + other.y.begin()) * b.nx;
            MPI_Datatype type = ownedType(other, ny);
            MPI_Recv(result.data() + start, 1, type, src, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Type_free(&type);
        }
        print_results(result, "Grid");
    } else {
        MPI_Datatype type = ownedType(b, b.y.size);
        MPI_Send(grid.data() + b.index(b.y.begin(), b.z.begin()), 1, type, 0, 1, MPI_COMM_WORLD);
        MPI_Type_free(&type);
    }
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
    int nx = 128;
    int ny = 0;  // Will be set to nx if not specified
    int nz = 0;  // Will be set to nx if not specified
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

    if (nx <= 0 || ny <= 0 || nz <= 0) {
        if (rank == 0) printf("Grid dimensions must be positive\n");
        return 1;
    }
    const Layout layout = chooseLayout(ny, nz, ranks);
    const bool active = rank < layout.py * layout.pz;
    if (rank == 0) {
        printf("3D Stencil Benchmark\n");
        printf("Grid size: %d x %d x %d\n", nx, ny, nz);
        printf("Iterations: %d\n", iterations);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing grid...\n");
    }

    const Block b(nx, ny, nz, layout, rank);
    std::vector<Real> grid(active ? b.index(0, b.z.size) : 0);
    if (active) {
        for (int z = 0; z < b.z.size; ++z) {
            const size_t start = (size_t(z + b.z.offset) * ny + b.y.offset) * nx;
            Real* plane = grid.data() + b.index(0, z);
            for (size_t i = 0; i < size_t(nx) * b.y.size; ++i)
                plane[i] = (start + i) % 19;
        }
    }
    // Both buffers retain the original fixed boundaries throughout.
    std::vector<Real> next = grid;
    if (rank == 0) printf("Running stencil computation...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    if (active) iterate(grid, next, b, iterations);
    const double elapsed = MPI_Wtime() - start;
    double duration = 0;
    MPI_Reduce(&elapsed, &duration, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        const double updates = double(std::max(0, nx-2)) * std::max(0, ny-2) *
                               std::max(0, nz-2) * iterations;
        printf("Computation time: %ld ms\n", long(duration * 1000));
        printf("Performance: %.3f MCellUpdates/s\n", duration > 0 ? updates / duration / 1e6 : 0);
    }
    if (printResults && active) report(grid, b, ny, nz, layout, rank);
    if (validate) {
        if (rank == 0) printf("Validating result...\n");
        Real local[3] = {std::numeric_limits<Real>::lowest(), std::numeric_limits<Real>::lowest(), 0};
        if (active) {
            for (int z = b.z.begin(); z < b.z.end(); ++z) {
                for (size_t i = b.index(b.y.begin(), z); i < b.index(b.y.end(), z); ++i) {
                    const Real value = grid[i];
                    local[0] = std::max(local[0], -value);
                    local[1] = std::max(local[1], value);
                    if (!std::isfinite(value)) local[2] = 1;
                }
            }
        }
        Real global[3];
        MPI_Allreduce(local, global, 3, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        const bool valid = !global[2] && global[0] <= 1e6 && global[1] <= 1e6;
        if (rank == 0) {
            if (global[2]) {
                printf("Validation failed: found NaN or Inf value\n");
            } else {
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
