#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <mpi.h>
#include "../common/results_output.hpp"

using Shape = std::array<int, 3>; // x is contiguous
struct Box {
    Shape lo, hi; // half-open
};

size_t volume(Shape n) {
    return size_t(n[0]) * n[1] * n[2];
}

// Minimize the area of internal interfaces. Strided x faces cost more
// to pack and splitting x also shortens the vectorized inner loop.
Shape processGrid(Shape n, int ranks) {
    for (int p = std::min<size_t>(ranks, volume(n)); p > 0; --p) {
        Shape best{};
        double cost = HUGE_VAL;
        for (int x = 1; x <= std::min(p, n[0]); ++x) {
            if (p % x) continue;
            for (int y = 1; y <= std::min(p / x, n[1]); ++y) {
                if ((p / x) % y) continue;
                int z = p / x / y;
                if (z > n[2]) continue;
                double area = 3.0 * (x - 1) / n[0] + 1.1 * (y - 1) / n[1]
                            + double(z - 1) / n[2];
                if (area < cost) {
                    cost = area;
                    best = {x, y, z};
                }
            }
        }
        if (best[0]) return best;
    }
    return {1, 1, 1};
}

Box partition(MPI_Comm comm, int rank, Shape global, Shape dims) {
    Shape coords;
    MPI_Cart_coords(comm, rank, 3, coords.data());
    Box b;
    for (int d = 0; d < 3; ++d) {
        int base = global[d] / dims[d], extra = global[d] % dims[d];
        b.lo[d] = coords[d] * base + std::min(coords[d], extra);
        b.hi[d] = b.lo[d] + base + (coords[d] < extra);
    }
    return b;
}

Shape extent(Box b) {
    return {b.hi[0] - b.lo[0], b.hi[1] - b.lo[1], b.hi[2] - b.lo[2]};
}

// MPI_ORDER_FORTRAN gives the same x-fastest layout as the solver.
MPI_Datatype subarray(Shape storage, Shape size, Shape start) {
    MPI_Datatype type;
    MPI_Type_create_subarray(3, storage.data(), size.data(), start.data(),
                             MPI_ORDER_FORTRAN, MPI_DOUBLE, &type);
    MPI_Type_commit(&type);
    return type;
}

struct Domain {
    Shape n, storage;
    size_t row, plane;
    Box owned, interior;
    int neighbor[3][2];
    std::vector<Box> boundary;

    Domain(MPI_Comm comm, Shape local) : n(local),
        storage{n[0]+2, n[1]+2, n[2]+2}, row(storage[0]), plane(row * storage[1]),
        owned{{1,1,1}, {n[0]+1,n[1]+1,n[2]+1}}, interior(owned) {
        // Peel off disjoint faces, including for one-cell-wide partitions.
        for (int d = 2; d >= 0; --d) {
            MPI_Cart_shift(comm, d, 1, &neighbor[d][0], &neighbor[d][1]);
            for (int side : {0, 1}) {
                if (neighbor[d][side] == MPI_PROC_NULL ||
                    interior.lo[d] == interior.hi[d]) continue;
                Box face = interior;
                if (side) face.lo[d] = --interior.hi[d];
                else face.hi[d] = ++interior.lo[d];
                boundary.push_back(face);
            }
        }
    }

    size_t index(int x, int y, int z) const {
        return z * plane + y * row + x;
    }

    void clamp(double* a) const {
        for (int z = 1; z <= n[2]; ++z) {
            double* p = a + index(1, 1, z);
            if (neighbor[0][0] == MPI_PROC_NULL)
                for (int y = 0; y < n[1]; ++y) (p+y*row)[-1] = p[y*row];
            if (neighbor[0][1] == MPI_PROC_NULL)
                for (int y = 0; y < n[1]; ++y) p[y*row+n[0]] = p[y*row+n[0]-1];
            if (neighbor[1][0] == MPI_PROC_NULL) std::copy_n(p, n[0], p-row);
            if (neighbor[1][1] == MPI_PROC_NULL)
                std::copy_n(p+(n[1]-1)*row, n[0], p+n[1]*row);
        }
        if (neighbor[2][0] == MPI_PROC_NULL) std::copy_n(a+plane, plane, a);
        if (neighbor[2][1] == MPI_PROC_NULL)
            std::copy_n(a+n[2]*plane, plane, a+(n[2]+1)*plane);
    }
};

// Both fields have stable addresses, so reuse the face transfers every step.
struct Exchange {
    MPI_Request requests[12];
    int count = 0;

    Exchange(MPI_Comm comm, const Domain& g, double* a) {
        for (int d = 0; d < 3; ++d) {
            Shape size = g.n;
            size[d] = 1;
            for (int side : {0, 1}) {
                int peer = g.neighbor[d][side];
                if (peer == MPI_PROC_NULL) continue;
                Shape start{1,1,1};
                start[d] = side ? g.n[d]+1 : 0;
                auto recv = subarray(g.storage, size, start);
                start[d] = side ? g.n[d] : 1;
                auto send = subarray(g.storage, size, start);
                MPI_Recv_init(a, 1, recv, peer, d, comm, &requests[count++]);
                MPI_Send_init(a, 1, send, peer, d, comm, &requests[count++]);
                MPI_Type_free(&recv);
                MPI_Type_free(&send);
            }
        }
    }

    ~Exchange() {
        for (int i = 0; i < count; ++i) MPI_Request_free(&requests[i]);
    }
};

template<bool potential>
void stencil(const Domain& g, Box b, const double* __restrict__ src,
             double* __restrict__ dst) {
    constexpr double e_AA = -2.0/9.0, e_BB = -2.0/9.0, e_AB = 2.0/9.0;
    constexpr double gamma = 0.5, dt = 0.01, D = 1.0;
    for (int z = b.lo[2]; z < b.hi[2]; ++z) {
        for (int y = b.lo[1]; y < b.hi[1]; ++y) {
            size_t end = g.index(b.hi[0], y, z);
            for (size_t i = g.index(b.lo[0], y, z); i < end; ++i) {
                double v = src[i];
                // Unit grid spacing in all three directions.
                double xx = src[i+1] + src[i-1] - 2.0*v;
                double yy = src[i+g.row] + src[i-g.row] - 2.0*v;
                double zz = src[i+g.plane] + src[i-g.plane] - 2.0*v;
                double lap = xx + yy + zz;
                if constexpr (potential) {
                    dst[i] = 4.5 * ((v+1.0)*e_AA + (v-1.0)*e_BB - 2.0*v*e_AB)
                           + 3.0*v + v*v*v - gamma*lap;
                } else {
                    // Once mu is complete only the center needs the old c.
                    dst[i] += dt * D * lap;
                }
            }
        }
    }
}

template<bool potential>
void sweep(const Domain& g, Exchange& halo, double* src, double* dst) {
    g.clamp(src);
    if (halo.count) MPI_Startall(halo.count, halo.requests);
    stencil<potential>(g, g.interior, src, dst);
    if (halo.count) MPI_Waitall(halo.count, halo.requests, MPI_STATUSES_IGNORE);
    for (Box b : g.boundary) stencil<potential>(g, b, src, dst);
}

void report(MPI_Comm comm, int rank, Shape global, Shape dims,
            const Domain& g, const double* c) {
    auto local = subarray(g.storage, g.n, {1,1,1});
    if (rank == 0) {
        std::vector<double> field(volume(global));
        for (int r = 0; r < int(volume(dims)); ++r) {
            Box b = partition(comm, r, global, dims);
            auto block = subarray(global, extent(b), b.lo);
            if (r == 0)
                MPI_Sendrecv(c, 1, local, 0, 0, field.data(), 1, block, 0, 0,
                             comm, MPI_STATUS_IGNORE);
            else
                MPI_Recv(field.data(), 1, block, r, 0, comm, MPI_STATUS_IGNORE);
            MPI_Type_free(&block);
        }
        print_results(field, "Concentration");
    } else {
        MPI_Send(c, 1, local, 0, 0, comm);
    }
    MPI_Type_free(&local);
}

bool validateResult(MPI_Comm comm, int rank, const Domain& g, const double* c) {
    double stats[3] = {-HUGE_VAL, -HUGE_VAL, 0};
    for (int z = 1; z <= g.n[2]; ++z)
        for (int y = 1; y <= g.n[1]; ++y)
            for (int x = 1; x <= g.n[0]; ++x) {
                double v = c[g.index(x,y,z)];
                stats[0] = std::max(stats[0], -v);
                stats[1] = std::max(stats[1], v);
                if (!std::isfinite(v)) stats[2] = 1;
            }
    MPI_Allreduce(MPI_IN_PLACE, stats, 3, MPI_DOUBLE, MPI_MAX, comm);
    bool valid = !stats[2] && stats[0] <= 10 && stats[1] <= 10;
    if (!rank) {
        if (stats[2]) printf("Validation failed: found NaN or Inf value\n");
        else {
            printf("Concentration range: [%.6f, %.6f]\n", -stats[0], stats[1]);
            if (!valid) printf("Validation failed: values out of expected range\n");
        }
        printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
    }
    return valid;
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

int run(int argc, char** argv) {
    int rank, ranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    int nx = 64;
    int ny = 0;
    int nz = 0;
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
            if (!rank) printUsage(argv[0]);
            return 0;
        } else {
            if (!rank) printf("Unknown option: %s\n", argv[i]);
            if (!rank) printUsage(argv[0]);
            return 1;
        }
    }
    
    if (ny == 0) ny = nx;
    if (nz == 0) nz = nx;
    
    if (nx <= 0 || ny <= 0 || nz <= 0) {
        if (!rank) printf("Grid dimensions must be positive\n");
        return 1;
    }

    Shape global{nx, ny, nz}, dims = processGrid(global, ranks);
    int periodic[3] = {};
    MPI_Comm comm;
    MPI_Cart_create(MPI_COMM_WORLD, 3, dims.data(), periodic, 0, &comm);
    if (comm == MPI_COMM_NULL) return 0;

    if (!rank) {
        printf("Cahn-Hilliard Phase Separation Benchmark\n");
        printf("Grid size: %d x %d x %d\n", nx, ny, nz);
        printf("Time steps: %d\n", iterations);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing concentration field...\n");
    }

    Box block = partition(comm, rank, global, dims);
    Domain g(comm, extent(block));
    std::vector<double> c(volume(g.storage)), mu(volume(g.storage));
    size_t gridSize = volume(global);
    for (int z = 0; z < g.n[2]; ++z) {
        for (int y = 0; y < g.n[1]; ++y) {
            size_t id = (size_t(block.lo[2]+z)*ny + block.lo[1]+y)*nx + block.lo[0];
            for (int x = 0; x < g.n[0]; ++x) {
                double pseudo = ((id+x+1)*1299709 % gridSize) / double(gridSize);
                c[g.index(x+1,y+1,z+1)] = -1.0 + 2.0*pseudo;
            }
        }
    }

    double elapsed;
    {
        Exchange concentration(comm, g, c.data()), potential(comm, g, mu.data());
        if (!rank) printf("Running Cahn-Hilliard simulation...\n");
        MPI_Barrier(comm);
        double start = MPI_Wtime();
        for (int t = 0; t < iterations; ++t) {
            sweep<true>(g, concentration, c.data(), mu.data());
            sweep<false>(g, potential, mu.data(), c.data());
        }
        elapsed = MPI_Wtime() - start;
    }
    double seconds;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, comm);
    if (!rank) {
        printf("Computation time: %ld ms\n", long(seconds * 1000));
        printf("Performance: %.3f MCellUpdates/s\n",
               seconds > 0 ? double(gridSize)*iterations/seconds/1e6 : 0.0);
    }
    if (printResults) report(comm, rank, global, dims, g, c.data());
    if (validate && !rank) printf("Validating result...\n");
    bool valid = !validate || validateResult(comm, rank, g, c.data());
    MPI_Comm_free(&comm);
    return valid ? 0 : 1;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int status = run(argc, argv);
    MPI_Finalize();
    return status;
}
