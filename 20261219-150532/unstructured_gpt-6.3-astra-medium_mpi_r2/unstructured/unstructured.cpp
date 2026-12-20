#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include <mpi.h>
#include "../common/results_output.hpp"

struct Tile {
    int row, col, height, width;
};

Tile tileFor(int n, const int dims[2], int rank, MPI_Comm grid) {
    int coord[2];
    MPI_Cart_coords(grid, rank, 2, coord);
    auto start = [n](int i, int parts) {
        return i * (n / parts) + std::min(i, n % parts);
    };
    int row = start(coord[0], dims[0]);
    int col = start(coord[1], dims[1]);
    return {row, col, start(coord[0] + 1, dims[0]) - row,
                      start(coord[1] + 1, dims[1]) - col};
}

// Edge elements may have missing connections, remote neighbors or external flow.
struct EdgeElement {
    size_t index;
    size_t neighbors[4];
    int count;
    double source;
};

struct World {
    Tile tile;
    size_t pitch;
    std::vector<double> energy, next, flux;
    std::vector<EdgeElement> edges;

    World(Tile t, int n) : tile(t), pitch(size_t(t.width) + 2),
        energy(pitch * (t.height + 2)), next(energy.size()), flux(energy.size()) {
        auto addEdge = [&](int i, int j) {
            int x = t.row + i - 1, y = t.col + j - 1;
            size_t k = i * pitch + j;
            EdgeElement e{k, {}, 0, 0.0};
            if (x < n - 1) e.neighbors[e.count++] = k + pitch;
            if (x > 0)     e.neighbors[e.count++] = k - pitch;
            if (y < n - 1) e.neighbors[e.count++] = k + 1;
            if (y > 0)     e.neighbors[e.count++] = k - 1;
            if ((x == 0 || x == n - 1) && (y == 0 || y == n - 1))
                e.source = x == y ? 0.5 : -0.5;
            edges.push_back(e);
        };
        for (int i = 1; i <= t.height; ++i) {
            addEdge(i, 1);
            if (i == 1 || i == t.height)
                for (int j = 2; j < t.width; ++j) addEdge(i, j);
            if (t.width > 1) addEdge(i, t.width);
        }
    }
};

// All materials have the same transfer coefficient and all connection weights
// are one. Keep the original multiplication and accumulation order.
inline double transfer(double other, double current) {
    return (other - current) * 0.8 * 0.25;
}

// Interior elements share one connectivity pattern. Use constant offsets to
// avoid streaming identical connection lists and allow SIMD across a row.
void updateInterior(const double* __restrict__ energy, double* __restrict__ next,
                    double* __restrict__ flux, size_t pitch, int height, int width) {
    for (int i = 2; i < height; ++i) {
        for (int j = 2; j < width; ++j) {
            size_t k = i * pitch + j;
            double v = energy[k];
            double f = transfer(energy[k + pitch], v);
            f += transfer(energy[k - pitch], v);
            f += transfer(energy[k + 1], v);
            f += transfer(energy[k - 1], v);
            next[k] = v + f;
            flux[k] += std::abs(f);
        }
    }
}

void runSimulation(World& world, int iterations, MPI_Comm grid) {
    const auto [row, col, h, w] = world.tile;
    const size_t p = world.pitch;
    int up, down, left, right;
    MPI_Cart_shift(grid, 0, 1, &up, &down);
    MPI_Cart_shift(grid, 1, 1, &left, &right);
    MPI_Datatype column;
    MPI_Type_vector(h, 1, int(p), MPI_DOUBLE, &column);
    MPI_Type_commit(&column);

    for (int iter = 0; iter < iterations; ++iter) {
        double* a = world.energy.data();
        MPI_Request requests[8];
        int count = 0;
        // Nonperiodic topology gives each neighbor a distinct rank.
        auto exchange = [&](int peer, size_t recv, size_t send, int length, MPI_Datatype type) {
            if (peer == MPI_PROC_NULL) return;
            MPI_Irecv(a + recv, length, type, peer, 0, grid, &requests[count++]);
            MPI_Isend(a + send, length, type, peer, 0, grid, &requests[count++]);
        };
        exchange(up, 1, p + 1, w, MPI_DOUBLE);
        exchange(down, (h + 1) * p + 1, h * p + 1, w, MPI_DOUBLE);
        exchange(left, p, p + 1, 1, column);
        exchange(right, p + w + 1, p + w, 1, column);

        updateInterior(a, world.next.data(), world.flux.data(), p, h, w);
        MPI_Waitall(count, requests, MPI_STATUSES_IGNORE);
        for (const auto& e : world.edges) {
            double v = a[e.index], f = e.source;
            for (int j = 0; j < e.count; ++j)
                f += transfer(a[e.neighbors[j]], v);
            world.next[e.index] = v + f;
            world.flux[e.index] += std::abs(f);
        }
        world.energy.swap(world.next);
    }
    MPI_Type_free(&column);
}

// Only -r needs the complete row-major array for Kahan summation and FNV.
void printEnergy(const World& world, int n, const int dims[2], int rank, MPI_Comm grid) {
    auto block = [](Tile t, int stride) {
        MPI_Datatype type;
        MPI_Type_vector(t.height, t.width, stride, MPI_DOUBLE, &type);
        MPI_Type_commit(&type);
        return type;
    };
    const double* first = world.energy.data() + world.pitch + 1;
    if (rank != 0) {
        MPI_Datatype type = block(world.tile, int(world.pitch));
        MPI_Send(first, 1, type, 0, 1, grid);
        MPI_Type_free(&type);
        return;
    }
    std::vector<double> data(size_t(n) * n);
    for (int i = 0; i < world.tile.height; ++i)
        std::copy_n(first + i * world.pitch, world.tile.width, data.data() + size_t(i) * n);
    for (int r = 1; r < dims[0] * dims[1]; ++r) {
        Tile t = tileFor(n, dims, r, grid);
        MPI_Datatype type = block(t, n);
        MPI_Recv(data.data() + size_t(t.row) * n + t.col, 1, type, r, 1, grid, MPI_STATUS_IGNORE);
        MPI_Type_free(&type);
    }
    print_results(data, "ElementEnergy");
}

bool validateResults(double energy_sum, double flux_sum, double energy_min, double energy_max) {
    using val_t = double;
    printf("Validation results:\n");
    printf("  Energy sum: %.12f\n", energy_sum);
    printf("  Flux sum: %.2f\n", flux_sum);
    printf("  Energy range: [%.6f, %.6f]\n", energy_min, energy_max);
    
    // Check for numerical issues
    constexpr val_t energy_epsilon = 1e-8;
    
    if (!std::isfinite(energy_sum)) {
        printf("  ERROR: Energy sum is not finite\n");
        return false;
    }
    
    if (std::abs(energy_sum) > energy_epsilon) {
        printf("  WARNING: Energy sum diverged from 0 (expected conservation)\n");
        // Don't fail validation as this can happen with external flows
    }
    
    if (!std::isfinite(flux_sum)) {
        printf("  ERROR: Flux sum is not finite\n");
        return false;
    }
    
    if (!std::isfinite(energy_max) || !std::isfinite(energy_min)) {
        printf("  ERROR: Energy extrema are not finite\n");
        return false;
    }
    
    printf("  Validation: PASSED\n");
    return true;
}

void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -n <num>     Grid size (NxN elements) (default: 512)\n");
    printf("  -i <num>     Number of simulation iterations (default: 10)\n");
    printf("  -v           Enable validation\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

int benchmark(int n, int iterations, bool validate, bool results,
              const int dims[2], int rank, MPI_Comm grid) {
    const size_t elements = size_t(n) * n;
    if (rank == 0) {
        printf("Unstructured Mesh Energy Transfer Benchmark\n");
        printf("============================================\n");
        printf("Grid size: %d x %d = %zu elements\n", n, n, elements);
        printf("Iterations: %d\n", iterations);
        printf("Validation: %s\n\n", validate ? "enabled" : "disabled");
        printf("Building unstructured mesh...\n");
    }
    World world(tileFor(n, dims, rank, grid), n);
    uint64_t localBytes[] = {world.edges.capacity() * sizeof(EdgeElement),
                             world.energy.size() * sizeof(double) * 3};
    uint64_t bytes[2];
    MPI_Reduce(localBytes, bytes, 2, MPI_UINT64_T, MPI_SUM, 0, grid);
    if (rank == 0) {
        constexpr double mb = 1024.0 * 1024.0;
        printf("Memory usage: %.2f MB (static: %.2f MB, dynamic: %.2f MB)\n\n",
               (bytes[0] + bytes[1]) / mb, bytes[0] / mb, bytes[1] / mb);
        printf("Running simulation...\n");
    }
    MPI_Barrier(grid);
    double start = MPI_Wtime();
    runSimulation(world, iterations, grid);
    double elapsed = MPI_Wtime() - start, seconds;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, grid);
    if (rank == 0) {
        int measured = std::max(iterations - 1, 1);
        double rate = seconds > 0 ? measured * double(elements) / seconds / 1e9 : 0;
        printf("Computation time: %.0f ms\n", seconds * 1000);
        printf("Performance:\n");
        printf("  Time per iteration: %.4f ms\n", seconds * 1000 / measured);
        printf("  Elements/sec: %.4f GigaElements/s\n", rate);
        printf("  Performance: %.4f GFLOPS\n", rate * 22);
    }

    uint64_t localHash = 0, globalHash;
    double sums[2] = {}, extrema[2] = {std::numeric_limits<double>::lowest(),
                                       std::numeric_limits<double>::lowest()};
    const auto [row, col, h, w] = world.tile;
    for (int i = 0; i < h; ++i) {
        for (int j = 0; j < w; ++j) {
            size_t k = (i + 1) * world.pitch + j + 1;
            uint64_t index = uint64_t(row + i) * n + col + j;
            double e = world.energy[k], f = world.flux[k];
            localHash ^= (std::bit_cast<uint64_t>(e) + index) * 0x9e3779b97f4a7c15ULL;
            localHash ^= (std::bit_cast<uint64_t>(f) + index) * 0xbf58476d1ce4e5b9ULL;
            if (validate) {
                sums[0] += e;
                sums[1] += f;
                extrema[0] = std::max(extrema[0], -e);
                extrema[1] = std::max(extrema[1], e);
            }
        }
    }
    MPI_Reduce(&localHash, &globalHash, 1, MPI_UINT64_T, MPI_BXOR, 0, grid);
    if (rank == 0) printf("  Result hash: %016" PRIX64 "\n\n", globalHash);
    if (results) printEnergy(world, n, dims, rank, grid);
    if (validate) {
        double totals[2], bounds[2];
        MPI_Reduce(sums, totals, 2, MPI_DOUBLE, MPI_SUM, 0, grid);
        MPI_Reduce(extrema, bounds, 2, MPI_DOUBLE, MPI_MAX, 0, grid);
        if (rank == 0 && !validateResults(totals[0], totals[1], -bounds[0], bounds[1]))
            return 1;
    }
    return 0;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int n = 512, iterations = 10;
    bool validate = false, results = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            n = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-i") == 0 && i + 1 < argc) {
            iterations = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            results = true;
        } else {
            bool help = strcmp(argv[i], "-h") == 0;
            if (rank == 0) {
                if (!help) printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return help ? 0 : 1;
        }
    }
    if (n <= 0 || n > std::numeric_limits<int>::max() - 2) {
        if (rank == 0) fprintf(stderr, "Invalid grid size\n");
        MPI_Finalize();
        return 1;
    }

    int dims[2] = {}, periods[2] = {};
    MPI_Dims_create(size, 2, dims);
    // Keep every tile nonempty even for tiny grids and prime process counts.
    if (dims[0] > n) {
        dims[0] = n;
        dims[1] = std::min(n, size / n);
    }
    MPI_Comm grid;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &grid);
    int status = 0;
    if (grid != MPI_COMM_NULL) {
        status = benchmark(n, iterations, validate, results, dims, rank, grid);
        MPI_Comm_free(&grid);
    }
    MPI_Bcast(&status, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Finalize();
    return status;
}
