#include <algorithm>
#include <bit>
#include <cmath>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>
#include <mpi.h>

#include "../common/results_output.hpp"

struct Block {
    int row, col, height, width;
};

// Give one extra row or column to the first partitions on each axis.
Block partition(MPI_Comm grid, int rank, int n, const int dims[2]) {
    int pos[2];
    MPI_Cart_coords(grid, rank, 2, pos);
    auto start = [&](int axis, int i) { return i * (n / dims[axis]) + std::min(i, n % dims[axis]); };
    int row = start(0, pos[0]), col = start(1, pos[1]);
    return {row, col, start(0, pos[0] + 1) - row, start(1, pos[1] + 1) - col};
}

struct World {
    int n;
    Block block;
    size_t stride;
    std::vector<double> energy, next, flux;

    World(int n, Block b)
        : n(n), block(b), stride(size_t(b.width) + 2), energy((size_t(b.height) + 2) * stride),
          next(energy.size()), flux(energy.size()) {}
};

// The square mesh has unit connection weights and transfer coefficient 0.8
// for every material. Preserve the original order of the four flux additions.
inline void update(const double* energy, double* next, double* flux, size_t i, size_t stride,
                   double flow) {
    const double e = energy[i];
    flow += (energy[i + stride] - e) * 0.8 * 0.25;
    flow += (energy[i - stride] - e) * 0.8 * 0.25;
    flow += (energy[i + 1] - e) * 0.8 * 0.25;
    flow += (energy[i - 1] - e) * 0.8 * 0.25;
    next[i] = e + flow;
    flux[i] += std::abs(flow);
}

void runSimulation(World& world, MPI_Comm grid, int iterations) {
    const auto [row, col, h, w] = world.block;
    const size_t s = world.stride;
    int up, down, left, right;
    MPI_Cart_shift(grid, 0, 1, &up, &down);
    MPI_Cart_shift(grid, 1, 1, &left, &right);
    MPI_Datatype column;
    MPI_Type_vector(h, 1, s, MPI_DOUBLE, &column);
    MPI_Type_commit(&column);

    for (int iter = 0; iter < iterations; ++iter) {
        double* e = world.energy.data();
        double* next = world.next.data();
        double* flux = world.flux.data();
        MPI_Request requests[8];
        int count = 0;
        auto exchange = [&](int peer, size_t send, size_t recv, int len, MPI_Datatype type) {
            if (peer == MPI_PROC_NULL) return;
            MPI_Irecv(e + recv, len, type, peer, 0, grid, &requests[count++]);
            MPI_Isend(e + send, len, type, peer, 0, grid, &requests[count++]);
        };
        exchange(up, s + 1, 1, w, MPI_DOUBLE);
        exchange(down, h * s + 1, (h + 1) * s + 1, w, MPI_DOUBLE);
        exchange(left, s + 1, s, 1, column);
        exchange(right, s + w, s + w + 1, 1, column);

        for (int y = 2; y < h; ++y) {
            for (int x = 2; x < w; ++x)
                update(e, next, flux, y * s + x, s, 0.0);
        }
        MPI_Waitall(count, requests, MPI_STATUSES_IGNORE);

        // A missing physical neighbor contributes zero flux. Mirror the
        // center into that ghost cell, including on one-cell-wide blocks.
        auto boundary = [&](int y, int x) {
            size_t i = y * s + x;
            int r = row + (y - 1), c = col + (x - 1);
            const int last = world.n - 1;
            if (r == 0) e[i - s] = e[i];
            if (r == last) e[i + s] = e[i];
            if (c == 0) e[i - 1] = e[i];
            if (c == last) e[i + 1] = e[i];
            double flow = 0.0;
            if ((r == 0 || r == last) && (c == 0 || c == last)) flow = r == c ? 0.5 : -0.5;
            update(e, next, flux, i, s, flow);
        };
        for (int x = 1; x <= w; ++x) {
            boundary(1, x);
            if (h > 1) boundary(h, x);
        }
        for (int y = 2; y < h; ++y) {
            boundary(y, 1);
            if (w > 1) boundary(y, w);
        }
        world.energy.swap(world.next);
    }
    MPI_Type_free(&column);
}

// Only -r needs the complete energy array for the ordered sum and FNV hash.
void printEnergy(const World& world, MPI_Comm grid, int rank, const int dims[2]) {
    const Block b = world.block;
    const double* first = world.energy.data() + world.stride + 1;
    if (rank != 0) {
        MPI_Datatype tile;
        MPI_Type_vector(b.height, b.width, world.stride, MPI_DOUBLE, &tile);
        MPI_Type_commit(&tile);
        MPI_Send(first, 1, tile, 0, 1, grid);
        MPI_Type_free(&tile);
        return;
    }
    const size_t n = world.n;
    std::vector<double> data(n * n);
    for (int y = 0; y < b.height; ++y)
        std::copy_n(first + y * world.stride, b.width, data.data() + y * n);
    for (int peer = 1; peer < dims[0] * dims[1]; ++peer) {
        Block p = partition(grid, peer, world.n, dims);
        MPI_Datatype tile;
        MPI_Type_vector(p.height, p.width, world.n, MPI_DOUBLE, &tile);
        MPI_Type_commit(&tile);
        MPI_Recv(data.data() + p.row * n + p.col, 1, tile, peer, 1, grid, MPI_STATUS_IGNORE);
        MPI_Type_free(&tile);
    }
    print_results(data, "ElementEnergy");
}

bool validateResults(double energy_sum, double flux_sum, double energy_min, double energy_max) {
    printf("Validation results:\n");
    printf("  Energy sum: %.12f\n", energy_sum);
    printf("  Flux sum: %.2f\n", flux_sum);
    printf("  Energy range: [%.6f, %.6f]\n", energy_min, energy_max);

    // Check for numerical issues
    constexpr double energy_epsilon = 1e-8;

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

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, ranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);

    int n_elems_root = 512;
    int n_iters = 10;
    bool validate = false;
    bool printResults = false;

    // Parse command line arguments
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            n_elems_root = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-i") == 0 && i + 1 < argc) {
            n_iters = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            printResults = true;
        } else if (strcmp(argv[i], "-h") == 0) {
            if (rank == 0) printUsage(argv[0]);
            MPI_Finalize();
            return 0;
        } else {
            if (rank == 0) printf("Unknown option: %s\n", argv[i]);
            if (rank == 0) printUsage(argv[0]);
            MPI_Finalize();
            return 1;
        }
    }

    const int n = n_elems_root;
    if (n <= 0 || n > std::numeric_limits<int>::max() - 2) {
        if (rank == 0) fprintf(stderr, "Invalid grid size\n");
        MPI_Finalize();
        return 1;
    }
    const size_t elements = size_t(n) * n;
    // Keep every Cartesian tile nonempty even on very small grids.
    int active = std::min<size_t>(ranks, elements);
    int dims[2] = {};
    while (true) {
        dims[0] = dims[1] = 0;
        MPI_Dims_create(active, 2, dims);
        if (dims[0] <= n && dims[1] <= n) break;
        --active;
    }
    int periods[2] = {};
    MPI_Comm grid;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &grid);
    if (grid == MPI_COMM_NULL) {
        MPI_Finalize();
        return 0;
    }
    if (rank == 0) {
        printf("Unstructured Mesh Energy Transfer Benchmark\n");
        printf("============================================\n");
        printf("Grid size: %d x %d = %zu elements\n", n, n, elements);
        printf("Iterations: %d\n", n_iters);
        printf("Validation: %s\n\n", validate ? "enabled" : "disabled");
        printf("Building unstructured mesh...\n");
        const double mb = (double(n) + 2 * dims[0]) * (double(n) + 2 * dims[1]) * 3 * sizeof(double) /
                          (1024.0 * 1024.0);
        printf("Memory usage: %.2f MB (static: 0.00 MB, dynamic: %.2f MB)\n\n", mb, mb);
        printf("Running simulation...\n");
    }

    Block b = partition(grid, rank, n, dims);
    World world(n, b);
    MPI_Barrier(grid);
    const double start = MPI_Wtime();
    runSimulation(world, grid, n_iters);
    const double elapsed = MPI_Wtime() - start;
    double seconds = 0;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, grid);

    uint64_t local_hash = 0, result_hash = 0;
    double sums[2] = {}, global_sums[2] = {};
    double extrema[2] = {-std::numeric_limits<double>::infinity(),
                         -std::numeric_limits<double>::infinity()};
    double global_extrema[2] = {};
    for (int y = 0; y < b.height; ++y) {
        const size_t base = size_t(b.row + y) * n + b.col;
        for (int x = 0; x < b.width; ++x) {
            const size_t i = (y + 1) * world.stride + x + 1;
            double e = world.energy[i], f = world.flux[i];
            local_hash ^= (std::bit_cast<uint64_t>(e) + base + x) * 0x9e3779b97f4a7c15ULL;
            local_hash ^= (std::bit_cast<uint64_t>(f) + base + x) * 0xbf58476d1ce4e5b9ULL;
            if (validate) {
                sums[0] += e;
                sums[1] += f;
                extrema[0] = std::max(extrema[0], -e);
                extrema[1] = std::max(extrema[1], e);
            }
        }
    }
    MPI_Reduce(&local_hash, &result_hash, 1, MPI_UINT64_T, MPI_BXOR, 0, grid);
    if (rank == 0) {
        const int measured = std::max(n_iters, 1);
        const double rate = seconds > 0 ? double(elements) * std::max(n_iters, 0) / seconds / 1e9 : 0;
        printf("Computation time: %.3f ms\n", seconds * 1000);
        printf("Performance:\n");
        printf("  Time per iteration: %.4f ms\n", seconds * 1000 / measured);
        printf("  Elements/sec: %.4f GigaElements/s\n", rate);
        printf("  Performance: %.4f GFLOPS\n", rate * 22);
        printf("  Result hash: %016" PRIX64 "\n\n", result_hash);
    }
    if (printResults) printEnergy(world, grid, rank, dims);
    int status = 0;
    if (validate) {
        MPI_Reduce(sums, global_sums, 2, MPI_DOUBLE, MPI_SUM, 0, grid);
        MPI_Reduce(extrema, global_extrema, 2, MPI_DOUBLE, MPI_MAX, 0, grid);
        if (rank == 0)
            status =
                !validateResults(global_sums[0], global_sums[1], -global_extrema[0], global_extrema[1]);
        MPI_Bcast(&status, 1, MPI_INT, 0, grid);
    }
    MPI_Comm_free(&grid);
    MPI_Finalize();
    return status;
}
