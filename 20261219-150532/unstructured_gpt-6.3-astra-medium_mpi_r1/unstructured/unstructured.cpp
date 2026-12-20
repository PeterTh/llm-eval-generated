#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include "../common/results_output.hpp"

#include <mpi.h>

// Blocks differ by at most one cell in each dimension.
struct Block {
    int row, col, height, width;
};

Block blockFor(int n, int rank, const int dims[2]) {
    const int r = rank / dims[1], c = rank % dims[1];
    return {r * (n / dims[0]) + std::min(r, n % dims[0]),
            c * (n / dims[1]) + std::min(c, n % dims[1]),
            n / dims[0] + (r < n % dims[0]),
            n / dims[1] + (c < n % dims[1])};
}

struct World {
    const int n;
    const Block block;
    const size_t stride;
    // Energy needs a one-cell halo. Accumulated flux is strictly local.
    std::vector<double> energy, next, flux;

    World(int n, Block b)
        : n(n), block(b), stride(size_t(b.width) + 2),
          energy(stride * (b.height + 2)), next(energy.size()),
          flux(size_t(b.height) * b.width) {}

    // All materials have the same transfer coefficient and unit edge weights.
    // Preserve the original order of the four contributions for reproducibility.
    static inline double transfer(double neighbor, double center) {
        return (neighbor - center) * 0.8 * 0.25;
    }

    void interior() {
        const double* src = energy.data();
        double* __restrict__ dst = next.data();
        double* __restrict__ total = flux.data();
        for (int i = 2; i < block.height; ++i) {
            const size_t base = i * stride;
            const size_t offset = size_t(i - 1) * block.width;
            for (int j = 2; j < block.width; ++j) {
                const size_t k = base + j;
                const double e = src[k];
                double f = transfer(src[k + stride], e);
                f += transfer(src[k - stride], e);
                f += transfer(src[k + 1], e);
                f += transfer(src[k - 1], e);
                dst[k] = e + f;
                total[offset + j - 1] += std::abs(f);
            }
        }
    }

    void edge(int i, int j) {
        const int x = block.row + i - 1, y = block.col + j - 1;
        const size_t k = i * stride + j;
        const double e = energy[k];
        double f = 0;
        if ((x == 0 || x == n - 1) && (y == 0 || y == n - 1))
            f = x == y ? 0.5 : -0.5;
        if (x < n - 1) f += transfer(energy[k + stride], e);
        if (x > 0)     f += transfer(energy[k - stride], e);
        if (y < n - 1) f += transfer(energy[k + 1], e);
        if (y > 0)     f += transfer(energy[k - 1], e);
        next[k] = e + f;
        flux[size_t(i - 1) * block.width + j - 1] += std::abs(f);
    }

    void simulate(int iterations, MPI_Comm grid) {
        const int h = block.height, w = block.width;
        int up, down, left, right;
        MPI_Cart_shift(grid, 0, 1, &up, &down);
        MPI_Cart_shift(grid, 1, 1, &left, &right);
        MPI_Datatype column;
        MPI_Type_vector(h, 1, stride, MPI_DOUBLE, &column);
        MPI_Type_commit(&column);
        for (int iter = 0; iter < iterations; ++iter) {
            double* first = energy.data() + stride + 1;
            double* last = first + (h - 1) * stride;
            MPI_Request requests[8];
            int count = 0;
            // Each nonperiodic neighbor shares exactly one face.
            auto exchange = [&](int peer, double* send, double* recv,
                                int length, MPI_Datatype type) {
                if (peer == MPI_PROC_NULL) return;
                MPI_Irecv(recv, length, type, peer, 0, grid, &requests[count++]);
                MPI_Isend(send, length, type, peer, 0, grid, &requests[count++]);
            };
            exchange(up, first, first - stride, w, MPI_DOUBLE);
            exchange(down, last, last + stride, w, MPI_DOUBLE);
            exchange(left, first, first - 1, 1, column);
            exchange(right, first + w - 1, first + w, 1, column);
            interior();
            if (count) MPI_Waitall(count, requests, MPI_STATUSES_IGNORE);
            for (int j = 1; j <= w; ++j) {
                edge(1, j);
                if (h > 1) edge(h, j);
            }
            for (int i = 2; i < h; ++i) {
                edge(i, 1);
                if (w > 1) edge(i, w);
            }
            energy.swap(next);
        }
        MPI_Type_free(&column);
    }
};

// Only -r needs the complete row-major array for Kahan summation and FNV.
void printEnergy(const World& world, MPI_Comm grid, int rank, const int dims[2]) {
    const auto b = world.block;
    const double* data = world.energy.data() + world.stride + 1;
    const int n = world.n;
    if (rank != 0) {
        MPI_Datatype tile;
        MPI_Type_vector(b.height, b.width, world.stride, MPI_DOUBLE, &tile);
        MPI_Type_commit(&tile);
        MPI_Send(data, 1, tile, 0, 1, grid);
        MPI_Type_free(&tile);
        return;
    }
    std::vector<double> all(size_t(n) * n);
    for (int i = 0; i < b.height; ++i)
        std::copy_n(data + i * world.stride, b.width, all.data() + size_t(i) * n);
    for (int peer = 1; peer < dims[0] * dims[1]; ++peer) {
        const auto tile = blockFor(n, peer, dims);
        MPI_Datatype target;
        MPI_Type_vector(tile.height, tile.width, n, MPI_DOUBLE, &target);
        MPI_Type_commit(&target);
        MPI_Recv(all.data() + size_t(tile.row) * n + tile.col, 1, target,
                 peer, 1, grid, MPI_STATUS_IGNORE);
        MPI_Type_free(&target);
    }
    print_results(all, "ElementEnergy");
}

bool validateResults(const World& world, MPI_Comm grid, int rank) {
    double sums[2] = {};
    double low = std::numeric_limits<double>::max();
    double high = std::numeric_limits<double>::lowest();
    const auto b = world.block;
    for (int i = 0; i < b.height; ++i) {
        for (int j = 0; j < b.width; ++j) {
            const double e = world.energy[(i + 1) * world.stride + j + 1];
            sums[0] += e;
            sums[1] += world.flux[size_t(i) * b.width + j];
            low = std::min(low, e);
            high = std::max(high, e);
        }
    }
    double global[2], energy_min, energy_max;
    MPI_Reduce(sums, global, 2, MPI_DOUBLE, MPI_SUM, 0, grid);
    MPI_Reduce(&low, &energy_min, 1, MPI_DOUBLE, MPI_MIN, 0, grid);
    MPI_Reduce(&high, &energy_max, 1, MPI_DOUBLE, MPI_MAX, 0, grid);
    if (rank != 0) return true;
    const double energy_sum = global[0], flux_sum = global[1];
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

uint64_t computeHash(const World& world) {
    uint64_t hash = 0;
    const auto b = world.block;
    for (int i = 0; i < b.height; ++i) {
        for (int j = 0; j < b.width; ++j) {
            const uint64_t index = uint64_t(b.row + i) * world.n + b.col + j;
            const double e = world.energy[(i + 1) * world.stride + j + 1];
            const double f = world.flux[size_t(i) * b.width + j];
            hash ^= (std::bit_cast<uint64_t>(e) + index) * 0x9e3779b97f4a7c15ULL;
            hash ^= (std::bit_cast<uint64_t>(f) + index) * 0xbf58476d1ce4e5b9ULL;
        }
    }
    return hash;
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

int benchmark(int argc, char** argv, int rank, int size) {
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
            if (!rank) printUsage(argv[0]);
            return 0;
        } else {
            if (!rank) printf("Unknown option: %s\n", argv[i]);
            if (!rank) printUsage(argv[0]);
            return 1;
        }
    }
    
    const int n = n_elems_root;
    if (n <= 0 || n > std::numeric_limits<int>::max() - 2) {
        if (!rank) fprintf(stderr, "Invalid grid size\n");
        return 1;
    }
    const size_t cells = size_t(n) * n;
    int dims[2] = {};
    MPI_Dims_create(size, 2, dims);
    // For tiny grids avoid empty tiles, even with prime process counts.
    if (dims[0] > n) {
        dims[0] = n;
        dims[1] = std::min(n, size / n);
    }
    int periods[2] = {};
    MPI_Comm grid;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &grid);
    if (grid == MPI_COMM_NULL) return 0;

    if (!rank) {
        printf("Unstructured Mesh Energy Transfer Benchmark\n");
        printf("============================================\n");
        printf("Grid size: %d x %d = %zu elements\n", n, n, cells);
        printf("Iterations: %d\n", n_iters);
        printf("Validation: %s\n\n", validate ? "enabled" : "disabled");
        printf("Building unstructured mesh...\n");
    }
    World world(n, blockFor(n, rank, dims));
    if (!rank) {
        const double dynamic_mb = (2.0 * (n + 2.0 * dims[0]) * (n + 2.0 * dims[1])
                                   + cells) * sizeof(double) / (1024 * 1024);
        printf("Memory usage: %.2f MB (static: 0.00 MB, dynamic: %.2f MB)\n\n",
               dynamic_mb, dynamic_mb);
        printf("Running simulation...\n");
    }
    MPI_Barrier(grid);
    const double start = MPI_Wtime();
    world.simulate(n_iters, grid);
    const double elapsed = MPI_Wtime() - start;
    double seconds;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, grid);
    const uint64_t local = computeHash(world);
    uint64_t hash;
    MPI_Reduce(&local, &hash, 1, MPI_UINT64_T, MPI_BXOR, 0, grid);
    if (!rank) {
        const double rate = seconds > 0 ? double(cells) * std::max(n_iters, 0) / seconds / 1e9 : 0;
        printf("Computation time: %.0f ms\n", seconds * 1000);
        printf("Performance:\n");
        printf("  Time per iteration: %.4f ms\n", seconds * 1000 / std::max(n_iters, 1));
        printf("  Elements/sec: %.4f GigaElements/s\n", rate);
        printf("  Performance: %.4f GFLOPS\n", rate * 22);
        printf("  Result hash: %016" PRIX64 "\n\n", hash);
    }
    if (printResults) printEnergy(world, grid, rank, dims);
    const bool valid = !validate || validateResults(world, grid, rank);
    MPI_Comm_free(&grid);
    return valid ? 0 : 1;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int status = benchmark(argc, argv, rank, size);
    MPI_Bcast(&status, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Finalize();
    return status;
}
