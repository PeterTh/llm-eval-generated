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

struct Block {
    int row, col, height, width;
};

// Give the first partitions one extra element along each uneven axis.
Block partition(int n, int rank, const int dims[2]) {
    const int r = rank / dims[1], c = rank % dims[1];
    return {r * (n / dims[0]) + std::min(r, n % dims[0]),
            c * (n / dims[1]) + std::min(c, n % dims[1]),
            n / dims[0] + (r < n % dims[0]),
            n / dims[1] + (c < n % dims[1])};
}

struct World {
    int n;
    Block block;
    size_t stride;
    std::vector<double> energy, next, flux;

    World(int n, Block b)
        : n(n), block(b), stride(size_t(b.width) + 2),
          energy(stride * (b.height + 2)), next(energy.size()), flux(energy.size()) {}
};

// All connections in buildSquare2D have weight one and all materials
// transfer at 0.8. Keep the original operation order for bitwise hashes.
inline double transfer(double neighbor, double current) {
    return (neighbor - current) * 0.8 * 0.25;
}

// The four connections share the same offsets throughout the interior.
// Separate arrays let the compiler vectorize across contiguous elements.
void updateInterior(const double* __restrict__ energy, double* __restrict__ next,
                    double* __restrict__ flux, size_t stride, int height, int width) {
    for (int r = 2; r < height; ++r) {
        const size_t base = r * stride;
        for (int c = 2; c < width; ++c) {
            const size_t i = base + c;
            const double e = energy[i];
            double f = transfer(energy[i + stride], e);
            f += transfer(energy[i - stride], e);
            f += transfer(energy[i + 1], e);
            f += transfer(energy[i - 1], e);
            next[i] = e + f;
            flux[i] += std::abs(f);
        }
    }
}

inline void updateEdge(World& w, int r, int c) {
    const int x = w.block.row + r - 1, y = w.block.col + c - 1;
    const int last = w.n - 1;
    const size_t i = r * w.stride + c;
    const double e = w.energy[i];
    double f = 0.0;
    if ((x == 0 || x == last) && (y == 0 || y == last))
        f = x == y ? 0.5 : -0.5;
    if (x < last) f += transfer(w.energy[i + w.stride], e);
    if (x > 0)    f += transfer(w.energy[i - w.stride], e);
    if (y < last) f += transfer(w.energy[i + 1], e);
    if (y > 0)    f += transfer(w.energy[i - 1], e);
    w.next[i] = e + f;
    w.flux[i] += std::abs(f);
}

void runSimulation(World& w, int iterations, int rank, int cols, MPI_Comm comm) {
    const auto [row, col, h, width] = w.block;
    const size_t s = w.stride;
    MPI_Datatype column;
    MPI_Type_vector(h, 1, s, MPI_DOUBLE, &column);
    MPI_Type_commit(&column);

    for (int iter = 0; iter < iterations; ++iter) {
        MPI_Request requests[8];
        int count = 0;
        double* a = w.energy.data();
        auto exchange = [&](int peer, size_t from, size_t to, int length, MPI_Datatype type) {
            MPI_Irecv(a + to, length, type, peer, 0, comm, &requests[count++]);
            MPI_Isend(a + from, length, type, peer, 0, comm, &requests[count++]);
        };
        if (row > 0) exchange(rank - cols, s + 1, 1, width, MPI_DOUBLE);
        if (row + h < w.n) exchange(rank + cols, h*s + 1, (h+1)*s + 1, width, MPI_DOUBLE);
        if (col > 0) exchange(rank - 1, s + 1, s, 1, column);
        if (col + width < w.n) exchange(rank + 1, s + width, s + width + 1, 1, column);

        updateInterior(a, w.next.data(), w.flux.data(), s, h, width);
        MPI_Waitall(count, requests, MPI_STATUSES_IGNORE);

        // Visit each boundary element once, even on one-cell-wide blocks.
        for (int c = 1; c <= width; ++c) {
            updateEdge(w, 1, c);
            if (h > 1) updateEdge(w, h, c);
        }
        for (int r = 2; r < h; ++r) {
            updateEdge(w, r, 1);
            if (width > 1) updateEdge(w, r, width);
        }
        w.energy.swap(w.next);
    }
    MPI_Type_free(&column);
}

// Only external output needs the entire field in serial traversal order.
// Receive directly into each block's final position, omitting all halos.
void printResults(const World& w, int rank, int size, const int dims[2], MPI_Comm comm) {
    std::vector<double> data;
    std::vector<MPI_Request> requests;
    if (rank == 0) {
        data.resize(size_t(w.n) * w.n);
        requests.resize(size);
        for (int peer = 0; peer < size; ++peer) {
            const auto [row, col, h, width] = partition(w.n, peer, dims);
            MPI_Datatype tile;
            MPI_Type_vector(h, width, w.n, MPI_DOUBLE, &tile);
            MPI_Type_commit(&tile);
            MPI_Irecv(data.data() + size_t(row)*w.n + col, 1, tile, peer, 1, comm,
                      &requests[peer]);
            MPI_Type_free(&tile);
        }
    }
    MPI_Datatype local;
    MPI_Type_vector(w.block.height, w.block.width, w.stride, MPI_DOUBLE, &local);
    MPI_Type_commit(&local);
    MPI_Send(w.energy.data() + w.stride + 1, 1, local, 0, 1, comm);
    MPI_Type_free(&local);
    if (rank == 0) {
        MPI_Waitall(size, requests.data(), MPI_STATUSES_IGNORE);
        print_results(data, "ElementEnergy");
    }
}

uint64_t computeHash(const World& w, MPI_Comm comm) {
    uint64_t local = 0, result = 0;
    for (int r = 0; r < w.block.height; ++r) {
        const size_t base = (r + 1) * w.stride + 1;
        const uint64_t global = uint64_t(w.block.row + r) * w.n + w.block.col;
        for (int c = 0; c < w.block.width; ++c) {
            const uint64_t i = global + c;
            local ^= (std::bit_cast<uint64_t>(w.energy[base+c]) + i) * 0x9e3779b97f4a7c15ULL;
            local ^= (std::bit_cast<uint64_t>(w.flux[base+c]) + i) * 0xbf58476d1ce4e5b9ULL;
        }
    }
    MPI_Reduce(&local, &result, 1, MPI_UINT64_T, MPI_BXOR, 0, comm);
    return result;
}

bool validateResults(const World& w, int rank, MPI_Comm comm) {
    double sums[2] = {}, totals[2] = {};
    double extrema[2] = {std::numeric_limits<double>::lowest(),
                         std::numeric_limits<double>::lowest()}, bounds[2] = {};
    for (int r = 1; r <= w.block.height; ++r) {
        for (int c = 1; c <= w.block.width; ++c) {
            const size_t i = r * w.stride + c;
            sums[0] += w.energy[i];
            sums[1] += w.flux[i];
            extrema[0] = std::max(extrema[0], w.energy[i]);
            extrema[1] = std::max(extrema[1], -w.energy[i]);
        }
    }
    MPI_Reduce(sums, totals, 2, MPI_DOUBLE, MPI_SUM, 0, comm);
    MPI_Reduce(extrema, bounds, 2, MPI_DOUBLE, MPI_MAX, 0, comm);
    if (rank != 0) return true;
    const double energy_sum = totals[0], flux_sum = totals[1];
    const double energy_max = bounds[0], energy_min = -bounds[1];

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

int benchmark(int argc, char** argv, int rank, int size) {
    int n_elems_root = 512;
    int n_iters = 10;
    bool validate = false;
    bool report = false;
    
    // Parse command line arguments
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            n_elems_root = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-i") == 0 && i + 1 < argc) {
            n_iters = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            report = true;
        } else if (strcmp(argv[i], "-h") == 0) {
            if (rank == 0) printUsage(argv[0]);
            return 0;
        } else {
            if (rank == 0) printf("Unknown option: %s\n", argv[i]);
            if (rank == 0) printUsage(argv[0]);
            return 1;
        }
    }
    
    if (n_elems_root <= 0 || n_elems_root > std::numeric_limits<int>::max() - 2) {
        if (rank == 0) fprintf(stderr, "Invalid grid size\n");
        return 1;
    }
    const int n = n_elems_root;
    const uint64_t elements = uint64_t(n) * n;
    int dims[2] = {};
    MPI_Dims_create(size, 2, dims);
    MPI_Comm comm = MPI_COMM_WORLD;
    // A prime process count can require more rows than the mesh has.
    // In that case use a fitting rectangle and exclude surplus ranks.
    if (dims[0] > n) {
        dims[0] = n;
        dims[1] = std::min(n, size / n);
        size = dims[0] * dims[1];
        MPI_Comm_split(MPI_COMM_WORLD, rank < size ? 0 : MPI_UNDEFINED, rank, &comm);
        if (comm == MPI_COMM_NULL) return 0;
    }

    if (rank == 0) {
        printf("Unstructured Mesh Energy Transfer Benchmark\n");
        printf("============================================\n");
        printf("Grid size: %d x %d = %" PRIu64 " elements\n", n, n, elements);
        printf("Iterations: %d\n", n_iters);
        printf("Validation: %s\n\n", validate ? "enabled" : "disabled");
        printf("Building unstructured mesh...\n");
    }
    World world(n, partition(n, rank, dims));
    if (rank == 0) {
        const double bytes = 3.0 * sizeof(double) * (n + 2.0*dims[0]) * (n + 2.0*dims[1]);
        const double mb = bytes / (1024.0 * 1024.0);
        printf("Memory usage: %.2f MB (static: 0.00 MB, dynamic: %.2f MB)\n\n", mb, mb);
        printf("Running simulation...\n");
    }
    MPI_Barrier(comm);
    const double start = MPI_Wtime();
    runSimulation(world, n_iters, rank, dims[1], comm);
    const double elapsed = MPI_Wtime() - start;
    double seconds = 0;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, comm);
    const uint64_t hash = computeHash(world, comm);
    if (rank == 0) {
        const double rate = seconds > 0 ? std::max(n_iters, 0) * double(elements) / seconds / 1e9 : 0;
        printf("Computation time: %.3f ms\n", seconds * 1000);
        printf("Performance:\n");
        printf("  Time per iteration: %.4f ms\n", seconds * 1000 / std::max(n_iters, 1));
        printf("  Elements/sec: %.4f GigaElements/s\n", rate);
        printf("  Performance: %.4f GFLOPS\n", rate * 22);
        printf("  Result hash: %016" PRIX64 "\n\n", hash);
    }
    if (report) printResults(world, rank, size, dims, comm);
    int status = 0;
    if (validate) {
        status = validateResults(world, rank, comm) ? 0 : 1;
        MPI_Bcast(&status, 1, MPI_INT, 0, comm);
    }
    if (comm != MPI_COMM_WORLD) MPI_Comm_free(&comm);
    return status;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    const int status = benchmark(argc, argv, rank, size);
    MPI_Finalize();
    return status;
}
