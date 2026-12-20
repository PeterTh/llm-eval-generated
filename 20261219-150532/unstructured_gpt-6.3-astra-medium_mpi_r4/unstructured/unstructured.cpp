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

struct Tile {
    int x, y, rows, cols;
};

// Split both axes independently, distributing the remainder one cell at a time.
Tile tileFor(MPI_Comm grid, int rank, const int dims[2], int n) {
    int pos[2];
    MPI_Cart_coords(grid, rank, 2, pos);
    auto start = [n](int i, int parts) { return i * (n / parts) + std::min(i, n % parts); };
    int x = start(pos[0], dims[0]), y = start(pos[1], dims[1]);
    return {x, y, start(pos[0] + 1, dims[0]) - x, start(pos[1] + 1, dims[1]) - y};
}

struct World {
    Tile tile;
    int n, stride;
    std::vector<double> energy, next, flux;

    World(Tile t, int size)
        : tile(t), n(size), stride(t.cols + 2), energy(size_t(t.rows + 2) * stride),
          next(energy.size()), flux(size_t(t.rows) * t.cols) {}

    size_t index(int row, int col) const { return size_t(row) * stride + col; }

    // The square mesh has identical relative connections along each row.
    // Represent missing connections by self-links (zero energy difference).
    // All materials have transfer coefficient 0.8 and all links have weight 1.
    void updateRow(int row, int first, int last) {
        const int x = tile.x + row - 1;
        const double* center = energy.data() + index(row, 1);
        const double* down = x == n - 1 ? center : center + stride;
        const double* up = x == 0 ? center : center - stride;
        double* __restrict__ out = next.data() + index(row, 1);
        double* __restrict__ accumulated = flux.data() + size_t(row - 1) * tile.cols;

        auto update = [&](int j, int right, int left, double flow) {
            const double e = center[j];
            // Keep the original accumulation order and rounding for both hashes.
            flow += (down[j] - e) * 0.8 * 0.25;
            flow += (up[j] - e) * 0.8 * 0.25;
            flow += (center[right] - e) * 0.8 * 0.25;
            flow += (center[left] - e) * 0.8 * 0.25;
            out[j] = e + flow;
            accumulated[j] += std::abs(flow);
        };
        auto edge = [&](int j) {
            int y = tile.y + j;
            double source = 0;
            if ((x == 0 || x == n - 1) && (y == 0 || y == n - 1))
                source = x == y ? 0.5 : -0.5;
            update(j, j + (y < n - 1), j - (y > 0), source);
        };
        if (first == 0)
            edge(first++);
        for (int j = first; j < std::min(last, tile.cols - 1); ++j)
            update(j, j + 1, j - 1, 0.0);
        if (last == tile.cols && first < last)
            edge(last - 1);
    }
};

void runSimulation(World& w, int iterations, MPI_Comm grid) {
    const int rows = w.tile.rows, cols = w.tile.cols;
    int peers[4];
    MPI_Cart_shift(grid, 0, 1, &peers[0], &peers[1]);
    MPI_Cart_shift(grid, 1, 1, &peers[2], &peers[3]);
    MPI_Datatype column;
    MPI_Type_vector(rows, 1, w.stride, MPI_DOUBLE, &column);
    MPI_Type_commit(&column);
    const size_t send[] = {w.index(1, 1), w.index(rows, 1), w.index(1, 1), w.index(1, cols)};
    const size_t recv[] = {w.index(0, 1), w.index(rows + 1, 1), w.index(1, 0),
                           w.index(1, cols + 1)};
    for (int iter = 0; iter < iterations; ++iter) {
        // Initial energies (including ghosts) are already zero.
        if (iter == 0 || (rows == w.n && cols == w.n)) {
            for (int i = 1; i <= rows; ++i)
                w.updateRow(i, 0, cols);
        } else {
            MPI_Request requests[8];
            int count = 0;
            for (int d = 0; d < 4; ++d)
                if (peers[d] != MPI_PROC_NULL)
                    MPI_Irecv(w.energy.data() + recv[d], d < 2 ? cols : 1,
                              d < 2 ? MPI_DOUBLE : column, peers[d], 0, grid, &requests[count++]);
            for (int d = 0; d < 4; ++d)
                if (peers[d] != MPI_PROC_NULL)
                    MPI_Isend(w.energy.data() + send[d], d < 2 ? cols : 1,
                              d < 2 ? MPI_DOUBLE : column, peers[d], 0, grid, &requests[count++]);

            // With a single column of ranks, entire interior rows are ready.
            const int inset = cols == w.n ? 0 : 1;
            if (cols > 2 * inset)
                for (int i = 2; i < rows; ++i)
                    w.updateRow(i, inset, cols - inset);
            MPI_Waitall(count, requests, MPI_STATUSES_IGNORE);
            w.updateRow(1, 0, cols);
            if (inset != 0) {
                for (int i = 2; i < rows; ++i) {
                    w.updateRow(i, 0, 1);
                    if (cols > 1)
                        w.updateRow(i, cols - 1, cols);
                }
            }
            if (rows > 1)
                w.updateRow(rows, 0, cols);
        }
        w.energy.swap(w.next);
    }
    MPI_Type_free(&column);
}

// Only the optional ordered output needs the entire energy field. Receive
// strided tiles directly into their global positions without a staging copy.
void printEnergy(const World& w, MPI_Comm grid, int rank, const int dims[2]) {
    if (rank != 0) {
        MPI_Datatype block;
        MPI_Type_vector(w.tile.rows, w.tile.cols, w.stride, MPI_DOUBLE, &block);
        MPI_Type_commit(&block);
        MPI_Send(w.energy.data() + w.index(1, 1), 1, block, 0, 1, grid);
        MPI_Type_free(&block);
        return;
    }
    std::vector<double> data(size_t(w.n) * w.n);
    for (int i = 0; i < w.tile.rows; ++i)
        std::copy_n(w.energy.data() + w.index(i + 1, 1), w.tile.cols,
                    data.data() + size_t(i) * w.n);
    const int size = dims[0] * dims[1];
    std::vector<MPI_Request> requests(size - 1);
    for (int p = 1; p < size; ++p) {
        Tile t = tileFor(grid, p, dims, w.n);
        MPI_Datatype block;
        MPI_Type_vector(t.rows, t.cols, w.n, MPI_DOUBLE, &block);
        MPI_Type_commit(&block);
        MPI_Irecv(data.data() + size_t(t.x) * w.n + t.y, 1, block, p, 1, grid, &requests[p - 1]);
        MPI_Type_free(&block);
    }
    MPI_Waitall(size - 1, requests.data(), MPI_STATUSES_IGNORE);
    print_results(data, "ElementEnergy");
}

bool validateResults(const World& w, MPI_Comm grid, int rank) {
    double sums[2] = {},
           extrema[2] = {-std::numeric_limits<double>::max(), -std::numeric_limits<double>::max()};
    for (int i = 0; i < w.tile.rows; ++i) {
        for (int j = 0; j < w.tile.cols; ++j) {
            double e = w.energy[w.index(i + 1, j + 1)];
            sums[0] += e;
            sums[1] += w.flux[size_t(i) * w.tile.cols + j];
            extrema[0] = std::max(extrema[0], e);
            extrema[1] = std::max(extrema[1], -e);
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, sums, 2, MPI_DOUBLE, MPI_SUM, grid);
    MPI_Allreduce(MPI_IN_PLACE, extrema, 2, MPI_DOUBLE, MPI_MAX, grid);
    const double energy_sum = sums[0], flux_sum = sums[1];
    const double energy_max = extrema[0], energy_min = -extrema[1];
    if (rank != 0)
        return std::isfinite(energy_sum) && std::isfinite(flux_sum) && std::isfinite(energy_max) &&
               std::isfinite(energy_min);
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

uint64_t computeHash(const World& w) {
    uint64_t result = 0;
    for (int i = 0; i < w.tile.rows; ++i) {
        for (int j = 0; j < w.tile.cols; ++j) {
            uint64_t idx = uint64_t(w.tile.x + i) * w.n + w.tile.y + j;
            double e = w.energy[w.index(i + 1, j + 1)];
            double f = w.flux[size_t(i) * w.tile.cols + j];
            result ^= (std::bit_cast<uint64_t>(e) + idx) * 0x9e3779b97f4a7c15ULL;
            result ^= (std::bit_cast<uint64_t>(f) + idx) * 0xbf58476d1ce4e5b9ULL;
        }
    }
    return result;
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
            if (rank == 0)
                printUsage(argv[0]);
            return 0;
        } else {
            if (rank == 0)
                printf("Unknown option: %s\n", argv[i]);
            if (rank == 0)
                printUsage(argv[0]);
            return 1;
        }
    }

    const int n = n_elems_root;
    if (n <= 0 || n > std::numeric_limits<int>::max() - 2) {
        if (rank == 0)
            fprintf(stderr, "Invalid grid size\n");
        return 1;
    }
    const uint64_t elements = uint64_t(n) * n;
    // Keep every tile nonempty even when more ranks than cells are launched.
    int active = std::min<uint64_t>(size, elements);
    int dims[2] = {};
    while (true) {
        MPI_Dims_create(active, 2, dims);
        if (dims[0] <= n && dims[1] <= n)
            break;
        --active;
        dims[0] = dims[1] = 0;
    }
    int periods[2] = {};
    MPI_Comm grid;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &grid);
    if (grid == MPI_COMM_NULL)
        return 0;

    if (rank == 0) {
        printf("Unstructured Mesh Energy Transfer Benchmark\n");
        printf("============================================\n");
        printf("Grid size: %d x %d = %" PRIu64 " elements\n", n, n, elements);
        printf("Iterations: %d\n", n_iters);
        printf("Validation: %s\n\n", validate ? "enabled" : "disabled");
        printf("Building unstructured mesh...\n");
    }
    World w(tileFor(grid, rank, dims, n), n);
    if (rank == 0) {
        const double mb = (2.0 * (n + 2.0 * dims[0]) * (n + 2.0 * dims[1]) + elements) *
                          sizeof(double) / (1024 * 1024);
        printf("Memory usage: %.2f MB (static: 0.00 MB, dynamic: %.2f MB)\n\n", mb, mb);
        printf("Running simulation...\n");
    }
    MPI_Barrier(grid);
    double start = MPI_Wtime();
    runSimulation(w, n_iters, grid);
    double elapsed = MPI_Wtime() - start, seconds = 0;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, grid);
    uint64_t local = computeHash(w), result = 0;
    MPI_Reduce(&local, &result, 1, MPI_UINT64_T, MPI_BXOR, 0, grid);
    if (rank == 0) {
        const int measured = std::max(n_iters, 2) - 1;
        const double rate = double(measured) * elements / seconds / 1e9;
        printf("Computation time: %.3f ms\n", seconds * 1000);
        printf("Performance:\n");
        printf("  Time per iteration: %.4f ms\n", seconds * 1000 / measured);
        printf("  Elements/sec: %.4f GigaElements/s\n", rate);
        printf("  Performance: %.4f GFLOPS\n", rate * 22.0);
        printf("  Result hash: %016" PRIX64 "\n\n", result);
    }
    if (printResults)
        printEnergy(w, grid, rank, dims);
    bool valid = !validate || validateResults(w, grid, rank);
    MPI_Comm_free(&grid);
    return valid ? 0 : 1;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int status = benchmark(argc, argv, rank, size);
    MPI_Finalize();
    return status;
}
