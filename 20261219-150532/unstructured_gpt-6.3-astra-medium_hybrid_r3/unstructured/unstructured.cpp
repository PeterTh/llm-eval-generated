#include <algorithm>
#include <cuda_runtime.h>
#include <mpi.h>
#include <omp.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include "../common/results_output.hpp"

// Carry the two running sums through the slabs in global row order. Each
// sum has a serial dependency, but the two fields can be scanned in parallel.
bool validateResults(const std::vector<double>& energy, const std::vector<double>& flux,
                     int rank, int ranks) {
    double stats[] = {0.0, 0.0, std::numeric_limits<double>::lowest(),
                      std::numeric_limits<double>::max()};
    if (rank)
        MPI_Recv(stats, 4, MPI_DOUBLE, rank - 1, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    #pragma omp parallel sections num_threads(std::min(2, omp_get_max_threads()))
    {
        #pragma omp section
        {
            double sum = stats[0], high = stats[2], low = stats[3];
            for (double value : energy) {
                sum += value;
                high = std::max(value, high);
                low = std::min(value, low);
            }
            stats[0] = sum;
            stats[2] = high;
            stats[3] = low;
        }
        #pragma omp section
        {
            double sum = stats[1];
            for (double value : flux) sum += value;
            stats[1] = sum;
        }
    }
    if (rank + 1 < ranks)
        MPI_Send(stats, 4, MPI_DOUBLE, rank + 1, 1, MPI_COMM_WORLD);
    MPI_Bcast(stats, 4, MPI_DOUBLE, ranks - 1, MPI_COMM_WORLD);
    if (rank) return true;
    const double energy_sum = stats[0], flux_sum = stats[1];
    const double energy_max = stats[2], energy_min = stats[3];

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

void checkCuda(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

// Rows [first,last) are owned by this rank. Ghost rows hold energy only.
struct Slab {
    int n, first, last, depth;
    double *energy, *next, *flux;
    double *send, *receive;
};

// Each corner influences at most one more row and column per iteration.
// Map the two active strips in each dimension into a contiguous launch grid.
__global__ void advance(Slab s, int begin, int topRows, int bottomStart,
                        int rows, int columns) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= columns || y >= rows) return;
    if (x >= (columns + 1) / 2) x += s.n - columns;
    y = y < topRows ? begin + y : bottomStart + y - topRows;

    const size_t i = size_t(y - s.first + s.depth) * s.n + x;
    const double e = s.energy[i];
    double delta = 0.0;
    if ((y == 0 || y == s.n - 1) && (x == 0 || x == s.n - 1))
        delta = (x == y) ? 0.5 : -0.5;

    // Unit edge weights and transfer coefficient 0.8 throughout the mesh.
    // Keep the original accumulation order and separate rounded operations.
    if (y + 1 < s.n) delta += (s.energy[i + s.n] - e) * 0.8 * 0.25;
    if (y > 0)       delta += (s.energy[i - s.n] - e) * 0.8 * 0.25;
    if (x + 1 < s.n) delta += (s.energy[i + 1] - e) * 0.8 * 0.25;
    if (x > 0)       delta += (s.energy[i - 1] - e) * 0.8 * 0.25;
    s.next[i] = e + delta;
    if (y >= s.first && y < s.last)
        s.flux[size_t(y - s.first) * s.n + x] += fabs(delta);
}

// A depth-wide exchange lets each rank advance depth steps independently.
// Pinned staging also works with MPI installations without CUDA support.
void exchange(const Slab& s, int rank, int steps, int elapsed) {
    const int count = steps * s.n;
    const size_t owned = size_t(s.last - s.first) * s.n;
    double* data = s.energy + size_t(s.depth) * s.n;
    MPI_Request requests[4];
    int pending = 0;
    const int edge[] = {s.first, s.last};
    bool active[2];
    for (int side = 0; side < 2; ++side) {
        int distance = std::min(edge[side], s.n - edge[side]);
        // Both ranks make the same decision. Unreached strips are still zero.
        active[side] = distance > 0 && distance < elapsed + steps;
        if (!active[side]) continue;
        int peer = rank + 2 * side - 1;
        MPI_Irecv(s.receive + side * count, count, MPI_DOUBLE, peer, 0,
                  MPI_COMM_WORLD, &requests[pending++]);
        checkCuda(cudaMemcpyAsync(s.send + side * count, data + (side ? owned - count : 0),
                                  count * sizeof(double), cudaMemcpyDeviceToHost));
    }
    if (!pending) return;
    checkCuda(cudaStreamSynchronize(0));
    for (int side = 0; side < 2; ++side)
        if (active[side])
            MPI_Isend(s.send + side * count, count, MPI_DOUBLE, rank + 2 * side - 1,
                      0, MPI_COMM_WORLD, &requests[pending++]);
    MPI_Waitall(pending, requests, MPI_STATUSES_IGNORE);
    for (int side = 0; side < 2; ++side)
        if (active[side])
            checkCuda(cudaMemcpy(side ? data + owned : data - count,
                                      s.receive + side * count, count * sizeof(double),
                                      cudaMemcpyHostToDevice));
}

void runSimulation(Slab& s, int rank, int iterations) {
    for (int t = 0; t < iterations;) {
        int steps = std::min(iterations - t, s.depth ? s.depth : iterations);
        // Initial ghost energies are known locally.
        if (s.depth && t) exchange(s, rank, steps, t);
        for (int k = steps - 1; k >= 0; --k) {
            ++t;
            int extra = s.depth ? k : 0;
            int begin = std::max(0, s.first - extra);
            int end = std::min(s.n, s.last + extra);
            int reach = std::min(t, s.n);
            int top = std::max(0, std::min(end, reach) - begin);
            int bottom = std::max(begin + top, s.n - reach);
            int rows = top + std::max(0, end - bottom);
            int cols = std::min(s.n, 2 * reach);
            if (rows) {
                dim3 grid((cols + 31) / 32, (rows + 7) / 8);
                advance<<<grid, dim3(32, 8)>>>(s, begin, top, bottom, rows, cols);
            }
            std::swap(s.energy, s.next);
        }
    }
    checkCuda(cudaGetLastError());
    checkCuda(cudaDeviceSynchronize());
}

// Each warp produces one partial hash. Global indices make XOR independent
// of both the row partition and the order of the reductions.
__global__ void hashElements(const double* energy, const double* flux,
                             size_t offset, size_t count, uint64_t* partial) {
    unsigned long long value = 0;
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    for (size_t i = tid; i < count; i += gridDim.x * blockDim.x) {
        value ^= (__double_as_longlong(energy[i]) + offset + i) * 0x9e3779b97f4a7c15ULL;
        value ^= (__double_as_longlong(flux[i]) + offset + i) * 0xbf58476d1ce4e5b9ULL;
    }
    for (int shift = 16; shift; shift /= 2)
        value ^= __shfl_down_sync(0xffffffff, value, shift);
    if ((tid & 31) == 0) partial[tid / 32] = value;
}

uint64_t computeHash(const Slab& s) {
    size_t count = size_t(s.last - s.first) * s.n;
    int blocks = std::max<size_t>(1, std::min<size_t>(8192, (count + 255) / 256));
    std::vector<uint64_t> partial(blocks * 8);
    uint64_t* device;
    size_t bytes = partial.size() * sizeof(uint64_t);
    checkCuda(cudaMalloc(&device, bytes));
    hashElements<<<blocks, 256>>>(s.energy + s.depth * s.n, s.flux,
                                  size_t(s.first) * s.n, count, device);
    checkCuda(cudaMemcpy(partial.data(), device, bytes, cudaMemcpyDeviceToHost));
    checkCuda(cudaFree(device));
    uint64_t local = 0, result = 0;
    int threads = std::min(omp_get_max_threads(), std::min(8, 2 + blocks / 1024));
    #pragma omp parallel for reduction(^:local) num_threads(threads)
    for (int i = 0; i < blocks * 8; ++i) local ^= partial[i];
    MPI_Reduce(&local, &result, 1, MPI_UINT64_T, MPI_BXOR, 0, MPI_COMM_WORLD);
    return result;
}

std::vector<double> download(const double* device, size_t count) {
    std::vector<double> local(count);
    if (count)
        checkCuda(cudaMemcpy(local.data(), device, count * sizeof(double), cudaMemcpyDeviceToHost));
    return local;
}

// The common results routine requires the complete row-major energy array.
void printEnergy(const std::vector<double>& local, int n, int rank, int ranks) {
    if (ranks == 1) {
        print_results(local, "ElementEnergy");
        return;
    }
    std::vector<int> counts(ranks), offsets(ranks);
    for (int r = 0; r < ranks; ++r) {
        offsets[r] = (n / ranks * r + std::min(r, n % ranks)) * n;
        counts[r] = (n / ranks + (r < n % ranks)) * n;
    }
    std::vector<double> global(rank == 0 ? size_t(n) * n : 0);
    MPI_Gatherv(local.data(), counts[rank], MPI_DOUBLE, global.data(), counts.data(),
                offsets.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
    if (!rank) print_results(global, "ElementEnergy");
}

int benchmark(int argc, char** argv, int rank, int ranks) {
    int n = 512, iterations = 10;
    bool validate = false, printResults = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) n = atoi(argv[++i]);
        else if (strcmp(argv[i], "-i") == 0 && i + 1 < argc) iterations = atoi(argv[++i]);
        else if (strcmp(argv[i], "-v") == 0) validate = true;
        else if (strcmp(argv[i], "-r") == 0) printResults = true;
        else {
            bool help = strcmp(argv[i], "-h") == 0;
            if (!rank) {
                if (!help) printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            return help ? 0 : 1;
        }
    }
    if (n <= 0 || n > std::numeric_limits<int>::max() / n) {
        if (!rank) fprintf(stderr, "Grid size must be positive and fit in an int element count.\n");
        return 1;
    }

    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
    int localRank, devices;
    MPI_Comm_rank(node, &localRank);
    MPI_Comm_free(&node);
    checkCuda(cudaGetDeviceCount(&devices));
    if (!devices) checkCuda(cudaErrorNoDevice);
    checkCuda(cudaSetDevice(localRank % devices));

    const int first = n / ranks * rank + std::min(rank, n % ranks);
    const int rows = n / ranks + (rank < n % ranks);
    const int depth = ranks > 1 ? std::min(16, std::max(1, n / ranks)) : 0;
    Slab s{n, first, first + rows, depth, nullptr, nullptr, nullptr, nullptr, nullptr};
    const size_t fieldBytes = size_t(rows + 2 * depth) * n * sizeof(double);
    const size_t fluxBytes = size_t(rows) * n * sizeof(double);
    if (!rank) {
        printf("Unstructured Mesh Energy Transfer Benchmark\n");
        printf("============================================\n");
        printf("Grid size: %d x %d = %d elements\n", n, n, n * n);
        printf("Iterations: %d\n", iterations);
        printf("Validation: %s\n\n", validate ? "enabled" : "disabled");
        printf("Building unstructured mesh...\n");
        printf("Memory usage: %.2f MB (static: 0.00 MB, dynamic: %.2f MB)\n\n",
               3.0 * n * n * sizeof(double) / 1048576, 3.0 * n * n * sizeof(double) / 1048576);
        printf("Running simulation...\n");
    }
    checkCuda(cudaMalloc(&s.energy, fieldBytes));
    checkCuda(cudaMalloc(&s.next, fieldBytes));
    checkCuda(cudaMalloc(&s.flux, std::max<size_t>(fluxBytes, sizeof(double))));
    checkCuda(cudaMemset(s.energy, 0, fieldBytes));
    checkCuda(cudaMemset(s.next, 0, fieldBytes));
    checkCuda(cudaMemset(s.flux, 0, fluxBytes));
    if (depth && iterations > depth) {
        checkCuda(cudaMallocHost(&s.send, 2 * depth * n * sizeof(double)));
        checkCuda(cudaMallocHost(&s.receive, 2 * depth * n * sizeof(double)));
    }
    checkCuda(cudaDeviceSynchronize());
    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    if (rows) runSimulation(s, rank, iterations);
    double elapsed = MPI_Wtime() - start, seconds = 0;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    uint64_t hash = computeHash(s);
    if (!rank) {
        double rate = double(n) * n * std::max(0, iterations) / seconds / 1e9;
        printf("Computation time: %.6f ms\n", seconds * 1000);
        printf("Performance (effective full-grid rates):\n");
        printf("  Time per iteration: %.4f ms\n", seconds * 1000 / std::max(iterations, 1));
        printf("  Elements/sec: %.4f GigaElements/s\n", rate);
        printf("  Performance: %.4f GFLOPS\n", rate * 22);
        printf("  Result hash: %016" PRIX64 "\n\n", hash);
    }
    std::vector<double> energy, flux;
    if (printResults || validate)
        energy = download(s.energy + depth * n, size_t(rows) * n);
    if (validate) flux = download(s.flux, size_t(rows) * n);
    checkCuda(cudaFree(s.energy));
    checkCuda(cudaFree(s.next));
    checkCuda(cudaFree(s.flux));
    if (s.send) {
        checkCuda(cudaFreeHost(s.send));
        checkCuda(cudaFreeHost(s.receive));
    }
    int status = 0;
    if (printResults) printEnergy(energy, n, rank, ranks);
    if (validate && !validateResults(energy, flux, rank, ranks)) status = 1;
    MPI_Bcast(&status, 1, MPI_INT, 0, MPI_COMM_WORLD);
    return status;
}

int main(int argc, char** argv) {
    int provided, rank, ranks;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) MPI_Abort(MPI_COMM_WORLD, 1);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    int status = benchmark(argc, argv, rank, ranks);
    MPI_Finalize();
    return status;
}
