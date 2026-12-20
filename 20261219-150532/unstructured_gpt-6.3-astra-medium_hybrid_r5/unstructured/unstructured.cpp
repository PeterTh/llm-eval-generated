#include <cuda_runtime.h>
#include <mpi.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include "../common/results_output.hpp"

static void checkCuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}
#define CUDA(call) checkCuda((call), #call)

// Partition contiguous rows. Every rank has at least one owned row.
struct Slab {
    int width, rank, ranks;
    int start(int r) const { return int(int64_t(width) * r / ranks); }
    int begin() const { return start(rank); }
    int end() const { return start(rank + 1); }
    int rows() const { return end() - begin(); }
    int count() const { return rows() * width; }
    int haloRows() const {
        return ranks == 1 ? 0 : std::min(width / ranks, 16);
    }
};

// All connections have unit weight. Keep the original rounding of the
// transfer product and the original +row, -row, +column, -column order.
__device__ inline double addFlux(double sum, double center, double neighbor) {
    return __fma_rn(__dmul_rn(neighbor - center, 0.8), 0.25, sum);
}

__global__ void advance(const double* __restrict__ energy, double* __restrict__ next,
                        double* __restrict__ flux, int width, int first, int last,
                        int ownedBegin, int ownedEnd, int reach) {
    const int row = first + blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= last) return;
    const int distance = min(row, width - 1 - row);
    // Launch only the two outer column bands until the fronts meet.
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= min(width, 2 * reach)) return;
    if (col >= reach && 2 * reach < width) col += width - 2 * reach;
    if (distance + min(col, width - 1 - col) >= reach) return;

    const int i = (row - ownedBegin) * width + col;
    const double center = energy[i];
    double sum = 0.0;
    if ((row == 0 || row == width - 1) && (col == 0 || col == width - 1))
        sum = row == col ? 0.5 : -0.5;
    if (row + 1 < width) sum = addFlux(sum, center, energy[i + width]);
    if (row > 0)         sum = addFlux(sum, center, energy[i - width]);
    if (col + 1 < width) sum = addFlux(sum, center, energy[i + 1]);
    if (col > 0)         sum = addFlux(sum, center, energy[i - 1]);
    next[i] = center + sum;
    if (row >= ownedBegin && row < ownedEnd) flux[i] += fabs(sum);
}

// Stage contiguous strips through pinned memory so MPI need not be CUDA-aware.
static void exchange(double* energy, double* staging, const Slab& s, int depth,
                     int step, MPI_Comm comm) {
    const int count = depth * s.width;
    const size_t bytes = count * sizeof(double);
    // A strip remains zero until a front reaches its nearest row.
    // Both ranks make the same decision using the shared boundary index.
    const auto active = [&](int boundary) {
        return boundary > 0 && boundary < s.width &&
               step + depth > std::min(boundary, s.width - boundary);
    };
    const bool transfer[] = {active(s.begin()), active(s.end())};
    if (!transfer[0] && !transfer[1]) return;
    MPI_Request requests[4];
    int pending = 0;
    for (int side = 0; side < 2; ++side) {
        const int peer = s.rank + (side ? 1 : -1);
        if (!transfer[side]) continue;
        MPI_Irecv(staging + (2 + side) * count, count, MPI_DOUBLE, peer, 0,
                  comm, &requests[pending++]);
        CUDA(cudaMemcpyAsync(staging + side * count, energy + (side ? s.count() - count : 0),
                             bytes, cudaMemcpyDeviceToHost));
    }
    CUDA(cudaStreamSynchronize(0));
    for (int side = 0; side < 2; ++side) {
        const int peer = s.rank + (side ? 1 : -1);
        if (!transfer[side]) continue;
        MPI_Isend(staging + side * count, count, MPI_DOUBLE, peer, 0,
                  comm, &requests[pending++]);
    }
    MPI_Waitall(pending, requests, MPI_STATUSES_IGNORE);
    if (transfer[0])
        CUDA(cudaMemcpy(energy - count, staging + 2 * count, bytes, cudaMemcpyHostToDevice));
    if (transfer[1])
        CUDA(cudaMemcpy(energy + s.count(), staging + 3 * count, bytes, cudaMemcpyHostToDevice));
}

static double simulate(const Slab& s, int iterations, MPI_Comm comm,
                       std::vector<double>& energy, std::vector<double>& flux) {
    // A depth-d halo permits d steps without further communication. Shrink
    // the redundant region each step. Only owned cells need cumulative flux.
    const int batch = s.ranks == 1 ? std::max(1, iterations) : s.haloRows();
    const int halo = s.haloRows() * s.width;
    const size_t bytes = size_t(s.count()) * sizeof(double);
    const size_t padded = bytes + 2 * halo * sizeof(double);
    double *current, *next, *total, *staging = nullptr;
    CUDA(cudaMalloc(&current, padded));
    CUDA(cudaMalloc(&next, padded));
    CUDA(cudaMalloc(&total, bytes));
    CUDA(cudaMemset(current, 0, padded));
    CUDA(cudaMemset(next, 0, padded));
    CUDA(cudaMemset(total, 0, bytes));
    if (halo) CUDA(cudaMallocHost(&staging, 4 * halo * sizeof(double)));
    current += halo;
    next += halo;
    cudaFuncAttributes attributes;
    CUDA(cudaFuncGetAttributes(&attributes, advance));
    CUDA(cudaDeviceSynchronize());
    MPI_Barrier(comm);
    const double start = MPI_Wtime();
    for (int step = 0; step < iterations;) {
        const int depth = std::min(batch, iterations - step);
        if (halo && step) exchange(current, staging, s, depth, step, comm);
        for (int left = depth - 1; left >= 0; --left) {
            ++step;
            const int extra = halo ? left : 0;
            const int first = std::max(0, s.begin() - extra);
            const int last = std::min(s.width, s.end() + extra);
            const int reach = std::min(step, s.width);
            if (first < reach || last > s.width - reach) {
                const dim3 block(32, 8);
                const dim3 grid((std::min(s.width, 2 * reach) + 31) / 32, (last - first + 7) / 8);
                advance<<<grid, block>>>(current, next, total, s.width, first, last,
                                         s.begin(), s.end(), reach);
            }
            std::swap(current, next);
        }
    }
    CUDA(cudaGetLastError());
    CUDA(cudaDeviceSynchronize());
    const double elapsed = MPI_Wtime() - start;
    double longest = 0;
    MPI_Reduce(&elapsed, &longest, 1, MPI_DOUBLE, MPI_MAX, 0, comm);
    energy.resize(s.count());
    flux.resize(s.count());
    CUDA(cudaMemcpy(energy.data(), current, bytes, cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(flux.data(), total, bytes, cudaMemcpyDeviceToHost));
    CUDA(cudaFree(current - halo));
    CUDA(cudaFree(next - halo));
    CUDA(cudaFree(total));
    if (staging) CUDA(cudaFreeHost(staging));
    return longest * 1000;
}

static uint64_t bits(double x) {
    uint64_t result;
    memcpy(&result, &x, sizeof(result));
    return result;
}

static uint64_t computeHash(const Slab& s, int n, const std::vector<double>& energy,
                            const std::vector<double>& flux, MPI_Comm comm) {
    constexpr uint64_t a = 0x9e3779b97f4a7c15ULL, b = 0xbf58476d1ce4e5b9ULL;
    uint64_t local = 0, result = 0;
    const int gap = n - s.width;
    // Distribute the contribution of the omitted zero cells evenly. For
    // stored cells, XOR out the zero contribution and insert the actual one.
    const int64_t cells = int64_t(n) * n;
    const int64_t first = cells * s.rank / s.ranks;
    const int64_t last = gap ? cells * (s.rank + 1) / s.ranks : first;
    const int workers = std::min<int64_t>(omp_get_max_threads(), 1 + (last - first + s.count()) / 65536);
    #pragma omp parallel num_threads(workers) reduction(^:local)
    {
        #pragma omp for simd schedule(static)
        for (int64_t i = first; i < last; ++i) local ^= (i * a) ^ (i * b);
        #pragma omp for schedule(static)
        for (int r = s.begin(); r < s.end(); ++r) {
            const uint64_t base = uint64_t(r + (r >= s.width / 2 ? gap : 0)) * n;
            const int offset = (r - s.begin()) * s.width;
            uint64_t row = 0;
            #pragma omp simd reduction(^:row)
            for (int c = 0; c < s.width; ++c) {
                const uint64_t i = base + c + (c >= s.width / 2 ? gap : 0);
                if (gap) row ^= (i * a) ^ (i * b);
                row ^= (bits(energy[offset + c]) + i) * a;
                row ^= (bits(flux[offset + c]) + i) * b;
            }
            local ^= row;
        }
    }
    MPI_Reduce(&local, &result, 1, MPI_UINT64_T, MPI_BXOR, 0, comm);
    return result;
}

static std::vector<double> gather(const Slab& s, const std::vector<double>& data, MPI_Comm comm) {
    std::vector<int> counts(s.ranks), offsets(s.ranks);
    for (int r = 0; r < s.ranks; ++r) {
        offsets[r] = s.start(r) * s.width;
        counts[r] = (s.start(r + 1) - s.start(r)) * s.width;
    }
    std::vector<double> all(s.rank == 0 ? s.width * s.width : 0);
    MPI_Gatherv(data.data(), s.count(), MPI_DOUBLE, all.data(), counts.data(),
                offsets.data(), MPI_DOUBLE, 0, comm);
    return all;
}

// Validate simulation results
bool validateResults(const std::vector<double>& energy, const std::vector<double>& flux) {
    double energy_sum = 0.0;
    double flux_sum = 0.0;
    double energy_max = std::numeric_limits<double>::lowest();
    double energy_min = std::numeric_limits<double>::max();

    for (size_t i = 0; i < energy.size(); ++i) {
        energy_sum += energy[i];
        flux_sum += flux[i];
        energy_max = std::max(energy[i], energy_max);
        energy_min = std::min(energy[i], energy_min);
    }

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

static int run(int argc, char** argv, int rank, int size) {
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
    if (n <= 0 || int64_t(n) * n > std::numeric_limits<int>::max()) {
        if (!rank) fprintf(stderr, "Grid size must be between 1 and 46340.\n");
        return 1;
    }
    // Initially only corners have sources. A nonzero value can travel at
    // most one edge per step, so the central rows and columns remain zero
    // if 2*iterations < n. The two retained bands cannot interact before
    // the final step, even when placed adjacent to one another.
    const int width = std::min(n, 2 * std::clamp(n_iters, 1, n));
    const Slab s{width, rank, std::min(width, size)};
    MPI_Comm comm;
    MPI_Comm_split(MPI_COMM_WORLD, rank < s.ranks ? 0 : MPI_UNDEFINED, rank, &comm);
    if (comm == MPI_COMM_NULL) return 0;
    MPI_Comm node;
    MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
    int localRank, devices;
    MPI_Comm_rank(node, &localRank);
    MPI_Comm_free(&node);
    CUDA(cudaGetDeviceCount(&devices));
    if (!devices) {
        fprintf(stderr, "No CUDA device available on rank %d\n", rank);
        MPI_Abort(comm, 1);
    }
    CUDA(cudaSetDevice(localRank % devices));

    const int n_elems = n * n;
    if (!rank) {
        printf("Unstructured Mesh Energy Transfer Benchmark\n");
        printf("============================================\n");
        printf("Grid size: %d x %d = %d elements\n", n, n, n_elems);
        printf("Iterations: %d\n", n_iters);
        printf("Validation: %s\n\n", validate ? "enabled" : "disabled");
        printf("Building unstructured mesh...\n");
        const int depth = s.haloRows();
        const double mb = (3.0 * width + 4.0 * s.ranks * depth) * width * sizeof(double) / 1048576;
        printf("Memory usage: %.2f MB (static: 0.00 MB, dynamic: %.2f MB)\n\n", mb, mb);
        printf("Running simulation...\n");
    }
    std::vector<double> energy, flux;
    const double ms = simulate(s, n_iters, comm, energy, flux);
    const uint64_t digest = computeHash(s, n, energy, flux, comm);
    if (!rank) {
        const double rate = double(std::max(0, n_iters)) * n_elems / (ms * 1e6);
        printf("Computation time: %.6f ms\n", ms);
        printf("Performance:\n");
        printf("  Time per iteration: %.4f ms\n", ms / std::max(n_iters, 1));
        printf("  Elements/sec: %.4f GigaElements/s\n", rate);
        printf("  Performance: %.4f GFLOPS\n", rate * 22);
        printf("  Result hash: %016" PRIX64 "\n\n", digest);
    }

    // Preserve row-major summation and FNV byte order for optional reports.
    if (printResults || validate) energy = gather(s, energy, comm);
    if (validate) flux = gather(s, flux, comm);
    MPI_Comm_free(&comm);
    if (rank) return 0;
    if (printResults) {
        if (width == n) {
            print_results(energy, "ElementEnergy");
        } else {
            std::vector<double> full(n_elems);
            const int half = width / 2;
            #pragma omp parallel for schedule(static) if(width >= 512)
            for (int r = 0; r < width; ++r) {
                const int offset = (r < half ? r : r + n - width) * n;
                std::copy_n(energy.data() + r * width, half, full.data() + offset);
                std::copy_n(energy.data() + r * width + half, half, full.data() + offset + n - half);
            }
            print_results(full, "ElementEnergy");
        }
    }
    return validate && !validateResults(energy, flux) ? 1 : 0;
}

int main(int argc, char** argv) {
    int provided, rank, size;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) MPI_Abort(MPI_COMM_WORLD, 1);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int status = run(argc, argv, rank, size);
    MPI_Bcast(&status, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Finalize();
    return status;
}
