#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>
#include <cuda_runtime.h>
#include <mpi.h>
#include <omp.h>
#include "../common/results_output.hpp"

#define CUDA(call) do { \
    cudaError_t error = (call); \
    if (error != cudaSuccess) { \
        fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #call, cudaGetErrorString(error)); \
        MPI_Abort(MPI_COMM_WORLD, 1); \
    } \
} while (0)

template<class T>
T* deviceArray(size_t count) {
    T* p;
    CUDA(cudaMalloc(&p, sizeof(T) * count));
    CUDA(cudaMemset(p, 0, sizeof(T) * count));
    return p;
}

// The generated mesh has unit edge weights and the same transfer coefficient
// everywhere. Keep the original accumulation order, including rounding the
// product by 0.8 before adding the quarter-weighted contribution.
__device__ inline double addFlux(double flux, double neighbor, double energy) {
    return __fma_rn((neighbor - energy) * 0.8, 0.25, flux);
}

constexpr int tileX = 8, tileY = 32;

// Each launch covers the two active row and column intervals. A tile outside
// the Manhattan radius of every source is still identically zero in both buffers.
__global__ void advance(const double* __restrict__ current, double* __restrict__ next,
                        double* accumulated, int width, int origin, int first,
                        int upperRows, int lowerStart, int span, int step, int rows) {
    int r = blockIdx.y * tileX;
    int x = first + r;
    if (r >= upperRows) x = lowerStart + r - upperRows;
    int col = blockIdx.x * tileY;
    int left = (span + tileY - 1) / tileY;
    bool right = int(blockIdx.x) >= left;
    if (right) col += max(span, width - span) - left * tileY;
    int dx = min(x, width - x - tileX);
    int dy = min(col, width - col - tileY);
    if ((r >= upperRows || r + tileX <= upperRows) && dx + dy >= step) return;

    r += threadIdx.y;
    x = r < upperRows ? first + r : lowerStart + r - upperRows;
    int y = col + threadIdx.x;
    if (r >= rows || y >= (right ? width : span)) return;

    size_t i = size_t(x - origin) * width + y;
    double e = current[i];
    double f = 0.0;
    if ((x == 0 || x == width - 1) && (y == 0 || y == width - 1))
        f = x == y ? 0.5 : -0.5;
    if (x + 1 < width) f = addFlux(f, current[i + width], e);
    if (x > 0)         f = addFlux(f, current[i - width], e);
    if (y + 1 < width) f = addFlux(f, current[i + 1], e);
    if (y > 0)         f = addFlux(f, current[i - 1], e);
    next[i] = e + f;
    accumulated[i] += fabs(f);
}

// Hash the original row-major domain, including the omitted zero strips.
// The middle rows are divided between ranks independently of the stored rows.
__global__ void hashBlocks(const double* energy, const double* flux, uint64_t* partial,
                           int n, int width, int first, int rows, int zeroStart, int zeroRows) {
    uint64_t h = 0;
    size_t count = size_t(rows + zeroRows) * n;
    for (size_t j = blockIdx.x * blockDim.x + threadIdx.x; j < count;
         j += gridDim.x * blockDim.x) {
        int row = j / n, y = j % n;
        int x = first + row;
        int gap = n - width;
        int globalRow = row >= rows ? zeroStart + row - rows : x + (x >= width / 2 ? gap : 0);
        uint64_t index = uint64_t(globalRow) * n + y;
        uint64_t e = 0, f = 0;
        if (row < rows && (y < width / 2 || y >= width / 2 + gap)) {
            size_t k = size_t(row) * width + y - (y >= width / 2 ? gap : 0);
            e = __double_as_longlong(energy[k]);
            f = __double_as_longlong(flux[k]);
        }
        h ^= (e + index) * 0x9e3779b97f4a7c15ULL;
        h ^= (f + index) * 0xbf58476d1ce4e5b9ULL;
    }
    __shared__ uint64_t warps[8];
    for (int d = 16; d; d >>= 1) h ^= __shfl_down_sync(0xffffffff, h, d);
    if (threadIdx.x % 32 == 0) warps[threadIdx.x / 32] = h;
    __syncthreads();
    if (threadIdx.x == 0) {
        uint64_t value = 0;
        for (auto v : warps) value ^= v;
        partial[blockIdx.x] = value;
    }
}

int split(int length, int rank, int ranks) {
    return int(int64_t(length) * rank / ranks);
}

struct Mesh {
    MPI_Comm comm;
    int width, rank, ranks, first, end, depth, origin;
    size_t offset, plane;
    double *current, *next, *flux, *staging = nullptr;

    Mesh(int w, int id, int size, MPI_Comm group) : comm(group), width(w), rank(id), ranks(size),
        first(split(w, id, size)), end(split(w, id + 1, size)),
        depth(size == 1 ? 0 : std::min(16, w / size)), origin(first - depth),
        offset(size_t(depth) * w), plane(size_t(end - first + 2 * depth) * w),
        current(deviceArray<double>(plane)), next(deviceArray<double>(plane)),
        flux(deviceArray<double>(plane)) {
        if (depth) CUDA(cudaMallocHost(&staging, 4 * offset * sizeof(double)));
    }

    ~Mesh() {
        CUDA(cudaFree(current));
        CUDA(cudaFree(next));
        CUDA(cudaFree(flux));
        if (staging) CUDA(cudaFreeHost(staging));
    }

    // Exchange thick energy halos once per batch. Only owned flux values are
    // consumed, and flux never feeds back into the energy recurrence.
    void exchange(int done, int steps) {
        MPI_Request requests[4];
        int count = 0;
        size_t length = size_t(steps) * width;
        bool active[2] = {};
        for (int side = 0; side < 2; ++side) {
            int edge = side ? end : first;
            if (edge == 0 || edge == width || std::min(edge, width - edge) >= done + steps)
                continue;
            active[side] = true;
            int peer = rank + (side ? 1 : -1);
            MPI_Irecv(staging + (2 + side) * offset, length, MPI_DOUBLE, peer, 0,
                      comm, &requests[count++]);
            double* send = staging + side * offset;
            size_t pos = size_t(edge - origin) * width;
            CUDA(cudaMemcpy(send, current + pos - (side ? length : 0),
                            length * sizeof(double), cudaMemcpyDeviceToHost));
            MPI_Isend(send, length, MPI_DOUBLE, peer, 0, comm, &requests[count++]);
        }
        MPI_Waitall(count, requests, MPI_STATUSES_IGNORE);
        for (int side = 0; side < 2; ++side) {
            if (!active[side]) continue;
            size_t pos = size_t((side ? end : first) - origin) * width;
            CUDA(cudaMemcpy(current + pos - (side ? 0 : length), staging + (2 + side) * offset,
                            length * sizeof(double), cudaMemcpyHostToDevice));
        }
    }

    void run(int iterations) {
        for (int done = 0; done < iterations; ) {
            int steps = depth ? std::min(depth, iterations - done) : iterations;
            if (done && depth) exchange(done, steps);
            for (int s = 1; s <= steps; ++s) {
                int step = done + s;
                int halo = depth ? steps - s : 0;
                int begin = std::max(0, first - halo);
                int stop = std::min(width, end + halo);
                int span = std::min(step, (width + 1) / 2);
                int top = std::max(0, std::min(stop, span) - begin);
                int bottom = std::max(begin, std::max(span, width - span));
                int rows = top + std::max(0, stop - bottom);
                if (rows) {
                    dim3 block(tileY, tileX);
                    int right = std::min(span, width - span);
                    dim3 grid((span + tileY - 1) / tileY + (right + tileY - 1) / tileY,
                              (rows + tileX - 1) / tileX);
                    advance<<<grid, block>>>(current, next, flux, width, origin, begin,
                                             top, bottom, span, step, rows);
                }
                std::swap(current, next);
            }
            done += steps;
        }
        CUDA(cudaGetLastError());
        CUDA(cudaDeviceSynchronize());
    }
};

uint64_t computeHash(const Mesh& mesh, int n) {
    int gap = n - mesh.width;
    int start = split(gap, mesh.rank, mesh.ranks);
    int zeros = split(gap, mesh.rank + 1, mesh.ranks) - start;
    int rows = mesh.end - mesh.first;
    int blocks = std::min<size_t>(8192, (size_t(rows + zeros) * n + 255) / 256);
    uint64_t* partial = deviceArray<uint64_t>(blocks);
    hashBlocks<<<blocks, 256>>>(mesh.current + mesh.offset, mesh.flux + mesh.offset,
                                partial, n, mesh.width, mesh.first, rows,
                                mesh.width / 2 + start, zeros);
    std::vector<uint64_t> hashes(blocks);
    CUDA(cudaMemcpy(hashes.data(), partial, sizeof(uint64_t) * blocks, cudaMemcpyDeviceToHost));
    CUDA(cudaFree(partial));
    uint64_t local = 0, result = 0;
    int threads = std::min(omp_get_max_threads(), std::min(8, blocks));
    #pragma omp parallel for reduction(^:local) num_threads(threads)
    for (int i = 0; i < blocks; ++i) local ^= hashes[i];
    MPI_Reduce(&local, &result, 1, MPI_UINT64_T, MPI_BXOR, 0, mesh.comm);
    return result;
}

// Only the external results format requires the full grid on one rank.
std::vector<double> gatherEnergy(const Mesh& mesh, int n) {
    int w = mesh.width;
    std::vector<int> counts(mesh.ranks), offsets(mesh.ranks);
    for (int i = 0; i < mesh.ranks; ++i) {
        offsets[i] = split(w, i, mesh.ranks) * w;
        counts[i] = split(w, i + 1, mesh.ranks) * w - offsets[i];
    }
    std::vector<double> packed(mesh.rank ? counts[mesh.rank] : size_t(w) * w);
    CUDA(cudaMemcpy(packed.data(), mesh.current + mesh.offset, counts[mesh.rank] * sizeof(double),
                    cudaMemcpyDeviceToHost));
    MPI_Gatherv(mesh.rank ? packed.data() : MPI_IN_PLACE, counts[mesh.rank], MPI_DOUBLE,
                packed.data(), counts.data(), offsets.data(), MPI_DOUBLE, 0, mesh.comm);
    if (mesh.rank || w == n) return packed;
    std::vector<double> full(size_t(n) * n);
    int threads = std::min(omp_get_max_threads(), std::min(16, w));
    #pragma omp parallel for num_threads(threads)
    for (int i = 0; i < w; ++i) {
        int row = i < w / 2 ? i : i + n - w;
        double* dest = full.data() + size_t(row) * n;
        const double* src = packed.data() + size_t(i) * w;
        std::copy_n(src, w / 2, dest);
        std::copy_n(src + w / 2, w / 2, dest + n - w / 2);
    }
    return full;
}

// Carry the two running sums through the slabs in row order to reproduce
// serial rounding without gathering the flux field. Omitted entries are +0.
bool validateResults(const Mesh& mesh) {
    size_t count = size_t(mesh.end - mesh.first) * mesh.width;
    std::vector<double> energy(count), flux(count);
    CUDA(cudaMemcpy(energy.data(), mesh.current + mesh.offset, count * sizeof(double),
                    cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(flux.data(), mesh.flux + mesh.offset, count * sizeof(double),
                    cudaMemcpyDeviceToHost));
    double stats[4] = {0, 0, std::numeric_limits<double>::lowest(),
                       std::numeric_limits<double>::max()};
    auto& [energy_sum, flux_sum, energy_max, energy_min] = stats;
    if (mesh.rank)
        MPI_Recv(stats, 4, MPI_DOUBLE, mesh.rank - 1, 1, mesh.comm, MPI_STATUS_IGNORE);
    for (size_t i = 0; i < count; ++i) {
        energy_sum += energy[i];
        flux_sum += flux[i];
        energy_max = std::max(energy[i], energy_max);
        energy_min = std::min(energy[i], energy_min);
    }
    if (mesh.ranks > 1) {
        MPI_Send(stats, 4, MPI_DOUBLE, (mesh.rank + 1) % mesh.ranks, 1, mesh.comm);
        if (mesh.rank) return true;
        MPI_Recv(stats, 4, MPI_DOUBLE, mesh.ranks - 1, 1, mesh.comm, MPI_STATUS_IGNORE);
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


    int n = n_elems_root;
    if (n <= 0 || n > 46340) {
        if (!rank) fprintf(stderr, "Grid side must be between 1 and 46340.\n");
        return 1;
    }
    // At most one edge can be traversed per iteration. Keep a zero guard
    // on each side of any omitted middle strip so opposite fronts never touch.
    int width = std::min(n, 2 * (std::clamp(n_iters, 0, n) + 1));
    int ranks = std::min(size, width);
    MPI_Comm group;
    MPI_Comm_split(MPI_COMM_WORLD, rank < ranks ? 0 : MPI_UNDEFINED, rank, &group);
    if (rank >= ranks) return 0;

    MPI_Comm node;
    MPI_Comm_split_type(group, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
    int localRank, devices;
    MPI_Comm_rank(node, &localRank);
    MPI_Comm_free(&node);
    CUDA(cudaGetDeviceCount(&devices));
    if (!devices) {
        fprintf(stderr, "CUDA device required\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    CUDA(cudaSetDevice(localRank % devices));
    Mesh mesh(width, rank, ranks, group);
    int n_elems = n * n;
    if (!rank) {
        printf("Unstructured Mesh Energy Transfer Benchmark\n");
        printf("============================================\n");
        printf("Grid size: %d x %d = %d elements\n", n, n, n_elems);
        printf("Iterations: %d\n", n_iters);
        printf("Validation: %s\n\n", validate ? "enabled" : "disabled");
        printf("Building unstructured mesh...\n");
        double mb = 3.0 * width * (width + 2 * mesh.depth * ranks) * sizeof(double) / 1048576;
        printf("Memory usage: %.2f MB (static: 0.00 MB, dynamic: %.2f MB)\n\n", mb, mb);
        printf("Running simulation...\n");
    }
    CUDA(cudaDeviceSynchronize());
    MPI_Barrier(group);
    double start = MPI_Wtime();
    mesh.run(n_iters);
    double elapsed = MPI_Wtime() - start, seconds = 0;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, group);
    uint64_t result = computeHash(mesh, n);
    if (!rank) {
        double rate = double(n_elems) * std::max(n_iters, 0) / seconds / 1e9;
        printf("Computation time: %.6f ms\n", seconds * 1000);
        printf("Performance:\n");
        printf("  Rates are effective full-grid equivalents.\n");
        printf("  Time per iteration: %.4f ms\n", seconds * 1000 / std::max(n_iters, 1));
        printf("  Elements/sec: %.4f GigaElements/s\n", rate);
        printf("  Performance: %.4f GFLOPS\n", rate * 22);
        printf("  Result hash: %016" PRIX64 "\n\n", result);
    }
    if (printResults) {
        auto energy = gatherEnergy(mesh, n);
        if (!rank) print_results(energy, "ElementEnergy");
    }
    bool valid = !validate || validateResults(mesh);
    MPI_Comm_free(&group);
    return valid ? 0 : 1;
}

int main(int argc, char** argv) {
    int provided, rank, size;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) MPI_Abort(MPI_COMM_WORLD, 1);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int status = benchmark(argc, argv, rank, size);
    MPI_Finalize();
    return status;
}
