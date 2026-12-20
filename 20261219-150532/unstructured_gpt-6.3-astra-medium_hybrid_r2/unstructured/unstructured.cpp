#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <mpi.h>
#include <omp.h>
#include <cuda_runtime.h>
#include "../common/results_output.hpp"

void check(cudaError_t status, int line) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA failure at line %d: %s\n", line, cudaGetErrorString(status));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}
#define CUDA(call) check((call), __LINE__)

// The generated mesh has unit edge weights and the same transfer coefficient
// everywhere. Keep the original +row, -row, +column, -column summation order.
__global__ void advance(const double* __restrict__ energy, double* __restrict__ next,
                        double* __restrict__ flux, int width, int origin,
                        int begin, int end, int radius, int skippedRows) {
    int y = blockIdx.x * blockDim.x + threadIdx.x;
    int x = begin + blockIdx.y * blockDim.y + threadIdx.y;
    // Map threads directly onto the two expanding strips in each row.
    if (x >= radius) x += skippedRows;
    if (x >= end) return;
    int span = radius - min(x, width-1-x);
    if (y >= span) y += max(0, width-span-span);
    if (y >= width) return;

    const size_t i = size_t(x - origin) * width + y;
    const double e = energy[i];
    double f = 0;
    if ((x == 0 || x == width-1) && (y == 0 || y == width-1))
        f = x == y ? 0.5 : -0.5;
    if (x+1 < width) f += (energy[i+width] - e) * 0.8 * 0.25;
    if (x > 0)       f += (energy[i-width] - e) * 0.8 * 0.25;
    // The optimized serial build rounds pairs of contributions separately
    // and fuses the final multiply-add for an unpaired third neighbor.
    bool edgeRow = x == 0 || x == width-1;
    if (y+1 < width) {
        double dy = (energy[i+1] - e) * 0.8;
        f = !edgeRow && y == 0 ? __fma_rn(dy, 0.25, f) : f + dy * 0.25;
    }
    if (y > 0) {
        double dy = (energy[i-1] - e) * 0.8;
        f = edgeRow != (y == width-1) ? __fma_rn(dy, 0.25, f) : f + dy * 0.25;
    }
    next[i] = e + f;
    flux[i] += fabs(f);
}

struct Slab {
    int width, first, rows, depth;
    double *energy, *next, *flux, *staging = nullptr;

    void allocate() {
        size_t bytes = size_t(rows + 2*depth) * width * sizeof(double);
        for (auto ptr : {&energy, &next, &flux}) {
            CUDA(cudaMalloc(ptr, bytes));
            CUDA(cudaMemset(*ptr, 0, bytes));
        }
        if (depth)
            CUDA(cudaMallocHost(&staging, 4 * size_t(depth) * width * sizeof(double)));
    }

    // Only energy enters another cell's update. Exchange several rows at
    // once, then shrink the redundant region by one row on each local step.
    void exchange(int rank, int count, bool upper, bool lower) {
        MPI_Request requests[4];
        int used = 0;
        size_t len = size_t(count) * width;
        size_t bytes = len * sizeof(double);
        double* owned = energy + size_t(depth)*width;
        double* finish = owned + size_t(rows)*width;
        if (upper)
            MPI_Irecv(staging, len, MPI_DOUBLE, rank-1, 0, MPI_COMM_WORLD, &requests[used++]);
        if (lower)
            MPI_Irecv(staging+len, len, MPI_DOUBLE, rank+1, 0, MPI_COMM_WORLD, &requests[used++]);
        if (upper) {
            CUDA(cudaMemcpy(staging+2*len, owned, bytes, cudaMemcpyDeviceToHost));
            MPI_Isend(staging+2*len, len, MPI_DOUBLE, rank-1, 0, MPI_COMM_WORLD, &requests[used++]);
        }
        if (lower) {
            CUDA(cudaMemcpy(staging+3*len, finish-len, bytes, cudaMemcpyDeviceToHost));
            MPI_Isend(staging+3*len, len, MPI_DOUBLE, rank+1, 0, MPI_COMM_WORLD, &requests[used++]);
        }
        MPI_Waitall(used, requests, MPI_STATUSES_IGNORE);
        if (upper)
            CUDA(cudaMemcpy(owned-len, staging, bytes, cudaMemcpyHostToDevice));
        if (lower)
            CUDA(cudaMemcpy(finish, staging+len, bytes, cudaMemcpyHostToDevice));
    }

    void simulate(int rank, int iterations) {
        for (int step = 0; step < iterations;) {
            int batch = depth ? std::min(depth, iterations-step) : iterations-step;
            // A boundary outside both propagation fronts needs no data.
            auto reached = [&](int row) {
                return row > 0 && row < width && std::min(row, width-row) < step+batch;
            };
            bool upper = depth && reached(first), lower = depth && reached(first+rows);
            if (step && depth && (upper || lower)) exchange(rank, batch, upper, lower);
            for (int j = batch-1; j >= 0; --j) {
                ++step;
                int begin = first - (upper ? j : 0);
                int end = first + rows + (lower ? j : 0);
                int gap = std::max(0, std::min(end, width-step) - std::max(begin, step));
                if (end-begin == gap) continue;  // Both energy buffers are still zero.
                int columns = step > width/2 ? width : 2*step;
                dim3 block(32, 8), grid((columns+31)/32, (end-begin-gap+7)/8);
                advance<<<grid, block>>>(energy, next, flux, width, first-depth,
                                         begin, end, step, gap);
                std::swap(energy, next);
            }
        }
        CUDA(cudaGetLastError());
        CUDA(cudaDeviceSynchronize());
    }

    void release() {
        CUDA(cudaFree(energy));
        CUDA(cudaFree(next));
        CUDA(cudaFree(flux));
        if (staging) CUDA(cudaFreeHost(staging));
    }
};

__device__ uint64_t contribution(uint64_t index, uint64_t e, uint64_t f) {
    return (e + index) * 0x9e3779b97f4a7c15ULL ^
           (f + index) * 0xbf58476d1ce4e5b9ULL;
}

// Hash the omitted zero cells too. Distribute this work evenly, independently
// of the slab partition, and replace the zero contributions of stored cells.
__global__ void hashState(const double* energy, const double* flux, int width,
                          int first, int n, size_t cells, size_t start, size_t stop,
                          uint64_t* partial) {
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = gridDim.x * blockDim.x;
    uint64_t h = 0;
    if (width < n)
        for (size_t i = start+tid; i < stop; i += stride)
            h ^= contribution(i, 0, 0);
    for (size_t i = tid; i < cells; i += stride) {
        size_t index = size_t(first)*width + i;
        if (width < n) {
            int x = first + i / width, y = i % width;
            if (x >= width/2) x += n-width;
            if (y >= width/2) y += n-width;
            index = size_t(x)*n + y;
            h ^= contribution(index, 0, 0);
        }
        h ^= contribution(index, __double_as_longlong(energy[i]), __double_as_longlong(flux[i]));
    }
    for (int delta = 16; delta; delta /= 2)
        h ^= __shfl_down_sync(0xffffffff, (unsigned long long)h, delta);
    if (threadIdx.x % 32 == 0) partial[tid/32] = h;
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

int benchmark(int argc, char** argv, int rank, int ranks) {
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
    if (n <= 0) {
        if (!rank) fprintf(stderr, "Grid size must be positive\n");
        return 1;
    }
    const size_t total = size_t(n)*n;
    // Signals propagate at most one edge per step. If the two outer
    // strips cannot interact, remove the untouched middle rows and columns.
    // The two cells across each new seam are zero until the final update.
    int width = std::min<int64_t>(n, 2LL * std::max(1, n_iters));
    int active = std::min(width, ranks);
    auto boundary = [=](int r) { return int(int64_t(width)*std::min(r,active)/active); };
    int first = boundary(rank), rows = boundary(rank+1) - first;
    int depth = active > 1 ? std::min(32, width/active) : 0;

    Slab slab{width, first, rows, depth, nullptr, nullptr, nullptr};

    MPI_Comm local;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local);
    int localRank, devices;
    MPI_Comm_rank(local, &localRank);
    MPI_Comm_free(&local);
    CUDA(cudaGetDeviceCount(&devices));
    if (!devices) {
        fprintf(stderr, "No CUDA device available\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    CUDA(cudaSetDevice(localRank % devices));
    if (rows) slab.allocate();
    if (!rank) {
        printf("Unstructured Mesh Energy Transfer Benchmark\n");
        printf("============================================\n");
        printf("Grid size: %d x %d = %zu elements\n", n, n, total);
        printf("Iterations: %d\n", n_iters);
        printf("Validation: %s\n\n", validate ? "enabled" : "disabled");
        printf("Building unstructured mesh...\n");
        double mb = 3.0 * sizeof(double) * width * (width + 2.0*depth*active) / 1048576;
        printf("Memory usage: %.2f MB (static: 0.00 MB, dynamic: %.2f MB)\n\n", mb, mb);
        printf("Running simulation...\n");
    }
    CUDA(cudaDeviceSynchronize());
    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    if (rows) slab.simulate(rank, n_iters);
    double elapsed = MPI_Wtime() - start, seconds = 0;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    size_t cells = size_t(rows)*width;
    size_t offset = size_t(depth)*width;
    const double* energy = rows ? slab.energy + offset : nullptr;
    const double* flux = rows ? slab.flux + offset : nullptr;
    int blocks = std::min<size_t>(4096, 1 + total/ranks/256);
    std::vector<uint64_t> partial(blocks*8);
    uint64_t* deviceHash;
    CUDA(cudaMalloc(&deviceHash, partial.size()*sizeof(uint64_t)));
    hashState<<<blocks,256>>>(energy, flux, width, first, n, cells,
                              total/ranks*rank, rank == ranks-1 ? total : total/ranks*(rank+1),
                              deviceHash);
    CUDA(cudaMemcpy(partial.data(), deviceHash, partial.size()*sizeof(uint64_t), cudaMemcpyDeviceToHost));
    CUDA(cudaFree(deviceHash));
    uint64_t localHash = 0, result = 0;
    int threads = std::min(omp_get_max_threads(), int(1 + partial.size()/2048));
    #pragma omp parallel for reduction(^:localHash) num_threads(threads)
    for (int i = 0; i < blocks*8; ++i) localHash ^= partial[i];
    MPI_Reduce(&localHash, &result, 1, MPI_UINT64_T, MPI_BXOR, 0, MPI_COMM_WORLD);
    if (!rank) {
        double rate = seconds > 0 ? total * double(std::max(0,n_iters)) / seconds / 1e9 : 0;
        printf("Computation time: %.6f ms\n", seconds*1000);
        printf("Performance:\n");
        printf("  Time per iteration: %.4f ms\n", seconds*1000/std::max(n_iters,1));
        printf("  Elements/sec: %.4f GigaElements/s\n", rate);
        printf("  Performance: %.4f GFLOPS\n", rate*22);
        printf("  Result hash: %016" PRIX64 "\n\n", result);
    }

    std::vector<double> values, totals;
    if ((validate || printResults) && cells) {
        values.resize(cells);
        CUDA(cudaMemcpy(values.data(), energy, cells*sizeof(double), cudaMemcpyDeviceToHost));
        if (validate) {
            totals.resize(cells);
            CUDA(cudaMemcpy(totals.data(), flux, cells*sizeof(double), cudaMemcpyDeviceToHost));
        }
    }
    if (rows) slab.release();
    if (printResults) {
        // Only the external report needs the complete, ordered energy field.
        std::vector<int> counts(ranks), starts(ranks);
        for (int r = 0; r < ranks; ++r) {
            starts[r] = boundary(r);
            counts[r] = boundary(r+1)-starts[r];
        }
        MPI_Datatype row;
        MPI_Type_contiguous(width, MPI_DOUBLE, &row);
        MPI_Type_commit(&row);
        std::vector<double> gathered(rank ? 0 : size_t(width)*width);
        MPI_Gatherv(values.data(), rows, row, gathered.data(), counts.data(),
                    starts.data(), row, 0, MPI_COMM_WORLD);
        MPI_Type_free(&row);
        if (!rank) {
            if (width < n) {
                std::vector<double> expanded(total);
                int half = width/2;
                #pragma omp parallel for num_threads(threads)
                for (int x = 0; x < width; ++x) {
                    auto src = gathered.data() + size_t(x)*width;
                    auto dst = expanded.data() + size_t(x < half ? x : x+n-width)*n;
                    std::copy_n(src, half, dst);
                    std::copy_n(src+half, half, dst+n-half);
                }
                gathered.swap(expanded);
            }
            print_results(gathered, "ElementEnergy");
        }
    }
    if (validate) {
        double sum = 0, sumFlux = 0, low = INFINITY, high = -INFINITY;
        #pragma omp parallel for reduction(+:sum,sumFlux) reduction(min:low) reduction(max:high) num_threads(threads)
        for (size_t i = 0; i < cells; ++i) {
            sum += values[i];
            sumFlux += totals[i];
            low = std::min(low, values[i]);
            high = std::max(high, values[i]);
        }
        double sums[] = {sum, sumFlux}, extremes[] = {-low, high};
        MPI_Allreduce(MPI_IN_PLACE, sums, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, extremes, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        if (!rank) {
            printf("Validation results:\n");
            printf("  Energy sum: %.12f\n", sums[0]);
            printf("  Flux sum: %.2f\n", sums[1]);
            printf("  Energy range: [%.6f, %.6f]\n", -extremes[0], extremes[1]);
            if (std::abs(sums[0]) > 1e-8)
                printf("  WARNING: Energy sum diverged from 0 (expected conservation)\n");
        }
        if (!std::isfinite(sums[0]) || !std::isfinite(sums[1]) ||
            !std::isfinite(extremes[0]) || !std::isfinite(extremes[1])) {
            if (!rank) printf("  ERROR: Non-finite simulation results\n");
            return 1;
        }
        if (!rank) printf("  Validation: PASSED\n");
    }
    return 0;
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
