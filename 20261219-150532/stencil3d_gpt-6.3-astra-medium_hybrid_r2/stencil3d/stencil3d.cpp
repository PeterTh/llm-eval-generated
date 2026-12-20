#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>
#include <mpi.h>
#ifdef OPEN_MPI
#include <mpi-ext.h>
#endif
#include <omp.h>
#include "../common/results_output.hpp"

using Real = double;

static void check(cudaError_t status, int line) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA error at line %d: %s\n", line, cudaGetErrorString(status));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}
#define CUDA(call) check((call), __LINE__)

// Split interior planes evenly. The offset excludes the lower boundary.
struct Slab {
    size_t offset, depth;
    Slab(size_t interior, int rank, int ranks)
        : offset(interior / ranks * rank + std::min<size_t>(rank, interior % ranks)),
          depth(interior / ranks + (size_t(rank) < interior % ranks)) {}
};

// Each warp follows contiguous x coordinates. Carry two values between
// successive planes so only one new axial load is needed per step.
__global__ void stencil(const Real* __restrict__ src, Real* __restrict__ dst, size_t nx, size_t ny,
                        size_t first, size_t count, size_t yBase) {
    const size_t x = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t y = yBase + blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (x == 0 || x >= nx - 1 || y >= ny - 1) return;
    const size_t plane = nx * ny;
    for (size_t base = blockIdx.z * 8; base < count; base += gridDim.z * 8) {
        size_t i = (first + base) * plane + y * nx + x;
        Real bottom = src[i - plane], center = src[i];
#pragma unroll 4
        for (int j = 0; j < 8 && base + j < count; ++j, i += plane) {
            Real top = src[i + plane];
            dst[i] = (center + src[i - 1] + src[i + 1] + src[i - nx] + src[i + nx] + bottom + top) / 7.0;
            bottom = center;
            center = top;
        }
    }
}

static void compute(Real*& src, Real*& dst, size_t nx, size_t ny, size_t depth, int iterations, int rank,
                    int ranks, size_t halo, MPI_Comm comm) {
    const size_t plane = nx * ny, bytes = plane * sizeof(Real);
    const int peer[] = {rank - 1, rank + 1};
    const size_t face[] = {1, depth}, ghost[] = {0, depth + 1};
    const bool left = rank > 0, right = rank + 1 < ranks;
    const int begin = left ? 0 : 1, end = right ? 2 : 1;
    bool direct = false;
#if defined(MPIX_CUDA_AWARE_SUPPORT) && MPIX_CUDA_AWARE_SUPPORT
    direct = MPIX_Query_cuda_support();
#endif
    Real* staging = nullptr;
    cudaStream_t copies;
    cudaEvent_t ready;
    CUDA(cudaStreamCreateWithFlags(&copies, cudaStreamNonBlocking));
    CUDA(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    if (ranks > 1 && iterations > 1 && halo == 1 && !direct) CUDA(cudaMallocHost(&staging, 4 * bytes));

    auto update = [&](size_t first, size_t count) {
        if (!count) return;
        constexpr size_t rows = 65535 * 8;
        for (size_t y = 0; y < ny - 2; y += rows) {
            dim3 blocks((nx + 31) / 32, (std::min(rows, ny - 2 - y) + 7) / 8,
                        std::min<size_t>(65535, (count + 7) / 8));
            stencil<<<blocks, dim3(32, 8)>>>(src, dst, nx, ny, first, count, y);
            CUDA(cudaGetLastError());
        }
    };

    MPI_Barrier(comm);
    double start = MPI_Wtime();
    for (int step = 0; step < iterations && nx > 2 && ny > 2 && depth; ++step) {
        // Initial ghosts are initialized locally. No exchange is necessary
        // after the last update, since only owned planes are reported.
        if (halo > 1) {
            // A radius-one stencil loses one valid plane on each internal
            // side per step. Physical boundaries remain fixed.
            size_t extra = halo - step - 1;
            update(left ? step + 1 : 1, depth + (left + right) * extra);
        } else if (ranks == 1 || step == iterations - 1) {
            update(1, depth);
        } else {
            MPI_Request requests[4];
            int n = 0;
            Real *send[2], *recv[2];
            for (int d = begin; d < end; ++d) {
                send[d] = direct ? dst + face[d] * plane : staging + d * plane;
                recv[d] = direct ? dst + ghost[d] * plane : staging + (2 + d) * plane;
                MPI_Irecv(recv[d], plane, MPI_DOUBLE, peer[d], 0, comm, &requests[n++]);
            }

            if (left) update(1, 1);
            if (right && (!left || depth > 1)) update(depth, 1);
            CUDA(cudaEventRecord(ready));
            CUDA(cudaStreamWaitEvent(copies, ready, 0));
            if (!direct) {
                for (int d = begin; d < end; ++d)
                    CUDA(cudaMemcpyAsync(send[d], dst + face[d] * plane, bytes, cudaMemcpyDeviceToHost,
                                         copies));
            }
            if (depth > size_t(left + right)) update(1 + left, depth - left - right);

            // The interior kernel runs while MPI progresses on the host.
            CUDA(cudaStreamSynchronize(copies));
            for (int d = begin; d < end; ++d)
                MPI_Isend(send[d], plane, MPI_DOUBLE, peer[d], 0, comm, &requests[n++]);
            MPI_Waitall(n, requests, MPI_STATUSES_IGNORE);
            if (!direct) {
                for (int d = begin; d < end; ++d)
                    CUDA(cudaMemcpyAsync(dst + ghost[d] * plane, recv[d], bytes, cudaMemcpyHostToDevice,
                                         copies));
                CUDA(cudaStreamSynchronize(copies));
            }
        }
        std::swap(src, dst);
    }
    CUDA(cudaDeviceSynchronize());
    double elapsed = MPI_Wtime() - start, seconds;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, comm);
    double localUpdates = nx > 2 && ny > 2 ? double(nx - 2) * (ny - 2) * depth : 0;
    double updates;
    MPI_Reduce(&localUpdates, &updates, 1, MPI_DOUBLE, MPI_SUM, 0, comm);
    if (!rank) {
        printf("Computation time: %.3f ms\n", seconds * 1000);
        printf("Performance: %.3f MCellUpdates/s\n",
               seconds > 0 ? updates * std::max(iterations, 0) / seconds / 1e6 : 0);
    }
    if (staging) CUDA(cudaFreeHost(staging));
    CUDA(cudaEventDestroy(ready));
    CUDA(cudaStreamDestroy(copies));
}

void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -x <num>     Grid size in X dimension (default: 128)\n");
    printf("  -y <num>     Grid size in Y dimension (default: same as X)\n");
    printf("  -z <num>     Grid size in Z dimension (default: same as X)\n");
    printf("  -i <num>     Number of iterations (default: 10)\n");
    printf("  -v           Enable validation\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

static int run(int argc, char** argv, int rank, int world) {
    size_t nx = 128;
    size_t ny = 0; // Will be set to nx if not specified
    size_t nz = 0; // Will be set to nx if not specified
    int iterations = 10;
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
    if (!nx || nx > INT_MAX || ny > INT_MAX || nz > INT_MAX || nx * ny > INT_MAX ||
        nx * ny > SIZE_MAX / sizeof(Real) / nz) {
        if (!rank) fprintf(stderr, "Invalid or oversized grid dimensions\n");
        return 1;
    }

    const size_t interior = nz > 2 ? nz - 2 : 0;
    const int ranks = std::min<size_t>(world, std::max<size_t>(1, interior));
    MPI_Comm comm, node;
    MPI_Comm_split(MPI_COMM_WORLD, rank < ranks ? 0 : MPI_UNDEFINED, rank, &comm);
    if (rank >= ranks) return 0;
    MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
    int localRank, devices;
    MPI_Comm_rank(node, &localRank);
    MPI_Comm_free(&node);
    CUDA(cudaGetDeviceCount(&devices));
    if (!devices) {
        fprintf(stderr, "No CUDA device available\n");
        MPI_Abort(comm, 1);
    }
    CUDA(cudaSetDevice(localRank % devices));

    if (!rank) {
        printf("3D Stencil Benchmark\n");
        printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
        printf("Iterations: %d\n", iterations);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing grid...\n");
    }
    const Slab slab(interior, rank, ranks);
    const size_t plane = nx * ny;
    // For short runs, initialize the entire domain of dependence locally.
    // Limit redundant work and leave headroom for device allocations.
    size_t halo = 1;
    if (ranks > 1 && iterations > 1 && iterations <= 16 && size_t(iterations) <= interior / ranks / 2) {
        size_t available, total;
        CUDA(cudaMemGetInfo(&available, &total));
        int fits = (slab.depth + 2 * iterations) * plane <= available / (3 * sizeof(Real));
        MPI_Allreduce(MPI_IN_PLACE, &fits, 1, MPI_INT, MPI_MIN, comm);
        if (fits) halo = iterations;
    }
    const size_t lower = rank ? halo : 1, upper = rank + 1 < ranks ? halo : 1;
    const size_t cells = plane * std::min(nz, slab.depth + lower + upper);
    Real *src, *dst;
    CUDA(cudaMalloc(&src, cells * sizeof(Real)));
    CUDA(cudaMalloc(&dst, cells * sizeof(Real)));

    // Bound host memory independently of slab size. Both buffers retain
    // the same fixed boundaries throughout the ping-pong updates.
    const size_t chunk = std::min<size_t>(plane * std::min(nz, interior / ranks + 2), 8 * 1024 * 1024);
    Real* scratch;
    CUDA(cudaMallocHost(&scratch, chunk * sizeof(Real)));
    const int threads = std::min<int>(omp_get_max_threads(), (chunk + 262143) / 262144);
    for (size_t base = 0; base < cells; base += chunk) {
        const size_t count = std::min(chunk, cells - base);
        const size_t global = (slab.offset + 1 - lower) * plane + base;
#pragma omp parallel for num_threads(threads) schedule(static)
        for (size_t i = 0; i < count; ++i) scratch[i] = (global + i) % 19;
        CUDA(cudaMemcpy(src + base, scratch, count * sizeof(Real), cudaMemcpyHostToDevice));
    }
    CUDA(cudaMemcpy(dst, src, cells * sizeof(Real), cudaMemcpyDeviceToDevice));
    CUDA(cudaDeviceSynchronize());
    if (!rank) printf("Running stencil computation...\n");
    compute(src, dst, nx, ny, slab.depth, iterations, rank, ranks, halo, comm);

    // Only -r needs the complete ordered array for Kahan summation and hash.
    // Stream each rank's owned data in bounded messages, excluding ghosts.
    std::vector<Real> grid;
    if (printResults && !rank) grid.resize(plane * nz);
    const size_t skip = rank ? lower * plane : 0;
    const size_t owned = cells - skip - (rank + 1 < ranks ? upper * plane : 0);
    Real low = INFINITY, high = -INFINITY;
    int bad = 0;
    if (printResults || validate) {
        for (size_t base = 0; base < owned; base += chunk) {
            size_t count = std::min(chunk, owned - base);
            CUDA(cudaMemcpy(scratch, src + skip + base, count * sizeof(Real), cudaMemcpyDeviceToHost));
            if (validate) {
#pragma omp parallel for num_threads(threads) reduction(min : low) reduction(max : high)                \
    reduction(| : bad)
                for (size_t i = 0; i < count; ++i) {
                    bad |= !std::isfinite(scratch[i]);
                    low = std::min(low, scratch[i]);
                    high = std::max(high, scratch[i]);
                }
            }
            if (printResults) {
                if (rank)
                    MPI_Send(scratch, count, MPI_DOUBLE, 0, 1, comm);
                else
                    std::copy_n(scratch, count, grid.data() + base);
            }
        }
    }
    if (printResults && !rank) {
        size_t pos = owned;
        for (int r = 1; r < ranks; ++r) {
            size_t remaining = (Slab(interior, r, ranks).depth + (r == ranks - 1)) * plane;
            while (remaining) {
                size_t count = std::min(chunk, remaining);
                MPI_Recv(grid.data() + pos, count, MPI_DOUBLE, r, 1, comm, MPI_STATUS_IGNORE);
                remaining -= count;
                pos += count;
            }
        }
        print_results(grid, "Grid");
    }
    int failed = 0;
    if (validate) {
        Real minVal, maxVal;
        MPI_Allreduce(&low, &minVal, 1, MPI_DOUBLE, MPI_MIN, comm);
        MPI_Allreduce(&high, &maxVal, 1, MPI_DOUBLE, MPI_MAX, comm);
        MPI_Allreduce(&bad, &failed, 1, MPI_INT, MPI_MAX, comm);
        if (!rank) {
            printf("Validating result...\n");
            if (failed)
                printf("Validation failed: found NaN or Inf value\n");
            else {
                printf("Value range: [%.6f, %.6f]\n", minVal, maxVal);
                if (maxVal > 1e6 || minVal < -1e6)
                    printf("Validation failed: values out of expected range\n");
            }
        }
        failed |= maxVal > 1e6 || minVal < -1e6;
        if (!rank) printf("Validation: %s\n", failed ? "FAILED" : "PASSED");
    }
    CUDA(cudaFreeHost(scratch));
    CUDA(cudaFree(src));
    CUDA(cudaFree(dst));
    MPI_Comm_free(&comm);
    return failed;
}

int main(int argc, char** argv) {
    int provided, rank, world;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) MPI_Abort(MPI_COMM_WORLD, 1);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world);
    int status = run(argc, argv, rank, world);
    MPI_Finalize();
    return status;
}
