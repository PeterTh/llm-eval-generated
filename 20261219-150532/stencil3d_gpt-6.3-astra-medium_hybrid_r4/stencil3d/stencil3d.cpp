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

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

// Consecutive lanes access consecutive x coordinates. Rotate three planes
// through registers so each z neighbor becomes the next center.
__global__ void stencil(const Real* __restrict__ src, Real* __restrict__ dst,
                        size_t nx, size_t ny, size_t first, size_t end, int depth) {
    const size_t x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x == 0 || x >= nx - 1) return;
    const size_t plane = nx * ny;
    for (size_t y = 1 + blockIdx.y * blockDim.y + threadIdx.y;
         y < ny - 1; y += gridDim.y * blockDim.y) {
        for (size_t z = first + blockIdx.z * depth; z < end; z += gridDim.z * depth) {
            size_t i = z * plane + y * nx + x;
            Real below = src[i - plane], center = src[i];
            for (int j = 0; j < depth && z + j < end; ++j, i += plane) {
                Real above = src[i + plane];
                dst[i] = (center + src[i-1] + src[i+1] + src[i-nx] + src[i+nx]
                          + below + above) / 7.0;
                below = center;
                center = above;
            }
        }
    }
}

struct Slab {
    size_t start, count;
    // Include physical boundary planes only on the two outer ranks.
    size_t begin, end;
};

Slab partition(int rank, int ranks, size_t nz) {
    size_t n = nz > 2 ? nz - 2 : 0;
    size_t extra = n % ranks;
    size_t start = (n / ranks) * rank + std::min(size_t(rank), extra);
    size_t count = n / ranks + (size_t(rank) < extra);
    return {start, count, rank ? start + 1 : 0,
            rank == ranks - 1 ? nz : start + count + 1};
}

// MPI counts are int even when the global result exceeds INT_MAX elements.
void gatherResults(const Real* local, int rank, int ranks, size_t nz, size_t plane) {
    std::vector<Real> grid(rank == 0 ? plane * nz : 0);
    for (int r = 0; r < ranks; ++r) {
        if (rank != 0 && rank != r) continue;
        Slab s = partition(r, ranks, nz);
        size_t length = (s.end - s.begin) * plane;
        for (size_t offset = 0; offset < length; ) {
            int chunk = std::min<size_t>(length - offset, INT_MAX);
            if (rank)
                MPI_Send(local + offset, chunk, MPI_DOUBLE, 0, 2, MPI_COMM_WORLD);
            else if (r)
                MPI_Recv(grid.data() + s.begin * plane + offset, chunk, MPI_DOUBLE,
                         r, 2, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            else
                std::copy_n(local + offset, chunk, grid.data() + offset);
            offset += chunk;
        }
    }
    if (!rank) print_results(grid, "Grid");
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

int run(int argc, char** argv, int rank, int ranks) {
    size_t nx = 128;
    size_t ny = 0;  // Will be set to nx if not specified
    size_t nz = 0;  // Will be set to nx if not specified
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
    
    if (!nx || nx > INT_MAX / ny || nz > SIZE_MAX / sizeof(Real) / (nx * ny)) {
        if (!rank) fprintf(stderr, "Invalid grid dimensions or plane too large for MPI\n");
        return 1;
    }
    if (!rank) {
        printf("3D Stencil Benchmark\n");
        printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
        printf("Iterations: %d\n", iterations);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing grid...\n");
    }

    // Only assign ranks that own at least one interior plane, except for
    // boundary-only grids, which are handled by rank zero.
    ranks = std::min<size_t>(ranks, nz > 2 ? nz - 2 : 1);
    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
    int localRank;
    MPI_Comm_rank(node, &localRank);
    MPI_Comm_free(&node);
    int valid = 1;
    MPI_Comm active;
    MPI_Comm_split(MPI_COMM_WORLD, rank < ranks ? 0 : MPI_UNDEFINED, rank, &active);
    if (rank >= ranks) {
        MPI_Bcast(&valid, 1, MPI_INT, 0, MPI_COMM_WORLD);
        return !valid;
    }
    int devices;
    check(cudaGetDeviceCount(&devices));
    if (!devices) {
        fprintf(stderr, "No CUDA device available\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    check(cudaSetDevice(localRank % devices));

    const Slab slab = partition(rank, ranks, nz);
    const size_t plane = nx * ny;
    const size_t planeBytes = plane * sizeof(Real);
    const size_t cells = plane * std::min(nz, slab.count + 2);
    Real *src, *dst;
    check(cudaMalloc(&src, cells * sizeof(Real)));
    check(cudaMalloc(&dst, cells * sizeof(Real)));
    cudaStream_t compute, transfer;
    cudaEvent_t ready;
    check(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking));
    check(cudaStreamCreateWithFlags(&transfer, cudaStreamNonBlocking));
    check(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));

    // Generate both halos locally on step zero. Bound pinned memory and
    // overlap OpenMP initialization of each tile with the previous upload.
    const size_t tile = std::min<size_t>(cells, 1 << 21);
    Real* host;
    check(cudaMallocHost(&host, 2 * tile * sizeof(Real)));
    int threads = std::min<size_t>(omp_get_max_threads(), (tile + 65535) / 65536);
    for (size_t offset = 0; offset < cells; offset += tile) {
        Real* data = host + ((offset / tile) % 2) * tile;
        size_t length = std::min(tile, cells - offset);
        size_t base = slab.start * plane + offset;
        #pragma omp parallel for simd num_threads(threads) schedule(static)
        for (size_t i = 0; i < length; ++i)
            data[i] = (base + i) % 19;
        check(cudaStreamSynchronize(transfer));
        check(cudaMemcpyAsync(src + offset, data, length * sizeof(Real),
                              cudaMemcpyHostToDevice, transfer));
    }
    // Both buffers retain fixed boundary values through all swaps.
    check(cudaMemcpyAsync(dst, src, cells * sizeof(Real), cudaMemcpyDeviceToDevice, transfer));
    check(cudaStreamSynchronize(transfer));
    check(cudaFreeHost(host));

    bool direct = false;
#if defined(OMPI_HAVE_MPI_EXT_CUDA) && OMPI_HAVE_MPI_EXT_CUDA
    direct = MPIX_Query_cuda_support() != 0;
#endif
    Real* staging = nullptr;
    if (ranks > 1 && !direct)
        check(cudaMallocHost(&staging, 4 * planeBytes));
    const int neighbors[] = {rank - 1, rank + 1};
    const size_t edges[] = {1, slab.count};
    const size_t halos[] = {0, slab.count + 1};

    auto update = [&](size_t first, size_t end) {
        if (first >= end) return;
        dim3 block(32, 8);
        int depth = plane < 65536 ? 2 : 8;
        dim3 blocks((nx + 31) / 32, std::min<size_t>(65535, (ny + 5) / 8),
                    std::min<size_t>(65535, (end - first + depth - 1) / depth));
        stencil<<<blocks, block, 0, compute>>>(src, dst, nx, ny, first, end, depth);
        check(cudaGetLastError());
    };

    // Resolve lazy CUDA module loading before timing the iterations.
    cudaFuncAttributes attributes;
    check(cudaFuncGetAttributes(&attributes, stencil));
    if (!rank) printf("Running stencil computation...\n");
    MPI_Barrier(active);
    double start = MPI_Wtime();
    for (int step = 0; step < iterations && nx > 2 && ny > 2 && slab.count; ++step) {
        if (ranks == 1 || step == iterations - 1) {
            update(1, slab.count + 1);
        } else {
            MPI_Request requests[4];
            int pending = 0;
            for (int d = 0; d < 2; ++d) {
                if (neighbors[d] < 0 || neighbors[d] >= ranks) continue;
                Real* recv = direct ? dst + halos[d] * plane : staging + d * plane;
                MPI_Irecv(recv, plane, MPI_DOUBLE, neighbors[d], 0, active, &requests[pending++]);
            }
            // Produce outgoing faces first. Bulk work can run while MPI
            // progresses because it only reads the previous step's halos.
            size_t first = 1, end = slab.count + 1;
            if (rank) {
                update(1, 2);
                ++first;
            }
            if (rank + 1 < ranks && first < end) {
                --end;
                update(end, end + 1);
            }
            check(cudaEventRecord(ready, compute));
            check(cudaStreamWaitEvent(transfer, ready, 0));
            update(first, end);
            if (!direct) {
                for (int d = 0; d < 2; ++d) {
                    if (neighbors[d] < 0 || neighbors[d] >= ranks) continue;
                    check(cudaMemcpyAsync(staging + (2 + d) * plane, dst + edges[d] * plane,
                                          planeBytes, cudaMemcpyDeviceToHost, transfer));
                }
            }
            check(cudaStreamSynchronize(transfer));
            for (int d = 0; d < 2; ++d) {
                if (neighbors[d] < 0 || neighbors[d] >= ranks) continue;
                Real* send = direct ? dst + edges[d] * plane : staging + (2 + d) * plane;
                MPI_Isend(send, plane, MPI_DOUBLE, neighbors[d], 0, active, &requests[pending++]);
            }
            MPI_Waitall(pending, requests, MPI_STATUSES_IGNORE);
            if (!direct) {
                for (int d = 0; d < 2; ++d) {
                    if (neighbors[d] < 0 || neighbors[d] >= ranks) continue;
                    check(cudaMemcpyAsync(dst + halos[d] * plane, staging + d * plane,
                                          planeBytes, cudaMemcpyHostToDevice, transfer));
                }
                check(cudaStreamSynchronize(transfer));
            }
        }
        std::swap(src, dst);
    }
    check(cudaStreamSynchronize(compute));
    double elapsed = MPI_Wtime() - start, seconds;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, active);
    if (!rank) {
        double updates = nx > 2 && ny > 2 && nz > 2
            ? double(nx - 2) * (ny - 2) * (nz - 2) * iterations : 0;
        printf("Computation time: %ld ms\n", long(seconds * 1000));
        printf("Performance: %.3f MCellUpdates/s\n", seconds ? updates / seconds / 1e6 : 0);
    }
    if (staging) check(cudaFreeHost(staging));
    check(cudaEventDestroy(ready));
    check(cudaStreamDestroy(transfer));
    check(cudaStreamDestroy(compute));
    check(cudaFree(dst));

    if (printResults || validate) {
        size_t length = (slab.end - slab.begin) * plane;
        Real* data = new Real[length];
        check(cudaMemcpy(data, src + (slab.begin - slab.start) * plane,
                         length * sizeof(Real), cudaMemcpyDeviceToHost));
        if (printResults) gatherResults(data, rank, ranks, nz, plane);
        if (validate) {
            Real lo = INFINITY, hi = -INFINITY;
            int bad = 0;
            #pragma omp parallel for num_threads(threads) reduction(min:lo) reduction(max:hi) reduction(|:bad)
            for (size_t i = 0; i < length; ++i) {
                lo = std::min(lo, data[i]);
                hi = std::max(hi, data[i]);
                bad |= !std::isfinite(data[i]);
            }
            Real local[] = {-lo, hi, Real(bad)}, global[3];
            MPI_Reduce(local, global, 3, MPI_DOUBLE, MPI_MAX, 0, active);
            if (!rank) {
                printf("Validating result...\n");
                if (global[2]) {
                    printf("Validation failed: found NaN or Inf value\n");
                    valid = 0;
                } else {
                    printf("Value range: [%.6f, %.6f]\n", -global[0], global[1]);
                    valid = global[0] <= 1e6 && global[1] <= 1e6;
                    if (!valid) printf("Validation failed: values out of expected range\n");
                }
                printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
            }
        }
        delete[] data;
    }
    check(cudaFree(src));
    MPI_Comm_free(&active);
    MPI_Bcast(&valid, 1, MPI_INT, 0, MPI_COMM_WORLD);
    return !valid;
}

int main(int argc, char** argv) {
    int provided, rank, ranks;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) MPI_Abort(MPI_COMM_WORLD, 1);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    int status = run(argc, argv, rank, ranks);
    MPI_Finalize();
    return status;
}
