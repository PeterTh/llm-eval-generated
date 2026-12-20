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

static void check(cudaError_t error, int line) {
    if (error != cudaSuccess) {
        fprintf(stderr, "CUDA failure at line %d: %s\n", line, cudaGetErrorString(error));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}
#define CUDA(call) check((call), __LINE__)

// Each warp reads contiguous rows. Slide a three-value register window
// along z so each column needs only one new axial load per step.
constexpr int tileZ = 8;
__global__ void stencil(const Real* __restrict__ in, Real* __restrict__ out,
                        size_t nx, size_t ny, size_t first, size_t end, size_t row) {
    const size_t x = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t y = row + blockIdx.y * blockDim.y + threadIdx.y + 1;
    const size_t plane = nx * ny;
    if (x == 0 || x >= nx - 1 || y >= ny - 1) return;
    for (size_t z = first + blockIdx.z * tileZ; z < end; z += gridDim.z * tileZ) {
        size_t i = z * plane + y * nx + x;
        Real down = in[i - plane], center = in[i];
        #pragma unroll
        for (int k = 0; k < tileZ; ++k) {
            if (z + k >= end) break;
            const Real up = in[i + plane];
            out[i] = (center + in[i-1] + in[i+1] + in[i-nx] + in[i+nx] + down + up) / 7.0;
            down = center;
            center = up;
            i += plane;
        }
    }
}

static void launch(const Real* in, Real* out, size_t nx, size_t ny,
                   size_t first, size_t end, cudaStream_t stream) {
    if (first >= end) return;
    const dim3 block(32, 8);
    // CUDA limits both grid.y and grid.z to 65535 blocks.
    for (size_t row = 0; row < ny - 2; row += 65535 * block.y) {
        const dim3 grid((nx + 30) / 32, std::min<size_t>(65535, (ny - row + 5) / 8),
                        std::min<size_t>(65535, (end - first + tileZ - 1) / tileZ));
        stencil<<<grid, block, 0, stream>>>(in, out, nx, ny, first, end, row);
        CUDA(cudaGetLastError());
    }
}

// Exchange the two input faces while the GPU computes independent planes.
// A null staging buffer means MPI supports device pointers directly.
static void exchange(Real* in, Real* out, size_t nx, size_t ny, size_t first,
                     size_t end, int rank, int ranks, Real* staging,
                     cudaStream_t compute, cudaStream_t transfer) {
    const size_t plane = nx * ny;
    const int peer[] = {rank - 1, rank + 1};
    Real* send[] = {in + first * plane, in + (end - 1) * plane};
    Real* recv[] = {send[0] - plane, send[1] + plane};
    MPI_Request requests[4];
    int count = 0;
    CUDA(cudaStreamSynchronize(compute));
    for (int d = 0; d < 2; ++d) {
        if (peer[d] < 0 || peer[d] >= ranks) continue;
        Real* buffer = staging ? staging + d * plane : recv[d];
        MPI_Irecv(buffer, plane, MPI_DOUBLE, peer[d], 0, MPI_COMM_WORLD, &requests[count++]);
        if (staging)
            CUDA(cudaMemcpyAsync(staging + (2+d)*plane, send[d], plane*sizeof(Real),
                                 cudaMemcpyDeviceToHost, transfer));
    }
    const size_t lo = first + (rank > 0);
    const size_t hi = end - (rank + 1 < ranks);
    launch(in, out, nx, ny, lo, hi, compute);
    if (staging) CUDA(cudaStreamSynchronize(transfer));
    for (int d = 0; d < 2; ++d) {
        if (peer[d] < 0 || peer[d] >= ranks) continue;
        Real* buffer = staging ? staging + (2+d)*plane : send[d];
        MPI_Isend(buffer, plane, MPI_DOUBLE, peer[d], 0, MPI_COMM_WORLD, &requests[count++]);
    }
    MPI_Waitall(count, requests, MPI_STATUSES_IGNORE);
    if (staging) {
        for (int d = 0; d < 2; ++d) {
            if (peer[d] < 0 || peer[d] >= ranks) continue;
            CUDA(cudaMemcpyAsync(recv[d], staging + d*plane, plane*sizeof(Real),
                                 cudaMemcpyHostToDevice, transfer));
        }
        CUDA(cudaStreamSynchronize(transfer));
    }
    if (lo >= hi) launch(in, out, nx, ny, first, end, compute);
    else {
        launch(in, out, nx, ny, first, lo, compute);
        launch(in, out, nx, ny, hi, end, compute);
    }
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

int run(int argc, char** argv) {
    int rank, ranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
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

    if (!nx || nx > INT_MAX || ny > INT_MAX || nz > INT_MAX ||
        nx * ny > INT_MAX || nz > SIZE_MAX / sizeof(Real) / (nx * ny)) {
        if (!rank) fprintf(stderr, "Invalid grid dimensions or plane too large for MPI.\n");
        return 1;
    }
    if (!rank) {
        printf("3D Stencil Benchmark\n");
        printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
        printf("Iterations: %d\n", iterations);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing grid...\n");
    }

    const size_t plane = nx * ny;
    const size_t depth = nz > 2 ? nz - 2 : 0;
    const bool work = depth && nx > 2 && ny > 2 && iterations > 0;
    ranks = work ? std::min<int>(ranks, depth) : 1;
    MPI_Comm active, node;
    MPI_Comm_split(MPI_COMM_WORLD, rank < ranks ? 0 : MPI_UNDEFINED, rank, &active);
    if (rank >= ranks) return 0;
    MPI_Comm_split_type(active, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
    int localRank, devices;
    MPI_Comm_rank(node, &localRank);
    MPI_Comm_free(&node);
    CUDA(cudaGetDeviceCount(&devices));
    if (!devices) {
        fprintf(stderr, "No CUDA device available\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    CUDA(cudaSetDevice(localRank % devices));

    // Partition the interior, assigning the two physical faces to the end ranks.
    auto split = [=](int r) { return depth * r / ranks; };
    auto offset = [=](int r) {
        if (r == 0) return size_t(0);
        return (r == ranks ? nz : split(r) + 1) * plane;
    };
    const size_t owned = offset(rank+1) - offset(rank);
    // Initial values are known globally. A wider initial halo lets short runs
    // finish without messages, with redundant work bounded by the slab depth.
    const size_t width = ranks == 1 ? 1 :
        std::min<size_t>(iterations, std::clamp<size_t>(depth / ranks / 3, 1, 32));
    const size_t first = rank ? width : 1;
    const size_t end = first + split(rank+1) - split(rank);
    const size_t base = rank ? offset(rank) - width * plane : 0;
    const size_t cells = owned + plane * width * ((rank > 0) + (rank+1 < ranks));
    Real *in, *out, *buffer, *staging = nullptr;
    CUDA(cudaMalloc(&in, cells * sizeof(Real)));
    CUDA(cudaMalloc(&out, cells * sizeof(Real)));
    constexpr size_t maxChunk = 8 * 1024 * 1024;
    const size_t chunk = std::min(cells, maxChunk);
    CUDA(cudaMallocHost(&buffer, chunk * sizeof(Real)));
    const int threads = std::min<int>(omp_get_max_threads(), (chunk + 65535) / 65536);
    for (size_t i = 0; i < cells; i += chunk) {
        const size_t n = std::min(chunk, cells-i);
        #pragma omp parallel for simd schedule(static) num_threads(threads)
        for (size_t j = 0; j < n; ++j) buffer[j] = (base + i + j) % 19;
        CUDA(cudaMemcpy(in+i, buffer, n*sizeof(Real), cudaMemcpyHostToDevice));
    }
    // Both buffers retain their fixed outer faces throughout the run.
    CUDA(cudaMemcpy(out, in, cells*sizeof(Real), cudaMemcpyDeviceToDevice));
    cudaStream_t compute, transfer;
    CUDA(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking));
    CUDA(cudaStreamCreateWithFlags(&transfer, cudaStreamNonBlocking));
    bool direct = false;
#if defined(MPIX_CUDA_AWARE_SUPPORT) && MPIX_CUDA_AWARE_SUPPORT
    direct = MPIX_Query_cuda_support() != 0;
#endif
    if (!direct && ranks > 1 && iterations > int(width))
        CUDA(cudaMallocHost(&staging, 4 * plane * sizeof(Real)));
    // Resolve lazy module loading before starting the iteration timer.
    cudaFuncAttributes attributes;
    CUDA(cudaFuncGetAttributes(&attributes, stencil));
    CUDA(cudaDeviceSynchronize());
    if (!rank) printf("Running stencil computation...\n");
    MPI_Barrier(active);
    const double start = MPI_Wtime();
    for (int step = 0; work && step < iterations; ++step) {
        if (ranks == 1 || step < int(width)) {
            const size_t extra = ranks == 1 ? 0 : width - step - 1;
            launch(in, out, nx, ny, first - (rank ? extra : 0),
                   end + (rank+1 < ranks ? extra : 0), compute);
        } else {
            exchange(in, out, nx, ny, first, end, rank, ranks, staging, compute, transfer);
        }
        std::swap(in, out);
    }
    CUDA(cudaStreamSynchronize(compute));
    const double elapsed = MPI_Wtime() - start;
    double seconds;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, active);
    if (!rank) {
        const double updates = work ? double(nx-2) * (ny-2) * depth * iterations : 0;
        printf("Computation time: %ld ms\n", long(seconds * 1000));
        printf("Performance: %.3f MCellUpdates/s\n", seconds ? updates / seconds / 1e6 : 0);
    }

    // Stream owned cells in global order. Only -r needs a full vector on rank
    // zero for the original order-sensitive sum and hash.
    std::vector<Real> grid;
    if (printResults && !rank) grid.resize(plane*nz);
    Real low = INFINITY, high = -INFINITY;
    int invalid = 0;
    const Real* data = in + (offset(rank) - base);
    for (size_t i = 0; (printResults || validate) && i < owned; i += chunk) {
        const size_t n = std::min(chunk, owned-i);
        CUDA(cudaMemcpy(buffer, data+i, n*sizeof(Real), cudaMemcpyDeviceToHost));
        if (validate) {
            #pragma omp parallel for simd num_threads(threads) reduction(min:low) reduction(max:high) reduction(|:invalid)
            for (size_t j = 0; j < n; ++j) {
                invalid |= !std::isfinite(buffer[j]);
                low = std::min(low, buffer[j]);
                high = std::max(high, buffer[j]);
            }
        }
        if (printResults) {
            if (rank) MPI_Send(buffer, n, MPI_DOUBLE, 0, 1, active);
            else std::copy_n(buffer, n, grid.data()+i);
        }
    }
    if (printResults && !rank) {
        for (int r = 1; r < ranks; ++r) {
            size_t i = offset(r);
            while (i < offset(r+1)) {
                MPI_Status status;
                MPI_Recv(grid.data()+i, std::min<size_t>(offset(r+1)-i, maxChunk),
                         MPI_DOUBLE, r, 1, active, &status);
                int received;
                MPI_Get_count(&status, MPI_DOUBLE, &received);
                i += received;
            }
        }
        print_results(grid, "Grid");
    }
    if (validate) {
        MPI_Allreduce(MPI_IN_PLACE, &invalid, 1, MPI_INT, MPI_MAX, active);
        MPI_Allreduce(MPI_IN_PLACE, &low, 1, MPI_DOUBLE, MPI_MIN, active);
        MPI_Allreduce(MPI_IN_PLACE, &high, 1, MPI_DOUBLE, MPI_MAX, active);
        if (!rank) {
            printf("Validating result...\n");
            if (invalid) printf("Validation failed: found NaN or Inf value\n");
            else {
                printf("Value range: [%.6f, %.6f]\n", low, high);
                if (high > 1e6 || low < -1e6)
                    printf("Validation failed: values out of expected range\n");
            }
        }
        invalid |= high > 1e6 || low < -1e6;
        if (!rank) printf("Validation: %s\n", invalid ? "FAILED" : "PASSED");
    }
    CUDA(cudaStreamDestroy(transfer));
    CUDA(cudaStreamDestroy(compute));
    if (staging) CUDA(cudaFreeHost(staging));
    CUDA(cudaFreeHost(buffer));
    CUDA(cudaFree(out));
    CUDA(cudaFree(in));
    MPI_Comm_free(&active);
    return invalid;
}

int main(int argc, char** argv) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) MPI_Abort(MPI_COMM_WORLD, 1);
    const int result = run(argc, argv);
    MPI_Finalize();
    return result;
}
