#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include <cuda_runtime.h>
#include <mpi.h>
#if defined(OPEN_MPI) && __has_include(<mpi-ext.h>)
#include <mpi-ext.h>
#endif
#include <omp.h>
#include "../common/results_output.hpp"

using Real = double;

void check(cudaError_t status, int line) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA failure at line %d: %s\n", line, cudaGetErrorString(status));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}
#define CUDA(call) check((call), __LINE__)

// Each warp reads contiguous X values. Keep a rolling window of three
// Z values in registers so advancing one plane needs only one new Z load.
template<int Depth>
__global__ void stencil(const Real* __restrict__ src, Real* __restrict__ dst,
                        size_t nx, size_t ny, size_t first, size_t count) {
    const size_t x = blockIdx.x * blockDim.x + threadIdx.x + 1;
    if (x >= nx - 1) return;
    const size_t plane = nx * ny;
    const size_t offset = blockIdx.z * Depth;
    for (size_t y = blockIdx.y * blockDim.y + threadIdx.y + 1;
         y < ny - 1; y += gridDim.y * blockDim.y) {
        size_t i = (first + offset) * plane + y * nx + x;
        Real lower = src[i - plane], center = src[i];
        for (int k = 0; k < Depth && offset + k < count; ++k, i += plane) {
            Real upper = src[i + plane];
            dst[i] = (center + src[i-1] + src[i+1] + src[i-nx] + src[i+nx]
                      + lower + upper) / 7.0;
            lower = center;
            center = upper;
        }
    }
}

struct Face {
    int peer;
    size_t owned, ghost;
    Real *send = nullptr, *recv = nullptr;
};

double compute(Real*& src, Real*& dst, size_t nx, size_t ny, size_t depth,
             int iterations, int rank, int active) {
    const size_t plane = nx * ny, bytes = plane * sizeof(Real);
    std::vector<Face> faces;
    if (rank > 0 && rank < active) faces.push_back({rank - 1, 1, 0});
    if (rank + 1 < active) faces.push_back({rank + 1, depth, depth + 1});
    bool direct = false;
#if defined(OMPI_HAVE_MPI_EXT_CUDA) && OMPI_HAVE_MPI_EXT_CUDA
    direct = MPIX_Query_cuda_support() != 0;
#endif
    cudaStream_t work, transfer;
    cudaEvent_t ready;
    CUDA(cudaStreamCreateWithFlags(&work, cudaStreamNonBlocking));
    CUDA(cudaStreamCreateWithFlags(&transfer, cudaStreamNonBlocking));
    CUDA(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    if (!direct) {
        for (auto& f : faces) {
            CUDA(cudaMallocHost(&f.send, bytes));
            CUDA(cudaMallocHost(&f.recv, bytes));
        }
    }

    const dim3 block(32, 8);
    auto launch = [&](size_t first, size_t count) {
        while (count) {
            const size_t n = std::min<size_t>(count, 65535 * 8);
            dim3 grid((nx - 2 + 31) / 32, std::min<size_t>(65535, (ny + 5) / 8), (n + 7) / 8);
            if (n == 1)
                stencil<1><<<grid, block, 0, work>>>(src, dst, nx, ny, first, n);
            else
                stencil<8><<<grid, block, 0, work>>>(src, dst, nx, ny, first, n);
            first += n;
            count -= n;
        }
    };

    cudaFuncAttributes attributes;
    CUDA(cudaFuncGetAttributes(&attributes, stencil<8>));
    CUDA(cudaFuncGetAttributes(&attributes, stencil<1>));
    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    // Initial ghosts are known analytically. Exchange newly computed planes
    // only when another iteration will consume them.
    for (int iter = 0; iter < iterations && depth && nx > 2 && ny > 2; ++iter) {
        if (faces.empty() || iter == iterations - 1) {
            launch(1, depth);
        } else {
            MPI_Request requests[4];
            int nr = 0;
            launch(faces.front().owned, 1);
            if (faces.size() == 2 && depth > 1) launch(depth, 1);
            CUDA(cudaEventRecord(ready, work));
            CUDA(cudaStreamWaitEvent(transfer, ready));
            if (!direct) {
                for (auto& f : faces)
                    CUDA(cudaMemcpyAsync(f.send, dst + f.owned * plane, bytes,
                                         cudaMemcpyDeviceToHost, transfer));
            }
            const size_t edges = std::min(depth, faces.size());
            launch(rank > 0 ? 2 : 1, depth - edges);
            CUDA(cudaStreamSynchronize(transfer));
            // The work stream has now consumed the previous pinned receives.
            for (auto& f : faces) {
                MPI_Irecv(direct ? dst + f.ghost * plane : f.recv, plane, MPI_DOUBLE,
                          f.peer, 0, MPI_COMM_WORLD, &requests[nr++]);
            }
            for (auto& f : faces) {
                MPI_Isend(direct ? dst + f.owned * plane : f.send, plane, MPI_DOUBLE,
                          f.peer, 0, MPI_COMM_WORLD, &requests[nr++]);
            }
            MPI_Waitall(nr, requests, MPI_STATUSES_IGNORE);
            if (!direct) {
                for (auto& f : faces)
                    CUDA(cudaMemcpyAsync(dst + f.ghost * plane, f.recv, bytes,
                                         cudaMemcpyHostToDevice, transfer));
                CUDA(cudaEventRecord(ready, transfer));
                CUDA(cudaStreamWaitEvent(work, ready));
            }
        }
        std::swap(src, dst);
    }
    CUDA(cudaGetLastError());
    CUDA(cudaStreamSynchronize(work));
    double elapsed = MPI_Wtime() - start, seconds = 0;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (!rank) {
        printf("Computation time: %.3f ms\n", seconds * 1000);
    }
    for (auto& f : faces) {
        if (!direct) {
            CUDA(cudaFreeHost(f.send));
            CUDA(cudaFreeHost(f.recv));
        }
    }
    CUDA(cudaEventDestroy(ready));
    CUDA(cudaStreamDestroy(transfer));
    CUDA(cudaStreamDestroy(work));
    return seconds;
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
    
    if (!nx || nx > SIZE_MAX / ny || nx * ny > SIZE_MAX / sizeof(Real) / nz) {
        if (!rank) fprintf(stderr, "Invalid grid size\n");
        return 1;
    }
    const size_t plane = nx * ny;
    const size_t interior = nz > 2 ? nz - 2 : 0;
    const int active = std::min<size_t>(ranks, std::max<size_t>(1, interior));
    if (active > 1 && plane > INT_MAX) {
        if (!rank) fprintf(stderr, "Halo exceeds MPI count limit\n");
        return 1;
    }
    if (!rank) {
        printf("3D Stencil Benchmark\n");
        printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
        printf("Iterations: %d\n", iterations);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing grid...\n");
    }

    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
    int localRank, devices;
    MPI_Comm_rank(node, &localRank);
    MPI_Comm_free(&node);
    CUDA(cudaGetDeviceCount(&devices));
    if (!devices) {
        fprintf(stderr, "Rank %d has no CUDA device available\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    CUDA(cudaSetDevice(localRank % devices));

    // Divide interior planes evenly. Include the two fixed end planes
    // exactly once when reporting results, excluding all internal ghosts.
    auto startPlane = [&](int r) {
        return r * (interior / active) + std::min<size_t>(r, interior % active);
    };
    auto outputStart = [&](int r) {
        return r == 0 ? size_t(0) : r >= active ? nz : startPlane(r) + 1;
    };
    const size_t depth = rank < active ? startPlane(rank+1) - startPlane(rank) : 0;
    const size_t cells = rank < active ? std::min(nz, depth + 2) * plane : 0;
    const size_t offset = startPlane(rank) * plane;
    const size_t owned = (outputStart(rank+1) - outputStart(rank)) * plane;
    const int threads = std::min<size_t>(omp_get_max_threads(), 1 + cells / 131072);
    std::unique_ptr<Real[]> host(new Real[cells]);
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (size_t i = 0; i < cells; ++i) host[i] = (offset + i) % 19;

    Real *src = nullptr, *dst = nullptr;
    if (cells) {
        const size_t bytes = cells * sizeof(Real);
        CUDA(cudaMalloc(&src, bytes));
        CUDA(cudaMalloc(&dst, bytes));
        CUDA(cudaMemcpy(src, host.get(), bytes, cudaMemcpyHostToDevice));
        // Both buffers retain their original physical boundaries throughout.
        CUDA(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice));
        CUDA(cudaDeviceSynchronize());
    }
    if (!validate && !printResults) host.reset();
    if (!rank) printf("Running stencil computation...\n");
    double seconds = compute(src, dst, nx, ny, depth, iterations, rank, active);
    if (!rank) {
        double updates = nx > 2 && ny > 2 ? double(nx-2) * (ny-2) * interior * iterations : 0;
        printf("Performance: %.3f MCellUpdates/s\n", seconds ? updates / seconds / 1e6 : 0);
    }
    if (owned && (validate || printResults))
        CUDA(cudaMemcpy(host.get(), src + (rank ? plane : 0), owned * sizeof(Real),
                        cudaMemcpyDeviceToHost));
    CUDA(cudaFree(src));
    CUDA(cudaFree(dst));

    if (printResults && rank < active) {
        // Chunk large slabs to keep MPI counts in range. Preserve the exact
        // linear order required by the original Kahan sum and byte hash.
        std::vector<Real> grid;
        if (!rank) {
            grid.resize(plane * nz);
            std::copy_n(host.get(), owned, grid.data());
        }
        const int first = rank ? rank : 1;
        const int limit = rank ? rank + 1 : active;
        for (int r = first; r < limit; ++r) {
            size_t begin = outputStart(r) * plane, end = outputStart(r+1) * plane;
            for (size_t i = begin; i < end; ) {
                int count = std::min<size_t>(end - i, INT_MAX);
                if (rank)
                    MPI_Send(host.get() + (i - begin), count, MPI_DOUBLE, 0, 1, MPI_COMM_WORLD);
                else
                    MPI_Recv(grid.data() + i, count, MPI_DOUBLE, r, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                i += count;
            }
        }
        if (!rank) print_results(grid, "Grid");
    }
    if (validate) {
        Real lo = INFINITY, hi = -INFINITY;
        int invalid = 0;
        #pragma omp parallel for reduction(min:lo) reduction(max:hi) reduction(|:invalid) num_threads(threads)
        for (size_t i = 0; i < owned; ++i) {
            Real value = host[i];
            invalid |= !std::isfinite(value);
            lo = std::min(lo, value);
            hi = std::max(hi, value);
        }
        Real local[] = {-lo, hi, double(invalid)}, global[3];
        MPI_Allreduce(local, global, 3, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        bool valid = !global[2] && global[0] <= 1e6 && global[1] <= 1e6;
        if (!rank) {
            printf("Validating result...\n");
            if (global[2]) printf("Validation failed: found NaN or Inf value\n");
            else {
                printf("Value range: [%.6f, %.6f]\n", -global[0], global[1]);
                if (!valid) printf("Validation failed: values out of expected range\n");
            }
            printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
        }
        return valid ? 0 : 1;
    }
    return 0;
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
