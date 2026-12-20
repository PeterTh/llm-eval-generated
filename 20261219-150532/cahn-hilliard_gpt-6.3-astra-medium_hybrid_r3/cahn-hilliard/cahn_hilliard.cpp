#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>
#include <mpi.h>
#ifdef OPEN_MPI
#include <mpi-ext.h>
#endif
#include <omp.h>
#include <cuda_runtime.h>

#include "../common/results_output.hpp"

static void check(cudaError_t status, int line) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA failure at line %d: %s\n", line, cudaGetErrorString(status));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}
#define CUDA(call) check((call), __LINE__)

struct Slab {
    int nx, ny, depth;
    size_t plane;
    bool lower, upper;
};

// Owned planes are numbered 1 through depth. At a physical face the
// stencil repeats the center, while internal faces read the adjacent halo.
template<bool potential, bool faces>
__global__ void stencil(const double* __restrict__ src, double* __restrict__ dst,
                        Slab s, int first, int end) {
    // Only grid.x can exceed 65535 blocks. Swap tile axes on tall grids.
    const bool tall = s.ny > 65535 * 8;
    const int x = (tall ? blockIdx.y : blockIdx.x) * blockDim.x + threadIdx.x;
    const int y = (tall ? blockIdx.x : blockIdx.y) * blockDim.y + threadIdx.y;
    if (x >= s.nx || y >= s.ny) return;

    constexpr int strip = faces ? 1 : 4;
    int z = faces ? (blockIdx.z == 0 ? 1 : s.depth) : first + blockIdx.z * strip;
    size_t i = z * s.plane + size_t(y) * s.nx + x;
    double v = src[i];
    double below = (z == 1 && !s.lower) ? v : src[i - s.plane];
    // Walk in Z so that neighboring planes are reused in registers.
    #pragma unroll
    for (int k = 0; k < strip; ++k, ++z, i += s.plane) {
        if (z >= end) break;
        const double above = (z == s.depth && !s.upper) ? v : src[i + s.plane];
        const double xx = (src[i + (x + 1 < s.nx)] + src[i - (x > 0)]) - 2.0 * v;
        const double yy = (src[i + (y + 1 < s.ny ? s.nx : 0)] +
                           src[i - (y > 0 ? s.nx : 0)]) - 2.0 * v;
        const double zz = (above + below) - 2.0 * v;
        const double lap = xx + yy + zz; // unit grid spacing
        if constexpr (potential) {
            constexpr double e = 2.0 / 9.0;
            double interaction = fma(v + 1.0, -e, (v - 1.0) * -e);
            interaction = fma(-2.0 * v, e, interaction);
            const double bulk = fma(v * v, v, fma(4.5, interaction, 3.0 * v));
            dst[i] = fma(-0.5, lap, bulk);
        } else {
            // Only the center concentration is needed after mu is complete.
            dst[i] = fma(0.01, lap, dst[i]);
        }
        below = v;
        v = above;
    }
}

struct Solver {
    Slab s;
    int rank;
    MPI_Comm comm;
    cudaStream_t compute, transfer;
    cudaEvent_t ready;
    double* staging = nullptr;

    Solver(Slab slab, int r, MPI_Comm c) : s(slab), rank(r), comm(c) {
        CUDA(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking));
        CUDA(cudaStreamCreateWithFlags(&transfer, cudaStreamNonBlocking));
        CUDA(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
        bool direct = false;
#if defined(OMPI_HAVE_MPI_EXT_CUDA) && OMPI_HAVE_MPI_EXT_CUDA
        direct = MPIX_Query_cuda_support() != 0;
#endif
        if ((s.lower || s.upper) && !direct)
            CUDA(cudaMallocHost(&staging, 4 * s.plane * sizeof(double)));
    }

    ~Solver() {
        if (staging) CUDA(cudaFreeHost(staging));
        CUDA(cudaEventDestroy(ready));
        CUDA(cudaStreamDestroy(transfer));
        CUDA(cudaStreamDestroy(compute));
    }

    // A null source exchanges the initial concentration without updating it.
    template<bool potential>
    void phase(const double* src, double* dst, bool last = false) {
        const dim3 block(32, 8);
        dim3 grid((s.nx + 31u) / 32, (s.ny + 7u) / 8);
        if (grid.y > 65535) std::swap(grid.x, grid.y);
        const bool exchange = !last && (s.lower || s.upper);
        const int first = exchange ? 2 : 1;
        const int end = exchange ? s.depth : s.depth + 1;
        // Finish the faces first. The transfer stream and MPI can then
        // move them while the compute stream works on the interior.
        if (exchange) {
            if (src) {
                grid.z = s.depth == 1 ? 1 : 2;
                stencil<potential, true><<<grid, block, 0, compute>>>(src, dst, s, 1, s.depth + 1);
            }
            CUDA(cudaEventRecord(ready, compute));
            CUDA(cudaStreamWaitEvent(transfer, ready));
        }
        if (src && first < end) {
            // Split unusually deep grids at the CUDA grid.z limit.
            for (int z = first; z < end; ) {
                int count = std::min(end - z, 65535 * 4);
                grid.z = (count + 3) / 4;
                stencil<potential, false><<<grid, block, 0, compute>>>(src, dst, s, z, z + count);
                z += count;
            }
        }
        if (!exchange) return;

        const size_t n = s.plane, bytes = n * sizeof(double);
        const int peers[] = {s.lower ? rank - 1 : MPI_PROC_NULL,
                             s.upper ? rank + 1 : MPI_PROC_NULL};
        double* face[] = {dst + n, dst + s.depth * n};
        double* halo[] = {dst, dst + (s.depth + 1) * n};
        MPI_Request requests[4];
        int used = 0;
        for (int side = 0; side < 2; ++side) {
            if (peers[side] == MPI_PROC_NULL) continue;
            if (staging)
                CUDA(cudaMemcpyAsync(staging + side * n, face[side], bytes,
                                     cudaMemcpyDeviceToHost, transfer));
        }
        // This also completes the previous upload before reusing its
        // pinned receive buffers, or the previous halo reads for direct MPI.
        CUDA(cudaStreamSynchronize(transfer));
        for (int side = 0; side < 2; ++side) {
            if (peers[side] == MPI_PROC_NULL) continue;
            double* recv = staging ? staging + (2 + side) * n : halo[side];
            MPI_Irecv(recv, n, MPI_DOUBLE, peers[side], 0, comm, &requests[used++]);
            double* send = staging ? staging + side * n : face[side];
            MPI_Isend(send, n, MPI_DOUBLE, peers[side], 0, comm, &requests[used++]);
        }
        MPI_Waitall(used, requests, MPI_STATUSES_IGNORE);
        if (staging) {
            for (int side = 0; side < 2; ++side)
                if (peers[side] != MPI_PROC_NULL)
                    CUDA(cudaMemcpyAsync(halo[side], staging + (2 + side) * n, bytes,
                                         cudaMemcpyHostToDevice, transfer));
            CUDA(cudaEventRecord(ready, transfer));
            CUDA(cudaStreamWaitEvent(compute, ready));
        }
    }
};

void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -x <num>     Grid size in X dimension (default: 64)\n");
    printf("  -y <num>     Grid size in Y dimension (default: same as X)\n");
    printf("  -z <num>     Grid size in Z dimension (default: same as X)\n");
    printf("  -i <num>     Number of time steps (default: 20)\n");
    printf("  -v           Enable validation\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

static int run(int argc, char** argv, int rank, int world) {
    size_t nx = 64;
    size_t ny = 0;
    size_t nz = 0;
    int iterations = 20;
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

    if (!rank) {
        printf("Cahn-Hilliard Phase Separation Benchmark\n");
        printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
        printf("Time steps: %d\n", iterations);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    if (!nx || nx > INT_MAX || ny > INT_MAX || nz >= INT_MAX || nx * ny > INT_MAX) {
        if (!rank) fprintf(stderr, "Invalid grid dimensions or MPI plane size\n");
        return 1;
    }
    const int ranks = std::min(size_t(world), nz);
    MPI_Comm comm;
    MPI_Comm_split(MPI_COMM_WORLD, rank < ranks ? 0 : MPI_UNDEFINED, rank, &comm);
    if (rank >= ranks) return 0;

    MPI_Comm local;
    MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local);
    int localRank, devices;
    MPI_Comm_rank(local, &localRank);
    MPI_Comm_free(&local);
    CUDA(cudaGetDeviceCount(&devices));
    if (!devices) {
        fprintf(stderr, "No CUDA device available\n");
        MPI_Abort(comm, 1);
    }
    CUDA(cudaSetDevice(localRank % devices));

    const size_t plane = nx * ny, volume = plane * nz;
    auto offset = [=](int r) {
        return (r * (nz / ranks) + std::min(size_t(r), nz % ranks)) * plane;
    };
    const size_t start = offset(rank), count = offset(rank + 1) - start;
    Slab slab{int(nx), int(ny), int(count / plane), plane, rank > 0, rank + 1 < ranks};
    double *c, *mu;
    CUDA(cudaMalloc(&c, (count + 2 * plane) * sizeof(double)));
    CUDA(cudaMalloc(&mu, (count + 2 * plane) * sizeof(double)));
    if (!rank) printf("Initializing concentration field...\n");
    std::unique_ptr<double[]> host(new double[count]);
    const int threads = std::min(size_t(omp_get_max_threads()), 1 + count / 65536);
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (size_t i = 0; i < count; ++i) {
        const double pseudo = ((start + i + 1) * 1299709 % volume) / double(volume);
        host[i] = -1.0 + 2.0 * pseudo;
    }
    CUDA(cudaMemcpy(c + plane, host.get(), count * sizeof(double), cudaMemcpyHostToDevice));
    CUDA(cudaStreamSynchronize(nullptr));
    if (!validate && !printResults) host.reset();

    {
        Solver solver(slab, rank, comm);
        if (!rank) printf("Running Cahn-Hilliard simulation...\n");
        MPI_Barrier(comm);
        const double begin = MPI_Wtime();
        if (iterations > 0 && ranks > 1) solver.phase<false>(nullptr, c);
        for (int t = 0; t < iterations; ++t) {
            solver.phase<true>(c, mu);
            solver.phase<false>(mu, c, t == iterations - 1);
        }
        CUDA(cudaGetLastError());
        CUDA(cudaStreamSynchronize(solver.compute));
        const double elapsed = MPI_Wtime() - begin;
        double seconds;
        MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, comm);
        if (!rank) {
            printf("Computation time: %.3f ms\n", seconds * 1000);
            printf("Performance: %.3f MCellUpdates/s\n", double(volume) * iterations / seconds / 1e6);
        }
    }
    if (host) CUDA(cudaMemcpy(host.get(), c + plane, count * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA(cudaFree(mu));
    CUDA(cudaFree(c));

    if (printResults) {
        // Preserve the original linear order for Kahan summation and hashing.
        // Gather in windows so MPI counts and displacements fit into int.
        std::vector<double> all(rank ? 0 : volume);
        std::vector<int> sizes(ranks), displacements(ranks);
        for (size_t base = 0; base < volume; base += INT_MAX) {
            const size_t end = std::min(volume, base + INT_MAX);
            for (int r = 0; r < ranks; ++r) {
                size_t lo = std::clamp(offset(r), base, end);
                sizes[r] = std::clamp(offset(r + 1), base, end) - lo;
                displacements[r] = lo - base;
            }
            MPI_Gatherv(host.get() + (sizes[rank] && base > start ? base - start : 0),
                        sizes[rank], MPI_DOUBLE, rank ? nullptr : all.data() + base,
                        sizes.data(), displacements.data(), MPI_DOUBLE, 0, comm);
        }
        if (!rank) print_results(all, "Concentration");
    }

    bool valid = true;
    if (validate) {
        if (!rank) printf("Validating result...\n");
        double low = host[0], high = host[0];
        int bad = 0;
        #pragma omp parallel for schedule(static) num_threads(threads) reduction(min:low) reduction(max:high) reduction(|:bad)
        for (size_t i = 0; i < count; ++i) {
            bad |= !std::isfinite(host[i]);
            low = std::min(low, host[i]);
            high = std::max(high, host[i]);
        }
        double range[] = {-low, high, double(bad)};
        MPI_Allreduce(MPI_IN_PLACE, range, 3, MPI_DOUBLE, MPI_MAX, comm);
        low = -range[0];
        high = range[1];
        valid = !range[2] && low >= -10.0 && high <= 10.0;
        if (!rank) {
            if (range[2]) printf("Validation failed: found NaN or Inf value\n");
            else {
                printf("Concentration range: [%.6f, %.6f]\n", low, high);
                if (!valid) printf("Validation failed: values out of expected range\n");
            }
            printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
        }
    }
    MPI_Comm_free(&comm);
    return valid ? 0 : 1;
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
