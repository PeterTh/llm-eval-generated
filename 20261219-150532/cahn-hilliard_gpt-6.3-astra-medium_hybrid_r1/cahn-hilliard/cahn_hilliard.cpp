#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>
#include <mpi.h>
#if defined(OPEN_MPI) && __has_include(<mpi-ext.h>)
#include <mpi-ext.h>
#endif
#include <omp.h>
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
    int lower, upper;
    size_t plane;
};

// The two passes read different fields. The update only needs its own old
// concentration, so it can safely overwrite that value in place.
template<bool potential, bool edges>
__global__ void stencil(const double* __restrict__ src, double* __restrict__ dst,
                        Slab s, int first, int end, int row) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = row + blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= s.nx || y >= s.ny) return;

    // Sweep short columns to reuse the two previous Z loads in registers.
    constexpr int tile = edges ? 1 : 8;
    int z = edges ? (blockIdx.z == 0 ? 0 : s.depth - 1) : first + blockIdx.z * tile;
    const int length = min(end - z, tile);
    size_t i = (z + 1) * s.plane + size_t(y) * s.nx + x;
    double v = src[i];
    double below = (z == 0 && s.lower == MPI_PROC_NULL) ? v : src[i - s.plane];
    #pragma unroll
    for (int j = 0; j < tile; ++j, ++z, i += s.plane) {
        if (j >= length) break;
        const double above = (z == s.depth - 1 && s.upper == MPI_PROC_NULL)
                                 ? v : src[i + s.plane];
        const double xx = (src[i + (x + 1 < s.nx)] + src[i - (x > 0)]) - 2.0 * v;
        const double yy = (src[i + (y + 1 < s.ny ? s.nx : 0)] +
                           src[i - (y > 0 ? s.nx : 0)]) - 2.0 * v;
        const double zz = (above + below) - 2.0 * v;
        const double lap = xx + yy + zz;  // unit grid spacing
        if constexpr (potential) {
            constexpr double e = 2.0 / 9.0;
            // Fix the contraction order of the original optimized expression.
            const double pair = fma(v + 1.0, -e, (v - 1.0) * -e);
            const double energy = fma(-2.0 * v, e, pair);
            const double bulk = fma(v * v, v, fma(4.5, energy, 3.0 * v));
            dst[i] = fma(-0.5, lap, bulk);
        } else {
            dst[i] = fma(0.01, lap, dst[i]);
        }
        below = v;
        v = above;
    }
}

struct Exchange {
    cudaStream_t compute, transfer;
    cudaEvent_t ready;
    double* staging = nullptr;
    bool direct = false;

    Exchange(const Slab& s, int ranks) {
        CUDA(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking));
        CUDA(cudaStreamCreateWithFlags(&transfer, cudaStreamNonBlocking));
        CUDA(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
#if defined(OMPI_HAVE_MPI_EXT_CUDA) && OMPI_HAVE_MPI_EXT_CUDA
        direct = MPIX_Query_cuda_support() != 0;
#endif
        if (ranks > 1 && !direct)
            CUDA(cudaMallocHost(&staging, 4 * s.plane * sizeof(double)));
    }

    ~Exchange() {
        if (staging) CUDA(cudaFreeHost(staging));
        CUDA(cudaEventDestroy(ready));
        CUDA(cudaStreamDestroy(transfer));
        CUDA(cudaStreamDestroy(compute));
    }

    // CUDA limits both grid.y and grid.z to 65535 blocks.
    template<bool potential, bool edges>
    void launch(const Slab& s, const double* src, double* dst, int first, int end) {
        constexpr int span = 65535 * 8;
        const dim3 block(32, 8);
        for (size_t row = 0; row < size_t(s.ny); row += span) {
            dim3 grid((s.nx + 31u) / 32, (std::min(span, s.ny - int(row)) + 7) / 8);
            for (int z = first; z < end; ) {
                const int next = edges ? end : z + std::min(span, end - z);
                grid.z = edges ? std::min(2, s.depth) : (next - z + 7) / 8;
                stencil<potential, edges><<<grid, block, 0, compute>>>(src, dst, s, z, next, int(row));
                z = next;
            }
        }
        CUDA(cudaGetLastError());
    }

    template<bool potential>
    void pass(const Slab& s, const double* src, double* dst, bool exchange, MPI_Comm comm) {
        const int first = exchange ? 1 : 0;
        const int end = s.depth - first;
        const int peer[] = {s.lower, s.upper};
        double* face[] = {dst + s.plane, dst + s.depth * s.plane};
        double* ghost[] = {dst, dst + (s.depth + 1) * s.plane};
        const size_t bytes = s.plane * sizeof(double);
        MPI_Request requests[4];
        int count = 0;
        if (exchange) {
            launch<potential, true>(s, src, dst, 0, s.depth);
            CUDA(cudaEventRecord(ready, compute));
            if (!direct) {
                CUDA(cudaStreamWaitEvent(transfer, ready));
                for (int d = 0; d < 2; ++d)
                    if (peer[d] != MPI_PROC_NULL)
                        CUDA(cudaMemcpyAsync(staging + d * s.plane, face[d], bytes,
                                             cudaMemcpyDeviceToHost, transfer));
            }
        }
        launch<potential, false>(s, src, dst, first, end);
        if (!exchange) return;

        // The interior kernel can run throughout the MPI exchange. The next
        // pass waits for both the interior and incoming halo copies.
        if (direct) CUDA(cudaEventSynchronize(ready));
        else CUDA(cudaStreamSynchronize(transfer));
        for (int d = 0; d < 2; ++d)
            if (peer[d] != MPI_PROC_NULL)
                MPI_Irecv(direct ? ghost[d] : staging + (2 + d) * s.plane,
                          int(s.plane), MPI_DOUBLE, peer[d], 0, comm, &requests[count++]);
        for (int d = 0; d < 2; ++d)
            if (peer[d] != MPI_PROC_NULL)
                MPI_Isend(direct ? face[d] : staging + d * s.plane,
                          int(s.plane), MPI_DOUBLE, peer[d], 0, comm, &requests[count++]);
        MPI_Waitall(count, requests, MPI_STATUSES_IGNORE);
        if (!direct) {
            for (int d = 0; d < 2; ++d)
                if (peer[d] != MPI_PROC_NULL)
                    CUDA(cudaMemcpyAsync(ghost[d], staging + (2 + d) * s.plane, bytes,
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

    if (!nx || nx > INT_MAX || ny > INT_MAX || nz > INT_MAX ||
        nx * ny > INT_MAX || nx * ny > SIZE_MAX / sizeof(double) / (nz + 2)) {
        if (!rank) fprintf(stderr, "Invalid or unsupported grid dimensions\n");
        return 1;
    }
    if (!rank) {
        printf("Cahn-Hilliard Phase Separation Benchmark\n");
        printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
        printf("Time steps: %d\n", iterations);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing concentration field...\n");
    }

    const int ranks = std::min(world, int(nz));
    MPI_Comm comm;
    MPI_Comm_split(MPI_COMM_WORLD, rank < ranks ? 0 : MPI_UNDEFINED, rank, &comm);
    if (rank >= ranks) return 0;

    MPI_Comm node;
    MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
    int localRank, devices;
    MPI_Comm_rank(node, &localRank);
    MPI_Comm_free(&node);
    CUDA(cudaGetDeviceCount(&devices));
    if (!devices) {
        fprintf(stderr, "Rank %d has no visible CUDA device\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    CUDA(cudaSetDevice(localRank % devices));

    const size_t plane = nx * ny, volume = plane * nz;
    auto offset = [=](int r) {
        return (r * (nz / ranks) + std::min(size_t(r), nz % ranks)) * plane;
    };
    const size_t begin = offset(rank), cells = offset(rank + 1) - begin;
    Slab s{int(nx), int(ny), int(cells / plane),
           rank ? rank - 1 : MPI_PROC_NULL, rank + 1 < ranks ? rank + 1 : MPI_PROC_NULL, plane};
    double *c, *mu;
    const size_t bytes = (cells + 2 * plane) * sizeof(double);
    CUDA(cudaMalloc(&c, bytes));
    CUDA(cudaMalloc(&mu, bytes));
    Exchange exchange(s, ranks);

    // Generate the first halos locally from global indices. Bound host memory
    // even for grids spanning many GPUs.
    const size_t prefix = rank ? plane : 0;
    const size_t initial = cells + prefix + (rank + 1 < ranks ? plane : 0);
    constexpr size_t maxChunk = size_t(1) << 22;
    const size_t chunk = std::min(initial, maxChunk);
    const int threads = std::min(omp_get_max_threads(), int((chunk + 65535) / 65536));
    double* host;
    CUDA(cudaMallocHost(&host, chunk * sizeof(double)));
    for (size_t pos = 0; pos < initial; pos += chunk) {
        const size_t n = std::min(chunk, initial - pos);
        const size_t base = begin - prefix + pos;
        #pragma omp parallel for schedule(static) num_threads(threads)
        for (size_t i = 0; i < n; ++i) {
            const double pseudo = ((base + i + 1) * 1299709 % volume) / double(volume);
            host[i] = -1.0 + 2.0 * pseudo;
        }
        CUDA(cudaMemcpy(c + plane - prefix + pos, host, n * sizeof(double), cudaMemcpyHostToDevice));
    }
    CUDA(cudaDeviceSynchronize());
    if (!rank) printf("Running Cahn-Hilliard simulation...\n");
    MPI_Barrier(comm);
    const double start = MPI_Wtime();
    for (int t = 0; t < iterations; ++t) {
        exchange.pass<true>(s, c, mu, ranks > 1, comm);
        exchange.pass<false>(s, mu, c, ranks > 1 && t + 1 < iterations, comm);
    }
    CUDA(cudaStreamSynchronize(exchange.compute));
    const double localTime = MPI_Wtime() - start;
    double elapsed;
    MPI_Reduce(&localTime, &elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, comm);
    if (!rank) {
        printf("Computation time: %ld ms\n", long(elapsed * 1000));
        printf("Performance: %.3f MCellUpdates/s\n",
               elapsed > 0 ? double(volume) * iterations / elapsed / 1e6 : 0.0);
    }

    // Only the ordered external hash and Kahan sum need the full grid.
    std::vector<double> result;
    if (printResults && !rank) result.resize(volume);
    double low = INFINITY, high = -INFINITY;
    int invalid = 0;
    if (printResults || validate) {
        for (size_t pos = 0; pos < cells; pos += chunk) {
            const size_t n = std::min(chunk, cells - pos);
            CUDA(cudaMemcpy(host, c + plane + pos, n * sizeof(double), cudaMemcpyDeviceToHost));
            if (validate) {
                #pragma omp parallel for num_threads(threads) reduction(min:low) reduction(max:high) reduction(|:invalid)
                for (size_t i = 0; i < n; ++i) {
                    invalid |= !std::isfinite(host[i]);
                    low = std::min(low, host[i]);
                    high = std::max(high, host[i]);
                }
            }
            if (printResults) {
                if (rank) MPI_Send(host, int(n), MPI_DOUBLE, 0, 1, comm);
                else std::copy_n(host, n, result.data() + pos);
            }
        }
        if (printResults && !rank) {
            for (int r = 1; r < ranks; ++r) {
                size_t pos = offset(r);
                while (pos < offset(r + 1)) {
                    const int n = int(std::min(offset(r + 1) - pos, maxChunk));
                    MPI_Recv(result.data() + pos, n, MPI_DOUBLE, r, 1, comm, MPI_STATUS_IGNORE);
                    pos += n;
                }
            }
            print_results(result, "Concentration");
        }
    }
    int failed = 0;
    if (validate) {
        MPI_Allreduce(MPI_IN_PLACE, &invalid, 1, MPI_INT, MPI_MAX, comm);
        MPI_Allreduce(MPI_IN_PLACE, &low, 1, MPI_DOUBLE, MPI_MIN, comm);
        MPI_Allreduce(MPI_IN_PLACE, &high, 1, MPI_DOUBLE, MPI_MAX, comm);
        failed = invalid || low < -10.0 || high > 10.0;
        if (!rank) {
            printf("Validating result...\n");
            if (invalid) printf("Validation failed: found NaN or Inf value\n");
            else {
                printf("Concentration range: [%.6f, %.6f]\n", low, high);
                if (failed) printf("Validation failed: values out of expected range\n");
            }
            printf("Validation: %s\n", failed ? "FAILED" : "PASSED");
        }
    }
    CUDA(cudaFreeHost(host));
    CUDA(cudaFree(c));
    CUDA(cudaFree(mu));
    MPI_Comm_free(&comm);
    return failed;
}

int main(int argc, char** argv) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) MPI_Abort(MPI_COMM_WORLD, 1);
    int rank, world;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world);
    int status = run(argc, argv, rank, world);
    MPI_Bcast(&status, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Finalize();
    return status;
}
