#include <cuda_runtime.h>
#include <mpi.h>
#ifdef OPEN_MPI
#include <mpi-ext.h>
#endif
#include <omp.h>
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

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

// Each thread slides a three-value window through a short column. The two
// passes read different fields, so the second can update c in place.
template<bool potential, int layers>
__global__ void stencil(const double* __restrict__ src, double* __restrict__ dst,
                        Slab s, int begin, int end) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= s.nx) return;
    for (int y = blockIdx.y * blockDim.y + threadIdx.y; y < s.ny;
         y += gridDim.y * blockDim.y) {
        for (int z = begin + blockIdx.z * layers; z < end; z += gridDim.z * layers) {
            size_t i = (size_t(z) + 1) * s.plane + size_t(y) * s.nx + x;
            double v = src[i];
            double prev = (z || s.lower) ? src[i - s.plane] : v;
            #pragma unroll
            for (int k = 0; k < layers; ++k) {
                if (z + k >= end) break;
                double next = (z + k + 1 < s.depth || s.upper) ? src[i + s.plane] : v;
                double xx = (src[i + (x + 1 < s.nx)] + src[i - (x > 0)]) - 2.0 * v;
                double yy = (src[i + (y + 1 < s.ny ? s.nx : 0)] +
                             src[i - (y ? s.nx : 0)]) - 2.0 * v;
                double zz = (next + prev) - 2.0 * v;
                double lap = (xx + yy) + zz; // unit grid spacing
                if constexpr (potential) {
                    constexpr double e = 2.0 / 9.0;
                    double mix = fma(v + 1.0, -e, (v - 1.0) * -e);
                    mix = fma(-2.0 * v, e, mix);
                    double bulk = fma(v * v, v, fma(4.5, mix, 3.0 * v));
                    dst[i] = bulk - 0.5 * lap;
                } else {
                    dst[i] = fma(0.01, lap, dst[i]);
                }
                prev = v;
                v = next;
                i += s.plane;
            }
        }
    }
}

template<bool potential, int layers>
void launch(const double* src, double* dst, Slab s, int begin, int end, cudaStream_t stream) {
    if (end <= begin) return;
    dim3 block(32, 8);
    dim3 grid((s.nx - 1) / 32 + 1, std::min(65535, (s.ny - 1) / 8 + 1),
              std::min(65535, (end - begin - 1) / layers + 1));
    stencil<potential, layers><<<grid, block, 0, stream>>>(src, dst, s, begin, end);
    CUDA(cudaGetLastError());
}

struct Exchange {
    Slab s;
    int rank;
    cudaStream_t interior, edge;
    cudaEvent_t ready;
    double* staging = nullptr;

    Exchange(Slab slab, int id) : s(slab), rank(id) {
        CUDA(cudaStreamCreateWithFlags(&interior, cudaStreamNonBlocking));
        CUDA(cudaStreamCreateWithFlags(&edge, cudaStreamNonBlocking));
        CUDA(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
        // Resolve lazy CUDA module loading outside the simulation timer.
        cudaFuncAttributes attr;
        CUDA(cudaFuncGetAttributes(&attr, stencil<true, 4>));
        CUDA(cudaFuncGetAttributes(&attr, stencil<false, 4>));
        CUDA(cudaFuncGetAttributes(&attr, stencil<true, 1>));
        CUDA(cudaFuncGetAttributes(&attr, stencil<false, 1>));
        bool direct = false;
#ifdef MPIX_CUDA_AWARE_SUPPORT
        direct = MPIX_Query_cuda_support() != 0;
#endif
        if (!direct && (s.lower || s.upper))
            CUDA(cudaMallocHost(&staging, 4 * s.plane * sizeof(double)));
    }

    ~Exchange() {
        if (staging) CUDA(cudaFreeHost(staging));
        CUDA(cudaEventDestroy(ready));
        CUDA(cudaStreamDestroy(interior));
        CUDA(cudaStreamDestroy(edge));
    }

    template<bool potential>
    void pass(double* src, double* dst) {
        if (!s.lower && !s.upper) {
            if (s.plane * s.depth < 1024 * 1024)
                launch<potential, 1>(src, dst, s, 0, s.depth, interior);
            else
                launch<potential, 4>(src, dst, s, 0, s.depth, interior);
            return;
        }

        // Only the previous edge kernels produce outgoing planes. The
        // previous interior kernel may still be running on its own stream.
        const size_t n = s.plane, bytes = n * sizeof(double);
        const int peer[] = {rank - 1, rank + 1};
        const bool active[] = {s.lower, s.upper};
        double* send[] = {src + n, src + s.depth * n};
        double* recv[] = {src, src + (s.depth + 1) * n};
        CUDA(cudaStreamSynchronize(edge));
        CUDA(cudaEventRecord(ready, interior));
        launch<potential, 4>(src, dst, s, s.lower, s.depth - s.upper, interior);
        MPI_Request requests[4];
        int count = 0;
        for (int d = 0; d < 2; ++d) {
            if (!active[d]) continue;
            MPI_Irecv(staging ? staging + d * n : recv[d], int(n), MPI_DOUBLE,
                      peer[d], 0, MPI_COMM_WORLD, &requests[count++]);
            if (staging)
                CUDA(cudaMemcpyAsync(staging + (2 + d) * n, send[d], bytes,
                                     cudaMemcpyDeviceToHost, edge));
        }
        if (staging) CUDA(cudaStreamSynchronize(edge));
        for (int d = 0; d < 2; ++d)
            if (active[d])
                MPI_Isend(staging ? staging + (2 + d) * n : send[d], int(n), MPI_DOUBLE,
                          peer[d], 0, MPI_COMM_WORLD, &requests[count++]);

        MPI_Waitall(count, requests, MPI_STATUSES_IGNORE);
        if (staging) {
            for (int d = 0; d < 2; ++d)
                if (active[d])
                    CUDA(cudaMemcpyAsync(recv[d], staging + d * n, bytes,
                                         cudaMemcpyHostToDevice, edge));
        }
        // Edges need the preceding pass's interior, not the current one.
        CUDA(cudaStreamWaitEvent(edge, ready, 0));
        if (s.lower) launch<potential, 1>(src, dst, s, 0, 1, edge);
        if (s.upper && (!s.lower || s.depth > 1))
            launch<potential, 1>(src, dst, s, s.depth - 1, s.depth, edge);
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

int run(int argc, char** argv, int rank, int ranks) {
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
        if (!rank) fprintf(stderr, "Invalid grid dimensions or plane too large\n");
        return 1;
    }

    ranks = std::min(ranks, int(nz));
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
        fprintf(stderr, "No CUDA device available\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    CUDA(cudaSetDevice(localRank % devices));

    const size_t plane = nx * ny, volume = plane * nz;
    auto offset = [=](int r) { return (nz / ranks * r + std::min(size_t(r), nz % ranks)) * plane; };
    const size_t first = offset(rank), cells = offset(rank + 1) - first;
    Slab slab{int(nx), int(ny), int(cells / plane), plane, rank > 0, rank + 1 < ranks};
    if (!rank) {
        printf("Cahn-Hilliard Phase Separation Benchmark\n");
        printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
        printf("Time steps: %d\n", iterations);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing concentration field...\n");
    }

    double *c, *mu;
    const size_t bytes = (cells + 2 * plane) * sizeof(double);
    CUDA(cudaMalloc(&c, bytes));
    CUDA(cudaMalloc(&mu, bytes));
    Exchange exchange(slab, rank);
    // Bound per-rank host storage even for large GPU subdomains.
    constexpr size_t chunk = 1u << 22;
    const size_t capacity = std::min(chunk, cells);
    std::unique_ptr<double[]> host(new double[capacity]);
    const int threads = std::min(omp_get_max_threads(), int(1 + capacity / 32768));
    for (size_t base = 0; base < cells; base += capacity) {
        const size_t len = std::min(capacity, cells - base);
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (size_t i = 0; i < len; ++i) {
            const size_t id = first + base + i;
            double pseudo = ((id + 1) * 1299709 % volume) / double(volume);
            host[i] = -1.0 + 2.0 * pseudo;
        }
        CUDA(cudaMemcpy(c + plane + base, host.get(), len * sizeof(double), cudaMemcpyHostToDevice));
    }
    CUDA(cudaDeviceSynchronize());
    if (!rank) printf("Running Cahn-Hilliard simulation...\n");
    MPI_Barrier(group);
    double start = MPI_Wtime();
    for (int t = 0; t < iterations; ++t) {
        exchange.pass<true>(c, mu);
        exchange.pass<false>(mu, c);
    }
    CUDA(cudaDeviceSynchronize());
    double elapsed = MPI_Wtime() - start, seconds;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, group);
    if (!rank) {
        printf("Computation time: %ld ms\n", long(seconds * 1000));
        printf("Performance: %.3f MCellUpdates/s\n", double(volume) * iterations / seconds / 1e6);
    }

    // Only -r needs the entire field in global order for the byte hash and
    // Kahan sum. Transfer it in bounded messages to avoid MPI count overflow.
    std::vector<double> result;
    if (printResults && !rank) result.resize(volume);
    double low = INFINITY, high = -INFINITY;
    int bad = 0;
    if (validate || printResults) {
        for (size_t base = 0; base < cells; base += capacity) {
            const size_t len = std::min(capacity, cells - base);
            double* data = printResults && !rank ? result.data() + base : host.get();
            CUDA(cudaMemcpy(data, c + plane + base, len * sizeof(double), cudaMemcpyDeviceToHost));
            if (validate) {
                #pragma omp parallel for num_threads(threads) reduction(min:low) reduction(max:high) reduction(|:bad)
                for (size_t i = 0; i < len; ++i) {
                    bad |= !std::isfinite(data[i]);
                    low = std::min(low, data[i]);
                    high = std::max(high, data[i]);
                }
            }
            if (printResults && rank) MPI_Send(data, int(len), MPI_DOUBLE, 0, 1, group);
        }
    }
    if (printResults && !rank) {
        for (int r = 1; r < ranks; ++r)
            for (size_t i = offset(r); i < offset(r + 1); i += chunk)
                MPI_Recv(result.data() + i, int(std::min(chunk, offset(r + 1) - i)),
                         MPI_DOUBLE, r, 1, group, MPI_STATUS_IGNORE);
        print_results(result, "Concentration");
    }
    if (validate) {
        MPI_Allreduce(MPI_IN_PLACE, &low, 1, MPI_DOUBLE, MPI_MIN, group);
        MPI_Allreduce(MPI_IN_PLACE, &high, 1, MPI_DOUBLE, MPI_MAX, group);
        MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_INT, MPI_MAX, group);
        if (!rank) {
            printf("Validating result...\n");
            if (bad) printf("Validation failed: found NaN or Inf value\n");
            else {
                printf("Concentration range: [%.6f, %.6f]\n", low, high);
                if (high > 10 || low < -10) printf("Validation failed: values out of expected range\n");
            }
        }
        bad |= high > 10 || low < -10;
        if (!rank) printf("Validation: %s\n", bad ? "FAILED" : "PASSED");
    }
    CUDA(cudaFree(c));
    CUDA(cudaFree(mu));
    MPI_Comm_free(&group);
    return bad;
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
