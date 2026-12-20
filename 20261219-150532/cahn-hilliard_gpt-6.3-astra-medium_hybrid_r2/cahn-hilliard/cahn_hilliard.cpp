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

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA failure: %s\n", cudaGetErrorString(status));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

struct Slab {
    int nx, plane, depth;
    int lower, upper;
};

constexpr int threads = 256;
constexpr int strip = 8;

// Each thread walks a short column, retaining three consecutive Z values.
// Local plane 0 and depth+1 are ghosts. Clamp only at physical faces.
template<bool potential, bool edges>
__global__ void stencil(Slab s, const double* __restrict__ input,
                        const double* __restrict__ old, double* __restrict__ output,
                        int begin, int end) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= s.plane) return;
    const int x = p % s.nx;
    const int left = x != 0, right = x != s.nx - 1;
    const int down = p >= s.nx ? s.nx : 0;
    const int up = p < s.plane - s.nx ? s.nx : 0;
    const size_t stride = s.plane;
    const int tile = blockIdx.y + blockIdx.z * gridDim.y;
    const int first = edges ? (blockIdx.y ? s.depth : 1) : begin + tile * strip;
    if (!edges && first >= end) return;
    const int limit = edges ? first + 1 : min(first + strip, end);
    size_t i = first * stride + p;
    double v = input[i];
    double prev = first == 1 && s.lower == MPI_PROC_NULL ? v : input[i - stride];
    #pragma unroll 4
    for (int z = first; z < limit; ++z, i += stride) {
        const double next = z == s.depth && s.upper == MPI_PROC_NULL ? v : input[i + stride];
        // Unit spacing in all directions.
        const double lap = (input[i + right] + input[i - left] - 2.0 * v)
                         + (input[i + up] + input[i - down] - 2.0 * v)
                         + (next + prev - 2.0 * v);
        if constexpr (potential) {
            constexpr double e = 2.0 / 9.0;
            const double pair = fma(v + 1.0, -e, (v - 1.0) * -e);
            const double energy = fma(-2.0 * v, e, pair);
            const double bulk = fma(v * v, v, fma(4.5, energy, 3.0 * v));
            output[i] = bulk - 0.5 * lap;
        } else {
            output[i] = old[i] + 0.01 * lap;
        }
        prev = v;
        v = next;
    }
}

struct Exchange {
    Slab slab;
    MPI_Comm comm;
    double* staging = nullptr;
    cudaEvent_t ready{};
    cudaStream_t transfer{};

    static dim3 grid(int blocks, int planes) {
        int tiles = (planes + strip - 1) / strip;
        int layers = (tiles + 65534) / 65535;
        return dim3(blocks, (tiles + layers - 1) / layers, layers);
    }

    template<bool potential>
    void apply(double* input, const double* old, double* output) const {
        const size_t plane = slab.plane;
        const int blocks = (plane + threads - 1) / threads;
        const int depth = slab.depth;
        if (slab.lower == MPI_PROC_NULL && slab.upper == MPI_PROC_NULL) {
            stencil<potential, false><<<grid(blocks, depth), threads>>>(
                slab, input, old, output, 1, depth + 1);
            return;
        }

        const int peer[] = {slab.lower, slab.upper};
        double* send[] = {input + plane, input + depth * plane};
        double* recv[] = {input, input + (depth + 1) * plane};
        const size_t bytes = plane * sizeof(double);
        // The transfer stream can read the previous pass alongside the
        // interior kernel. Reuse the event only after queuing its wait.
        check(cudaEventRecord(ready));
        if (staging) {
            check(cudaStreamWaitEvent(transfer, ready));
            for (int side = 0; side < 2; ++side) {
                if (peer[side] == MPI_PROC_NULL) continue;
                check(cudaMemcpyAsync(staging + side * plane, send[side], bytes, cudaMemcpyDeviceToHost, transfer));
                send[side] = staging + side * plane;
                recv[side] = staging + (side + 2) * plane;
            }
        }
        // Wait only for outgoing data. MPI progresses while the GPU processes
        // all planes that do not need a remote neighbor.
        if (depth > 2) {
            stencil<potential, false><<<grid(blocks, depth - 2), threads>>>(
                slab, input, old, output, 2, depth);
        }
        if (staging) check(cudaStreamSynchronize(transfer));
        else check(cudaEventSynchronize(ready));
        MPI_Request requests[4];
        for (int side = 0; side < 2; ++side) {
            MPI_Irecv(recv[side], slab.plane, MPI_DOUBLE, peer[side], 0, comm, &requests[side]);
            MPI_Isend(send[side], slab.plane, MPI_DOUBLE, peer[side], 0, comm, &requests[side + 2]);
        }
        MPI_Waitall(4, requests, MPI_STATUSES_IGNORE);
        if (staging) {
            if (peer[0] != MPI_PROC_NULL)
                check(cudaMemcpyAsync(input, recv[0], bytes, cudaMemcpyHostToDevice, transfer));
            if (peer[1] != MPI_PROC_NULL)
                check(cudaMemcpyAsync(input + (depth + 1) * plane, recv[1], bytes, cudaMemcpyHostToDevice, transfer));
            check(cudaEventRecord(ready, transfer));
            check(cudaStreamWaitEvent(nullptr, ready));
        }
        stencil<potential, true><<<dim3(blocks, depth == 1 ? 1 : 2), threads>>>(
            slab, input, old, output, 0, 0);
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

    if (!nx || nx > INT_MAX / ny || nz > INT_MAX - 16 || nx * ny > SIZE_MAX / nz / sizeof(double)) {
        if (!rank) fprintf(stderr, "Invalid or oversized grid\n");
        return 1;
    }
    if (!rank) {
        printf("Cahn-Hilliard Phase Separation Benchmark\n");
        printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
        printf("Time steps: %d\n", iterations);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing concentration field...\n");
    }

    // Assign devices by node-local rank, also respecting scheduler visibility.
    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
    int localRank, devices;
    MPI_Comm_rank(node, &localRank);
    MPI_Comm_free(&node);
    const int active = std::min(size_t(ranks), nz);
    MPI_Comm comm;
    MPI_Comm_split(MPI_COMM_WORLD, rank < active ? 0 : MPI_UNDEFINED, rank, &comm);
    if (rank >= active) return 0;
    check(cudaGetDeviceCount(&devices));
    if (!devices) {
        fprintf(stderr, "No CUDA device available\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    check(cudaSetDevice(localRank % devices));

    const size_t plane = nx * ny, volume = plane * nz;
    auto offset = [=](int r) {
        return (r * (nz / active) + std::min(size_t(r), nz % active)) * plane;
    };
    const size_t start = offset(rank), count = offset(rank + 1) - start;
    Slab slab{int(nx), int(plane), int(count / plane),
              rank ? rank - 1 : MPI_PROC_NULL, rank + 1 < active ? rank + 1 : MPI_PROC_NULL};
    Exchange exchange{slab, comm};
    if (active > 1) {
        check(cudaEventCreateWithFlags(&exchange.ready, cudaEventDisableTiming));
        bool direct = false;
#if defined(MPIX_CUDA_AWARE_SUPPORT) && MPIX_CUDA_AWARE_SUPPORT
        direct = MPIX_Query_cuda_support();
#endif
        if (!direct) {
            check(cudaStreamCreateWithFlags(&exchange.transfer, cudaStreamNonBlocking));
            check(cudaMallocHost(&exchange.staging, 4 * plane * sizeof(double)));
        }
    }

    double *cold, *cnew, *mu;
    const size_t bytes = (count + 2 * plane) * sizeof(double);
    check(cudaMalloc(&cold, bytes));
    check(cudaMalloc(&cnew, bytes));
    check(cudaMalloc(&mu, bytes));

    // Avoid starting a full node's worth of threads for small slabs.
    const int workers = std::min(size_t(omp_get_max_threads()), 1 + count / 65536);
    std::vector<double> host(printResults && !rank ? volume : count);
    #pragma omp parallel for schedule(static) num_threads(workers)
    for (size_t i = 0; i < count; ++i) {
        const double pseudo = ((start + i + 1) * 1299709 % volume) / double(volume);
        host[i] = -1.0 + 2.0 * pseudo;
    }
    check(cudaMemcpy(cold + plane, host.data(), count * sizeof(double), cudaMemcpyHostToDevice));
    check(cudaDeviceSynchronize());
    if (!rank) printf("Running Cahn-Hilliard simulation...\n");
    MPI_Barrier(comm);
    double begin = MPI_Wtime();
    for (int t = 0; t < iterations; ++t) {
        exchange.apply<true>(cold, nullptr, mu);
        exchange.apply<false>(mu, cold, cnew);
        std::swap(cold, cnew);
    }
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    double elapsed = MPI_Wtime() - begin, seconds;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, comm);
    if (!rank) {
        printf("Computation time: %ld ms\n", long(seconds * 1000));
        printf("Performance: %.3f MCellUpdates/s\n", double(volume) * iterations / seconds / 1e6);
    }

    if (validate || printResults)
        check(cudaMemcpy(host.data(), cold + plane, count * sizeof(double), cudaMemcpyDeviceToHost));
    check(cudaFree(cold));
    check(cudaFree(cnew));
    check(cudaFree(mu));
    if (exchange.staging) {
        check(cudaStreamDestroy(exchange.transfer));
        check(cudaFreeHost(exchange.staging));
    }
    if (active > 1) check(cudaEventDestroy(exchange.ready));

    if (printResults) {
        // Preserve the serial Kahan sum and byte hash in global index order.
        // Chunk transfers so MPI counts remain representable on large grids.
        for (int r = 1; r < active; ++r) {
            if (rank && rank != r) continue;
            const size_t n = offset(r + 1) - offset(r);
            for (size_t i = 0; i < n; i += INT_MAX) {
                int chunk = std::min(n - i, size_t(INT_MAX));
                if (rank)
                    MPI_Send(host.data() + i, chunk, MPI_DOUBLE, 0, 1, comm);
                else
                    MPI_Recv(host.data() + offset(r) + i, chunk, MPI_DOUBLE, r, 1,
                             comm, MPI_STATUS_IGNORE);
            }
        }
        if (!rank) print_results(host, "Concentration");
    }
    if (!validate) {
        MPI_Comm_free(&comm);
        return 0;
    }

    double low = host[0], high = host[0];
    int invalid = 0;
    #pragma omp parallel for reduction(min:low) reduction(max:high) reduction(|:invalid) num_threads(workers)
    for (size_t i = 0; i < count; ++i) {
        invalid |= !std::isfinite(host[i]);
        low = std::min(low, host[i]);
        high = std::max(high, host[i]);
    }
    MPI_Allreduce(MPI_IN_PLACE, &invalid, 1, MPI_INT, MPI_MAX, comm);
    MPI_Allreduce(MPI_IN_PLACE, &low, 1, MPI_DOUBLE, MPI_MIN, comm);
    MPI_Allreduce(MPI_IN_PLACE, &high, 1, MPI_DOUBLE, MPI_MAX, comm);
    const bool valid = !invalid && low >= -10.0 && high <= 10.0;
    if (!rank) {
        printf("Validating result...\n");
        if (invalid) {
            printf("Validation failed: found NaN or Inf value\n");
        } else {
            printf("Concentration range: [%.6f, %.6f]\n", low, high);
            if (!valid) printf("Validation failed: values out of expected range\n");
        }
        printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
    }
    MPI_Comm_free(&comm);
    return valid ? 0 : 1;
}

int main(int argc, char** argv) {
    int provided, rank, ranks;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) MPI_Abort(MPI_COMM_WORLD, 1);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    const int status = run(argc, argv, rank, ranks);
    MPI_Finalize();
    return status;
}
