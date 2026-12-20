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

static void check(cudaError_t status, int line) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA error at line %d: %s\n", line, cudaGetErrorString(status));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}
#define CUDA(call) check((call), __LINE__)

struct Slab {
    int nx, ny, depth;
    size_t plane;
    int lower, upper;
};

// Owned planes are numbered 1..depth. At physical faces the neighbor
// is the center itself, while internal faces read the adjacent ghost plane.
template<bool potential, int planesPerThread>
__global__ void stencil(const double* __restrict__ input, double* __restrict__ output,
                        Slab s, int first, int last, int stride, int yOffset) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = yOffset + blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= s.nx || y >= s.ny) return;
    const size_t xy = size_t(y) * s.nx + x;
    // A one-plane launch handles the two faces, skipping the interior.
    const int extent = planesPerThread == 1 ? int(last > first) : last-first;
    for (int base = blockIdx.z * planesPerThread; base <= extent;
         base += gridDim.z * planesPerThread) {
        int z = first + base * stride;
        size_t i = z * s.plane + xy;
        double center = input[i];
        double below = (z == 1 && s.lower == MPI_PROC_NULL) ? center : input[i-s.plane];
        #pragma unroll
        for (int j = 0; j < planesPerThread; ++j) {
            if (z > last) break;
            const double above = (z == s.depth && s.upper == MPI_PROC_NULL)
                                 ? center : input[i+s.plane];
            const double xx = input[i+(x+1 < s.nx)] + input[i-(x > 0)] - 2.0*center;
            const double yy = input[i+(y+1 < s.ny ? s.nx : 0)] +
                              input[i-(y > 0 ? s.nx : 0)] - 2.0*center;
            const double zz = above + below - 2.0*center;
            const double lap = xx + yy + zz; // unit grid spacing
            if constexpr (potential) {
                constexpr double e = 2.0/9.0;
                const double pair = fma(center+1.0, -e, (center-1.0)*(-e));
                const double energy = fma(-2.0*center, e, pair);
                const double bulk = fma(center*center, center, fma(4.5, energy, 3.0*center));
                output[i] = bulk - 0.5*lap;
            } else {
                // Only this thread reads the old concentration at i.
                output[i] = fma(0.01, lap, output[i]);
            }
            below = center;
            center = above;
            ++z;
            i += s.plane;
        }
    }
}

struct Solver {
    Slab s;
    cudaStream_t compute, transfer;
    cudaEvent_t facesReady;
    double* staging = nullptr;

    explicit Solver(Slab slab) : s(slab) {
        CUDA(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking));
        CUDA(cudaStreamCreateWithFlags(&transfer, cudaStreamNonBlocking));
        CUDA(cudaEventCreateWithFlags(&facesReady, cudaEventDisableTiming));
        // Resolve lazy module loading and PTX compilation before timing.
        cudaFuncAttributes attributes;
        CUDA(cudaFuncGetAttributes(&attributes, stencil<true, 4>));
        CUDA(cudaFuncGetAttributes(&attributes, stencil<false, 4>));
        CUDA(cudaFuncGetAttributes(&attributes, stencil<true, 1>));
        CUDA(cudaFuncGetAttributes(&attributes, stencil<false, 1>));
        CUDA(cudaEventRecord(facesReady, compute));
        bool direct = false;
#if defined(OMPI_HAVE_MPI_EXT_CUDA) && OMPI_HAVE_MPI_EXT_CUDA
        direct = MPIX_Query_cuda_support();
#endif
        if (!direct && (s.lower != MPI_PROC_NULL || s.upper != MPI_PROC_NULL))
            CUDA(cudaMallocHost(&staging, 4*s.plane*sizeof(double)));
    }

    ~Solver() {
        if (staging) CUDA(cudaFreeHost(staging));
        CUDA(cudaEventDestroy(facesReady));
        CUDA(cudaStreamDestroy(transfer));
        CUDA(cudaStreamDestroy(compute));
    }

    template<bool potential, int chunk = 4>
    void launch(double* input, double* output, int first, int last, int stride = 1) {
        if (first > last) return;
        const dim3 block(32, 8);
        const int blocks = (last-first)/stride/chunk + 1;
        constexpr int rows = 65535*8;
        for (int y = 0; y < s.ny; y += rows) {
            const dim3 grid((s.nx+31)/32, (std::min(s.ny-y, rows)+7)/8, std::min(blocks, 65535));
            stencil<potential, chunk><<<grid, block, 0, compute>>>(
                input, output, s, first, last, stride, y);
            CUDA(cudaGetLastError());
        }
    }

    template<bool potential>
    void phase(double* input, double* output) {
        if (s.lower == MPI_PROC_NULL && s.upper == MPI_PROC_NULL) {
            launch<potential>(input, output, 1, s.depth);
            return;
        }
        // The previous phase produced its faces first. Its interior can
        // continue on the compute stream throughout this exchange.
        const int peer[] = {s.lower, s.upper};
        double* face[] = {input+s.plane, input+s.depth*s.plane};
        double* ghost[] = {input, input+(s.depth+1)*s.plane};
        MPI_Request requests[4];
        int n = 0;
        const size_t bytes = s.plane*sizeof(double);
        if (staging) CUDA(cudaStreamWaitEvent(transfer, facesReady, 0));
        for (int k = 0; k < 2; ++k) {
            if (peer[k] == MPI_PROC_NULL) continue;
            double* recv = staging ? staging+(2+k)*s.plane : ghost[k];
            MPI_Irecv(recv, s.plane, MPI_DOUBLE, peer[k], 0, MPI_COMM_WORLD, &requests[n++]);
            if (staging)
                CUDA(cudaMemcpyAsync(staging+k*s.plane, face[k], bytes, cudaMemcpyDeviceToHost, transfer));
        }
        if (staging) CUDA(cudaStreamSynchronize(transfer));
        else CUDA(cudaEventSynchronize(facesReady));
        for (int k = 0; k < 2; ++k) {
            if (peer[k] == MPI_PROC_NULL) continue;
            MPI_Isend(staging ? staging+k*s.plane : face[k], s.plane, MPI_DOUBLE,
                      peer[k], 0, MPI_COMM_WORLD, &requests[n++]);
        }
        MPI_Waitall(n, requests, MPI_STATUSES_IGNORE);
        if (staging) {
            for (int k = 0; k < 2; ++k)
                if (peer[k] != MPI_PROC_NULL)
                    CUDA(cudaMemcpyAsync(ghost[k], staging+(2+k)*s.plane, bytes,
                                         cudaMemcpyHostToDevice, transfer));
            CUDA(cudaStreamSynchronize(transfer));
        }
        launch<potential, 1>(input, output, 1, s.depth, std::max(1, s.depth-1));
        CUDA(cudaEventRecord(facesReady, compute));
        launch<potential>(input, output, 2, s.depth-1);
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

    if (!rank) {
        printf("Cahn-Hilliard Phase Separation Benchmark\n");
        printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
        printf("Time steps: %d\n", iterations);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    if (!nx || nx > INT_MAX-32 || ny > INT_MAX-65535*8 || nz > INT_MAX-4*65535 ||
        nx*ny > INT_MAX || nx*ny > SIZE_MAX/sizeof(double)/(nz+2)) {
        if (!rank) fprintf(stderr, "Invalid or unsupported grid dimensions\n");
        return 1;
    }
    const size_t plane = nx*ny, volume = plane*nz;
    const int active = std::min(ranks, int(nz));
    auto offset = [=](int r) {
        return (r*(nz/ranks) + std::min(size_t(r), nz%ranks))*plane;
    };
    const size_t start = offset(rank), count = offset(rank+1)-start;
    const Slab slab{int(nx), int(ny), int(count/plane), plane,
                    rank ? rank-1 : MPI_PROC_NULL, rank+1 < active ? rank+1 : MPI_PROC_NULL};

    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
    int localRank;
    MPI_Comm_rank(node, &localRank);
    MPI_Comm_free(&node);

    if (!rank) printf("Initializing concentration field...\n");
    std::vector<double> host(count);
    const int threads = std::min<size_t>(omp_get_max_threads(), 1+count/65536);
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (size_t i = 0; i < count; ++i) {
        const double pseudo = ((start+i+1)*1299709 % volume) / double(volume);
        host[i] = -1.0 + 2.0*pseudo;
    }

    double elapsed = 0;
    if (count) {
        int devices;
        CUDA(cudaGetDeviceCount(&devices));
        if (!devices) {
            fprintf(stderr, "No CUDA device available on rank %d\n", rank);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        CUDA(cudaSetDevice(localRank % devices));
        Solver solver(slab);
        double *c, *mu;
        const size_t bytes = (count+2*plane)*sizeof(double);
        CUDA(cudaMalloc(&c, bytes));
        CUDA(cudaMalloc(&mu, bytes));
        CUDA(cudaMemcpy(c+plane, host.data(), count*sizeof(double), cudaMemcpyHostToDevice));
        CUDA(cudaDeviceSynchronize());
        if (!validate && !printResults) std::vector<double>().swap(host);

        if (!rank) printf("Running Cahn-Hilliard simulation...\n");
        MPI_Barrier(MPI_COMM_WORLD);
        const double begin = MPI_Wtime();
        for (int step = 0; step < iterations; ++step) {
            solver.phase<true>(c, mu);
            solver.phase<false>(mu, c);
        }
        CUDA(cudaStreamSynchronize(solver.compute));
        elapsed = MPI_Wtime()-begin;
        if (validate || printResults)
            CUDA(cudaMemcpy(host.data(), c+plane, count*sizeof(double), cudaMemcpyDeviceToHost));
        CUDA(cudaFree(mu));
        CUDA(cudaFree(c));
    } else {
        MPI_Barrier(MPI_COMM_WORLD);
    }
    double seconds;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (!rank) {
        printf("Computation time: %ld ms\n", long(seconds*1000));
        printf("Performance: %.3f MCellUpdates/s\n", seconds ? double(volume)*iterations/seconds/1e6 : 0);
    }

    // Preserve the original linear order for Kahan summation and byte hashing.
    if (printResults) {
        if (!rank) host.resize(volume);
        for (int r = 1; r < active; ++r) {
            if (rank && rank != r) continue;
            for (size_t i = offset(r); i < offset(r+1); ) {
                const int n = std::min<size_t>(INT_MAX, offset(r+1)-i);
                if (rank) MPI_Send(host.data()+(i-start), n, MPI_DOUBLE, 0, 1, MPI_COMM_WORLD);
                else MPI_Recv(host.data()+i, n, MPI_DOUBLE, r, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                i += n;
            }
        }
        if (!rank) print_results(host, "Concentration");
    }
    if (validate) {
        double low = INFINITY, high = -INFINITY;
        int invalid = 0;
        #pragma omp parallel for reduction(min:low) reduction(max:high) reduction(|:invalid) num_threads(threads)
        for (size_t i = 0; i < count; ++i) {
            invalid |= !std::isfinite(host[i]);
            low = std::min(low, host[i]);
            high = std::max(high, host[i]);
        }
        double range[] = {-low, high, double(invalid)};
        MPI_Allreduce(MPI_IN_PLACE, range, 3, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        const bool valid = !range[2] && range[0] <= 10 && range[1] <= 10;
        if (!rank) {
            printf("Validating result...\n");
            if (range[2]) printf("Validation failed: found NaN or Inf value\n");
            else {
                printf("Concentration range: [%.6f, %.6f]\n", -range[0], range[1]);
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
    const int status = run(argc, argv, rank, ranks);
    MPI_Finalize();
    return status;
}
