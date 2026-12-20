#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>
#include <cuda_runtime.h>
#include <mpi.h>
#include <omp.h>

#include "../common/results_output.hpp"

using Real = double;

#define CUDA(call) checkCuda((call), #call, __LINE__)
void checkCuda(cudaError_t status, const char* call, int line) {
    if (status != cudaSuccess) {
        fprintf(stderr, "Line %d: %s: %s\n", line, call, cudaGetErrorString(status));
        std::abort();
    }
}

// Initialize both buffers, including fixed faces and the first input halos.
__global__ void initialize(Real* a, Real* b, size_t offset, size_t count) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += gridDim.x * blockDim.x) {
        a[i] = b[i] = Real((offset + i) % 19);
    }
}

// Adjacent lanes traverse x. Keep the three consecutive z values in registers.
__global__ void stencil(const Real* __restrict__ in, Real* __restrict__ out,
                        size_t nx, size_t ny, size_t begin, size_t end, size_t row) {
    const size_t x = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t y = blockIdx.y * blockDim.y + threadIdx.y + row;
    if (!x || x >= nx - 1 || y >= ny - 1) return;
    const size_t plane = nx * ny;
    for (size_t first = begin + blockIdx.z * 8; first < end; first += gridDim.z * 8) {
        size_t i = first * plane + y * nx + x;
        Real below = in[i - plane], center = in[i];
        for (size_t z = first; z < end && z < first + 8; ++z, i += plane) {
            Real above = in[i + plane];
            out[i] = (center + in[i-1] + in[i+1] + in[i-nx] + in[i+nx]
                      + below + above) / 7.0;
            below = center;
            center = above;
        }
    }
}

// Reduce locally before transferring validation statistics to the host.
// A non-finite value forces the upper bound to infinity.
__global__ void ranges(const Real* data, size_t count, double2* bounds) {
    Real lo = INFINITY, hi = -INFINITY;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += gridDim.x * blockDim.x) {
        const Real value = data[i];
        lo = fmin(lo, value);
        hi = isfinite(value) ? fmax(hi, value) : INFINITY;
    }
    __shared__ double2 local[256];
    const unsigned t = threadIdx.x;
    local[t] = make_double2(lo, hi);
    for (unsigned stride = 128; stride; stride /= 2) {
        __syncthreads();
        if (t < stride) {
            local[t].x = fmin(local[t].x, local[t+stride].x);
            local[t].y = fmax(local[t].y, local[t+stride].y);
        }
    }
    if (!t) bounds[blockIdx.x] = local[0];
}

struct Slab {
    size_t start, depth, offset, count;
    Real *input, *output;
    cudaStream_t compute, transfer;
    cudaEvent_t ready;
    // Alternate send buffers so a neighbor may still be reading the last one.
    Real* send[2][2] = {};
    Real* receive[2] = {};

    void update(size_t nx, size_t ny, size_t begin, size_t end) {
        if (begin >= end || nx < 3 || ny < 3) return;
        for (size_t row = 1; row < ny-1; row += 65535*8) {
            dim3 blocks((nx+31)/32, std::min<size_t>(65535, (ny-1-row+7)/8),
                        std::min<size_t>(65535, (end-begin+7)/8));
            stencil<<<blocks, dim3(32,8), 0, compute>>>(input, output, nx, ny, begin, end, row);
            CUDA(cudaGetLastError());
        }
    }
};

// Only the two outer faces of an OpenMP team cross MPI ranks.
void exchange(std::vector<Slab>& slabs, int rank, int parity, int plane) {
    MPI_Request requests[4];
    int n = 0;
    for (int side = 0; side < 2; ++side) {
        Slab& s = side ? slabs.back() : slabs.front();
        if (!s.receive[side]) continue;
        int peer = rank + (side ? 1 : -1);
        MPI_Irecv(s.receive[side], plane, MPI_DOUBLE, peer, 0, MPI_COMM_WORLD, &requests[n++]);
        MPI_Isend(s.send[parity][side], plane, MPI_DOUBLE, peer, 0, MPI_COMM_WORLD, &requests[n++]);
    }
    MPI_Waitall(n, requests, MPI_STATUSES_IGNORE);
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
        if (!rank) fprintf(stderr, "Invalid grid size or plane exceeds MPI count limit\n");
        return 1;
    }
    const size_t plane = nx * ny, bytes = plane * sizeof(Real);
    if (!rank) {
        printf("3D Stencil Benchmark\n");
        printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
        printf("Iterations: %d\n", iterations);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing grid...\n");
    }

    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
    int localRank, localSize, devices;
    MPI_Comm_rank(node, &localRank);
    MPI_Comm_size(node, &localSize);
    MPI_Comm_free(&node);
    CUDA(cudaGetDeviceCount(&devices));
    if (!devices) {
        fprintf(stderr, "No CUDA device available\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    omp_set_dynamic(0);
    // Interleave visible GPUs across ranks on the same host. A launcher may
    // also restrict each rank to a single device via CUDA_VISIBLE_DEVICES.
    int available = 1 + (devices - 1 - localRank % devices) / localSize;
    int workers = std::min({omp_get_max_threads(), omp_get_thread_limit(), available});
    std::vector<int> counts(ranks);
    MPI_Allgather(&workers, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
    // Distribute interior planes evenly. Include physical end faces in the output.
    const size_t interior = nz > 2 ? nz - 2 : 0;
    const int total = std::min<size_t>(std::max<size_t>(1, interior),
                                       std::accumulate(counts.begin(), counts.end(), 0));
    const int base = std::accumulate(counts.begin(), counts.begin()+rank, 0);
    workers = std::clamp(total - base, 0, workers);
    auto boundary = [=](int id) -> size_t {
        if (id == 0) return 0;
        if (id >= total) return nz;
        return 1 + interior * id / total;
    };
    const size_t start = boundary(base), length = (boundary(base+workers)-start)*plane;
    std::vector<Slab> slabs(workers);
    std::vector<Real> result;
    if (printResults) result.resize(rank ? length : plane*nz);
    double begin = 0, elapsed = 0;
    Real minimum = INFINITY, maximum = -INFINITY;
    // Extra initial planes can be regenerated independently on each GPU.
    // Shrink the overlap by one per step, then exchange just one plane.
    const int extra = total > 1 ? std::min({15, std::max(1, iterations)-1,
                                            int(interior/total/8)}) : 0;

    #pragma omp parallel num_threads(std::max(1, workers)) reduction(min:minimum) reduction(max:maximum)
    {
        const int t = omp_get_thread_num(), id = base+t;
        const bool left = id > 0, right = id+1 < total;
        const size_t shift = left * extra * plane;
        Slab empty{};
        Slab& s = workers ? slabs[t] : empty;
        if (workers) {
            if (omp_get_num_threads() != workers) std::abort();
            CUDA(cudaSetDevice((localRank + t*localSize) % devices));
            s.start = boundary(id);
            s.depth = boundary(id+1) - s.start;
            s.offset = left * plane;
            s.count = (s.depth + left + right)*plane;
            CUDA(cudaStreamCreateWithFlags(&s.compute, cudaStreamNonBlocking));
            CUDA(cudaStreamCreateWithFlags(&s.transfer, cudaStreamNonBlocking));
            CUDA(cudaEventCreateWithFlags(&s.ready, cudaEventDisableTiming));
            const size_t capacity = s.count + shift + right * extra * plane;
            CUDA(cudaMalloc(&s.input, capacity*sizeof(Real)));
            CUDA(cudaMalloc(&s.output, capacity*sizeof(Real)));
            initialize<<<4096,256,0,s.compute>>>(s.input, s.output, s.start*plane-s.offset-shift, capacity);
            for (int side = 0; side < 2; ++side) {
                if (!(side ? right : left) || iterations <= extra+1) continue;
                for (auto& pair : s.send)
                    CUDA(cudaHostAlloc(&pair[side], bytes, cudaHostAllocPortable));
                if (side ? t == workers-1 : t == 0)
                    CUDA(cudaHostAlloc(&s.receive[side], bytes, cudaHostAllocPortable));
            }
            CUDA(cudaStreamSynchronize(s.compute));
        }
        #pragma omp barrier
        #pragma omp master
        {
            if (!rank) printf("Running stencil computation...\n");
            MPI_Barrier(MPI_COMM_WORLD);
            begin = MPI_Wtime();
        }
        #pragma omp barrier
        if (workers) {
            const size_t end = s.count/plane - 1;
            for (int iter = 0; iter < iterations; ++iter) {
                if (iter < extra) {
                    const size_t width = extra - iter;
                    s.update(nx, ny, left ? 1+iter : 1, end + left*extra + right*width);
                    if (iter+1 == extra) {
                        s.input += shift;
                        s.output += shift;
                    }
                } else if (total == 1 || iter == iterations-1) {
                    s.update(nx, ny, 1, end);
                } else {
                    const int p = iter & 1;
                    // Finish outgoing planes first, then overlap copies and MPI with the bulk.
                    if (left) s.update(nx, ny, 1, 2);
                    if (right && (!left || end > 2)) s.update(nx, ny, end-1, end);
                    CUDA(cudaEventRecord(s.ready, s.compute));
                    CUDA(cudaStreamWaitEvent(s.transfer, s.ready, 0));
                    if (left) CUDA(cudaMemcpyAsync(s.send[p][0], s.output+plane, bytes,
                                                   cudaMemcpyDeviceToHost, s.transfer));
                    if (right) CUDA(cudaMemcpyAsync(s.send[p][1], s.output+(end-1)*plane, bytes,
                                                    cudaMemcpyDeviceToHost, s.transfer));
                    s.update(nx, ny, 1+left, end-right);
                    CUDA(cudaStreamSynchronize(s.transfer));
                    #pragma omp barrier
                    // Local copies can run while the primary thread handles MPI.
                    if (t > 0) CUDA(cudaMemcpyAsync(s.output, slabs[t-1].send[p][1], bytes,
                                                    cudaMemcpyHostToDevice, s.transfer));
                    if (t+1 < workers)
                        CUDA(cudaMemcpyAsync(s.output+end*plane, slabs[t+1].send[p][0], bytes,
                                             cudaMemcpyHostToDevice, s.transfer));
                    if (ranks > 1) {
                        #pragma omp master
                        exchange(slabs, rank, p, plane);
                        #pragma omp barrier
                        for (int side = 0; side < 2; ++side) {
                            if (s.receive[side])
                                CUDA(cudaMemcpyAsync(s.output+(side ? end*plane : 0), s.receive[side],
                                                     bytes, cudaMemcpyHostToDevice, s.transfer));
                        }
                    }
                    CUDA(cudaEventRecord(s.ready, s.transfer));
                    CUDA(cudaStreamWaitEvent(s.compute, s.ready, 0));
                }
                std::swap(s.input, s.output);
            }
            CUDA(cudaStreamSynchronize(s.compute));
        }
        #pragma omp barrier
        #pragma omp master
        elapsed = MPI_Wtime() - begin;

        if (workers) {
            const size_t elements = s.depth * plane;
            const Real* owned = s.input + s.offset;
            if (validate) {
                constexpr int blocks = 1024;
                double2* bounds;
                CUDA(cudaMalloc(&bounds, blocks*sizeof(double2)));
                ranges<<<blocks,256>>>(owned, elements, bounds);
                std::vector<double2> host(blocks);
                CUDA(cudaMemcpy(host.data(), bounds, blocks*sizeof(double2), cudaMemcpyDeviceToHost));
                CUDA(cudaFree(bounds));
                for (auto range : host) {
                    minimum = std::min(minimum, range.x);
                    maximum = std::max(maximum, range.y);
                }
            }
            if (printResults)
                CUDA(cudaMemcpy(result.data()+(s.start-start)*plane, owned,
                                elements*sizeof(Real), cudaMemcpyDeviceToHost));
            for (auto& pair : s.send)
                for (Real* ptr : pair) if (ptr) CUDA(cudaFreeHost(ptr));
            for (Real* ptr : s.receive) if (ptr) CUDA(cudaFreeHost(ptr));
            CUDA(cudaFree(s.input-shift));
            CUDA(cudaFree(s.output-shift));
            CUDA(cudaEventDestroy(s.ready));
            CUDA(cudaStreamDestroy(s.transfer));
            CUDA(cudaStreamDestroy(s.compute));
        }
    }
    double duration;
    MPI_Reduce(&elapsed, &duration, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (!rank) {
        double updates = nx > 2 && ny > 2 ? double(nx-2)*(ny-2)*interior*iterations : 0;
        printf("Computation time: %ld ms\n", long(duration*1000));
        printf("Performance: %.3f MCellUpdates/s\n", duration ? updates/duration/1e6 : 0);
    }
    if (printResults) {
        // Preserve the original linear order for Kahan summation and the byte hash.
        int first = counts[0];
        for (int r = 1; r < ranks && first < total; ++r) {
            size_t pos = boundary(first)*plane;
            first += counts[r];
            size_t stop = boundary(first)*plane;
            if (rank != 0 && rank != r) continue;
            for (size_t i = pos; i < stop;) {
                int n = std::min<size_t>(stop-i, 1<<26);
                if (!rank) MPI_Recv(result.data()+i, n, MPI_DOUBLE, r, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                else MPI_Send(result.data()+(i-pos), n, MPI_DOUBLE, 0, 1, MPI_COMM_WORLD);
                i += n;
            }
        }
        if (!rank) print_results(result, "Grid");
    }
    if (validate) {
        MPI_Allreduce(MPI_IN_PLACE, &minimum, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &maximum, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        bool invalid = !std::isfinite(maximum);
        bool valid = !invalid && minimum >= -1e6 && maximum <= 1e6;
        if (!rank) {
            printf("Validating result...\n");
            if (invalid) printf("Validation failed: found NaN or Inf value\n");
            else {
                printf("Value range: [%.6f, %.6f]\n", minimum, maximum);
                if (!valid) printf("Validation failed: values out of expected range\n");
            }
            printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
        }
        return !valid;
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
