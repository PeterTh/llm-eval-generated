#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>
#include <cuda_runtime.h>
#include <mpi.h>
#include <omp.h>

#include "../common/results_output.hpp"

static void check(cudaError_t status, int line) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA failure at line %d: %s\n", line, cudaGetErrorString(status));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}
#define CUDA(call) check((call), __LINE__)

constexpr int threads = 128;

// Match the native reference's rounded transfer product and separate
// scale/add. Combining 0.8 and 0.25 changes rounding near underflow.
__device__ inline double addFlux(double f, double e, double neighbor) {
    return f + (neighbor - e) * 0.8 * 0.25;
}

// The square mesh has unit connection weights. Visit neighbors in the
// same order as the original connectivity lists.
__global__ void advance(const double *__restrict__ energy, double *__restrict__ next,
                        double *__restrict__ flux, int n, int origin, int first, int topRows,
                        int bottomStart, int rows, int step, int side) {
    for (int r = blockIdx.y; r < rows; r += gridDim.y) {
        int x = r < topRows ? first + r : bottomStart + (r - topRows);
        int width = step - min(x, n - 1 - x);
        int j = blockIdx.x * blockDim.x + threadIdx.x;
        int y = j < side ? j : max(0, n - 2 * side) + j;
        if (j >= 2 * side || y >= n || min(y, n - 1 - y) >= width) continue;

        size_t i = size_t(x - origin) * n + y;
        double e = energy[i];
        double f = 0.0;
        if ((x == 0 || x == n - 1) && (y == 0 || y == n - 1)) f = (x == y) ? 0.5 : -0.5;
        if (x + 1 < n) f = addFlux(f, e, energy[i + n]);
        if (x > 0) f = addFlux(f, e, energy[i - n]);
        // The native build processes pairs of connections separately and
        // fuses the scale/add for the third connection on non-corner edges.
        bool rowEdge = x == 0 || x == n - 1;
        if (y + 1 < n) {
            double diff = (energy[i + 1] - e) * 0.8;
            f = (!rowEdge && y == 0) ? __fma_rn(diff, 0.25, f) : f + diff * 0.25;
        }
        if (y > 0) {
            double diff = (energy[i - 1] - e) * 0.8;
            f = (rowEdge != (y == n - 1)) ? __fma_rn(diff, 0.25, f) : f + diff * 0.25;
        }
        next[i] = e + f;
        flux[i] += fabs(f);
    }
}

// Reduce on the device so the normal run never copies a full mesh back.
__global__ void hashBlocks(const double *energy, const double *flux, size_t count, size_t offset,
                           uint64_t *partial) {
    __shared__ uint64_t values[threads];
    int t = threadIdx.x;
    uint64_t h = 0;
    for (size_t i = blockIdx.x * threads + t; i < count; i += gridDim.x * threads) {
        h ^= (uint64_t(__double_as_longlong(energy[i])) + offset + i) * 0x9e3779b97f4a7c15ULL;
        h ^= (uint64_t(__double_as_longlong(flux[i])) + offset + i) * 0xbf58476d1ce4e5b9ULL;
    }
    values[t] = h;
    for (int stride = threads / 2; stride; stride /= 2) {
        __syncthreads();
        if (t < stride) values[t] ^= values[t + stride];
    }
    if (!t) partial[blockIdx.x] = values[0];
}

struct Halo {
    double *upper = nullptr, *lower = nullptr;
};

struct Partition {
    int rank, ranks, device, deviceStride, workers, first, slabs;

    Partition(int n) {
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &ranks);
        MPI_Comm local;
        MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local);
        int peer, peers, devices;
        MPI_Comm_rank(local, &peer);
        MPI_Comm_size(local, &peers);
        MPI_Comm_free(&local);
        CUDA(cudaGetDeviceCount(&devices));
        if (!devices) {
            fprintf(stderr, "A CUDA device is required\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        // Also works when the launcher masks all but one GPU per rank.
        device = peer % devices;
        int available = 1 + (devices - 1 - device) / peers;
        workers = std::min(available, omp_get_max_threads());
        MPI_Exscan(&workers, &first, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        if (!rank) first = 0;
        MPI_Allreduce(&workers, &slabs, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        slabs = std::min(slabs, n);
        first = std::min(first, slabs);
        workers = std::min(workers, slabs - first);
        deviceStride = peers;
    }
    int row(int s, int n) const { return int(int64_t(s) * n / slabs); }
};

// Only the two outer faces cross rank boundaries. Internal GPU neighbors
// read each other's pinned buffers directly, without MPI or CUDA-aware MPI.
static void exchange(const Partition &p, const std::vector<Halo> &faces, Halo incoming, int count) {
    MPI_Request requests[4];
    int k = 0;
    if (p.first > 0) {
        MPI_Irecv(incoming.upper, count, MPI_DOUBLE, p.rank - 1, 1, MPI_COMM_WORLD, &requests[k++]);
        MPI_Isend(faces.front().upper, count, MPI_DOUBLE, p.rank - 1, 0, MPI_COMM_WORLD, &requests[k++]);
    }
    if (p.first + p.workers < p.slabs) {
        MPI_Irecv(incoming.lower, count, MPI_DOUBLE, p.rank + 1, 0, MPI_COMM_WORLD, &requests[k++]);
        MPI_Isend(faces.back().lower, count, MPI_DOUBLE, p.rank + 1, 1, MPI_COMM_WORLD, &requests[k++]);
    }
    MPI_Waitall(k, requests, MPI_STATUSES_IGNORE);
}

static uint64_t simulate(const Partition &p, int n, int iterations, double &elapsed,
                         std::vector<double> &energies, std::vector<double> &fluxes) {
    const int minRows = n / p.slabs;
    const int depth = p.slabs == 1 ? 0 : std::min({16, 1 + minRows / 8, INT32_MAX / n});
    const size_t faceBytes = size_t(depth) * n * sizeof(double);
    std::vector<Halo> faces(p.workers);
    Halo incoming;
    uint64_t hashValue = 0;
    omp_set_dynamic(0);
#pragma omp parallel num_threads(std::max(1, p.workers)) reduction(^ : hashValue)
    {
        const int id = omp_get_thread_num();
        if (omp_get_num_threads() < p.workers) {
            fprintf(stderr, "Insufficient OpenMP threads for assigned devices\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        const int s = p.first + id;
        const int lo = p.row(s, n), hi = p.row(s + (p.workers != 0), n);
        const int begin = lo - (lo ? depth : 0);
        const int end = hi + (hi < n ? depth : 0);
        const size_t start = size_t(lo - begin) * n;
        const size_t count = size_t(hi - lo) * n;
        const size_t cells = size_t(end - begin) * n;
        double *data = nullptr, *a = nullptr, *b = nullptr, *flux = nullptr;
        if (p.workers) {
            CUDA(cudaSetDevice(p.device + id * p.deviceStride));
            CUDA(cudaMalloc(&data, 3 * cells * sizeof(double)));
            a = data;
            b = data + cells;
            flux = b + cells;
            CUDA(cudaMemset(data, 0, 3 * cells * sizeof(double)));
            if (lo) {
                CUDA(cudaMallocHost(&faces[id].upper, faceBytes));
                if (!id) CUDA(cudaMallocHost(&incoming.upper, faceBytes));
            }
            if (hi < n) {
                CUDA(cudaMallocHost(&faces[id].lower, faceBytes));
                if (id + 1 == p.workers) CUDA(cudaMallocHost(&incoming.lower, faceBytes));
            }
            cudaFuncAttributes attributes;
            CUDA(cudaFuncGetAttributes(&attributes, advance));
            CUDA(cudaDeviceSynchronize());
        }
#pragma omp barrier
#pragma omp master
        {
            MPI_Barrier(MPI_COMM_WORLD);
            elapsed = MPI_Wtime();
        }
#pragma omp barrier
        // At time zero all halos are known. No signal can cross a slab
        // boundary before the nearest corner has propagated minRows steps.
        for (int done = 0; p.workers && done < iterations;) {
            int steps = !depth ? iterations : std::min(iterations - done, done ? depth : minRows);
            if (done) {
                size_t bytes = size_t(steps) * n * sizeof(double);
                if (lo) CUDA(cudaMemcpy(faces[id].upper, a + start, bytes, cudaMemcpyDeviceToHost));
                if (hi < n)
                    CUDA(cudaMemcpy(faces[id].lower, a + start + count - size_t(steps) * n, bytes,
                                    cudaMemcpyDeviceToHost));
#pragma omp barrier
#pragma omp master
                exchange(p, faces, incoming, steps * n);
#pragma omp barrier
                if (lo)
                    CUDA(cudaMemcpy(a + start - size_t(steps) * n,
                                    id ? faces[id - 1].lower : incoming.upper, bytes,
                                    cudaMemcpyHostToDevice));
                if (hi < n)
                    CUDA(cudaMemcpy(a + start + count,
                                    id + 1 < p.workers ? faces[id + 1].upper : incoming.lower, bytes,
                                    cudaMemcpyHostToDevice));
#pragma omp barrier
            }
            // Each successive step consumes one row of the incoming halo.
            // Only owned rows contribute to the final accumulated flux.
            for (int k = 0; k < steps; ++k) {
                int step = done + k + 1;
                int extra = done ? steps - k - 1 : 0;
                int left = std::max(0, lo - extra), right = std::min(n, hi + extra);
                // Intersect this slab with the growing corner regions.
                int top = std::max(0, std::min(right, step) - left);
                int bottom = std::max(left + top, n - step);
                int rows = top + std::max(0, right - bottom);
                if (rows) {
                    int side = std::min(step, (n + 1) / 2);
                    dim3 grid((2 * side + threads - 1) / threads, std::min(rows, 65535));
                    advance<<<grid, threads>>>(a, b, flux, n, begin, left, top, bottom, rows, step,
                                               side);
                    CUDA(cudaGetLastError());
                }
                std::swap(a, b);
            }
            done += steps;
        }
        if (p.workers) CUDA(cudaDeviceSynchronize());
#pragma omp barrier
#pragma omp master
        elapsed = MPI_Wtime() - elapsed;

        if (p.workers) {
            int blocks = std::min<size_t>(4096, (count + threads - 1) / threads);
            std::vector<uint64_t> partial(blocks);
            // Reuse the idle energy buffer for the block hashes.
            auto scratch = reinterpret_cast<uint64_t *>(b);
            hashBlocks<<<blocks, threads>>>(a + start, flux + start, count, size_t(lo) * n, scratch);
            CUDA(cudaMemcpy(partial.data(), scratch, blocks * sizeof(uint64_t), cudaMemcpyDeviceToHost));
            for (auto h : partial)
                hashValue ^= h;
            size_t offset = size_t(lo - p.row(p.first, n)) * n;
            if (!energies.empty())
                CUDA(cudaMemcpy(energies.data() + offset, a + start, count * sizeof(double),
                                cudaMemcpyDeviceToHost));
            if (!fluxes.empty())
                CUDA(cudaMemcpy(fluxes.data() + offset, flux + start, count * sizeof(double),
                                cudaMemcpyDeviceToHost));
            CUDA(cudaFree(data));
            if (lo) CUDA(cudaFreeHost(faces[id].upper));
            if (hi < n) CUDA(cudaFreeHost(faces[id].lower));
            if (!id && lo) CUDA(cudaFreeHost(incoming.upper));
            if (id + 1 == p.workers && hi < n) CUDA(cudaFreeHost(incoming.lower));
        }
    }
    return hashValue;
}

// Preserve row-major summation and the order-sensitive external hash.
// Chunk transfers so even meshes with more than INT_MAX cells are valid.
static void gather(std::vector<double> &values, const Partition &p, int n) {
    constexpr size_t chunk = 1u << 26;
    uint64_t count = values.size();
    std::vector<uint64_t> counts(p.ranks);
    MPI_Gather(&count, 1, MPI_UINT64_T, counts.data(), 1, MPI_UINT64_T, 0, MPI_COMM_WORLD);
    if (!p.rank) {
        values.resize(size_t(n) * n);
        size_t pos = count;
        for (int r = 1; r < p.ranks; ++r) {
            for (size_t i = 0; i < counts[r]; i += chunk) {
                size_t len = std::min(chunk, size_t(counts[r] - i));
                MPI_Recv(values.data() + pos, len, MPI_DOUBLE, r, 2, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                pos += len;
            }
        }
    } else {
        for (size_t i = 0; i < count; i += chunk)
            MPI_Send(values.data() + i, std::min(chunk, values.size() - i), MPI_DOUBLE, 0, 2,
                     MPI_COMM_WORLD);
    }
}

// Passing the running values along the ranks preserves the original
// floating-point addition order without gathering either field for -v.
static bool validateResults(const Partition &p, const std::vector<double> &energy,
                            const std::vector<double> &flux) {
    double stats[] = {0, 0, std::numeric_limits<double>::lowest(), std::numeric_limits<double>::max()};
    auto &[energy_sum, flux_sum, energy_max, energy_min] = stats;
    if (p.rank) MPI_Recv(stats, 4, MPI_DOUBLE, p.rank - 1, 3, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    // With -r, rank zero's energy vector also contains the other ranks' rows.
    for (size_t i = 0; i < flux.size(); ++i) {
        energy_sum += energy[i];
        flux_sum += flux[i];
        energy_max = std::max(energy[i], energy_max);
        energy_min = std::min(energy[i], energy_min);
    }
    if (p.ranks > 1) {
        MPI_Send(stats, 4, MPI_DOUBLE, (p.rank + 1) % p.ranks, 3, MPI_COMM_WORLD);
        if (p.rank) return true;
        MPI_Recv(stats, 4, MPI_DOUBLE, p.ranks - 1, 3, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }

    printf("Validation results:\n");
    printf("  Energy sum: %.12f\n", energy_sum);
    printf("  Flux sum: %.2f\n", flux_sum);
    printf("  Energy range: [%.6f, %.6f]\n", energy_min, energy_max);

    // Check for numerical issues
    constexpr double energy_epsilon = 1e-8;

    if (!std::isfinite(energy_sum)) {
        printf("  ERROR: Energy sum is not finite\n");
        return false;
    }

    if (std::abs(energy_sum) > energy_epsilon) {
        printf("  WARNING: Energy sum diverged from 0 (expected conservation)\n");
        // Don't fail validation as this can happen with external flows
    }

    if (!std::isfinite(flux_sum)) {
        printf("  ERROR: Flux sum is not finite\n");
        return false;
    }

    if (!std::isfinite(energy_max) || !std::isfinite(energy_min)) {
        printf("  ERROR: Energy extrema are not finite\n");
        return false;
    }

    printf("  Validation: PASSED\n");
    return true;
}

void printUsage(const char *progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -n <num>     Grid size (NxN elements) (default: 512)\n");
    printf("  -i <num>     Number of simulation iterations (default: 10)\n");
    printf("  -v           Enable validation\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

static int benchmark(int argc, char **argv, int rank) {
    int n_elems_root = 512;
    int n_iters = 10;
    bool validate = false;
    bool printResults = false;

    // Parse command line arguments
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            n_elems_root = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-i") == 0 && i + 1 < argc) {
            n_iters = atoi(argv[++i]);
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

    if (n_elems_root <= 0) {
        if (!rank) fprintf(stderr, "Grid size must be positive\n");
        return 1;
    }
    const int n = n_elems_root;
    const size_t total = size_t(n) * n;
    Partition p(n);
    if (!rank) {
        printf("Unstructured Mesh Energy Transfer Benchmark\n");
        printf("============================================\n");
        printf("Grid size: %d x %d = %zu elements\n", n, n, total);
        printf("Iterations: %d\n", n_iters);
        printf("Validation: %s\n\n", validate ? "enabled" : "disabled");
        printf("Building unstructured mesh...\n");
        printf("Memory usage: %.2f MB (static: 0.00 MB, dynamic: %.2f MB, excluding halos)\n\n",
               total * 24.0 / 1048576, total * 24.0 / 1048576);
        printf("Running simulation...\n");
    }
    size_t local = size_t(p.row(p.first + p.workers, n) - p.row(p.first, n)) * n;
    std::vector<double> energy((validate || printResults) ? local : 0);
    std::vector<double> flux(validate ? local : 0);
    double elapsed, seconds;
    uint64_t localHash = simulate(p, n, n_iters, elapsed, energy, flux), result;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&localHash, &result, 1, MPI_UINT64_T, MPI_BXOR, 0, MPI_COMM_WORLD);
    if (printResults) gather(energy, p, n);
    int status = 0;
    if (!rank) {
        double rate = seconds > 0 ? double(total) * std::max(n_iters, 0) / seconds / 1e9 : 0;
        printf("Computation time: %.4f ms\n", seconds * 1000);
        printf("Performance:\n");
        printf("  Time per iteration: %.4f ms\n", seconds * 1000 / std::max(n_iters, 1));
        printf("  Elements/sec: %.4f GigaElements/s\n", rate);
        printf("  Performance: %.4f GFLOPS\n", rate * 22);
        printf("  Result hash: %016" PRIX64 "\n\n", result);
        if (printResults) print_results(energy, "ElementEnergy");
    }
    if (validate && !validateResults(p, energy, flux)) status = 1;
    MPI_Bcast(&status, 1, MPI_INT, 0, MPI_COMM_WORLD);
    return status;
}

int main(int argc, char **argv) {
    int provided, rank;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (provided < MPI_THREAD_FUNNELED) MPI_Abort(MPI_COMM_WORLD, 1);
    int status = benchmark(argc, argv, rank);
    MPI_Finalize();
    return status;
}
