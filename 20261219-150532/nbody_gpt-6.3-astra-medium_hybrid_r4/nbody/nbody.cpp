#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>
#include <mpi.h>
#include <omp.h>

#include "../common/results_output.hpp"

constexpr double SOFTENING = 1e-9;
constexpr double DT = 0.01;
using Vec3 = double3;
static_assert(sizeof(Vec3) == 3 * sizeof(double));

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA failure: %s\n", cudaGetErrorString(status));
        // A worker cannot call MPI under MPI_THREAD_FUNNELED.
        std::abort();
    }
}

__device__ inline double inverseDistance(double x, double y, double z) {
    // Match the native build’s fused accumulation and rounded square root.
    double squared = fma(z, z, fma(x, x, __dmul_rn(y, y))) + SOFTENING;
    return __drcp_rn(__dsqrt_rn(squared));
}

// Each thread owns a target. All threads, including the inactive tail,
// cooperate to load successive tiles of sources in the original order.
template<int tile>
__global__ void advance(const Vec3* __restrict__ positions, Vec3* __restrict__ next,
                        Vec3* __restrict__ velocities, int n, int first, int count) {
    __shared__ Vec3 sources[tile];
    int i = blockIdx.x * tile + threadIdx.x;
    Vec3 p = positions[first + (i < count ? i : 0)];
    Vec3 force = {};
    for (int base = 0; base < n; base += tile) {
        int j = base + threadIdx.x;
        if (j < n) sources[threadIdx.x] = positions[j];
        __syncthreads();
        if (i < count) {
            #pragma unroll 8
            for (int k = 0; k < min(tile, n - base); ++k) {
                double x = sources[k].x - p.x;
                double y = sources[k].y - p.y;
                double z = sources[k].z - p.z;
                double inv = inverseDistance(x, y, z);
                double scale = inv * inv * inv;
                force.x = fma(x, scale, force.x);
                force.y = fma(y, scale, force.y);
                force.z = fma(z, scale, force.z);
            }
        }
        __syncthreads();
    }
    if (i < count) {
        Vec3 v = velocities[i];
        // The original rounds the velocity increment before adding it.
        v.x += __dmul_rn(DT, force.x);
        v.y += __dmul_rn(DT, force.y);
        v.z += __dmul_rn(DT, force.z);
        velocities[i] = v;
        next[first + i] = make_double3(fma(DT, v.x, p.x), fma(DT, v.y, p.y), fma(DT, v.z, p.z));
    }
}

// Walk halfway around a ring to assign every unordered pair exactly once,
// with nearly identical work per target even across rank boundaries.
__global__ void energyPerBody(const Vec3* positions, const Vec3* velocities,
                              double* energies, int n, int first, int count) {
    int local = blockIdx.x * blockDim.x + threadIdx.x;
    if (local >= count) return;
    int i = first + local;
    Vec3 p = positions[i], v = velocities[local];
    double energy = 0.5 * (v.x*v.x + v.y*v.y + v.z*v.z);
    int pairs = (n - 1) / 2 + (n % 2 == 0 && i < n / 2);
    for (int offset = 1; offset <= pairs; ++offset) {
        int j = i + offset;
        Vec3 q = positions[j < n ? j : j - n];
        energy -= inverseDistance(q.x - p.x, q.y - p.y, q.z - p.z);
    }
    energies[local] = energy;
}

struct Device {
    int id, first, count;
    Vec3 *positions, *next, *velocities;

    void step(int n) {
        if (count < 8192)
            advance<32><<<(count + 31)/32, 32>>>(positions, next, velocities, n, first, count);
        else
            advance<128><<<(count + 127)/128, 128>>>(positions, next, velocities, n, first, count);
        check(cudaGetLastError());
        std::swap(positions, next);
    }
};

int validateBody(Vec3 p, Vec3 v) {
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z) ||
        !std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) return 1;
    if (fabs(p.x) > 1e6 || fabs(p.y) > 1e6 || fabs(p.z) > 1e6) return 2;
    if (fabs(v.x) > 1e6 || fabs(v.y) > 1e6 || fabs(v.z) > 1e6) return 3;
    return 0;
}

void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -n <num>     Number of bodies (default: 1024)\n");
    printf("  -s <num>     Number of simulation steps (default: 10)\n");
    printf("  -v           Enable validation (checks energy conservation)\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

int run(int argc, char** argv, int rank, int ranks) {
    int numBodies = 1024;
    int numSteps = 10;
    bool validate = false;
    bool printResults = false;

    // Parse command line arguments
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            numBodies = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-s") == 0 && i + 1 < argc) {
            numSteps = atoi(argv[++i]);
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

    const int n = numBodies;
    if (n < 0) {
        if (!rank) fprintf(stderr, "Number of bodies must be nonnegative\n");
        return 1;
    }
    if (!rank) {
        printf("N-Body Simulation\n");
        printf("Number of bodies: %d\n", n);
        printf("Number of steps: %d\n", numSteps);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
    int localRank, localSize, visible;
    MPI_Comm_rank(node, &localRank);
    MPI_Comm_size(node, &localSize);
    MPI_Comm_free(&node);
    check(cudaGetDeviceCount(&visible));
    if (!visible) {
        fprintf(stderr, "Rank %d has no CUDA device\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    MPI_Datatype vec;
    MPI_Type_contiguous(3, MPI_DOUBLE, &vec);
    MPI_Type_commit(&vec);
    // Respect scheduler visibility masks. Weight rank partitions by GPU
    // count so a rank driving two GPUs receives twice as many targets.
    int available = std::max(1, (visible + localSize - 1 - localRank) / localSize);
    std::vector<int> gpuCounts(ranks), counts(ranks), starts(ranks);
    MPI_Allgather(&available, 1, MPI_INT, gpuCounts.data(), 1, MPI_INT, MPI_COMM_WORLD);
    int totalGPUs = 0;
    for (int g : gpuCounts) totalGPUs += g;
    int assigned = 0;
    for (int r = 0; r < ranks; ++r) {
        starts[r] = assigned * (n / totalGPUs) + std::min(assigned, n % totalGPUs);
        assigned += gpuCounts[r];
        counts[r] = assigned * (n / totalGPUs) + std::min(assigned, n % totalGPUs) - starts[r];
    }
    int first = starts[rank], count = counts[rank];
    int workers = std::min(available, count);
    int threads = std::max(1, std::min(workers, omp_get_max_threads()));
    std::vector<Device> devices(workers);
    size_t bytes = sizeof(Vec3) * std::max(n, 1);
    Vec3 *positions, *velocities;
    check(cudaSetDevice(localRank % visible));
    check(cudaHostAlloc(&positions, bytes, cudaHostAllocPortable));
    check(cudaHostAlloc(&velocities, bytes, cudaHostAllocPortable));
    if (!rank) {
        unsigned seed = 42;
        auto sample = [&]() { return 2.0 * (rand_r(&seed) / double(RAND_MAX)) - 1.0; };
        for (int i = 0; i < n; ++i) {
            positions[i] = {sample(), sample(), sample()};
            velocities[i] = {sample(), sample(), sample()};
        }
    }
    MPI_Bcast(positions, n, vec, 0, MPI_COMM_WORLD);
    MPI_Scatterv(velocities, counts.data(), starts.data(), vec,
                 rank ? velocities + first : MPI_IN_PLACE, count, vec, 0, MPI_COMM_WORLD);

    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int w = 0; w < workers; ++w) {
        Device& d = devices[w];
        d.id = (localRank + w * localSize) % visible;
        d.first = first + w * (count / workers) + std::min(w, count % workers);
        d.count = count / workers + (w < count % workers);
        check(cudaSetDevice(d.id));
        check(cudaMalloc(&d.positions, bytes));
        check(cudaMalloc(&d.next, bytes));
        check(cudaMalloc(&d.velocities, d.count * sizeof(Vec3)));
        check(cudaMemcpy(d.positions, positions, bytes, cudaMemcpyHostToDevice));
        check(cudaMemcpy(d.velocities, velocities + d.first, d.count * sizeof(Vec3), cudaMemcpyHostToDevice));
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    if (ranks == 1 && workers == 1) {
        // Queue the entire trajectory without host synchronization.
        for (int step = 0; step < numSteps; ++step) devices[0].step(n);
        check(cudaDeviceSynchronize());
    } else {
        for (int step = 0; step < numSteps; ++step) {
            #pragma omp parallel for num_threads(threads) schedule(static)
            for (int w = 0; w < workers; ++w) {
                Device& d = devices[w];
                check(cudaSetDevice(d.id));
                if (step) check(cudaMemcpy(d.positions, positions, bytes, cudaMemcpyHostToDevice));
                d.step(n);
            }
            // Finish reading the shared snapshot before any worker overwrites it.
            #pragma omp parallel for num_threads(threads) schedule(static)
            for (int w = 0; w < workers; ++w) {
                Device& d = devices[w];
                check(cudaSetDevice(d.id));
                if (step + 1 < numSteps || printResults || validate)
                    check(cudaMemcpy(positions + d.first, d.positions + d.first,
                                     d.count * sizeof(Vec3), cudaMemcpyDeviceToHost));
                else
                    check(cudaDeviceSynchronize());
            }
            if (ranks > 1 && (step + 1 < numSteps || validate || printResults))
                MPI_Allgatherv(MPI_IN_PLACE, 0, vec, positions, counts.data(), starts.data(), vec, MPI_COMM_WORLD);
        }
    }
    double elapsed = MPI_Wtime() - start, longest;
    MPI_Reduce(&elapsed, &longest, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (!rank) printf("Simulation time: %ld ms\n", long(longest * 1000));

    std::vector<double> energies(validate ? count : 0);
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int w = 0; w < workers; ++w) {
        Device& d = devices[w];
        check(cudaSetDevice(d.id));
        if ((printResults || validate) && workers == 1 && ranks == 1)
            check(cudaMemcpy(positions, d.positions, bytes, cudaMemcpyDeviceToHost));
        if (validate) {
            if (workers > 1 || ranks > 1)
                check(cudaMemcpy(d.positions, positions, bytes, cudaMemcpyHostToDevice));
            double* partial = reinterpret_cast<double*>(d.next);
            energyPerBody<<<(d.count + 127)/128, 128>>>(d.positions, d.velocities, partial, n, d.first, d.count);
            check(cudaGetLastError());
            check(cudaMemcpy(energies.data() + (d.first - first), partial,
                             d.count * sizeof(double), cudaMemcpyDeviceToHost));
        }
        if (printResults || validate)
            check(cudaMemcpy(velocities + d.first, d.velocities, d.count * sizeof(Vec3), cudaMemcpyDeviceToHost));
        check(cudaFree(d.positions));
        check(cudaFree(d.next));
        check(cudaFree(d.velocities));
    }

    if (printResults) {
        MPI_Gatherv(rank ? velocities + first : MPI_IN_PLACE, count, vec,
                    velocities, counts.data(), starts.data(), vec, 0, MPI_COMM_WORLD);
        if (!rank) {
            std::vector<double> data(size_t(n) * 6);
            #pragma omp parallel for schedule(static) if(n >= 16384)
            for (int i = 0; i < n; ++i) {
                memcpy(data.data() + size_t(i)*6, positions + i, sizeof(Vec3));
                memcpy(data.data() + size_t(i)*6 + 3, velocities + i, sizeof(Vec3));
            }
            print_results(data, "Bodies");
        }
    }
    int failure = 0;
    if (validate) {
        int bad = n;
        double energy = 0, total;
        #pragma omp parallel for reduction(min:bad) reduction(+:energy) if(count >= 16384)
        for (int i = first; i < first + count; ++i) {
            if (validateBody(positions[i], velocities[i])) bad = std::min(bad, i);
            energy += energies[i - first];
        }
        int index;
        MPI_Allreduce(&bad, &index, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        MPI_Reduce(&energy, &total, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        if (index < n) {
            int cause = bad == index ? validateBody(positions[index], velocities[index]) : 0;
            MPI_Allreduce(&cause, &failure, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        }
        if (!rank) {
            printf("Validating simulation results...\n");
            if (failure) {
                const char* messages[] = {"", "found NaN or Inf value in body state",
                    "body position exceeds reasonable bounds", "body velocity exceeds reasonable bounds"};
                printf("Validation failed: %s\nValidation: FAILED\n", messages[failure]);
            } else {
                printf("Final energy: %.6f\nValidation: PASSED\n", total);
            }
        }
    }
    check(cudaFreeHost(positions));
    check(cudaFreeHost(velocities));
    MPI_Type_free(&vec);
    return failure ? 1 : 0;
}

int main(int argc, char** argv) {
    int provided, rank, ranks;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) MPI_Abort(MPI_COMM_WORLD, 1);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    int result = run(argc, argv, rank, ranks);
    MPI_Finalize();
    return result;
}
