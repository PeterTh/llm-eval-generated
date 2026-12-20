#include <algorithm>
#include <mpi.h>
#include <omp.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../common/results_output.hpp"

constexpr double SOFTENING = 1e-9;
constexpr double DT = 0.01;

using Vec3 = double3;

struct Body {
    Vec3 pos;
    Vec3 vel;
};

void randomizeBodies(std::vector<Body>& bodies, unsigned int seed = 42) {
    for (auto& body : bodies) {
        body.pos.x = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        body.pos.y = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        body.pos.z = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        body.vel.x = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        body.vel.y = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        body.vel.z = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
    }
}

void checkCuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
        // A CUDA failure may occur on an OpenMP worker.
        std::abort();
    }
}
#define CUDA(call) checkCuda((call), #call)

__device__ double inverseDistance(Vec3 d) {
    const double xy = fma(d.x, d.x, d.y * d.y);
    return __drcp_rn(__dsqrt_rn(fma(d.z, d.z, xy) + SOFTENING));
}

__device__ Vec3 difference(Vec3 a, Vec3 b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

// Each thread owns a target. All threads, including the last partial block,
// cooperate on source loads. Read only the old positions throughout the step.
template<int tile>
__global__ void advance(const Vec3* __restrict__ positions, Vec3* __restrict__ next,
                        Vec3* __restrict__ velocities, int first, int count, int n) {
    __shared__ Vec3 sources[tile];
    const int lane = threadIdx.x;
    const int i = blockIdx.x * tile + lane;
    const Vec3 p = i < count ? positions[first + i] : Vec3{};
    Vec3 force{};
    for (int base = 0; base < n; base += tile) {
        if (base + lane < n) sources[lane] = positions[base + lane];
        if constexpr (tile == 32) __syncwarp();
        else __syncthreads();
        const int length = min(tile, n - base);
        #pragma unroll 16
        for (int j = 0; j < length; ++j) {
            Vec3 d = difference(sources[j], p);
            double inv = inverseDistance(d);
            double scale = inv * inv * inv;
            force.x = fma(d.x, scale, force.x);
            force.y = fma(d.y, scale, force.y);
            force.z = fma(d.z, scale, force.z);
        }
        if constexpr (tile == 32) __syncwarp();
        else __syncthreads();
    }
    if (i >= count) return;
    Vec3 v = velocities[i];
    // Match the separate rounding of the velocity increment in the CPU build.
    v.x += __dmul_rn(DT, force.x);
    v.y += __dmul_rn(DT, force.y);
    v.z += __dmul_rn(DT, force.z);
    velocities[i] = v;
    next[first + i] = {fma(DT, v.x, p.x), fma(DT, v.y, p.y), fma(DT, v.z, p.z)};
}

// Cyclic rows balance the triangular potential-energy calculation across GPUs.
__global__ void energyRows(const Vec3* positions, double* rows, int worker,
                           int workers, int n) {
    __shared__ double sums[128];
    int i = blockIdx.x * workers + worker;
    int lane = threadIdx.x;
    Vec3 p = positions[i];
    double sum = 0;
    for (int j = i + 1 + lane; j < n; j += blockDim.x)
        sum -= inverseDistance(difference(positions[j], p));
    sums[lane] = sum;
    for (int stride = 64; stride; stride /= 2) {
        __syncthreads();
        if (lane < stride) sums[lane] += sums[lane + stride];
    }
    if (!lane) rows[blockIdx.x] = sums[0];
}

struct Device {
    int id, first, count;
    Vec3 *positions, *next, *velocities;

    void step(int n) {
        if (count < 16384)
            advance<32><<<(count + 31) / 32, 32>>>(positions, next, velocities, first, count, n);
        else
            advance<128><<<(count + 127) / 128, 128>>>(positions, next, velocities, first, count, n);
        CUDA(cudaGetLastError());
        std::swap(positions, next);
    }
};

// Validate that simulation produces finite, reasonable values
bool validateSimulation(const std::vector<Body>& bodies) {
    for (const auto& body : bodies) {
        // Check for NaN or Inf values
        if (!std::isfinite(body.pos.x) || !std::isfinite(body.pos.y) || !std::isfinite(body.pos.z) ||
            !std::isfinite(body.vel.x) || !std::isfinite(body.vel.y) || !std::isfinite(body.vel.z)) {
            printf("Validation failed: found NaN or Inf value in body state\n");
            return false;
        }
        
        // Check for extreme values (bodies shouldn't fly off to infinity)
        const double maxPos = 1e6;
        const double maxVel = 1e6;
        if (std::abs(body.pos.x) > maxPos || std::abs(body.pos.y) > maxPos || std::abs(body.pos.z) > maxPos) {
            printf("Validation failed: body position exceeds reasonable bounds\n");
            return false;
        }
        if (std::abs(body.vel.x) > maxVel || std::abs(body.vel.y) > maxVel || std::abs(body.vel.z) > maxVel) {
            printf("Validation failed: body velocity exceeds reasonable bounds\n");
            return false;
        }
    }
    return true;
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
    
    if (numBodies < 0) return 1;
    const int n = numBodies;
    if (!rank) {
        printf("N-Body Simulation\n");
        printf("Number of bodies: %d\n", n);
        printf("Number of steps: %d\n", numSteps);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
    int localRank, localRanks, visible;
    MPI_Comm_rank(node, &localRank);
    MPI_Comm_size(node, &localRanks);
    MPI_Comm_free(&node);
    CUDA(cudaGetDeviceCount(&visible));
    if (!visible) {
        fprintf(stderr, "No CUDA device available\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    // Assign visible devices round-robin, including jobs with one masked GPU per rank.
    int devices = std::max(1, (visible + localRanks - 1 - localRank) / localRanks);
    std::vector<int> counts(ranks), offsets(ranks);
    MPI_Allgather(&devices, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
    int workers = 0;
    for (int r = 0; r < ranks; ++r) {
        offsets[r] = workers;
        workers += counts[r];
    }
    const int firstWorker = offsets[rank];
    // Give the first n % workers devices one extra target.
    auto boundary = [=](int w) { return (n / workers) * w + std::min(w, n % workers); };
    for (int r = 0; r < ranks; ++r) {
        counts[r] = boundary(offsets[r] + counts[r]) - boundary(offsets[r]);
        offsets[r] = boundary(offsets[r]);
    }
    MPI_Datatype triple;
    MPI_Type_contiguous(3, MPI_DOUBLE, &triple);
    MPI_Type_commit(&triple);
    static_assert(sizeof(Vec3) == 3 * sizeof(double));
    const size_t bytes = sizeof(Vec3) * std::max(1, n);
    CUDA(cudaSetDevice(localRank % visible));
    Vec3* positions;
    CUDA(cudaMallocHost(&positions, bytes));
    std::vector<Vec3> velocities(std::max(1, n));
    std::vector<Body> bodies(rank ? 0 : n);
    const int threads = std::min(omp_get_max_threads(), 1 + n / 2048);
    if (!rank) {
        randomizeBodies(bodies);
        #pragma omp parallel for num_threads(threads)
        for (int i = 0; i < n; ++i) {
            positions[i] = bodies[i].pos;
            velocities[i] = bodies[i].vel;
        }
    }
    MPI_Bcast(positions, n, triple, 0, MPI_COMM_WORLD);
    MPI_Scatterv(velocities.data(), counts.data(), offsets.data(), triple,
                 rank ? velocities.data() + offsets[rank] : MPI_IN_PLACE,
                 counts[rank], triple, 0, MPI_COMM_WORLD);

    std::vector<Device> gpu(devices);
    #pragma omp parallel for num_threads(devices) schedule(static)
    for (int g = 0; g < devices; ++g) {
        Device& d = gpu[g];
        d.id = (localRank + g * localRanks) % visible;
        d.first = boundary(firstWorker + g);
        d.count = boundary(firstWorker + g + 1) - d.first;
        if (!d.count) continue;
        CUDA(cudaSetDevice(d.id));
        CUDA(cudaMalloc(&d.positions, bytes));
        CUDA(cudaMalloc(&d.next, bytes));
        CUDA(cudaMalloc(&d.velocities, d.count * sizeof(Vec3)));
        CUDA(cudaMemcpy(d.positions, positions, bytes, cudaMemcpyHostToDevice));
        CUDA(cudaMemcpy(d.velocities, velocities.data() + d.first,
                        d.count * sizeof(Vec3), cudaMemcpyHostToDevice));
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    // Keep the host team alive across steps. Only the primary thread calls MPI.
    // The pinned buffer is shared by all GPUs on this rank and works with
    // MPI implementations that cannot access CUDA allocations directly.
    #pragma omp parallel num_threads(devices)
    {
        for (int step = 0; step < numSteps; ++step) {
            const bool exchange = workers > 1 && step + 1 < numSteps;
            #pragma omp for schedule(static)
            for (int g = 0; g < devices; ++g) {
                Device& d = gpu[g];
                if (!d.count) continue;
                CUDA(cudaSetDevice(d.id));
                d.step(n);
                if (exchange)
                    CUDA(cudaMemcpy(positions + d.first, d.positions + d.first,
                                    d.count * sizeof(Vec3), cudaMemcpyDeviceToHost));
                else if (step + 1 == numSteps)
                    CUDA(cudaDeviceSynchronize());
            }
            if (!exchange) continue;
            if (ranks > 1) {
                #pragma omp master
                {
                    MPI_Allgatherv(MPI_IN_PLACE, 0, triple, positions, counts.data(),
                                   offsets.data(), triple, MPI_COMM_WORLD);
                }
                #pragma omp barrier
            }
            #pragma omp for schedule(static)
            for (int g = 0; g < devices; ++g) {
                Device& d = gpu[g];
                if (!d.count) continue;
                CUDA(cudaSetDevice(d.id));
                CUDA(cudaMemcpy(d.positions, positions, bytes, cudaMemcpyHostToDevice));
            }
        }
    }
    double elapsed = MPI_Wtime() - start, duration;
    MPI_Reduce(&elapsed, &duration, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (!rank) printf("Simulation time: %ld ms\n", long(duration * 1000));

    if (validate || printResults) {
        #pragma omp parallel for num_threads(devices)
        for (int g = 0; g < devices; ++g) {
            Device& d = gpu[g];
            if (!d.count) continue;
            CUDA(cudaSetDevice(d.id));
            CUDA(cudaMemcpy(positions + d.first, d.positions + d.first,
                            d.count * sizeof(Vec3), cudaMemcpyDeviceToHost));
            CUDA(cudaMemcpy(velocities.data() + d.first, d.velocities,
                            d.count * sizeof(Vec3), cudaMemcpyDeviceToHost));
        }
        if (validate)
            MPI_Allgatherv(MPI_IN_PLACE, 0, triple, positions, counts.data(),
                           offsets.data(), triple, MPI_COMM_WORLD);
        else
            MPI_Gatherv(rank ? positions + offsets[rank] : MPI_IN_PLACE, counts[rank],
                        triple, positions, counts.data(), offsets.data(), triple, 0, MPI_COMM_WORLD);
        MPI_Gatherv(rank ? velocities.data() + offsets[rank] : MPI_IN_PLACE,
                    counts[rank], triple, velocities.data(), counts.data(),
                    offsets.data(), triple, 0, MPI_COMM_WORLD);
    }
    int valid = 1;
    if (!rank && printResults) {
        std::vector<double> data(size_t(n) * 6);
        #pragma omp parallel for num_threads(threads)
        for (int i = 0; i < n; ++i) {
            std::memcpy(data.data() + size_t(i) * 6, positions + i, sizeof(Vec3));
            std::memcpy(data.data() + size_t(i) * 6 + 3, &velocities[i], sizeof(Vec3));
        }
        print_results(data, "Bodies");
    }
    if (validate) {
        if (!rank) {
            printf("Validating simulation results...\n");
            #pragma omp parallel for num_threads(threads)
            for (int i = 0; i < n; ++i) bodies[i] = {positions[i], velocities[i]};
            valid = validateSimulation(bodies);
        }
        MPI_Bcast(&valid, 1, MPI_INT, 0, MPI_COMM_WORLD);
    }
    double potential = 0;
    #pragma omp parallel for num_threads(devices) reduction(+:potential)
    for (int g = 0; g < devices; ++g) {
        Device& d = gpu[g];
        if (!d.count) continue;
        CUDA(cudaSetDevice(d.id));
        if (validate && valid) {
            int w = firstWorker + g;
            int rows = d.count;
            // Reuse the inactive position allocation as reduction scratch.
            auto scratch = reinterpret_cast<double*>(d.next);
            CUDA(cudaMemcpy(d.positions, positions, bytes, cudaMemcpyHostToDevice));
            energyRows<<<rows, 128>>>(d.positions, scratch, w, workers, n);
            CUDA(cudaGetLastError());
            std::vector<double> partial(rows);
            CUDA(cudaMemcpy(partial.data(), scratch, rows * sizeof(double), cudaMemcpyDeviceToHost));
            potential += kahan_sum(partial);
        }
        CUDA(cudaFree(d.positions));
        CUDA(cudaFree(d.next));
        CUDA(cudaFree(d.velocities));
    }
    if (validate && valid) {
        double energy;
        MPI_Reduce(&potential, &energy, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        if (!rank) {
            std::vector<double> kinetic(n);
            #pragma omp parallel for num_threads(threads)
            for (int i = 0; i < n; ++i) {
                Vec3 v = velocities[i];
                kinetic[i] = 0.5 * (v.x * v.x + v.y * v.y + v.z * v.z);
            }
            energy += kahan_sum(kinetic);
            printf("Final energy: %.6f\n", energy);
        }
    }
    if (!rank && validate) printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
    CUDA(cudaFreeHost(positions));
    MPI_Type_free(&triple);
    return !valid;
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
