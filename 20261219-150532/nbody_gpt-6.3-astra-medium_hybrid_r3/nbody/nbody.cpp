#include <algorithm>
#include <cuda_runtime.h>
#include <mpi.h>
#include <omp.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../common/results_output.hpp"

constexpr double SOFTENING = 1e-9;
constexpr double DT = 0.01;

using Vec3 = double3;
static_assert(sizeof(Vec3) == 3 * sizeof(double));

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

void checkCuda(cudaError_t status, int line) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA error at line %d: %s\n", line, cudaGetErrorString(status));
        // A worker thread cannot call MPI under MPI_THREAD_FUNNELED.
        std::abort();
    }
}
#define CUDA_CHECK(call) checkCuda((call), __LINE__)

__device__ __forceinline__ double inverseDistance(double x, double y, double z) {
    const double r2 = fma(z, z, fma(x, x, __dmul_rn(y, y))) + SOFTENING;
    return __ddiv_rn(1.0, __dsqrt_rn(r2));
}

// Each thread owns a target. All threads, including the last partial block,
// cooperate in loading consecutive tiles of the immutable position snapshot.
template<int TILE>
__global__ void advance(const Vec3* __restrict__ pos, Vec3* __restrict__ next,
                        Vec3* __restrict__ vel, int first, int count, int n) {
    __shared__ Vec3 sources[TILE];
    const int i = blockIdx.x * TILE + threadIdx.x;
    const Vec3 p = pos[first + (i < count ? i : 0)];
    double fx = 0, fy = 0, fz = 0;
    for (int base = 0; base < n; base += TILE) {
        const int length = min(TILE, n - base);
        if (threadIdx.x < length)
            sources[threadIdx.x] = pos[base + threadIdx.x];
        if constexpr (TILE == 32) __syncwarp();
        else __syncthreads();
        #pragma unroll 8
        for (int j = 0; j < length; ++j) {
            const double x = sources[j].x - p.x;
            const double y = sources[j].y - p.y;
            const double z = sources[j].z - p.z;
            const double inv = inverseDistance(x, y, z);
            const double scale = inv * inv * inv;
            fx = fma(x, scale, fx);
            fy = fma(y, scale, fy);
            fz = fma(z, scale, fz);
        }
        if constexpr (TILE == 32) __syncwarp();
        else __syncthreads();
    }
    if (i < count) {
        Vec3 v = vel[i];
        // Preserve the separate rounding of the reference velocity increment.
        v.x += __dmul_rn(DT, fx);
        v.y += __dmul_rn(DT, fy);
        v.z += __dmul_rn(DT, fz);
        vel[i] = v;
        next[first + i] = make_double3(fma(DT, v.x, p.x), fma(DT, v.y, p.y),
                                       fma(DT, v.z, p.z));
    }
}

// Count each pair once, retaining a deterministic partial sum for each row.
__global__ void potentialEnergy(const Vec3* pos, double* rows, int first, int count, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const Vec3 p = pos[first + i];
    double energy = 0;
    for (int j = first + i + 1; j < n; ++j)
        energy -= inverseDistance(pos[j].x - p.x, pos[j].y - p.y, pos[j].z - p.z);
    rows[i] = energy;
}

struct Device {
    int id, first, count;
    Vec3 *pos, *next, *vel;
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
    
    if (numBodies < 0) {
        if (!rank) fprintf(stderr, "Invalid body count\n");
        return 1;
    }
    if (!rank) {
        printf("N-Body Simulation\n");
        printf("Number of bodies: %d\n", numBodies);
        printf("Number of steps: %d\n", numSteps);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
    int localRank, localSize, visible;
    MPI_Comm_rank(node, &localRank);
    MPI_Comm_size(node, &localSize);
    MPI_Comm_free(&node);
    CUDA_CHECK(cudaGetDeviceCount(&visible));
    if (!visible) {
        fprintf(stderr, "No CUDA device available\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // Assign disjoint GPUs on a node, also supporting per-rank visibility masks.
    const int workers = std::max(1, (visible + localSize - 1 - localRank) / localSize);
    std::vector<int> counts(ranks), offsets(ranks);
    MPI_Allgather(&workers, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
    int total = 0;
    for (int c : counts) total += c;
    auto boundary = [=](int index) { return int(1LL * numBodies * index / total); };
    int index = 0;
    for (int r = 0; r < ranks; ++r) {
        offsets[r] = boundary(index);
        index += counts[r];
        counts[r] = boundary(index) - offsets[r];
    }
    MPI_Datatype vec;
    MPI_Type_contiguous(3, MPI_DOUBLE, &vec);
    MPI_Type_commit(&vec);

    const size_t bytes = sizeof(Vec3) * std::max(1, numBodies);
    CUDA_CHECK(cudaSetDevice(localRank % visible));
    Vec3 *positions, *velocities;
    CUDA_CHECK(cudaHostAlloc(&positions, bytes, cudaHostAllocPortable));
    CUDA_CHECK(cudaHostAlloc(&velocities, bytes, cudaHostAllocPortable));
    std::vector<Body> bodies(rank == 0 ? numBodies : 0);
    if (!rank) {
        randomizeBodies(bodies);
        #pragma omp parallel for schedule(static) if(numBodies > 16384)
        for (int i = 0; i < numBodies; ++i) {
            positions[i] = bodies[i].pos;
            velocities[i] = bodies[i].vel;
        }
    }
    MPI_Bcast(positions, numBodies, vec, 0, MPI_COMM_WORLD);
    MPI_Scatterv(velocities, counts.data(), offsets.data(), vec,
                 rank ? velocities + offsets[rank] : MPI_IN_PLACE, counts[rank], vec, 0, MPI_COMM_WORLD);

    std::vector<Device> devices(workers);
    const int threads = std::min(workers, omp_get_max_threads());
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int w = 0; w < workers; ++w) {
        Device& d = devices[w];
        d.id = (localRank + w * localSize) % visible;
        d.first = offsets[rank] + int(1LL * counts[rank] * w / workers);
        d.count = offsets[rank] + int(1LL * counts[rank] * (w + 1) / workers) - d.first;
        if (!d.count) continue;
        CUDA_CHECK(cudaSetDevice(d.id));
        CUDA_CHECK(cudaMalloc(&d.pos, bytes));
        CUDA_CHECK(cudaMalloc(&d.next, bytes));
        CUDA_CHECK(cudaMalloc(&d.vel, d.count * sizeof(Vec3)));
        CUDA_CHECK(cudaMemcpy(d.pos, positions, bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d.vel, velocities + d.first, d.count * sizeof(Vec3), cudaMemcpyHostToDevice));
    }

    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    const bool output = validate || printResults;
    for (int step = 0; step < numSteps; ++step) {
        const bool exchange = total > 1 && step + 1 < numSteps;
        const bool download = exchange || (output && step + 1 == numSteps);
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (int w = 0; w < workers; ++w) {
            Device& d = devices[w];
            if (!d.count) continue;
            CUDA_CHECK(cudaSetDevice(d.id));
            if (total > 1 && step)
                CUDA_CHECK(cudaMemcpyAsync(d.pos, positions, bytes, cudaMemcpyHostToDevice));
            // Spread small partitions over more SMs with one warp per block.
            if (d.count < 8192)
                advance<32><<<(d.count + 31) / 32, 32>>>(d.pos, d.next, d.vel, d.first, d.count, numBodies);
            else
                advance<128><<<(d.count + 127) / 128, 128>>>(d.pos, d.next, d.vel, d.first, d.count, numBodies);
            CUDA_CHECK(cudaGetLastError());
            std::swap(d.pos, d.next);
            if (download)
                CUDA_CHECK(cudaMemcpyAsync(velocities + d.first, d.pos + d.first,
                                      d.count * sizeof(Vec3), cudaMemcpyDeviceToHost));
        }
        // Launch on all devices before waiting, even with fewer threads than GPUs.
        if (exchange || step + 1 == numSteps) {
            #pragma omp parallel for num_threads(threads) schedule(static)
            for (int w = 0; w < workers; ++w) {
                if (!devices[w].count) continue;
                CUDA_CHECK(cudaSetDevice(devices[w].id));
                CUDA_CHECK(cudaStreamSynchronize(nullptr));
            }
        }
        // Velocities stay on device. Reuse their host storage as a second
        // snapshot so concurrent uploads and downloads never alias.
        if (download) std::swap(positions, velocities);
        if (exchange && ranks > 1)
            MPI_Allgatherv(MPI_IN_PLACE, 0, vec, positions, counts.data(), offsets.data(), vec, MPI_COMM_WORLD);
    }
    const double elapsed = MPI_Wtime() - start;
    double duration;
    MPI_Reduce(&elapsed, &duration, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (!rank) printf("Simulation time: %ld ms\n", long(duration * 1000));

    std::vector<double> energy(validate ? std::max(1, numBodies) : 0);
    if (validate)
        MPI_Allgatherv(MPI_IN_PLACE, 0, vec, positions, counts.data(), offsets.data(), vec, MPI_COMM_WORLD);
    else if (printResults)
        MPI_Gatherv(rank ? positions + offsets[rank] : MPI_IN_PLACE, counts[rank], vec,
                    positions, counts.data(), offsets.data(), vec, 0, MPI_COMM_WORLD);
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int w = 0; w < workers; ++w) {
        Device& d = devices[w];
        if (!d.count) continue;
        CUDA_CHECK(cudaSetDevice(d.id));
        if (output)
            CUDA_CHECK(cudaMemcpy(velocities + d.first, d.vel, d.count * sizeof(Vec3), cudaMemcpyDeviceToHost));
        if (validate) {
            if (total > 1) CUDA_CHECK(cudaMemcpy(d.pos, positions, bytes, cudaMemcpyHostToDevice));
            double* rows = reinterpret_cast<double*>(d.next);
            potentialEnergy<<<(d.count + 127) / 128, 128>>>(d.pos, rows, d.first, d.count, numBodies);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(energy.data() + d.first, rows, d.count * sizeof(double), cudaMemcpyDeviceToHost));
        }
        CUDA_CHECK(cudaFree(d.vel));
        CUDA_CHECK(cudaFree(d.pos));
        CUDA_CHECK(cudaFree(d.next));
    }
    if (validate)
        MPI_Gatherv(rank ? energy.data() + offsets[rank] : MPI_IN_PLACE, counts[rank], MPI_DOUBLE,
                    energy.data(), counts.data(), offsets.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
    if (output) {
        MPI_Gatherv(rank ? velocities + offsets[rank] : MPI_IN_PLACE, counts[rank], vec,
                    velocities, counts.data(), offsets.data(), vec, 0, MPI_COMM_WORLD);
        if (!rank) {
            #pragma omp parallel for schedule(static) if(numBodies > 16384)
            for (int i = 0; i < numBodies; ++i)
                bodies[i] = {positions[i], velocities[i]};
        }
    }
    CUDA_CHECK(cudaFreeHost(positions));
    CUDA_CHECK(cudaFreeHost(velocities));
    MPI_Type_free(&vec);
    if (rank) return 0;

    // Print results for external validation
    if (printResults) {
        // Serialize body positions and velocities for hashing
        std::vector<double> bodyData;
        bodyData.reserve(bodies.size() * 6);
        for (const auto& body : bodies) {
            bodyData.push_back(body.pos.x);
            bodyData.push_back(body.pos.y);
            bodyData.push_back(body.pos.z);
            bodyData.push_back(body.vel.x);
            bodyData.push_back(body.vel.y);
            bodyData.push_back(body.vel.z);
        }
        print_results(bodyData, "Bodies");
    }
    
    // Validation: check that simulation produces finite, reasonable values
    if (validate) {
        printf("Validating simulation results...\n");
        
        if (validateSimulation(bodies)) {
            // Report final energy for reference
            double finalEnergy = 0;
            for (const auto& body : bodies) {
                const Vec3 v = body.vel;
                finalEnergy += 0.5 * (v.x * v.x + v.y * v.y + v.z * v.z);
            }
            for (double row : energy) finalEnergy += row;
            printf("Final energy: %.6f\n", finalEnergy);
            printf("Validation: PASSED\n");
            return 0;
        } else {
            printf("Validation: FAILED\n");
            return 1;
        }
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
    MPI_Bcast(&status, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Finalize();
    return status;
}
