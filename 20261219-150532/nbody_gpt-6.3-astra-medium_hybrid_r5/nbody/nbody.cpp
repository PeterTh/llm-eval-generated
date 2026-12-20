#include <algorithm>
#include <climits>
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

struct Vec3 {
    double x, y, z;
};

void randomizeBodies(std::vector<Vec3>& positions, std::vector<Vec3>& velocities) {
    unsigned int seed = 42;
    auto sample = [&]() { return 2.0 * (rand_r(&seed) / double(RAND_MAX)) - 1.0; };
    for (size_t i = 0; i < positions.size(); ++i) {
        positions[i] = {sample(), sample(), sample()};
        velocities[i] = {sample(), sample(), sample()};
    }
}

static_assert(sizeof(Vec3) == 3 * sizeof(double));

void checkCuda(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(error));
        std::abort();
    }
}
#define CUDA(call) checkCuda((call), #call)

__device__ inline double inverseDistance(double x, double y, double z) {
    const double squared = fma(z, z, fma(x, x, y * y)) + SOFTENING;
    return 1.0 / sqrt(squared);
}

// Each thread owns a target. All threads, including the last partial block,
// cooperate on loading consecutive source tiles in the original summation order.
template<int tile>
__global__ void advance(const Vec3* __restrict__ positions, Vec3* __restrict__ next,
                        Vec3* __restrict__ velocities, int n, int first, int count) {
    __shared__ Vec3 sources[tile];
    const int lane = threadIdx.x;
    const int i = blockIdx.x * tile + lane;
    const Vec3 p = i < count ? positions[first + i] : Vec3{};
    Vec3 force{};
    for (int base = 0; base < n; base += tile) {
        if (base + lane < n) sources[lane] = positions[base + lane];
        __syncthreads();
        const int length = min(tile, n - base);
        #pragma unroll 8
        for (int j = 0; j < length; ++j) {
            const double x = sources[j].x - p.x;
            const double y = sources[j].y - p.y;
            const double z = sources[j].z - p.z;
            const double inv = inverseDistance(x, y, z);
            const double scale = inv * inv * inv;
            force.x = fma(x, scale, force.x);
            force.y = fma(y, scale, force.y);
            force.z = fma(z, scale, force.z);
        }
        __syncthreads();
    }
    if (i < count) {
        Vec3 v = velocities[i];
        // Preserve the host loop's separate rounding of the velocity increment.
        v.x += __dmul_rn(DT, force.x);
        v.y += __dmul_rn(DT, force.y);
        v.z += __dmul_rn(DT, force.z);
        velocities[i] = v;
        next[first + i] = {fma(DT, v.x, p.x), fma(DT, v.y, p.y), fma(DT, v.z, p.z)};
    }
}

// Traverse a half-circle of neighbors per body to balance the triangular sum.
// For even n, only the lower index counts a diametrically opposite pair.
__global__ void potentialEnergy(const Vec3* positions, double* energy, int n,
                                int first, int count) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= count) return;
    const int i = first + k;
    const Vec3 p = positions[i];
    const int pairs = (n - 1) / 2 + (n % 2 == 0 && i < n / 2);
    double sum = 0;
    for (int d = 1; d <= pairs; ++d) {
        const Vec3 q = positions[i + d < n ? i + d : i + d - n];
        sum -= inverseDistance(q.x - p.x, q.y - p.y, q.z - p.z);
    }
    energy[k] = sum;
}

// Validate that simulation produces finite, reasonable values
bool validateSimulation(const std::vector<Vec3>& positions, const std::vector<Vec3>& velocities) {
    for (size_t i = 0; i < positions.size(); ++i) {
        const Vec3 pos = positions[i], vel = velocities[i];
        // Check for NaN or Inf values
        if (!std::isfinite(pos.x) || !std::isfinite(pos.y) || !std::isfinite(pos.z) ||
            !std::isfinite(vel.x) || !std::isfinite(vel.y) || !std::isfinite(vel.z)) {
            printf("Validation failed: found NaN or Inf value in body state\n");
            return false;
        }
        
        // Check for extreme values (bodies shouldn't fly off to infinity)
        const double maxPos = 1e6;
        const double maxVel = 1e6;
        if (std::abs(pos.x) > maxPos || std::abs(pos.y) > maxPos || std::abs(pos.z) > maxPos) {
            printf("Validation failed: body position exceeds reasonable bounds\n");
            return false;
        }
        if (std::abs(vel.x) > maxVel || std::abs(vel.y) > maxVel || std::abs(vel.z) > maxVel) {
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
    if (numBodies < 0 || numBodies > INT_MAX / 3) {
        if (!rank) fprintf(stderr, "Invalid number of bodies\n");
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
    int localRank, localRanks, visible;
    MPI_Comm_rank(node, &localRank);
    MPI_Comm_size(node, &localRanks);
    MPI_Comm_free(&node);
    CUDA(cudaGetDeviceCount(&visible));
    if (!visible) {
        fprintf(stderr, "Rank %d has no CUDA device\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    // A scheduler may expose just one GPU per rank. Otherwise split the
    // node's visible GPUs among ranks and drive each with an OpenMP worker.
    const int workers = std::max(1, (visible + localRanks - 1 - localRank) / localRanks);
    std::vector<int> offsets(ranks + 1), counts(ranks);
    MPI_Allgather(&workers, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
    for (int r = 0; r < ranks; ++r) offsets[r + 1] = offsets[r] + counts[r];
    const int total = offsets.back();
    const int startWorker = offsets[rank];
    auto boundary = [=](int w) { return int(1LL * numBodies * w / total); };
    for (int r = 0; r <= ranks; ++r) offsets[r] = 3 * boundary(offsets[r]);
    for (int r = 0; r < ranks; ++r) counts[r] = offsets[r + 1] - offsets[r];

    const bool output = printResults || validate;
    std::vector<Vec3> positions(numBodies), velocities(rank ? counts[rank] / 3 : numBodies);
    if (!rank) randomizeBodies(positions, velocities);
    MPI_Bcast(positions.data(), 3 * numBodies, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Scatterv(velocities.data(), counts.data(), offsets.data(), MPI_DOUBLE,
                 rank ? static_cast<void*>(velocities.data()) : MPI_IN_PLACE,
                 counts[rank], MPI_DOUBLE, 0, MPI_COMM_WORLD);

    const size_t bytes = sizeof(Vec3) * numBodies;
    CUDA(cudaSetDevice(localRank % visible));
    if (total > 1 && bytes)
        CUDA(cudaHostRegister(positions.data(), bytes, cudaHostRegisterPortable));
    std::vector<double> potential(validate ? counts[rank] / 3 : 0);
    double begin = 0, elapsed = 0;
    omp_set_dynamic(0);
    #pragma omp parallel num_threads(workers)
    {
        const int worker = omp_get_thread_num();
        if (omp_get_num_threads() != workers) {
            fprintf(stderr, "Insufficient OpenMP workers for the assigned GPUs\n");
            std::abort();
        }
        CUDA(cudaSetDevice((localRank + worker * localRanks) % visible));
        const int first = boundary(startWorker + worker);
        const int count = boundary(startWorker + worker + 1) - first;
        const int local = first - offsets[rank] / 3;
        const size_t localBytes = sizeof(Vec3) * count;
        Vec3 *current = nullptr, *next = nullptr, *vel = nullptr;
        if (count) {
            CUDA(cudaMalloc(&current, bytes));
            CUDA(cudaMalloc(&next, bytes));
            CUDA(cudaMalloc(&vel, localBytes));
            CUDA(cudaMemcpy(current, positions.data(), bytes, cudaMemcpyHostToDevice));
            CUDA(cudaMemcpy(vel, velocities.data() + local, localBytes, cudaMemcpyHostToDevice));
            CUDA(cudaDeviceSynchronize());
            // Resolve lazy CUDA module loading before timing the simulation.
            cudaFuncAttributes attributes;
            if (count < 8192)
                CUDA(cudaFuncGetAttributes(&attributes, advance<32>));
            else
                CUDA(cudaFuncGetAttributes(&attributes, advance<128>));
        }
        #pragma omp barrier
        #pragma omp master
        {
            MPI_Barrier(MPI_COMM_WORLD);
            begin = MPI_Wtime();
        }
        #pragma omp barrier
        for (int step = 0; step < numSteps; ++step) {
            if (count) {
                if (count < 8192)
                    advance<32><<<(count + 31) / 32, 32>>>(current, next, vel, numBodies, first, count);
                else
                    advance<128><<<(count + 127) / 128, 128>>>(current, next, vel, numBodies, first, count);
                CUDA(cudaGetLastError());
                std::swap(current, next);
            }
            if (total > 1 && step + 1 < numSteps) {
                if (count)
                    CUDA(cudaMemcpy(positions.data() + first, current + first, localBytes, cudaMemcpyDeviceToHost));
                #pragma omp barrier
                #pragma omp master
                {
                    if (ranks > 1)
                        MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DOUBLE, positions.data(),
                                       counts.data(), offsets.data(), MPI_DOUBLE, MPI_COMM_WORLD);
                }
                #pragma omp barrier
                if (count)
                    CUDA(cudaMemcpy(current, positions.data(), bytes, cudaMemcpyHostToDevice));
                // No worker may overwrite its host slice while another GPU
                // is still reading the previous snapshot.
                #pragma omp barrier
            }
        }
        CUDA(cudaDeviceSynchronize());
        #pragma omp barrier
        #pragma omp master
        {
            double seconds = MPI_Wtime() - begin;
            MPI_Reduce(&seconds, &elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        }
        if (output && count) {
            CUDA(cudaMemcpy(positions.data() + first, current + first, localBytes, cudaMemcpyDeviceToHost));
            CUDA(cudaMemcpy(velocities.data() + local, vel, localBytes, cudaMemcpyDeviceToHost));
        }
        #pragma omp barrier
        #pragma omp master
        {
            if (output && ranks > 1) {
                if (validate)
                    MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DOUBLE, positions.data(),
                                   counts.data(), offsets.data(), MPI_DOUBLE, MPI_COMM_WORLD);
                else
                    MPI_Gatherv(rank ? static_cast<void*>(positions.data() + offsets[rank] / 3) : MPI_IN_PLACE,
                                counts[rank], MPI_DOUBLE, positions.data(), counts.data(), offsets.data(),
                                MPI_DOUBLE, 0, MPI_COMM_WORLD);
                MPI_Gatherv(rank ? static_cast<void*>(velocities.data()) : MPI_IN_PLACE,
                            counts[rank], MPI_DOUBLE, velocities.data(), counts.data(), offsets.data(),
                            MPI_DOUBLE, 0, MPI_COMM_WORLD);
            }
        }
        #pragma omp barrier
        if (validate && count) {
            if (total > 1) CUDA(cudaMemcpy(current, positions.data(), bytes, cudaMemcpyHostToDevice));
            double* sums = reinterpret_cast<double*>(next);
            potentialEnergy<<<(count + 127) / 128, 128>>>(current, sums, numBodies, first, count);
            CUDA(cudaGetLastError());
            CUDA(cudaMemcpy(potential.data() + local, sums, count * sizeof(double), cudaMemcpyDeviceToHost));
        }
        if (count) {
            CUDA(cudaFree(vel));
            CUDA(cudaFree(next));
            CUDA(cudaFree(current));
        }
    }
    if (total > 1 && bytes) CUDA(cudaHostUnregister(positions.data()));

    double energy = 0;
    if (validate) {
        double localEnergy = 0;
        #pragma omp parallel for reduction(+:localEnergy) if(potential.size() > 32768)
        for (int i = 0; i < counts[rank] / 3; ++i) {
            const Vec3 v = velocities[i];
            localEnergy += potential[i] + 0.5 * (v.x*v.x + v.y*v.y + v.z*v.z);
        }
        MPI_Reduce(&localEnergy, &energy, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    }
    int status = 0;
    if (!rank) {
        printf("Simulation time: %lld ms\n", static_cast<long long>(elapsed * 1000));
        if (printResults) {
            std::vector<double> data(6ULL * numBodies);
            #pragma omp parallel for if(numBodies > 32768)
            for (int i = 0; i < numBodies; ++i) {
                const size_t k = 6ULL * i;
                memcpy(data.data() + k, &positions[i], sizeof(Vec3));
                memcpy(data.data() + k + 3, &velocities[i], sizeof(Vec3));
            }
            print_results(data, "Bodies");
        }
        if (validate) {
            printf("Validating simulation results...\n");
            if (validateSimulation(positions, velocities)) {
                printf("Final energy: %.6f\nValidation: PASSED\n", energy);
            } else {
                printf("Validation: FAILED\n");
                status = 1;
            }
        }
    }
    MPI_Bcast(&status, 1, MPI_INT, 0, MPI_COMM_WORLD);
    return status;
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
