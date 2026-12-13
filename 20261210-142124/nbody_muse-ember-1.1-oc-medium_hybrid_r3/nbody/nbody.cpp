// Hybrid MPI + OpenMP + CUDA direct N-body.
//
// Decomposition:
//   * MPI: bodies are split into contiguous blocks, one block per rank.
//     Every step each rank all-gathers positions (O(N) communication) and
//     computes the forces on its own block against *all* bodies:
//     O(N^2/P) computation, O(N) communication per step.
//   * CUDA: each rank owns one GPU (node-local rank -> device id).  A
//     tiled, shared-memory FP64 kernel (j-loop in the original order)
//     computes forces for a fraction of the local block.
//   * OpenMP: the remaining local bodies are computed on the host by
//     this rank's threads concurrently with the asynchronous GPU kernel.
//     The GPU/host split is calibrated once at start-up from measured
//     pair-throughput of each device, so the two overlap rather than
//     serialise.  OpenMP also parallelises integration, the final
//     energy/validation reduction, and result assembly.
//
// This single translation unit is compiled as CUDA (see CMakeLists), so
// no additional source files are needed.  Arithmetic stays in double
// precision and the per-body summation order over j is unchanged, which
// keeps the results equivalent to the serial code (up to the usual
// FP contraction differences inside the device kernel).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <mpi.h>
#include <omp.h>
#include <cuda_runtime.h>

#include "../common/results_output.hpp"

constexpr double SOFTENING = 1e-9;
constexpr double DT = 0.01;

struct Vec3 {
    double x, y, z;
    constexpr Vec3(const double x = 0, const double y = 0, const double z = 0) noexcept : x(x), y(y), z(z) {}
};

struct Body {
    Vec3 pos;
    Vec3 vel;
};

#define CUDA_CHECK(expr)                                                       \
    do {                                                                       \
        cudaError_t err_ = (expr);                                             \
        if (err_ != cudaSuccess) {                                             \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #expr,       \
                         __FILE__, __LINE__, cudaGetErrorString(err_));        \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

// Device kernel: forces for `count` consecutive local bodies against all
// `n` bodies.  Positions are staged through shared memory in tiles; the
// j order is the original one.  `lx,ly,lz` are the positions of the rows this block
// computes (local slice, SoA, on device); `gx,gy,gz` are all positions.
__global__ void nbodyKernel(const double* __restrict__ gx,
                            const double* __restrict__ gy,
                            const double* __restrict__ gz,
                            const double* __restrict__ lx,
                            const double* __restrict__ ly,
                            const double* __restrict__ lz,
                            double* __restrict__ vx,
                            double* __restrict__ vy,
                            double* __restrict__ vz,
                            const int count, const int n) {
    constexpr int TILE = 256;
    __shared__ double sx[TILE];
    __shared__ double sy[TILE];
    __shared__ double sz[TILE];

    const int tid = threadIdx.x;
    const int i = blockIdx.x * TILE + tid;

    double xi = 0.0, yi = 0.0, zi = 0.0;
    if (i < count) { xi = lx[i]; yi = ly[i]; zi = lz[i]; }

    double Fx = 0.0, Fy = 0.0, Fz = 0.0;
    for (int base = 0; base < n; base += TILE) {
        const int j = base + tid;
        if (j < n) { sx[tid] = gx[j]; sy[tid] = gy[j]; sz[tid] = gz[j]; }
        __syncthreads();
        const int lim = (n - base < TILE) ? (n - base) : TILE;
        #pragma unroll 4
        for (int k = 0; k < lim; ++k) {
            const double dx = sx[k] - xi;
            const double dy = sy[k] - yi;
            const double dz = sz[k] - zi;
            const double distSqr = dx * dx + dy * dy + dz * dz + SOFTENING;
            const double invDist = rsqrt(distSqr);
            const double invDist3 = invDist * invDist * invDist;
            Fx += dx * invDist3;
            Fy += dy * invDist3;
            Fz += dz * invDist3;
        }
        __syncthreads();
    }
    if (i < count) {
        vx[i] += DT * Fx;
        vy[i] += DT * Fy;
        vz[i] += DT * Fz;
    }
}

// Host (OpenMP) force loop for local rows [begin,end) against all bodies.
static void computeForcesCPU(const double* __restrict__ ax,
                             const double* __restrict__ ay,
                             const double* __restrict__ az,
                             const double* __restrict__ lx,
                             const double* __restrict__ ly,
                             const double* __restrict__ lz,
                             double* __restrict__ vx,
                             double* __restrict__ vy,
                             double* __restrict__ vz,
                             const int begin, const int end, const int n) {
    #pragma omp parallel for schedule(static)
    for (int i = begin; i < end; ++i) {
        const double xi = lx[i], yi = ly[i], zi = lz[i];
        double Fx = 0.0, Fy = 0.0, Fz = 0.0;
        for (int j = 0; j < n; ++j) {
            const double dx = ax[j] - xi;
            const double dy = ay[j] - yi;
            const double dz = az[j] - zi;
            const double distSqr = dx * dx + dy * dy + dz * dz + SOFTENING;
            const double invDist = 1.0 / std::sqrt(distSqr);
            const double invDist3 = invDist * invDist * invDist;
            Fx += dx * invDist3;
            Fy += dy * invDist3;
            Fz += dz * invDist3;
        }
        vx[i] += DT * Fx;
        vy[i] += DT * Fy;
        vz[i] += DT * Fz;
    }
}

// Identical initialisation to the serial code (same rand_r sequence).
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

bool validateSimulation(const std::vector<Body>& bodies) {
    bool ok = true;
    #pragma omp parallel for reduction(&&:ok) schedule(static)
    for (size_t i = 0; i < bodies.size(); ++i) {
        const auto& body = bodies[i];
        if (!std::isfinite(body.pos.x) || !std::isfinite(body.pos.y) || !std::isfinite(body.pos.z) ||
            !std::isfinite(body.vel.x) || !std::isfinite(body.vel.y) || !std::isfinite(body.vel.z)) {
            ok = false;
        }
        const double maxPos = 1e6, maxVel = 1e6;
        if (std::abs(body.pos.x) > maxPos || std::abs(body.pos.y) > maxPos ||
            std::abs(body.pos.z) > maxPos || std::abs(body.vel.x) > maxVel ||
            std::abs(body.vel.y) > maxVel || std::abs(body.vel.z) > maxVel) {
            ok = false;
        }
    }
    if (!ok) printf("Validation failed: found NaN/Inf or out-of-bounds body state\n");
    return ok;
}

double computeTotalEnergy(const std::vector<Body>& bodies) {
    double energy = 0.0;
    const size_t n = bodies.size();
    #pragma omp parallel for reduction(+:energy) schedule(static)
    for (size_t i = 0; i < n; ++i) {
        const auto& b = bodies[i];
        energy += 0.5 * (b.vel.x * b.vel.x + b.vel.y * b.vel.y + b.vel.z * b.vel.z);
    }
    double potential = 0.0;
    #pragma omp parallel for reduction(+:potential) schedule(dynamic, 16)
    for (size_t i = 0; i < n; ++i) {
        double inner = 0.0;
        for (size_t j = i + 1; j < n; ++j) {
            const double dx = bodies[j].pos.x - bodies[i].pos.x;
            const double dy = bodies[j].pos.y - bodies[i].pos.y;
            const double dz = bodies[j].pos.z - bodies[i].pos.z;
            inner -= 1.0 / std::sqrt(dx * dx + dy * dy + dz * dz + SOFTENING);
        }
        potential += inner;
    }
    return energy + potential;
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

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    const bool root = (rank == 0);

    int numBodies = 1024;
    int numSteps = 10;
    bool validate = false;
    bool printResults = false;
    bool help = false, bad = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) numBodies = atoi(argv[++i]);
        else if (strcmp(argv[i], "-s") == 0 && i + 1 < argc) numSteps = atoi(argv[++i]);
        else if (strcmp(argv[i], "-v") == 0) validate = true;
        else if (strcmp(argv[i], "-r") == 0) printResults = true;
        else if (strcmp(argv[i], "-h") == 0) help = true;
        else { bad = true; if (root) printf("Unknown option: %s\n", argv[i]); }
    }
    if (numBodies < 0) numBodies = 0;
    if (numSteps < 0) numSteps = 0;
    if (help || bad) {
        if (root) printUsage(argv[0]);
        MPI_Finalize();
        return help ? 0 : 1;
    }

    // Threads per rank: respect an explicit OMP_NUM_THREADS if set,
    // otherwise share the node's cores evenly between MPI ranks.
    int cores = omp_get_num_procs();
    int threadsPerRank;
    if (std::getenv("OMP_NUM_THREADS") != nullptr) {
        threadsPerRank = std::max(1, omp_get_max_threads());
    } else {
        threadsPerRank = std::max(1, (cores + size - 1) / std::max(1, size));
    }
    threadsPerRank = std::min(std::max(1, threadsPerRank), std::max(1, cores));
    omp_set_num_threads(threadsPerRank);

    // One GPU per rank: node-local rank determines the device.
    int deviceCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    if (deviceCount == 0) {
        if (root) std::fprintf(stderr, "No CUDA device found\n");
        MPI_Finalize();
        return 1;
    }
    int shmRank = rank;
    {
        MPI_Comm shmComm;
        if (MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &shmComm) == MPI_SUCCESS) {
            MPI_Comm_rank(shmComm, &shmRank);
            MPI_Comm_free(&shmComm);
        }
    }
    const int device = ((shmRank % deviceCount) + deviceCount) % deviceCount;
    CUDA_CHECK(cudaSetDevice(device));
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    // Partition: contiguous, balanced blocks.
    const int N = numBodies;
    std::vector<int> counts(size), offsets(size);
    {
        int base = (size > 0) ? N / size : N;
        int rem = (size > 0) ? N % size : 0;
        int off = 0;
        for (int r = 0; r < size; ++r) {
            counts[r] = base + (r < rem ? 1 : 0);
            offsets[r] = off;
            off += counts[r];
        }
    }
    const int localN = counts[rank];

    // Identical initial state on every rank (serial rand_r, as original).
    std::vector<double> lx(localN), ly(localN), lz(localN);
    std::vector<double> lvx(localN), lvy(localN), lvz(localN);
    {
        std::vector<Body> bodies(N);
        randomizeBodies(bodies);
        const int s = offsets[rank];
        for (int i = 0; i < localN; ++i) {
            lx[i] = bodies[s + i].pos.x; ly[i] = bodies[s + i].pos.y; lz[i] = bodies[s + i].pos.z;
            lvx[i] = bodies[s + i].vel.x; lvy[i] = bodies[s + i].vel.y; lvz[i] = bodies[s + i].vel.z;
        }
    }

    std::vector<double> ax(N), ay(N), az(N);  // gathered positions

    // Device buffers.
    double *dgx = nullptr, *dgy = nullptr, *dgz = nullptr;
    double *dlx = nullptr, *dly = nullptr, *dlz = nullptr;
    double *dvx = nullptr, *dvy = nullptr, *dvz = nullptr;
    if (N > 0) {
        CUDA_CHECK(cudaMalloc(&dgx, (size_t)N * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&dgy, (size_t)N * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&dgz, (size_t)N * sizeof(double)));
    }
    if (localN > 0) {
        CUDA_CHECK(cudaMalloc(&dlx, (size_t)localN * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&dly, (size_t)localN * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&dlz, (size_t)localN * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&dvx, (size_t)localN * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&dvy, (size_t)localN * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&dvz, (size_t)localN * sizeof(double)));
    }

    auto allgatherPositions = [&]() {
        MPI_Allgatherv(lx.data(), localN, MPI_DOUBLE, ax.data(), counts.data(), offsets.data(), MPI_DOUBLE, MPI_COMM_WORLD);
        MPI_Allgatherv(ly.data(), localN, MPI_DOUBLE, ay.data(), counts.data(), offsets.data(), MPI_DOUBLE, MPI_COMM_WORLD);
        MPI_Allgatherv(lz.data(), localN, MPI_DOUBLE, az.data(), counts.data(), offsets.data(), MPI_DOUBLE, MPI_COMM_WORLD);
    };

    // ---- Calibrate GPU vs OpenMP-CPU throughput (before timing) ----
    double gpuFraction = 0.85;
    if (N > 0 && localN > 0 && numSteps > 0) {
        allgatherPositions();
        // Large enough sample to occupy many SMs / all threads, as in the
        // real workload; aim for tens of millions of pairs per timed run.
        const int sample = std::min(localN, 16384);
        long long pairsPerIter = (long long)sample * (long long)N;
        int reps = 1;
        if (pairsPerIter > 0) reps = (int)std::max(1LL, std::min(64LL, 64000000LL / pairsPerIter));

        // GPU timing (scratch velocities on device).
        CUDA_CHECK(cudaMemcpyAsync(dgx, ax.data(), (size_t)N * sizeof(double), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(dgy, ay.data(), (size_t)N * sizeof(double), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(dgz, az.data(), (size_t)N * sizeof(double), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(dlx, lx.data(), (size_t)localN * sizeof(double), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(dly, ly.data(), (size_t)localN * sizeof(double), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(dlz, lz.data(), (size_t)localN * sizeof(double), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(dvx, lvx.data(), (size_t)localN * sizeof(double), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(dvy, lvy.data(), (size_t)localN * sizeof(double), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(dvz, lvz.data(), (size_t)localN * sizeof(double), cudaMemcpyHostToDevice, stream));
        const int blocks = (sample + 255) / 256;
        // warm-up
        nbodyKernel<<<blocks, 256, 0, stream>>>(dgx, dgy, dgz, dlx, dly, dlz, dvx, dvy, dvz, sample, N);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r)
            nbodyKernel<<<blocks, 256, 0, stream>>>(dgx, dgy, dgz, dlx, dly, dlz, dvx, dvy, dvz, sample, N);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto t1 = std::chrono::steady_clock::now();
        double gpuSec = std::chrono::duration<double>(t1 - t0).count();

        // CPU timing (scratch velocities on host).
        std::vector<double> svx(localN), svy(localN), svz(localN);
        computeForcesCPU(ax.data(), ay.data(), az.data(), lx.data(), ly.data(), lz.data(),
                         svx.data(), svy.data(), svz.data(), 0, sample, N);  // warm-up
        t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r)
            computeForcesCPU(ax.data(), ay.data(), az.data(), lx.data(), ly.data(), lz.data(),
                             svx.data(), svy.data(), svz.data(), 0, sample, N);
        t1 = std::chrono::steady_clock::now();
        double cpuSec = std::chrono::duration<double>(t1 - t0).count();

        double gpuPairs = (double)reps * (double)pairsPerIter;
        double gpuRate = (gpuSec > 0) ? gpuPairs / gpuSec : 0.0;
        double cpuRate = (cpuSec > 0) ? gpuPairs / cpuSec : 0.0;
        if (gpuRate + cpuRate > 0.0) {
            gpuFraction = gpuRate / (gpuRate + cpuRate);
            gpuFraction = std::min(0.99, std::max(0.01, gpuFraction));
        }
        if (root) {
            std::printf("Hybrid split: GPU %.1f%% / CPU(OpenMP x%d) %.1f%% (GPU %.3g pairs/s, CPU %.3g pairs/s)\n",
                        100.0 * gpuFraction, threadsPerRank, 100.0 * (1.0 - gpuFraction),
                        gpuRate, cpuRate);
        }
    }
    const int gpuCount = (localN > 0) ? (int)std::lround(gpuFraction * (double)localN) : 0;
    const int cpuBegin = std::min(localN, gpuCount);
    const int cpuEnd = localN;

    if (root) {
        printf("N-Body Simulation\n");
        printf("Number of bodies: %d\n", numBodies);
        printf("Number of steps: %d\n", numSteps);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("MPI ranks: %d, OpenMP threads/rank: %d, CUDA devices: %d\n", size, threadsPerRank, deviceCount);
    }
    std::fflush(stdout);

    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    const int gpuBlocks = (gpuCount > 0) ? (gpuCount + 255) / 256 : 0;

    for (int step = 0; step < numSteps; ++step) {
        if (localN == 0 || N == 0) {
            // Still participate in collectives below via allgather.
        }
        allgatherPositions();

        if (localN > 0 && N > 0) {
            // Upload positions (all) + local positions/velocities.
            CUDA_CHECK(cudaMemcpyAsync(dgx, ax.data(), (size_t)N * sizeof(double), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(dgy, ay.data(), (size_t)N * sizeof(double), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(dgz, az.data(), (size_t)N * sizeof(double), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(dlx, lx.data(), (size_t)localN * sizeof(double), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(dly, ly.data(), (size_t)localN * sizeof(double), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(dlz, lz.data(), (size_t)localN * sizeof(double), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(dvx, lvx.data(), (size_t)localN * sizeof(double), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(dvy, lvy.data(), (size_t)localN * sizeof(double), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(dvz, lvz.data(), (size_t)localN * sizeof(double), cudaMemcpyHostToDevice, stream));

            if (gpuCount > 0) {
                nbodyKernel<<<gpuBlocks, 256, 0, stream>>>(dgx, dgy, dgz, dlx, dly, dlz, dvx, dvy, dvz, gpuCount, N);
            }
            // Concurrent OpenMP work on the host while the GPU runs.
            if (cpuEnd > cpuBegin) {
                computeForcesCPU(ax.data(), ay.data(), az.data(),
                                 lx.data(), ly.data(), lz.data(),
                                 lvx.data(), lvy.data(), lvz.data(),
                                 cpuBegin, cpuEnd, N);
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            if (gpuCount > 0) {
                CUDA_CHECK(cudaMemcpy(lvx.data(), dvx, (size_t)gpuCount * sizeof(double), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(lvy.data(), dvy, (size_t)gpuCount * sizeof(double), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(lvz.data(), dvz, (size_t)gpuCount * sizeof(double), cudaMemcpyDeviceToHost));
            }
        }

        // Integrate (OpenMP).
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < localN; ++i) {
            lx[i] += lvx[i] * DT;
            ly[i] += lvy[i] * DT;
            lz[i] += lvz[i] * DT;
        }
    }

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    long local_ms = duration.count();
    long max_ms = 0;
    MPI_Reduce(&local_ms, &max_ms, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    if (root) printf("Simulation time: %ld ms\n", max_ms);

    // Assemble the full state on every rank (root uses it for output).
    std::vector<double> fx(N), fy(N), fz(N), fvx(N), fvy(N), fvz(N);
    MPI_Allgatherv(lx.data(), localN, MPI_DOUBLE, fx.data(), counts.data(), offsets.data(), MPI_DOUBLE, MPI_COMM_WORLD);
    MPI_Allgatherv(ly.data(), localN, MPI_DOUBLE, fy.data(), counts.data(), offsets.data(), MPI_DOUBLE, MPI_COMM_WORLD);
    MPI_Allgatherv(lz.data(), localN, MPI_DOUBLE, fz.data(), counts.data(), offsets.data(), MPI_DOUBLE, MPI_COMM_WORLD);
    MPI_Allgatherv(lvx.data(), localN, MPI_DOUBLE, fvx.data(), counts.data(), offsets.data(), MPI_DOUBLE, MPI_COMM_WORLD);
    MPI_Allgatherv(lvy.data(), localN, MPI_DOUBLE, fvy.data(), counts.data(), offsets.data(), MPI_DOUBLE, MPI_COMM_WORLD);
    MPI_Allgatherv(lvz.data(), localN, MPI_DOUBLE, fvz.data(), counts.data(), offsets.data(), MPI_DOUBLE, MPI_COMM_WORLD);

    int result = 0;
    if (root) {
        if (printResults) {
            std::vector<double> bodyData;
            bodyData.reserve((size_t)N * 6);
            for (int i = 0; i < N; ++i) {
                bodyData.push_back(fx[i]); bodyData.push_back(fy[i]); bodyData.push_back(fz[i]);
                bodyData.push_back(fvx[i]); bodyData.push_back(fvy[i]); bodyData.push_back(fvz[i]);
            }
            print_results(bodyData, "Bodies");
        }
        if (validate) {
            printf("Validating simulation results...\n");
            std::vector<Body> bodies(N);
            for (int i = 0; i < N; ++i) {
                bodies[i].pos = Vec3(fx[i], fy[i], fz[i]);
                bodies[i].vel = Vec3(fvx[i], fvy[i], fvz[i]);
            }
            if (validateSimulation(bodies)) {
                double finalEnergy = computeTotalEnergy(bodies);
                printf("Final energy: %.6f\n", finalEnergy);
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
                result = 1;
            }
        }
    }

    if (dgx) cudaFree(dgx); if (dgy) cudaFree(dgy); if (dgz) cudaFree(dgz);
    if (dlx) cudaFree(dlx); if (dly) cudaFree(dly); if (dlz) cudaFree(dlz);
    if (dvx) cudaFree(dvx); if (dvy) cudaFree(dvy); if (dvz) cudaFree(dvz);
    cudaStreamDestroy(stream);

    MPI_Finalize();
    return result;
}
