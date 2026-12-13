// Hybrid MPI + OpenMP + CUDA N-body simulation.
//
// Parallelization scheme (applied unconditionally):
//   * MPI: bodies are partitioned contiguously across ranks. After every
//     step a single MPI_Allgatherv of the (3*N) positions makes the full
//     position set available on every rank (needed for the O(N^2) force
//     evaluation). Final velocities are gathered to rank 0, and the
//     validation/energy reductions are MPI reductions over the local slices.
//   * CUDA: each MPI rank owns one GPU (rank % numGPUs). A tiled,
//     shared-memory double-precision kernel evaluates forces for the GPU
//     portion of the rank's local bodies and integrates them on device.
//     Positions/velocities stay resident on the GPU across steps; only the
//     freshly gathered positions are copied host->device each step.
//   * OpenMP: while the GPU kernel runs asynchronously on its stream, the
//     CPU threads of the same rank concurrently evaluate forces and
//     integrate the remaining slice of the local bodies. The GPU/CPU split
//     is calibrated at start-up from measured pair-evaluation rates so the
//     two sides finish together regardless of the CPU/GPU balance of the
//     node. OpenMP also parallelizes the energy and validation reductions.
//
// Arithmetic semantics match the original code: double precision, the same
// softening, the same force law summed in increasing j order per body
// (the reciprocal square root uses a float seed plus two double-precision
// Newton iterations, accurate to a few ulps), and the same initial
// conditions (rand_r with seed 42 generated identically, then partitioned).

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

#define CHECK_CUDA(call)                                                        \
    do {                                                                        \
        cudaError_t err_ = (call);                                              \
        if (err_ != cudaSuccess) {                                              \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call,        \
                         __FILE__, __LINE__, cudaGetErrorString(err_));         \
            MPI_Abort(MPI_COMM_WORLD, 1);                                       \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

// ---------------------------------------------------------------------------
// CUDA kernel: one thread per body in [startIdx, startIdx+count).
// Forces are accumulated over all n bodies in increasing j order (tiling
// preserves that order), using the original double-precision formula.
// `posIn` is read-only during the kernel and updated positions are written
// to the separate `posOut` buffer (double buffering): writing positions
// in place would race with blocks that are still reading them as sources.
// If update != 0 the velocity is advanced and the position integrated.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128)
nbodyKernel(const double* __restrict__ posIn, double* __restrict__ posOut,
            double* __restrict__ vel, int n,
            int startIdx, int count, int update) {
    __shared__ double tile[128][3];
    const int tid = threadIdx.x;
    const int idx = startIdx + blockIdx.x * blockDim.x + tid;
    const bool active = (idx < startIdx + count) && (idx < n);

    double xi = 0.0, yi = 0.0, zi = 0.0;
    if (active) {
        xi = posIn[3 * idx + 0];
        yi = posIn[3 * idx + 1];
        zi = posIn[3 * idx + 2];
    }

    double Fx = 0.0, Fy = 0.0, Fz = 0.0;
    for (int tileStart = 0; tileStart < n; tileStart += 128) {
        const int loadIdx = tileStart + tid;
        if (loadIdx < n) {
            tile[tid][0] = posIn[3 * loadIdx + 0];
            tile[tid][1] = posIn[3 * loadIdx + 1];
            tile[tid][2] = posIn[3 * loadIdx + 2];
        }
        __syncthreads();
        const int tileCount = min(128, n - tileStart);
        if (active) {
            for (int t = 0; t < tileCount; ++t) {
                const double dx = tile[t][0] - xi;
                const double dy = tile[t][1] - yi;
                const double dz = tile[t][2] - zi;
                const double distSqr = dx * dx + dy * dy + dz * dz + SOFTENING;
                // FP64 sqrt+division is very slow on consumer GPUs. Seed
                // with the float rsqrt approximation, then take two Newton
                // iterations in double: relative error ~1e-7 -> ~1e-13 ->
                // at double rounding level (a few ulps), at a fraction of
                // the cost. (distSqr >= SOFTENING > 0 and, for positions
                // within the validated bounds, well inside float range.)
                double invDist = (double)rsqrtf((float)distSqr);
                invDist *= 1.5 - 0.5 * distSqr * invDist * invDist;
                invDist *= 1.5 - 0.5 * distSqr * invDist * invDist;
                const double invDist3 = invDist * invDist * invDist;
                Fx += dx * invDist3;
                Fy += dy * invDist3;
                Fz += dz * invDist3;
            }
        }
        __syncthreads();
    }

    if (active && update) {
        double vx = vel[3 * idx + 0] + DT * Fx;
        double vy = vel[3 * idx + 1] + DT * Fy;
        double vz = vel[3 * idx + 2] + DT * Fz;
        vel[3 * idx + 0] = vx;
        vel[3 * idx + 1] = vy;
        vel[3 * idx + 2] = vz;
        posOut[3 * idx + 0] = xi + vx * DT;
        posOut[3 * idx + 1] = yi + vy * DT;
        posOut[3 * idx + 2] = zi + vz * DT;
    }
}

// ---------------------------------------------------------------------------
// CPU (OpenMP) force + integration for a global index range
// [startIdx, startIdx+count). Reads the replicated full position array,
// updates the local velocity slice, and writes updated positions into the
// contiguous local receive buffer used by MPI_Allgatherv. If update == 0
// forces are written to `forceScratch` instead (used only for calibration).
// ---------------------------------------------------------------------------
static void computeCpuSlice(const double* __restrict__ fullPos,
                            double* __restrict__ localVel,
                            double* __restrict__ localPos,
                            double* __restrict__ forceScratch,
                            int n, int localStart, int startIdx, int count,
                            int update) {
    // Use only as many threads as the work warrants (~5e4 pairs/thread):
    // waking hundreds of threads for a tiny slice costs more than it saves.
    const int maxThreads = omp_get_max_threads();
    const long long pairs = (long long)count * (long long)n;
    int threads = (int)std::max(1LL, std::min<long long>(
                                        maxThreads, pairs / 50000LL));
    if (pairs > 0 && threads < 1) threads = 1;
#pragma omp parallel for schedule(static) num_threads(threads)
    for (int i = startIdx; i < startIdx + count; ++i) {
        const double xi = fullPos[3 * i + 0];
        const double yi = fullPos[3 * i + 1];
        const double zi = fullPos[3 * i + 2];
        double Fx = 0.0, Fy = 0.0, Fz = 0.0;
        for (int j = 0; j < n; ++j) {
            const double dx = fullPos[3 * j + 0] - xi;
            const double dy = fullPos[3 * j + 1] - yi;
            const double dz = fullPos[3 * j + 2] - zi;
            const double distSqr = dx * dx + dy * dy + dz * dz + SOFTENING;
            // Same Newton-refined reciprocal sqrt as the GPU kernel:
            // float seed, two double Newton steps (~few ulps accurate).
            double invDist =
                (double)(1.0f / std::sqrt((float)distSqr));
            invDist *= 1.5 - 0.5 * distSqr * invDist * invDist;
            invDist *= 1.5 - 0.5 * distSqr * invDist * invDist;
            const double invDist3 = invDist * invDist * invDist;
            Fx += dx * invDist3;
            Fy += dy * invDist3;
            Fz += dz * invDist3;
        }
        const int li = i - localStart;
        if (update) {
            const double vx = localVel[3 * li + 0] + DT * Fx;
            const double vy = localVel[3 * li + 1] + DT * Fy;
            const double vz = localVel[3 * li + 2] + DT * Fz;
            localVel[3 * li + 0] = vx;
            localVel[3 * li + 1] = vy;
            localVel[3 * li + 2] = vz;
            localPos[3 * li + 0] = xi + vx * DT;
            localPos[3 * li + 1] = yi + vy * DT;
            localPos[3 * li + 2] = zi + vz * DT;
        } else {
            forceScratch[3 * li + 0] = Fx;
            forceScratch[3 * li + 1] = Fy;
            forceScratch[3 * li + 2] = Fz;
        }
    }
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
    // ---- MPI initialization (with funneled threading: only the master
    // thread calls MPI, worker threads do the OpenMP CPU slice) ----
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int worldSize = 1, rank = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &worldSize);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    const bool isMaster = (rank == 0);

    int numBodies = 1024;
    int numSteps = 10;
    bool validate = false;
    bool printResults = false;
    bool help = false;
    const char* badOption = nullptr;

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
            help = true;
        } else {
            badOption = argv[i];
        }
    }
    if (help) {
        if (isMaster) printUsage(argv[0]);
        MPI_Finalize();
        return 0;
    }
    if (badOption) {
        if (isMaster) {
            printf("Unknown option: %s\n", badOption);
            printUsage(argv[0]);
        }
        MPI_Finalize();
        return 1;
    }
    if (numBodies < 0) numBodies = 0;
    if (numSteps < 0) numSteps = 0;
    const int n = numBodies;

    if (isMaster) {
        printf("N-Body Simulation\n");
        printf("Number of bodies: %d\n", numBodies);
        printf("Number of steps: %d\n", numSteps);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        std::fflush(stdout);
    }

    // ---- Contiguous balanced partition across MPI ranks ----
    const int base = (worldSize > 0) ? n / worldSize : n;
    const int rem = (worldSize > 0) ? n % worldSize : 0;
    const int localStart = rank * base + std::min(rank, rem);
    const int localN = base + (rank < rem ? 1 : 0);

    std::vector<int> recvCounts3(worldSize), displs3(worldSize);
    for (int r = 0; r < worldSize; ++r) {
        const int cntR = base + (r < rem ? 1 : 0);
        const int startR = r * base + std::min(r, rem);
        recvCounts3[r] = 3 * cntR;
        displs3[r] = 3 * startR;
    }

    // ---- Initial conditions: identical generation on every rank (seed 42,
    // rand_r sequence exactly as in the original), then each rank keeps
    // only its slice of the velocities. ----
    const size_t allocN = std::max(1, n);
    std::vector<double> fullVelInit(3 * allocN, 0.0);

    double* fullPos = nullptr;   // pinned, replicated on every rank
    double* localPos = nullptr;  // pinned, this rank's updated positions
    CHECK_CUDA(cudaHostAlloc(&fullPos, 3 * allocN * sizeof(double),
                             cudaHostAllocDefault));
    CHECK_CUDA(cudaHostAlloc(&localPos, 3 * std::max(1, localN) * sizeof(double),
                             cudaHostAllocDefault));
    std::vector<double> localVel(3 * std::max(1, localN), 0.0);

    {
        unsigned int seed = 42;
        for (int i = 0; i < n; ++i) {
            fullPos[3 * i + 0] = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
            fullPos[3 * i + 1] = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
            fullPos[3 * i + 2] = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
            fullVelInit[3 * i + 0] = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
            fullVelInit[3 * i + 1] = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
            fullVelInit[3 * i + 2] = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        }
        // OpenMP-parallel copy of this rank's velocity slice.
#pragma omp parallel for schedule(static)
        for (int li = 0; li < localN; ++li) {
            const int gi = localStart + li;
            localVel[3 * li + 0] = fullVelInit[3 * gi + 0];
            localVel[3 * li + 1] = fullVelInit[3 * gi + 1];
            localVel[3 * li + 2] = fullVelInit[3 * gi + 2];
            localPos[3 * li + 0] = fullPos[3 * gi + 0];
            localPos[3 * li + 1] = fullPos[3 * gi + 1];
            localPos[3 * li + 2] = fullPos[3 * gi + 2];
        }
    }

    // ---- GPU setup: one device per rank ----
    int gpuCount = 0;
    CHECK_CUDA(cudaGetDeviceCount(&gpuCount));
    if (gpuCount <= 0) {
        std::fprintf(stderr, "No CUDA device available\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
    const int gpuDevice = rank % gpuCount;
    CHECK_CUDA(cudaSetDevice(gpuDevice));
    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreate(&stream));

    double* dPos = nullptr;
    double* dPosOut = nullptr;
    double* dVel = nullptr;
    CHECK_CUDA(cudaMalloc(&dPos, 3 * allocN * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&dPosOut, 3 * allocN * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&dVel, 3 * allocN * sizeof(double)));
    CHECK_CUDA(cudaMemcpyAsync(dPos, fullPos, 3 * allocN * sizeof(double),
                               cudaMemcpyHostToDevice, stream));
    if (localN > 0) {
        CHECK_CUDA(cudaMemcpyAsync(dVel + 3 * localStart, localVel.data(),
                                   3 * localN * sizeof(double),
                                   cudaMemcpyHostToDevice, stream));
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));

    // ---- Calibrate GPU vs CPU pair-evaluation rates to split the local
    // slice between the CUDA kernel and the OpenMP CPU slice. ----
    double cpuFraction = 0.15;
    if (localN > 0 && n > 0) {
        // Probe on a fixed-size subset problem (first probeBodies bodies
        // interacting with the first nSub bodies; both are valid subsets
        // of the replicated positions): enough bodies for representative
        // GPU occupancy even when n itself is huge, while keeping the
        // probe cost bounded (~6e7 pairs total).
        const int probeBodies = std::min(localN, 8192);
        const int nSub = std::min(n, 8192);
        long long pairsPerRep = (long long)probeBodies * (long long)nSub;
        int reps = 1;
        if (pairsPerRep > 0) {
            reps = (int)std::max(1LL, std::min(20LL, 64000000LL / pairsPerRep));
        }
        const double totalPairs = (double)pairsPerRep * (double)reps;

        // GPU rate (probe kernel does not update state)
        cudaEvent_t ev0, ev1;
        CHECK_CUDA(cudaEventCreate(&ev0));
        CHECK_CUDA(cudaEventCreate(&ev1));
        const int probeBlocks = (probeBodies + 127) / 128;
        // Warm-up rep (not timed): wakes the GPU clocks and loads the
        // module so the measured rate is representative.
        nbodyKernel<<<probeBlocks, 128, 0, stream>>>(
            dPos, dPosOut, dVel, nSub, 0, probeBodies, 0);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaEventRecord(ev0, stream));
        for (int r = 0; r < reps; ++r) {
            nbodyKernel<<<probeBlocks, 128, 0, stream>>>(
                dPos, dPosOut, dVel, nSub, 0, probeBodies, 0);
        }
        CHECK_CUDA(cudaEventRecord(ev1, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        float gpuMs = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&gpuMs, ev0, ev1));
        CHECK_CUDA(cudaEventDestroy(ev0));
        CHECK_CUDA(cudaEventDestroy(ev1));
        const double gpuRate = (gpuMs > 0.0f)
                                   ? totalPairs / (gpuMs * 1e-3)
                                   : 1e18;

        // CPU rate (OpenMP probe, forces written to scratch)
        std::vector<double> forceScratch(3 * std::max(1, probeBodies), 0.0);
        // Warm-up rep (not timed) so OpenMP thread wake-up does not
        // distort the measured CPU rate.
        computeCpuSlice(fullPos, localVel.data(), localPos,
                        forceScratch.data(), nSub, 0, 0, probeBodies, 0);
        auto cpuT0 = std::chrono::high_resolution_clock::now();
        for (int r = 0; r < reps; ++r) {
            computeCpuSlice(fullPos, localVel.data(), localPos,
                            forceScratch.data(), nSub, 0, 0, probeBodies, 0);
        }
        auto cpuT1 = std::chrono::high_resolution_clock::now();
        const double cpuSec =
            std::chrono::duration<double>(cpuT1 - cpuT0).count();
        const double cpuRate = (cpuSec > 0.0) ? totalPairs / cpuSec : 0.0;

        if (cpuRate > 0.0 && gpuRate > 0.0) {
            cpuFraction = cpuRate / (cpuRate + gpuRate);
        } else {
            cpuFraction = 0.0;
        }
        cpuFraction = std::max(0.02, std::min(0.90, cpuFraction));
    }
    const int cpuCount =
        (localN > 0) ? (int)std::lround(localN * cpuFraction) : 0;
    const int gpuCountLocal = localN - cpuCount;
    const int gpuStart = localStart;               // [gpuStart, gpuStart+gpuCountLocal)
    const int cpuStart = localStart + gpuCountLocal;  // [cpuStart, localEnd)

    // ---- Timed simulation loop ----
    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    const int gpuBlocks =
        (gpuCountLocal > 0) ? (gpuCountLocal + 127) / 128 : 0;

    for (int step = 0; step < numSteps; ++step) {
        // 1) Launch GPU work for the GPU slice (async on this rank's stream).
        if (gpuBlocks > 0) {
            nbodyKernel<<<gpuBlocks, 128, 0, stream>>>(
                dPos, dPosOut, dVel, n, gpuStart, gpuCountLocal, 1);
        }
        // 2) CPU/OpenMP work for the remaining slice, concurrently:
        //    the parallel region runs while the kernel executes.
        computeCpuSlice(fullPos, localVel.data(), localPos, nullptr, n,
                        localStart, cpuStart, cpuCount, 1);
        // 3) Wait for the kernel, then fetch the GPU slice's new positions.
        CHECK_CUDA(cudaStreamSynchronize(stream));
        if (gpuCountLocal > 0) {
            CHECK_CUDA(cudaMemcpyAsync(localPos, dPosOut + 3 * gpuStart,
                                       3 * gpuCountLocal * sizeof(double),
                                       cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
        }
        // 4) Replicate all updated positions on every rank.
        MPI_Allgatherv(localPos, 3 * localN, MPI_DOUBLE, fullPos,
                       recvCounts3.data(), displs3.data(), MPI_DOUBLE,
                       MPI_COMM_WORLD);
        // 5) Refresh the device copy of all positions for the next step.
        if (n > 0) {
            CHECK_CUDA(cudaMemcpyAsync(dPos, fullPos,
                                       3 * (size_t)n * sizeof(double),
                                       cudaMemcpyHostToDevice, stream));
        }
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));
    auto end = std::chrono::high_resolution_clock::now();

    long localDurationMs =
        std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    long maxDurationMs = 0;
    MPI_Reduce(&localDurationMs, &maxDurationMs, 1, MPI_LONG, MPI_MAX, 0,
               MPI_COMM_WORLD);
    if (isMaster) {
        printf("Simulation time: %ld ms\n", maxDurationMs);
        std::fflush(stdout);
    }

    // ---- Fetch this rank's GPU-slice velocities back to host ----
    if (gpuCountLocal > 0) {
        CHECK_CUDA(cudaMemcpy(localVel.data(), dVel + 3 * gpuStart,
                              3 * gpuCountLocal * sizeof(double),
                              cudaMemcpyDeviceToHost));
    }

    // ---- Gather full velocities to rank 0 for result printing.
    // (Done before validation, matching the original output order.) ----
    if (printResults) {
        std::vector<double> fullVel;
        double* fullVelPtr = nullptr;
        if (isMaster) {
            fullVel.assign(3 * allocN, 0.0);
            fullVelPtr = fullVel.data();
        }
        MPI_Gatherv(localVel.data(), 3 * localN, MPI_DOUBLE, fullVelPtr,
                    recvCounts3.data(), displs3.data(), MPI_DOUBLE, 0,
                    MPI_COMM_WORLD);
        if (isMaster) {
            std::vector<double> bodyData;
            bodyData.reserve((size_t)n * 6);
            for (int i = 0; i < n; ++i) {
                bodyData.push_back(fullPos[3 * i + 0]);
                bodyData.push_back(fullPos[3 * i + 1]);
                bodyData.push_back(fullPos[3 * i + 2]);
                bodyData.push_back(fullVel[3 * i + 0]);
                bodyData.push_back(fullVel[3 * i + 1]);
                bodyData.push_back(fullVel[3 * i + 2]);
            }
            print_results(bodyData, "Bodies");
            std::fflush(stdout);
        }
        if (validate) MPI_Barrier(MPI_COMM_WORLD);
    }

    // ---- Validation + energy (distributed, OpenMP reductions). Each rank
    // checks its own bodies and contributes pairs (i in slice, j > i). ----
    double finalEnergy = 0.0;
    if (validate) {
        // Failure codes mirror the original messages: 1 = non-finite
        // state, 2 = values beyond the reasonable bounds; 0 = OK.
        int localFail = 0;
#pragma omp parallel for reduction(max : localFail) schedule(static)
        for (int li = 0; li < localN; ++li) {
            const int gi = localStart + li;
            const double px = fullPos[3 * gi + 0], py = fullPos[3 * gi + 1],
                         pz = fullPos[3 * gi + 2];
            const double vx = localVel[3 * li + 0], vy = localVel[3 * li + 1],
                         vz = localVel[3 * li + 2];
            if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz) ||
                !std::isfinite(vx) || !std::isfinite(vy) || !std::isfinite(vz)) {
                localFail = std::max(localFail, 1);
            } else if (std::abs(px) > 1e6 || std::abs(py) > 1e6 ||
                       std::abs(pz) > 1e6 || std::abs(vx) > 1e6 ||
                       std::abs(vy) > 1e6 || std::abs(vz) > 1e6) {
                localFail = std::max(localFail, 2);
            }
        }
        int globalFail = 0;
        MPI_Allreduce(&localFail, &globalFail, 1, MPI_INT, MPI_MAX,
                      MPI_COMM_WORLD);
        const int globalOk = (globalFail == 0) ? 1 : 0;

        double localEnergy = 0.0;
#pragma omp parallel for reduction(+ : localEnergy) schedule(static)
        for (int li = 0; li < localN; ++li) {
            const int gi = localStart + li;
            const double vx = localVel[3 * li + 0], vy = localVel[3 * li + 1],
                         vz = localVel[3 * li + 2];
            double e = 0.5 * (vx * vx + vy * vy + vz * vz);
            const double xi = fullPos[3 * gi + 0], yi = fullPos[3 * gi + 1],
                         zi = fullPos[3 * gi + 2];
            for (int j = gi + 1; j < n; ++j) {
                const double dx = fullPos[3 * j + 0] - xi;
                const double dy = fullPos[3 * j + 1] - yi;
                const double dz = fullPos[3 * j + 2] - zi;
                const double dist =
                    std::sqrt(dx * dx + dy * dy + dz * dz + SOFTENING);
                e -= 1.0 / dist;
            }
            localEnergy += e;
        }
        MPI_Reduce(&localEnergy, &finalEnergy, 1, MPI_DOUBLE, MPI_SUM, 0,
                   MPI_COMM_WORLD);

        if (isMaster) {
            printf("Validating simulation results...\n");
            if (globalFail == 1) {
                printf("Validation failed: found NaN or Inf value in body state\n");
            } else if (globalFail == 2) {
                printf("Validation failed: body position exceeds reasonable bounds\n");
            }
            if (globalOk) {
                printf("Final energy: %.6f\n", finalEnergy);
            }
            printf("Validation: %s\n", globalOk ? "PASSED" : "FAILED");
            std::fflush(stdout);
        }
        // Cleanup before possible early exit.
        CHECK_CUDA(cudaFree(dPos));
        CHECK_CUDA(cudaFree(dPosOut));
        CHECK_CUDA(cudaFree(dVel));
        CHECK_CUDA(cudaStreamDestroy(stream));
        CHECK_CUDA(cudaFreeHost(fullPos));
        CHECK_CUDA(cudaFreeHost(localPos));
        MPI_Finalize();
        return globalOk ? 0 : 1;
    }

    CHECK_CUDA(cudaFree(dPos));
    CHECK_CUDA(cudaFree(dPosOut));
    CHECK_CUDA(cudaFree(dVel));
    CHECK_CUDA(cudaStreamDestroy(stream));
    CHECK_CUDA(cudaFreeHost(fullPos));
    CHECK_CUDA(cudaFreeHost(localPos));
    MPI_Finalize();
    return 0;
}
