// Hybrid MPI + OpenMP + CUDA direct N-body simulation.
//
// Parallelization scheme (always active, no serial fallback path):
//   * MPI: 1-D block decomposition of the bodies over ranks.  Each step,
//     every rank contributes its updated positions and receives all other
//     ranks' positions with a single MPI_Allgatherv, so each rank can
//     evaluate the full O(N) force sum for its local bodies.
//   * OpenMP: one OpenMP thread per GPU owned by the rank (see the device
//     mapping in main()).  The threads cooperatively run the time-step
//     loop -- a single thread performs the MPI collective on pinned host
//     buffers while the others wait at the barrier -- and OpenMP also
//     parallelizes the host-side energy, validation and result packing.
//     When several ranks share a node the node has at least as many ranks
//     as GPUs, so each thread still owns exactly one GPU; when a single
//     rank runs on a node, its threads spread over all GPUs of the node.
//   * CUDA: the O(N^2) force + integration kernel runs on the GPU with
//     bodies resident in device memory.  It is tiled through shared
//     memory, with one warp per body cooperatively summing the forces
//     (warp-shuffle reduction; only the summation order differs from
//     the original sequential loop).
//
// Communication uses pinned host staging buffers (cudaMallocHost copies
// around a host MPI_Allgatherv).  This works with any MPI library,
// including builds without CUDA-aware MPI support, and the O(N) staging
// cost is negligible next to the O(N^2) force evaluation.

#include <chrono>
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

struct Vec3 {
    double x, y, z;
    constexpr Vec3(const double x = 0, const double y = 0, const double z = 0) noexcept : x(x), y(y), z(z) {}
};

struct Body {
    Vec3 pos;
    Vec3 vel;
};

#define CUDA_CHECK(call)                                                            \
    do {                                                                            \
        const cudaError_t err_ = (call);                                            \
        if (err_ != cudaSuccess) {                                                  \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,       \
                         cudaGetErrorString(err_));                                 \
            MPI_Abort(MPI_COMM_WORLD, 1);                                           \
        }                                                                           \
    } while (0)

// ---------------------------------------------------------------------------
// CUDA kernel: one warp per local body (32 lanes cooperatively scan the
// sources, then a warp-shuffle reduction combines the partial forces),
// which gives 32x more threads than the bodies alone provide and keeps
// every SM busy even when the local slice is small.  Sources are staged
// tile-by-tile through shared memory.  Updates velocity (force) and
// position (integration) in place for the warp's body, exactly like
// computeForces() followed by integrateBodies() in the original code
// (only the order of the floating-point force summation differs).
// ---------------------------------------------------------------------------
__global__ void computeForcesAndIntegrateKernel(const double3* __restrict__ fullPos,
                                                double3* __restrict__ localPos,
                                                double3* __restrict__ localVel,
                                                const int nFull, const int nLocal,
                                                const int localOffset) {
    constexpr int TILE = 256;
    constexpr int WARPS_PER_BLOCK = TILE / 32;
    __shared__ double3 tile[TILE];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int i = blockIdx.x * WARPS_PER_BLOCK + warp;
    // No early return: every thread must participate in tile loads and
    // __syncthreads(), even in the last (partial) block.
    const bool active = (i < nLocal);
    const double3 self = active ? fullPos[localOffset + i] : make_double3(0.0, 0.0, 0.0);
    const double xi = self.x, yi = self.y, zi = self.z;

    double Fx = 0.0, Fy = 0.0, Fz = 0.0;
    for (int tileStart = 0; tileStart < nFull; tileStart += TILE) {
        const int j = tileStart + tid;
        if (j < nFull) tile[tid] = fullPos[j];
        __syncthreads();
        const int tileEnd = min(TILE, nFull - tileStart);
        for (int jj = lane; jj < tileEnd; jj += 32) {
            const double dx = tile[jj].x - xi;
            const double dy = tile[jj].y - yi;
            const double dz = tile[jj].z - zi;
            const double distSqr = dx * dx + dy * dy + dz * dz + SOFTENING;
            const double invDist = 1.0 / std::sqrt(distSqr);
            const double invDist3 = invDist * invDist * invDist;
            Fx += dx * invDist3;
            Fy += dy * invDist3;
            Fz += dz * invDist3;
        }
        __syncthreads();
    }

    // Warp reduction of the partial force sums.
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        Fx += __shfl_down_sync(0xffffffffu, Fx, offset);
        Fy += __shfl_down_sync(0xffffffffu, Fy, offset);
        Fz += __shfl_down_sync(0xffffffffu, Fz, offset);
    }

    if (!active || lane != 0) return;

    double3 v = localVel[i];
    v.x += DT * Fx;
    v.y += DT * Fy;
    v.z += DT * Fz;
    localVel[i] = v;

    double3 p = localPos[i];
    p.x += v.x * DT;
    p.y += v.y * DT;
    p.z += v.z * DT;
    localPos[i] = p;
}

void randomizeBodies(std::vector<Body>& bodies, unsigned int seed = 42) {
    // Sequential rand_r chain: identical body set on every rank (and
    // identical to the original code), whatever the decomposition is.
    for (auto& body : bodies) {
        body.pos.x = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        body.pos.y = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        body.pos.z = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        body.vel.x = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        body.vel.y = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        body.vel.z = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
    }
}

double computeTotalEnergy(const std::vector<Body>& bodies) {
    double energy = 0.0;
    const size_t n = bodies.size();

    // Kinetic energy (assuming unit mass)
#pragma omp parallel for reduction(+ : energy) schedule(static)
    for (size_t i = 0; i < n; ++i) {
        const auto& body = bodies[i];
        energy += 0.5 * (body.vel.x * body.vel.x +
                         body.vel.y * body.vel.y +
                         body.vel.z * body.vel.z);
    }

    // Potential energy (assuming unit mass for all bodies)
#pragma omp parallel for reduction(+ : energy) schedule(static)
    for (size_t i = 0; i < n; ++i) {
        double local = 0.0;
        for (size_t j = i + 1; j < n; ++j) {
            const double dx = bodies[j].pos.x - bodies[i].pos.x;
            const double dy = bodies[j].pos.y - bodies[i].pos.y;
            const double dz = bodies[j].pos.z - bodies[i].pos.z;
            const double dist = std::sqrt(dx * dx + dy * dy + dz * dz + SOFTENING);
            local -= 1.0 / dist;
        }
        energy += local;
    }

    return energy;
}

// Validate that simulation produces finite, reasonable values
bool validateSimulation(const std::vector<Body>& bodies) {
    const double maxPos = 1e6;
    const double maxVel = 1e6;
    long long bad = 0;
#pragma omp parallel for reduction(+ : bad) schedule(static)
    for (size_t i = 0; i < bodies.size(); ++i) {
        const auto& body = bodies[i];
        if (!std::isfinite(body.pos.x) || !std::isfinite(body.pos.y) || !std::isfinite(body.pos.z) ||
            !std::isfinite(body.vel.x) || !std::isfinite(body.vel.y) || !std::isfinite(body.vel.z) ||
            std::abs(body.pos.x) > maxPos || std::abs(body.pos.y) > maxPos || std::abs(body.pos.z) > maxPos ||
            std::abs(body.vel.x) > maxVel || std::abs(body.vel.y) > maxVel || std::abs(body.vel.z) > maxVel) {
            bad += 1;
        }
    }
    if (bad > 0) {
        printf("Validation failed: found NaN/Inf or out-of-bounds value in body state\n");
        return false;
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

int main(int argc, char** argv) {
    int numBodies = 1024;
    int numSteps = 10;
    bool validate = false;
    bool printResults = false;

    MPI_Init(&argc, &argv);
    int rank = 0, worldSize = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &worldSize);
    const bool isRoot = (rank == 0);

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
            if (isRoot) printUsage(argv[0]);
            MPI_Finalize();
            return 0;
        } else {
            if (isRoot) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 1;
        }
    }

    const int N = numBodies;
    if (isRoot) {
        printf("N-Body Simulation\n");
        printf("Number of bodies: %d\n", N);
        printf("Number of steps: %d\n", numSteps);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        std::fflush(stdout);
    }

    // ---- Device mapping -------------------------------------------------
    // Node-local ranks come from MPI_COMM_TYPE_SHARED.  GPUs of the node
    // are distributed over its ranks; each OpenMP thread in the time-step
    // region owns (at most) one of its rank's GPUs, capped by the number
    // of OpenMP threads available.  The typical launch (one rank per GPU,
    // or one rank per node) therefore uses every GPU exactly once.
    int nodeRank = 0, nodeSize = 1, numDevices = 0;
    {
        MPI_Comm nodeComm = MPI_COMM_NULL;
        MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &nodeComm);
        if (nodeComm != MPI_COMM_NULL) {
            MPI_Comm_rank(nodeComm, &nodeRank);
            MPI_Comm_size(nodeComm, &nodeSize);
            MPI_Comm_free(&nodeComm);
        }
    }
    CUDA_CHECK(cudaGetDeviceCount(&numDevices));
    if (numDevices <= 0) {
        if (isRoot) std::fprintf(stderr, "No CUDA devices found\n");
        MPI_Finalize();
        return 1;
    }

    int gpusPerRank = 1;
    int deviceBase = nodeRank % numDevices;
    if (nodeSize <= numDevices) {
        const int devBase = numDevices / nodeSize;
        const int devRem = numDevices % nodeSize;
        deviceBase = nodeRank * devBase + std::min(nodeRank, devRem);
        const int devCount = devBase + (nodeRank < devRem ? 1 : 0);
        gpusPerRank = std::max(1, std::min(devCount, omp_get_max_threads()));
    }

    // ---- 1-D block decomposition over MPI ranks -------------------------
    const int base = (worldSize > 0) ? N / worldSize : N;
    const int rem = (worldSize > 0) ? N % worldSize : 0;
    const int localCount = base + (rank < rem ? 1 : 0);
    const int localStart = rank * base + std::min(rank, rem);

    std::vector<int> recvCounts(worldSize), recvDispls(worldSize);
    for (int r = 0; r < worldSize; ++r) {
        const int cnt = base + (r < rem ? 1 : 0);
        const int start = r * base + std::min(r, rem);
        recvCounts[r] = 3 * cnt;
        recvDispls[r] = 3 * start;
    }

    // Identical initial conditions on every rank (original rand_r chain).
    std::vector<Body> bodies(static_cast<size_t>(std::max(N, 0)));
    randomizeBodies(bodies);

    // Pinned host staging buffers for the position allgather.
    double* pinnedLocal = nullptr;   // 3 * localCount
    double* pinnedFull = nullptr;    // 3 * N
    CUDA_CHECK(cudaSetDevice(deviceBase));
    CUDA_CHECK(cudaMallocHost(&pinnedLocal, sizeof(double) * static_cast<size_t>(std::max(1, 3 * localCount))));
    CUDA_CHECK(cudaMallocHost(&pinnedFull, sizeof(double) * static_cast<size_t>(std::max(1, 3 * N))));

    // Host staging for the final gather back to rank 0.
    std::vector<double> hostLocalPos(static_cast<size_t>(std::max(1, 3 * localCount)), 0.0);
    std::vector<double> hostLocalVel(static_cast<size_t>(std::max(1, 3 * localCount)), 0.0);

    std::chrono::high_resolution_clock::time_point simStart, simEnd;

    // ---- Hybrid time-step loop ------------------------------------------
#pragma omp parallel num_threads(gpusPerRank)
    {
        const int tid = omp_get_thread_num();
        const int devId = (deviceBase + tid) % numDevices;
        CUDA_CHECK(cudaSetDevice(devId));

        // This thread's sub-slice of the rank's local bodies.
        const int subBase = (gpusPerRank > 0) ? localCount / gpusPerRank : localCount;
        const int subRem = (gpusPerRank > 0) ? localCount % gpusPerRank : 0;
        const int subCount = subBase + (tid < subRem ? 1 : 0);
        const int subStartLocal = tid * subBase + std::min(tid, subRem);  // offset within rank
        const int subStart = localStart + subStartLocal;                  // global index

        cudaStream_t stream = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

        double3* devFullPos = nullptr;   // all N positions (allgather result)
        double3* devLocalPos = nullptr;  // this thread's bodies
        double3* devLocalVel = nullptr;
        if (N > 0) CUDA_CHECK(cudaMalloc(&devFullPos, sizeof(double3) * static_cast<size_t>(N)));
        if (subCount > 0) {
            CUDA_CHECK(cudaMalloc(&devLocalPos, sizeof(double3) * static_cast<size_t>(subCount)));
            CUDA_CHECK(cudaMalloc(&devLocalVel, sizeof(double3) * static_cast<size_t>(subCount)));
            // Upload this sub-slice from the (identical) host copy.
            std::vector<double3> stagePos(static_cast<size_t>(subCount));
            std::vector<double3> stageVel(static_cast<size_t>(subCount));
            for (int i = 0; i < subCount; ++i) {
                const Body& b = bodies[static_cast<size_t>(subStart + i)];
                stagePos[static_cast<size_t>(i)] = {b.pos.x, b.pos.y, b.pos.z};
                stageVel[static_cast<size_t>(i)] = {b.vel.x, b.vel.y, b.vel.z};
            }
            CUDA_CHECK(cudaMemcpyAsync(devLocalPos, stagePos.data(),
                                       sizeof(double3) * static_cast<size_t>(subCount),
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(devLocalVel, stageVel.data(),
                                       sizeof(double3) * static_cast<size_t>(subCount),
                                       cudaMemcpyHostToDevice, stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));

        // Warm up lazy initialization (CUDA module load on first kernel
        // launch, MPI transport setup on first collective, pinned-buffer
        // page faults) so these one-time costs are not charged to the
        // timed simulation loop.  The dummy launch touches no state
        // (nLocal == 0) and the priming allgather is overwritten by the
        // real one in the first step.
        if (N > 0) {
            CUDA_CHECK(cudaMemcpyAsync(devFullPos, pinnedFull,
                                       sizeof(double3) * static_cast<size_t>(N),
                                       cudaMemcpyHostToDevice, stream));
            computeForcesAndIntegrateKernel<<<1, 256, 0, stream>>>(
                devFullPos, devLocalPos, devLocalVel, 1, 0, 0);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
#pragma omp barrier
#pragma omp single
        {
            std::memset(pinnedLocal, 0, sizeof(double) * static_cast<size_t>(std::max(1, 3 * localCount)));
            std::memset(pinnedFull, 0, sizeof(double) * static_cast<size_t>(std::max(1, 3 * N)));
            MPI_Allgatherv(pinnedLocal, 3 * localCount, MPI_DOUBLE,
                           pinnedFull, recvCounts.data(), recvDispls.data(),
                           MPI_DOUBLE, MPI_COMM_WORLD);
            simStart = std::chrono::high_resolution_clock::now();
        }

        constexpr int BLOCK = 256;
        for (int step = 0; step < numSteps; ++step) {
            // Stage this thread's updated positions on the host.
            if (subCount > 0) {
                CUDA_CHECK(cudaMemcpyAsync(pinnedLocal + 3 * subStartLocal, devLocalPos,
                                           sizeof(double3) * static_cast<size_t>(subCount),
                                           cudaMemcpyDeviceToHost, stream));
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));

#pragma omp barrier
#pragma omp single
            {
                MPI_Allgatherv(pinnedLocal, 3 * localCount, MPI_DOUBLE,
                               pinnedFull, recvCounts.data(), recvDispls.data(),
                               MPI_DOUBLE, MPI_COMM_WORLD);
            }

            if (N > 0) {
                CUDA_CHECK(cudaMemcpyAsync(devFullPos, pinnedFull,
                                           sizeof(double3) * static_cast<size_t>(N),
                                           cudaMemcpyHostToDevice, stream));
                if (subCount > 0) {
                    // One warp per body: BLOCK threads = 8 warps = 8 bodies.
                    const int grid = (subCount + (BLOCK / 32) - 1) / (BLOCK / 32);
                    computeForcesAndIntegrateKernel<<<grid, BLOCK, 0, stream>>>(
                        devFullPos, devLocalPos, devLocalVel, N, subCount, subStart);
                    CUDA_CHECK(cudaGetLastError());
                }
            }
        }

        CUDA_CHECK(cudaStreamSynchronize(stream));
#pragma omp barrier
#pragma omp single
        { simEnd = std::chrono::high_resolution_clock::now(); }

        // Copy final local state back to host staging (after the timer).
        if (subCount > 0) {
            CUDA_CHECK(cudaMemcpyAsync(hostLocalPos.data() + 3 * subStartLocal, devLocalPos,
                                       sizeof(double3) * static_cast<size_t>(subCount),
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(hostLocalVel.data() + 3 * subStartLocal, devLocalVel,
                                       sizeof(double3) * static_cast<size_t>(subCount),
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }

        if (devFullPos) CUDA_CHECK(cudaFree(devFullPos));
        if (devLocalPos) CUDA_CHECK(cudaFree(devLocalPos));
        if (devLocalVel) CUDA_CHECK(cudaFree(devLocalVel));
        CUDA_CHECK(cudaStreamDestroy(stream));
    }

    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(simEnd - simStart);
    long localDurationMs = duration.count(), maxDurationMs = 0;
    MPI_Reduce(&localDurationMs, &maxDurationMs, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    if (isRoot) printf("Simulation time: %ld ms\n", maxDurationMs);

    // ---- Gather final state to rank 0 (original body order) -------------
    std::vector<double> fullPosHost(static_cast<size_t>(std::max(1, 3 * N)), 0.0);
    std::vector<double> fullVelHost(static_cast<size_t>(std::max(1, 3 * N)), 0.0);
    {
        std::vector<int> gCounts(worldSize), gDispls(worldSize);
        for (int r = 0; r < worldSize; ++r) {
            const int cnt = base + (r < rem ? 1 : 0);
            const int start = r * base + std::min(r, rem);
            gCounts[r] = 3 * cnt;
            gDispls[r] = 3 * start;
        }
        MPI_Gatherv(hostLocalPos.data(), 3 * localCount, MPI_DOUBLE,
                    fullPosHost.data(), gCounts.data(), gDispls.data(),
                    MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Gatherv(hostLocalVel.data(), 3 * localCount, MPI_DOUBLE,
                    fullVelHost.data(), gCounts.data(), gDispls.data(),
                    MPI_DOUBLE, 0, MPI_COMM_WORLD);
    }

    int exitCode = 0;
    if (isRoot) {
        std::vector<Body> finalBodies(static_cast<size_t>(std::max(N, 0)));
        // Deterministic packing (each body writes only its own slots);
        // OpenMP-parallel over bodies.
#pragma omp parallel for schedule(static)
        for (int i = 0; i < N; ++i) {
            finalBodies[static_cast<size_t>(i)].pos = {fullPosHost[3 * static_cast<size_t>(i)],
                                                       fullPosHost[3 * static_cast<size_t>(i) + 1],
                                                       fullPosHost[3 * static_cast<size_t>(i) + 2]};
            finalBodies[static_cast<size_t>(i)].vel = {fullVelHost[3 * static_cast<size_t>(i)],
                                                       fullVelHost[3 * static_cast<size_t>(i) + 1],
                                                       fullVelHost[3 * static_cast<size_t>(i) + 2]};
        }

        // Print results for external validation
        if (printResults) {
            std::vector<double> bodyData;
            bodyData.resize(static_cast<size_t>(std::max(N, 0)) * 6);
#pragma omp parallel for schedule(static)
            for (int i = 0; i < N; ++i) {
                const Body& b = finalBodies[static_cast<size_t>(i)];
                double* dst = bodyData.data() + 6 * static_cast<size_t>(i);
                dst[0] = b.pos.x; dst[1] = b.pos.y; dst[2] = b.pos.z;
                dst[3] = b.vel.x; dst[4] = b.vel.y; dst[5] = b.vel.z;
            }
            print_results(bodyData, "Bodies");
        }

        // Validation: check that simulation produces finite, reasonable values
        if (validate) {
            printf("Validating simulation results...\n");
            if (validateSimulation(finalBodies)) {
                double finalEnergy = computeTotalEnergy(finalBodies);
                printf("Final energy: %.6f\n", finalEnergy);
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
                exitCode = 1;
            }
        }
    }

    CUDA_CHECK(cudaFreeHost(pinnedLocal));
    CUDA_CHECK(cudaFreeHost(pinnedFull));
    MPI_Finalize();
    return exitCode;
}
