// Hybrid MPI + OpenMP + CUDA N-body simulation.
//
// Parallel decomposition:
//   * MPI: bodies are block-partitioned across ranks (one rank per GPU).
//     Each step, ranks exchange their updated positions with non-blocking
//     point-to-point messages. The local (own) segment's force contribution
//     is computed on the GPU immediately, while remote segments are still
//     in flight; each remote segment is copied to the GPU and consumed as
//     its receive completes. This overlaps communication with computation.
//   * CUDA: each rank owns one GPU (rank % deviceCount). A tiled kernel
//     (shared-memory source tiles, one thread per owned body, bodies in
//     segment order) accumulates force contributions per source segment
//     into a device force buffer, followed by a fused velocity/position
//     update kernel for the owned bodies. Positions of all bodies are
//     resident on every GPU; velocities/forces only for owned bodies.
//   * OpenMP: host-side phases are parallelized -- packing the owned
//     segment into pinned buffers, serializing results for output, body
//     validation and the O(N^2) total-energy reduction on rank 0.
//
// Semantics match the original code: same SOFTENING/DT, same initial
// conditions (identical rand_r sequence), forces use the positions at the
// start of the step for every body, velocity update precedes position
// integration, and summation over sources proceeds in increasing index
// order within each thread (segment partials are combined in segment
// order, local segment first).
#include <algorithm>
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
constexpr int BLOCK = 32;
constexpr int MSG_TAG = 1234;

struct Vec3 {
    double x, y, z;
    constexpr Vec3(const double x = 0, const double y = 0, const double z = 0) noexcept : x(x), y(y), z(z) {}
};

struct Body {
    Vec3 pos;
    Vec3 vel;
};

// Identical sequence to the original serial code.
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

// ---------------------------------------------------------------- CUDA ---
// Accumulate interactions from source bodies [segBegin, segEnd) into the
// force of every owned body. Source bodies are staged through shared
// memory in tiles. Forces are accumulated into a device buffer (zeroed
// per step) so segments can be processed in any arrival order while the
// GPU works. gridDim.y splits the source segment into disjoint subranges
// (one thread block-row per subrange), multiplying the thread count so
// small per-rank body counts still saturate all SMs; each thread adds its
// partial sum once with atomicAdd, sources in increasing order within a
// thread.
__global__ void __launch_bounds__(BLOCK)
computeSegmentKernel(const double3* __restrict__ pos,
                     double3* __restrict__ force,
                     int segBegin, int segEnd,
                     int localBegin, int localEnd) {
    __shared__ double3 tile[BLOCK];
    const int tid = threadIdx.x;
    const int iLocal = blockIdx.x * BLOCK + tid;
    const int i = localBegin + iLocal;
    const bool active = (i < localEnd);
    double3 myPos = make_double3(0.0, 0.0, 0.0);
    if (active) myPos = pos[i];

    const int segLen = segEnd - segBegin;
    const int chunk = (segLen + (int)gridDim.y - 1) / max(1, (int)gridDim.y);
    const int subBegin = segBegin + (int)blockIdx.y * chunk;
    const int subEnd = min(subBegin + chunk, segEnd);

    double Fx = 0.0, Fy = 0.0, Fz = 0.0;
    for (int tileBegin = subBegin; tileBegin < subEnd; tileBegin += BLOCK) {
        const int tileEnd = min(tileBegin + BLOCK, subEnd);
        const int src = tileBegin + tid;
        if (src < tileEnd) tile[tid] = pos[src];
        __syncthreads();
        if (active) {
            const int cnt = tileEnd - tileBegin;
            for (int k = 0; k < cnt; ++k) {
                const double dx = tile[k].x - myPos.x;
                const double dy = tile[k].y - myPos.y;
                const double dz = tile[k].z - myPos.z;
                const double distSqr = dx * dx + dy * dy + dz * dz + SOFTENING;
                const double invDist = 1.0 / sqrt(distSqr);
                const double invDist3 = invDist * invDist * invDist;
                Fx += dx * invDist3;
                Fy += dy * invDist3;
                Fz += dz * invDist3;
            }
        }
        __syncthreads();
    }
    if (active && subBegin < subEnd) {
        atomicAdd(&force[iLocal].x, Fx);
        atomicAdd(&force[iLocal].y, Fy);
        atomicAdd(&force[iLocal].z, Fz);
    }
}

// vel += DT * force; pos += vel * DT  (owned bodies only). Runs strictly
// after all force segments of the step, so every body interacts using the
// positions from the start of the step, exactly as in the serial code.
__global__ void __launch_bounds__(BLOCK)
integrateKernel(double3* __restrict__ pos, double3* __restrict__ vel,
                const double3* __restrict__ force,
                int localBegin, int localEnd) {
    const int iLocal = blockIdx.x * BLOCK + threadIdx.x;
    const int i = localBegin + iLocal;
    if (i >= localEnd) return;
    double3 v = vel[iLocal];
    const double3 f = force[iLocal];
    v.x += DT * f.x; v.y += DT * f.y; v.z += DT * f.z;
    vel[iLocal] = v;
    double3 p = pos[i];
    p.x += v.x * DT; p.y += v.y * DT; p.z += v.z * DT;
    pos[i] = p;
}

#define CUDA_CHECK(expr)                                                        \
    do {                                                                        \
        cudaError_t err_ = (expr);                                              \
        if (err_ != cudaSuccess) {                                              \
            fprintf(stderr, "[rank %d] CUDA error at %s:%d: %s\n", rank,        \
                    __FILE__, __LINE__, cudaGetErrorString(err_));              \
            MPI_Abort(MPI_COMM_WORLD, 1);                                       \
        }                                                                       \
    } while (0)

// ---------------------------------------------------------------- host ---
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
#pragma omp parallel for reduction(- : energy) schedule(static)
    for (size_t i = 0; i < n; ++i) {
        double pair = 0.0;
        for (size_t j = i + 1; j < n; ++j) {
            const double dx = bodies[j].pos.x - bodies[i].pos.x;
            const double dy = bodies[j].pos.y - bodies[i].pos.y;
            const double dz = bodies[j].pos.z - bodies[i].pos.z;
            const double dist = std::sqrt(dx * dx + dy * dy + dz * dz + SOFTENING);
            pair += 1.0 / dist;
        }
        energy -= pair;
    }

    return energy;
}

// Validate that simulation produces finite, reasonable values
bool validateSimulation(const std::vector<Body>& bodies) {
    const size_t n = bodies.size();
    bool ok = true;
#pragma omp parallel for reduction(&& : ok) schedule(static)
    for (size_t i = 0; i < n; ++i) {
        const auto& body = bodies[i];
        const double maxPos = 1e6;
        const double maxVel = 1e6;
        const bool finite = std::isfinite(body.pos.x) && std::isfinite(body.pos.y) &&
                            std::isfinite(body.pos.z) && std::isfinite(body.vel.x) &&
                            std::isfinite(body.vel.y) && std::isfinite(body.vel.z);
        const bool bounded = std::abs(body.pos.x) <= maxPos && std::abs(body.pos.y) <= maxPos &&
                             std::abs(body.pos.z) <= maxPos && std::abs(body.vel.x) <= maxVel &&
                             std::abs(body.vel.y) <= maxVel && std::abs(body.vel.z) <= maxVel;
        if (!finite || !bounded) ok = false;
    }
    if (!ok) {
        // Sequential re-check (failure path only) for a precise diagnostic.
        for (const auto& body : bodies) {
            if (!std::isfinite(body.pos.x) || !std::isfinite(body.pos.y) || !std::isfinite(body.pos.z) ||
                !std::isfinite(body.vel.x) || !std::isfinite(body.vel.y) || !std::isfinite(body.vel.z)) {
                printf("Validation failed: found NaN or Inf value in body state\n");
                return false;
            }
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
    MPI_Init(&argc, &argv);
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    const bool isRoot = (rank == 0);

    // Default OpenMP team size: share the node's cores evenly between
    // ranks unless the user set OMP_NUM_THREADS explicitly.
    if (!std::getenv("OMP_NUM_THREADS")) {
        const int procs = omp_get_num_procs();
        omp_set_num_threads(std::max(1, (procs + size - 1) / size));
    }

    int numBodies = 1024;
    int numSteps = 10;
    bool validate = false;
    bool printResults = false;

    // Parse command line arguments (identical on every rank)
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

    if (numBodies < 0) numBodies = 0;
    if (numSteps < 0) numSteps = 0;
    const int N = numBodies;

    // ---- Block partition of bodies across MPI ranks --------------------
    std::vector<int> segStart(size), segCount(size);
    {
        const int base = (size > 0) ? N / size : 0;
        const int rem = (size > 0) ? N % size : 0;
        int off = 0;
        for (int r = 0; r < size; ++r) {
            segCount[r] = base + (r < rem ? 1 : 0);
            segStart[r] = off;
            off += segCount[r];
        }
    }
    const int myStart = segStart[rank];
    const int myCount = segCount[rank];
    const int myEnd = myStart + myCount;

    // ---- Initial conditions: identical rand_r sequence on every rank ---
    std::vector<Body> initBodies(N);
    randomizeBodies(initBodies);

    // ---- GPU selection: one device per rank (cyclic over visible GPUs) -
    int devCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&devCount));
    if (devCount <= 0) {
        fprintf(stderr, "[rank %d] no CUDA device available\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    CUDA_CHECK(cudaSetDevice(rank % devCount));
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    // Pinned host buffers: full positions (receive buffer) + owned vel.
    double3* hPos = nullptr;   // [N] all bodies (owned segment valid at step start)
    double3* hVel = nullptr;   // [myCount]
    if (N > 0) CUDA_CHECK(cudaHostAlloc(&hPos, (size_t)N * sizeof(double3), cudaHostAllocDefault));
    if (myCount > 0) CUDA_CHECK(cudaHostAlloc(&hVel, (size_t)myCount * sizeof(double3), cudaHostAllocDefault));

    // Pack initial state into pinned buffers (OpenMP).
#pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
        hPos[i] = make_double3(initBodies[i].pos.x, initBodies[i].pos.y, initBodies[i].pos.z);
    }
#pragma omp parallel for schedule(static)
    for (int i = 0; i < myCount; ++i) {
        const Body& b = initBodies[myStart + i];
        hVel[i] = make_double3(b.vel.x, b.vel.y, b.vel.z);
    }
    initBodies.clear();
    initBodies.shrink_to_fit();

    // Device buffers.
    double3 *dPos = nullptr, *dVel = nullptr, *dForce = nullptr;
    if (N > 0) CUDA_CHECK(cudaMalloc(&dPos, (size_t)N * sizeof(double3)));
    if (myCount > 0) {
        CUDA_CHECK(cudaMalloc(&dVel, (size_t)myCount * sizeof(double3)));
        CUDA_CHECK(cudaMalloc(&dForce, (size_t)myCount * sizeof(double3)));
        CUDA_CHECK(cudaMemcpy(dVel, hVel, (size_t)myCount * sizeof(double3), cudaMemcpyHostToDevice));
        // Owned positions start resident on the device; remote segments
        // are streamed in per step as they arrive.
        CUDA_CHECK(cudaMemcpy(dPos + myStart, hPos + myStart,
                              (size_t)myCount * sizeof(double3), cudaMemcpyHostToDevice));
    }

    if (isRoot) {
        printf("N-Body Simulation\n");
        printf("Number of bodies: %d\n", N);
        printf("Number of steps: %d\n", numSteps);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        fflush(stdout);
    }

    std::vector<MPI_Request> sendReq(size, MPI_REQUEST_NULL), recvReq(size, MPI_REQUEST_NULL);
    const int blocks = (myCount + BLOCK - 1) / BLOCK;
    // Split each source segment across this many block-rows so the total
    // thread count stays large enough to saturate the GPU even when the
    // per-rank body count is small.
    int splitFactor = 1;
    while (splitFactor < 8 && myCount > 0 && myCount * splitFactor < 16384) splitFactor *= 2;
    const dim3 forceGrid(blocks, splitFactor);

    MPI_Barrier(MPI_COMM_WORLD);
    const auto start = std::chrono::high_resolution_clock::now();

    for (int step = 0; step < numSteps; ++step) {
        if (myCount > 0) CUDA_CHECK(cudaMemsetAsync(dForce, 0, (size_t)myCount * sizeof(double3), stream));

        // Post receives for remote segments, then sends of our segment.
        // Our segment is already in hPos[myStart..myEnd) from the previous
        // step's device-to-host copy (or initialization).
        for (int r = 0; r < size; ++r) {
            if (r == rank || segCount[r] == 0 || myCount == 0) continue;
            MPI_Irecv(hPos + segStart[r], 3 * segCount[r], MPI_DOUBLE, r, MSG_TAG,
                      MPI_COMM_WORLD, &recvReq[r]);
        }
        for (int r = 0; r < size; ++r) {
            if (r == rank || segCount[r] == 0 || myCount == 0) continue;
            MPI_Isend(hPos + myStart, 3 * myCount, MPI_DOUBLE, r, MSG_TAG,
                      MPI_COMM_WORLD, &sendReq[r]);
        }

        // Local segment first: its positions are already on the device, so
        // this kernel runs while remote segments are in transit.
        if (myCount > 0 && myCount > 0) {
                computeSegmentKernel<<<forceGrid, BLOCK, 0, stream>>>(
                dPos, dForce, myStart, myEnd, myStart, myEnd);
        }

        // Remote segments in rank order: wait, stream to device, compute.
        // The copy and kernel queue behind earlier work on the same stream,
        // so MPI waiting (here, on the host) overlaps GPU computation.
        for (int r = 0; r < size; ++r) {
            if (r == rank || segCount[r] == 0 || myCount == 0) continue;
            MPI_Wait(&recvReq[r], MPI_STATUS_IGNORE);
            if (N > 0) {
                CUDA_CHECK(cudaMemcpyAsync(dPos + segStart[r], hPos + segStart[r],
                                           (size_t)segCount[r] * sizeof(double3),
                                           cudaMemcpyHostToDevice, stream));
            }
            if (myCount > 0) {
            computeSegmentKernel<<<forceGrid, BLOCK, 0, stream>>>(
                    dPos, dForce, segStart[r], segStart[r] + segCount[r], myStart, myEnd);
            }
        }

        // Sends read hPos[myStart..myEnd); they must be complete before
        // the copy below overwrites that segment (local segment only).
        if (size > 1) MPI_Waitall(size, sendReq.data(), MPI_STATUSES_IGNORE);
        if (myCount > 0) {
            integrateKernel<<<blocks, BLOCK, 0, stream>>>(dPos, dVel, dForce, myStart, myEnd);
            CUDA_CHECK(cudaMemcpyAsync(hPos + myStart, dPos + myStart,
                                       (size_t)myCount * sizeof(double3),
                                       cudaMemcpyDeviceToHost, stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    const auto end = std::chrono::high_resolution_clock::now();
    MPI_Barrier(MPI_COMM_WORLD);
    const long localDuration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    long duration = 0;
    MPI_Reduce(&localDuration, &duration, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    if (isRoot) {
        printf("Simulation time: %ld ms\n", duration);
        fflush(stdout);
    }

    // ---- Gather final state on rank 0 for output / validation ----------
    std::vector<Body> bodies;
    bool validationOk = true;
    if (printResults || validate) {
        if (myCount > 0) {
            CUDA_CHECK(cudaMemcpy(hVel, dVel, (size_t)myCount * sizeof(double3), cudaMemcpyDeviceToHost));
        }
        // Pack owned bodies as [px,py,pz,vx,vy,vz] (OpenMP) and gather.
        std::vector<double> sendData((size_t)myCount * 6);
#pragma omp parallel for schedule(static)
        for (int i = 0; i < myCount; ++i) {
            sendData[(size_t)i * 6 + 0] = hPos[myStart + i].x;
            sendData[(size_t)i * 6 + 1] = hPos[myStart + i].y;
            sendData[(size_t)i * 6 + 2] = hPos[myStart + i].z;
            sendData[(size_t)i * 6 + 3] = hVel[i].x;
            sendData[(size_t)i * 6 + 4] = hVel[i].y;
            sendData[(size_t)i * 6 + 5] = hVel[i].z;
        }
        std::vector<double> recvData;
        std::vector<int> counts(size), displs(size);
        for (int r = 0; r < size; ++r) {
            counts[r] = segCount[r] * 6;
            displs[r] = segStart[r] * 6;
        }
        if (isRoot) recvData.resize((size_t)N * 6);
        MPI_Gatherv(sendData.data(), (int)sendData.size(), MPI_DOUBLE,
                    recvData.data(), counts.data(), displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        if (isRoot) {
            bodies.resize(N);
#pragma omp parallel for schedule(static)
            for (int i = 0; i < N; ++i) {
                bodies[i].pos = Vec3(recvData[(size_t)i * 6 + 0], recvData[(size_t)i * 6 + 1], recvData[(size_t)i * 6 + 2]);
                bodies[i].vel = Vec3(recvData[(size_t)i * 6 + 3], recvData[(size_t)i * 6 + 4], recvData[(size_t)i * 6 + 5]);
            }
        }
    }

    if (isRoot && printResults) {
        std::vector<double> bodyData((size_t)N * 6);
#pragma omp parallel for schedule(static)
        for (int i = 0; i < N; ++i) {
            bodyData[(size_t)i * 6 + 0] = bodies[i].pos.x;
            bodyData[(size_t)i * 6 + 1] = bodies[i].pos.y;
            bodyData[(size_t)i * 6 + 2] = bodies[i].pos.z;
            bodyData[(size_t)i * 6 + 3] = bodies[i].vel.x;
            bodyData[(size_t)i * 6 + 4] = bodies[i].vel.y;
            bodyData[(size_t)i * 6 + 5] = bodies[i].vel.z;
        }
        print_results(bodyData, "Bodies");
    }

    if (validate) {
        if (isRoot) {
            printf("Validating simulation results...\n");
            if (validateSimulation(bodies)) {
                double finalEnergy = computeTotalEnergy(bodies);
                printf("Final energy: %.6f\n", finalEnergy);
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
                validationOk = false;
            }
            fflush(stdout);
        }
        // Broadcast the verdict so every rank exits with the same status.
        MPI_Bcast(&validationOk, 1, MPI_CXX_BOOL, 0, MPI_COMM_WORLD);
    }

    // ---- Cleanup ---------------------------------------------------------
    if (dPos) cudaFree(dPos);
    if (dVel) cudaFree(dVel);
    if (dForce) cudaFree(dForce);
    if (hPos) cudaFreeHost(hPos);
    if (hVel) cudaFreeHost(hVel);
    cudaStreamDestroy(stream);
    MPI_Finalize();
    return validate && !validationOk ? 1 : 0;
}
