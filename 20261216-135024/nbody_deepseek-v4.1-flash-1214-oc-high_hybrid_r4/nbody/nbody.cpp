#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <mpi.h>
#include <cuda_runtime.h>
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

struct DeviceVec3 {
    double x, y, z;
};

static_assert(sizeof(DeviceVec3) == 3 * sizeof(double), "DeviceVec3 must be tightly packed");

static inline void checkCuda(cudaError_t err) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

static double* allocPinned(size_t count) {
    if (count == 0) count = 1;
    double* ptr = nullptr;
    checkCuda(cudaHostAlloc(reinterpret_cast<void**>(&ptr), count * sizeof(double), cudaHostAllocDefault));
    return ptr;
}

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

// Each block computes the force on one body. Threads within the block split
// the O(N) interaction loop and reduce the three force components in shared
// memory.
__global__ void computeForcesKernel(const DeviceVec3* __restrict__ posAll,
                                    DeviceVec3* __restrict__ forces,
                                    int n, int start, int count) {
    constexpr int WARPS = 8; // blockDim.x == 256
    const int localIdx = blockIdx.x;
    if (localIdx >= count) return;

    const int gi = start + localIdx;
    const DeviceVec3 pi = posAll[gi];
    const double xi = pi.x;
    const double yi = pi.y;
    const double zi = pi.z;

    double fx = 0.0, fy = 0.0, fz = 0.0;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        const DeviceVec3 pj = posAll[j];
        const double dx = pj.x - xi;
        const double dy = pj.y - yi;
        const double dz = pj.z - zi;
        const double distSqr = dx * dx + dy * dy + dz * dz + SOFTENING;
        const double invDist = 1.0 / sqrt(distSqr);
        const double invDist3 = invDist * invDist * invDist;
        fx += dx * invDist3;
        fy += dy * invDist3;
        fz += dz * invDist3;
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        fx += __shfl_down_sync(0xffffffffu, fx, offset);
        fy += __shfl_down_sync(0xffffffffu, fy, offset);
        fz += __shfl_down_sync(0xffffffffu, fz, offset);
    }

    __shared__ double sFx[WARPS];
    __shared__ double sFy[WARPS];
    __shared__ double sFz[WARPS];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        sFx[warp] = fx;
        sFy[warp] = fy;
        sFz[warp] = fz;
    }
    __syncthreads();

    if (warp == 0) {
        fx = (lane < WARPS) ? sFx[lane] : 0.0;
        fy = (lane < WARPS) ? sFy[lane] : 0.0;
        fz = (lane < WARPS) ? sFz[lane] : 0.0;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            fx += __shfl_down_sync(0xffffffffu, fx, offset);
            fy += __shfl_down_sync(0xffffffffu, fy, offset);
            fz += __shfl_down_sync(0xffffffffu, fz, offset);
        }
        if (lane == 0) {
            forces[localIdx].x = fx;
            forces[localIdx].y = fy;
            forces[localIdx].z = fz;
        }
    }
}

double computeTotalEnergyPacked(const double* pos, const double* vel, int n) {
    double kinetic = 0.0;
    #pragma omp parallel for reduction(+:kinetic) schedule(static)
    for (int i = 0; i < n; ++i) {
        const double vx = vel[3 * i + 0];
        const double vy = vel[3 * i + 1];
        const double vz = vel[3 * i + 2];
        kinetic += 0.5 * (vx * vx + vy * vy + vz * vz);
    }

    double potential = 0.0;
    #pragma omp parallel for reduction(+:potential) schedule(static)
    for (int i = 0; i < n; ++i) {
        const double xi = pos[3 * i + 0];
        const double yi = pos[3 * i + 1];
        const double zi = pos[3 * i + 2];
        double local = 0.0;
        for (int j = i + 1; j < n; ++j) {
            const double dx = pos[3 * j + 0] - xi;
            const double dy = pos[3 * j + 1] - yi;
            const double dz = pos[3 * j + 2] - zi;
            const double dist = std::sqrt(dx * dx + dy * dy + dz * dz + SOFTENING);
            local -= 1.0 / dist;
        }
        potential += local;
    }

    return kinetic + potential;
}

bool validateSimulationPacked(const double* pos, const double* vel, int n) {
    for (int i = 0; i < n; ++i) {
        const double px = pos[3 * i + 0];
        const double py = pos[3 * i + 1];
        const double pz = pos[3 * i + 2];
        const double vx = vel[3 * i + 0];
        const double vy = vel[3 * i + 1];
        const double vz = vel[3 * i + 2];

        if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz) ||
            !std::isfinite(vx) || !std::isfinite(vy) || !std::isfinite(vz)) {
            std::printf("Validation failed: found NaN or Inf value in body state\n");
            return false;
        }

        const double maxPos = 1e6;
        const double maxVel = 1e6;
        if (std::abs(px) > maxPos || std::abs(py) > maxPos || std::abs(pz) > maxPos) {
            std::printf("Validation failed: body position exceeds reasonable bounds\n");
            return false;
        }
        if (std::abs(vx) > maxVel || std::abs(vy) > maxVel || std::abs(vz) > maxVel) {
            std::printf("Validation failed: body velocity exceeds reasonable bounds\n");
            return false;
        }
    }
    return true;
}

void printUsage(const char* progName) {
    std::printf("Usage: %s [options]\n", progName);
    std::printf("Options:\n");
    std::printf("  -n <num>     Number of bodies (default: 1024)\n");
    std::printf("  -s <num>     Number of simulation steps (default: 10)\n");
    std::printf("  -v           Enable validation (checks energy conservation)\n");
    std::printf("  -r           Print results for external validation\n");
    std::printf("  -h           Show this help message\n");
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0;
    int worldSize = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &worldSize);

    int numBodies = 1024;
    int numSteps = 10;
    bool validate = false;
    bool printResults = false;
    bool badArg = false;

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
            if (rank == 0) printUsage(argv[0]);
            MPI_Finalize();
            return 0;
        } else {
            if (rank == 0) {
                std::printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            badArg = true;
            break;
        }
    }

    if (badArg) {
        MPI_Finalize();
        return 1;
    }

    if (rank == 0) {
        std::printf("N-Body Simulation\n");
        std::printf("Number of bodies: %d\n", numBodies);
        std::printf("Number of steps: %d\n", numSteps);
        std::printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // Assign one GPU per rank, cycling over the GPUs visible on this node.
    MPI_Comm localComm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &localComm);
    int localRank = 0;
    MPI_Comm_rank(localComm, &localRank);
    MPI_Comm_free(&localComm);

    int deviceCount = 0;
    checkCuda(cudaGetDeviceCount(&deviceCount));
    if (deviceCount <= 0) {
        if (rank == 0) std::fprintf(stderr, "No CUDA device found\n");
        MPI_Finalize();
        return 1;
    }
    checkCuda(cudaSetDevice(localRank % deviceCount));

    const int base = numBodies / worldSize;
    const int rem = numBodies % worldSize;
    const int localCount = base + (rank < rem ? 1 : 0);
    const int localStart = rank * base + (rank < rem ? rank : rem);

    std::vector<int> commCounts(worldSize);
    std::vector<int> commDispls(worldSize);
    for (int r = 0; r < worldSize; ++r) {
        const int c = base + (r < rem ? 1 : 0);
        const int s = r * base + (r < rem ? r : rem);
        commCounts[r] = c * 3;
        commDispls[r] = s * 3;
    }

    // Deterministic initialization matching the serial RNG sequence.
    std::vector<Body> bodies(static_cast<size_t>(numBodies > 0 ? numBodies : 0));
    randomizeBodies(bodies);

    double* localPosHost = allocPinned(static_cast<size_t>(localCount) * 3);
    double* localVelHost = allocPinned(static_cast<size_t>(localCount) * 3);

    const int initThreads = std::max(1, std::min(omp_get_max_threads(), 16));
    #pragma omp parallel for schedule(static) num_threads(initThreads)
    for (int idx = 0; idx < localCount; ++idx) {
        const int g = localStart + idx;
        localPosHost[3 * idx + 0] = bodies[g].pos.x;
        localPosHost[3 * idx + 1] = bodies[g].pos.y;
        localPosHost[3 * idx + 2] = bodies[g].pos.z;
        localVelHost[3 * idx + 0] = bodies[g].vel.x;
        localVelHost[3 * idx + 1] = bodies[g].vel.y;
        localVelHost[3 * idx + 2] = bodies[g].vel.z;
    }
    std::vector<Body>().swap(bodies);

    double* posAllHost = allocPinned(static_cast<size_t>(numBodies > 0 ? numBodies : 1) * 3);
    double* localForcesHost = allocPinned(static_cast<size_t>(localCount) * 3);

    const size_t globalDoubles = static_cast<size_t>(numBodies > 0 ? numBodies : 1) * 3;
    const size_t localDoubles = static_cast<size_t>(localCount > 0 ? localCount : 1) * 3;

    DeviceVec3* d_posAll = nullptr;
    DeviceVec3* d_forces = nullptr;
    checkCuda(cudaMalloc(reinterpret_cast<void**>(&d_posAll), globalDoubles * sizeof(double)));
    checkCuda(cudaMalloc(reinterpret_cast<void**>(&d_forces), localDoubles * sizeof(double)));

    // Initial global position gather and upload.
    MPI_Allgatherv(localPosHost, localCount * 3, MPI_DOUBLE,
                   posAllHost, commCounts.data(), commDispls.data(), MPI_DOUBLE,
                   MPI_COMM_WORLD);
    checkCuda(cudaMemcpy(d_posAll, posAllHost, globalDoubles * sizeof(double), cudaMemcpyHostToDevice));

    const int integThreads = std::max(1, std::min(omp_get_max_threads(), std::max(1, (localCount + 255) / 256)));
    constexpr int BLOCK_THREADS = 256;

    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    for (int step = 0; step < numSteps; ++step) {
        if (localCount > 0) {
            computeForcesKernel<<<localCount, BLOCK_THREADS>>>(
                d_posAll, d_forces, numBodies, localStart, localCount);
            checkCuda(cudaGetLastError());
            checkCuda(cudaMemcpy(localForcesHost, d_forces,
                                 static_cast<size_t>(localCount) * 3 * sizeof(double),
                                 cudaMemcpyDeviceToHost));
        }

        // OpenMP updates velocities and positions for the local bodies.
        #pragma omp parallel for schedule(static) num_threads(integThreads)
        for (int idx = 0; idx < localCount; ++idx) {
            const double fx = localForcesHost[3 * idx + 0];
            const double fy = localForcesHost[3 * idx + 1];
            const double fz = localForcesHost[3 * idx + 2];

            const double vx = localVelHost[3 * idx + 0] + DT * fx;
            const double vy = localVelHost[3 * idx + 1] + DT * fy;
            const double vz = localVelHost[3 * idx + 2] + DT * fz;
            localVelHost[3 * idx + 0] = vx;
            localVelHost[3 * idx + 1] = vy;
            localVelHost[3 * idx + 2] = vz;

            localPosHost[3 * idx + 0] += vx * DT;
            localPosHost[3 * idx + 1] += vy * DT;
            localPosHost[3 * idx + 2] += vz * DT;
        }

        // Exchange updated positions across all ranks.
        MPI_Allgatherv(localPosHost, localCount * 3, MPI_DOUBLE,
                       posAllHost, commCounts.data(), commDispls.data(), MPI_DOUBLE,
                       MPI_COMM_WORLD);

        if (step + 1 < numSteps) {
            checkCuda(cudaMemcpy(d_posAll, posAllHost, globalDoubles * sizeof(double), cudaMemcpyHostToDevice));
        }
    }

    auto end = std::chrono::high_resolution_clock::now();
    long long durationMs = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    long long maxDurationMs = 0;
    MPI_Reduce(&durationMs, &maxDurationMs, 1, MPI_LONG_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        std::printf("Simulation time: %lld ms\n", maxDurationMs);
    }

    double* velAllHost = nullptr;
    if ((printResults || validate) && rank == 0) {
        velAllHost = static_cast<double*>(std::malloc(static_cast<size_t>(numBodies > 0 ? numBodies : 1) * 3 * sizeof(double)));
        if (!velAllHost) {
            std::fprintf(stderr, "Host allocation failed\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    if (printResults || validate) {
        MPI_Gatherv(localVelHost, localCount * 3, MPI_DOUBLE,
                    rank == 0 ? velAllHost : nullptr, commCounts.data(), commDispls.data(), MPI_DOUBLE,
                    0, MPI_COMM_WORLD);
    }

    if (printResults && rank == 0) {
        std::vector<double> bodyData(static_cast<size_t>(numBodies) * 6);
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < numBodies; ++i) {
            bodyData[6 * i + 0] = posAllHost[3 * i + 0];
            bodyData[6 * i + 1] = posAllHost[3 * i + 1];
            bodyData[6 * i + 2] = posAllHost[3 * i + 2];
            bodyData[6 * i + 3] = velAllHost[3 * i + 0];
            bodyData[6 * i + 4] = velAllHost[3 * i + 1];
            bodyData[6 * i + 5] = velAllHost[3 * i + 2];
        }
        print_results(bodyData, "Bodies");
    }

    int exitCode = 0;
    if (validate) {
        if (rank == 0) {
            std::printf("Validating simulation results...\n");
            if (validateSimulationPacked(posAllHost, velAllHost, numBodies)) {
                const double finalEnergy = computeTotalEnergyPacked(posAllHost, velAllHost, numBodies);
                std::printf("Final energy: %.6f\n", finalEnergy);
                std::printf("Validation: PASSED\n");
                exitCode = 0;
            } else {
                std::printf("Validation: FAILED\n");
                exitCode = 1;
            }
        }
        MPI_Bcast(&exitCode, 1, MPI_INT, 0, MPI_COMM_WORLD);
    }

    if (velAllHost) std::free(velAllHost);
    checkCuda(cudaFree(d_posAll));
    checkCuda(cudaFree(d_forces));
    checkCuda(cudaFreeHost(localPosHost));
    checkCuda(cudaFreeHost(localVelHost));
    checkCuda(cudaFreeHost(posAllHost));
    checkCuda(cudaFreeHost(localForcesHost));

    MPI_Finalize();
    return exitCode;
}
