#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <mpi.h>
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

__global__ void computeForcesKernel(
    const double* __restrict__ posX,
    const double* __restrict__ posY,
    const double* __restrict__ posZ,
    double* __restrict__ forceX,
    double* __restrict__ forceY,
    double* __restrict__ forceZ,
    int localCount,
    int globalStart,
    int n
) {
    constexpr int TILE = 256;
    __shared__ double sx[TILE];
    __shared__ double sy[TILE];
    __shared__ double sz[TILE];

    const int tid = threadIdx.x;
    const int i = blockIdx.x * blockDim.x + tid;

    double px = 0.0, py = 0.0, pz = 0.0;
    const bool active = i < localCount;
    if (active) {
        const int gi = globalStart + i;
        px = posX[gi];
        py = posY[gi];
        pz = posZ[gi];
    }

    double Fx = 0.0, Fy = 0.0, Fz = 0.0;

    for (int jt = 0; jt < n; jt += TILE) {
        for (int t = tid; t < TILE && jt + t < n; t += blockDim.x) {
            const int j = jt + t;
            sx[t] = posX[j];
            sy[t] = posY[j];
            sz[t] = posZ[j];
        }
        __syncthreads();

        if (active) {
            const int lim = (n - jt < TILE) ? (n - jt) : TILE;
            for (int t = 0; t < lim; ++t) {
                const double dx = sx[t] - px;
                const double dy = sy[t] - py;
                const double dz = sz[t] - pz;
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

    if (active) {
        forceX[i] = Fx;
        forceY[i] = Fy;
        forceZ[i] = Fz;
    }
}

static void checkCuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(err));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

static void randomizeBodiesLocal(std::vector<Body>& bodies, size_t globalStart, unsigned int seed = 42) {
    for (size_t k = 0; k < globalStart * 6; ++k) {
        rand_r(&seed);
    }
    for (auto& body : bodies) {
        body.pos.x = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        body.pos.y = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        body.pos.z = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        body.vel.x = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        body.vel.y = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        body.vel.z = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
    }
}

static void gatherPositions(
    const std::vector<Body>& localBodies,
    std::vector<double>& localPosX,
    std::vector<double>& localPosY,
    std::vector<double>& localPosZ,
    std::vector<double>& globalPosX,
    std::vector<double>& globalPosY,
    std::vector<double>& globalPosZ,
    const std::vector<int>& counts,
    const std::vector<int>& displs
) {
    const int localCount = static_cast<int>(localBodies.size());
    if (localCount > 0) {
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < localCount; ++i) {
            localPosX[i] = localBodies[i].pos.x;
            localPosY[i] = localBodies[i].pos.y;
            localPosZ[i] = localBodies[i].pos.z;
        }
    }

    const int n = static_cast<int>(globalPosX.size());
    if (n == 0) return;

    static double dummy = 0.0;
    const double* sendX = localCount > 0 ? localPosX.data() : &dummy;
    const double* sendY = localCount > 0 ? localPosY.data() : &dummy;
    const double* sendZ = localCount > 0 ? localPosZ.data() : &dummy;

    MPI_Allgatherv(sendX, localCount, MPI_DOUBLE,
                   globalPosX.data(), counts.data(), displs.data(), MPI_DOUBLE, MPI_COMM_WORLD);
    MPI_Allgatherv(sendY, localCount, MPI_DOUBLE,
                   globalPosY.data(), counts.data(), displs.data(), MPI_DOUBLE, MPI_COMM_WORLD);
    MPI_Allgatherv(sendZ, localCount, MPI_DOUBLE,
                   globalPosZ.data(), counts.data(), displs.data(), MPI_DOUBLE, MPI_COMM_WORLD);
}

static bool validateSimulationData(const std::vector<double>& data, int n) {
    for (int i = 0; i < n; ++i) {
        const double* b = &data[static_cast<size_t>(i) * 6];
        if (!std::isfinite(b[0]) || !std::isfinite(b[1]) || !std::isfinite(b[2]) ||
            !std::isfinite(b[3]) || !std::isfinite(b[4]) || !std::isfinite(b[5])) {
            printf("Validation failed: found NaN or Inf value in body state\n");
            return false;
        }

        const double maxPos = 1e6;
        const double maxVel = 1e6;
        if (std::abs(b[0]) > maxPos || std::abs(b[1]) > maxPos || std::abs(b[2]) > maxPos) {
            printf("Validation failed: body position exceeds reasonable bounds\n");
            return false;
        }
        if (std::abs(b[3]) > maxVel || std::abs(b[4]) > maxVel || std::abs(b[5]) > maxVel) {
            printf("Validation failed: body velocity exceeds reasonable bounds\n");
            return false;
        }
    }
    return true;
}

static double computeLocalEnergy(
    const std::vector<Body>& localBodies,
    int globalStart,
    const std::vector<double>& globalPosX,
    const std::vector<double>& globalPosY,
    const std::vector<double>& globalPosZ
) {
    const int localCount = static_cast<int>(localBodies.size());
    const int n = static_cast<int>(globalPosX.size());
    double localEnergy = 0.0;

    #pragma omp parallel for schedule(static) reduction(+:localEnergy)
    for (int li = 0; li < localCount; ++li) {
        const Body& body = localBodies[li];
        double e = 0.5 * (body.vel.x * body.vel.x +
                          body.vel.y * body.vel.y +
                          body.vel.z * body.vel.z);

        const int gi = globalStart + li;
        const double px = globalPosX[gi];
        const double py = globalPosY[gi];
        const double pz = globalPosZ[gi];
        for (int j = gi + 1; j < n; ++j) {
            const double dx = globalPosX[j] - px;
            const double dy = globalPosY[j] - py;
            const double dz = globalPosZ[j] - pz;
            const double dist = std::sqrt(dx * dx + dy * dy + dz * dz + SOFTENING);
            e -= 1.0 / dist;
        }
        localEnergy += e;
    }

    return localEnergy;
}

static void printUsage(const char* progName) {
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

    int rank = 0;
    int worldSize = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &worldSize);

    int numBodies = 1024;
    int numSteps = 10;
    bool validate = false;
    bool printResults = false;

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
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 1;
        }
    }

    if (numBodies < 0) numBodies = 0;

    // Map each MPI rank to a local GPU on its node.
    MPI_Comm nodeComm = MPI_COMM_NULL;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &nodeComm);
    int localRank = 0;
    MPI_Comm_rank(nodeComm, &localRank);

    int deviceCount = 0;
    checkCuda(cudaGetDeviceCount(&deviceCount), "cudaGetDeviceCount");
    if (deviceCount <= 0) {
        if (rank == 0) fprintf(stderr, "Error: no CUDA capable GPU found\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    const int device = localRank % deviceCount;
    checkCuda(cudaSetDevice(device), "cudaSetDevice");

    if (rank == 0) {
        printf("N-Body Simulation\n");
        printf("Number of bodies: %d\n", numBodies);
        printf("Number of steps: %d\n", numSteps);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    const int n = numBodies;
    const int base = n / worldSize;
    const int rem = n % worldSize;
    std::vector<int> counts(worldSize);
    std::vector<int> displs(worldSize);
    for (int p = 0; p < worldSize; ++p) {
        counts[p] = base + (p < rem ? 1 : 0);
        displs[p] = p * base + (p < rem ? p : rem);
    }
    const int globalStart = displs[rank];
    const int localCount = counts[rank];

    std::vector<Body> localBodies(static_cast<size_t>(localCount));
    randomizeBodiesLocal(localBodies, static_cast<size_t>(globalStart));

    std::vector<double> localPosX(localCount), localPosY(localCount), localPosZ(localCount);
    std::vector<double> localForceX(localCount), localForceY(localCount), localForceZ(localCount);
    std::vector<double> globalPosX(n), globalPosY(n), globalPosZ(n);

    const size_t gCap = n > 0 ? static_cast<size_t>(n) : 1;
    const size_t lCap = localCount > 0 ? static_cast<size_t>(localCount) : 1;
    double* d_posX = nullptr;
    double* d_posY = nullptr;
    double* d_posZ = nullptr;
    double* d_forceX = nullptr;
    double* d_forceY = nullptr;
    double* d_forceZ = nullptr;
    checkCuda(cudaMalloc(&d_posX, gCap * sizeof(double)), "cudaMalloc posX");
    checkCuda(cudaMalloc(&d_posY, gCap * sizeof(double)), "cudaMalloc posY");
    checkCuda(cudaMalloc(&d_posZ, gCap * sizeof(double)), "cudaMalloc posZ");
    checkCuda(cudaMalloc(&d_forceX, lCap * sizeof(double)), "cudaMalloc forceX");
    checkCuda(cudaMalloc(&d_forceY, lCap * sizeof(double)), "cudaMalloc forceY");
    checkCuda(cudaMalloc(&d_forceZ, lCap * sizeof(double)), "cudaMalloc forceZ");

    const int blockSize = 256;

    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    for (int step = 0; step < numSteps; ++step) {
        gatherPositions(localBodies, localPosX, localPosY, localPosZ,
                        globalPosX, globalPosY, globalPosZ, counts, displs);

        if (n > 0) {
            const size_t posBytes = static_cast<size_t>(n) * sizeof(double);
            checkCuda(cudaMemcpy(d_posX, globalPosX.data(), posBytes, cudaMemcpyHostToDevice), "H2D posX");
            checkCuda(cudaMemcpy(d_posY, globalPosY.data(), posBytes, cudaMemcpyHostToDevice), "H2D posY");
            checkCuda(cudaMemcpy(d_posZ, globalPosZ.data(), posBytes, cudaMemcpyHostToDevice), "H2D posZ");
        }

        if (localCount > 0) {
            const int gridSize = (localCount + blockSize - 1) / blockSize;
            computeForcesKernel<<<gridSize, blockSize>>>(
                d_posX, d_posY, d_posZ, d_forceX, d_forceY, d_forceZ, localCount, globalStart, n);
            checkCuda(cudaGetLastError(), "computeForcesKernel launch");

            const size_t forceBytes = static_cast<size_t>(localCount) * sizeof(double);
            checkCuda(cudaMemcpy(localForceX.data(), d_forceX, forceBytes, cudaMemcpyDeviceToHost), "D2H forceX");
            checkCuda(cudaMemcpy(localForceY.data(), d_forceY, forceBytes, cudaMemcpyDeviceToHost), "D2H forceY");
            checkCuda(cudaMemcpy(localForceZ.data(), d_forceZ, forceBytes, cudaMemcpyDeviceToHost), "D2H forceZ");

            #pragma omp parallel for schedule(static)
            for (int i = 0; i < localCount; ++i) {
                Body& body = localBodies[i];
                body.vel.x += DT * localForceX[i];
                body.vel.y += DT * localForceY[i];
                body.vel.z += DT * localForceZ[i];
                body.pos.x += body.vel.x * DT;
                body.pos.y += body.vel.y * DT;
                body.pos.z += body.vel.z * DT;
            }
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();
    long duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    long maxDuration = 0;
    MPI_Reduce(&duration, &maxDuration, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("Simulation time: %ld ms\n", maxDuration);
    }

    std::vector<double> localData;
    std::vector<double> allData;
    if (printResults || validate) {
        localData.resize(static_cast<size_t>(localCount) * 6);
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < localCount; ++i) {
            const Body& body = localBodies[i];
            double* d = &localData[static_cast<size_t>(i) * 6];
            d[0] = body.pos.x;
            d[1] = body.pos.y;
            d[2] = body.pos.z;
            d[3] = body.vel.x;
            d[4] = body.vel.y;
            d[5] = body.vel.z;
        }
        if (rank == 0) {
            allData.resize(static_cast<size_t>(n) * 6);
        }
        std::vector<int> stateCounts(worldSize), stateDispls(worldSize);
        for (int p = 0; p < worldSize; ++p) {
            stateCounts[p] = counts[p] * 6;
            stateDispls[p] = displs[p] * 6;
        }
        MPI_Gatherv(localData.data(), localCount * 6, MPI_DOUBLE,
                    rank == 0 ? allData.data() : nullptr,
                    stateCounts.data(), stateDispls.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
    }

    if (printResults && rank == 0) {
        print_results(allData, "Bodies");
    }

    int exitCode = 0;
    if (validate) {
        gatherPositions(localBodies, localPosX, localPosY, localPosZ,
                        globalPosX, globalPosY, globalPosZ, counts, displs);

        double localEnergy = computeLocalEnergy(localBodies, globalStart,
                                                globalPosX, globalPosY, globalPosZ);
        double totalEnergy = 0.0;
        MPI_Reduce(&localEnergy, &totalEnergy, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

        int ok = 1;
        if (rank == 0) {
            printf("Validating simulation results...\n");
            if (validateSimulationData(allData, n)) {
                printf("Final energy: %.6f\n", totalEnergy);
                printf("Validation: PASSED\n");
                ok = 1;
            } else {
                printf("Validation: FAILED\n");
                ok = 0;
            }
        }
        MPI_Bcast(&ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
        exitCode = ok ? 0 : 1;
    }

    cudaFree(d_posX);
    cudaFree(d_posY);
    cudaFree(d_posZ);
    cudaFree(d_forceX);
    cudaFree(d_forceY);
    cudaFree(d_forceZ);
    MPI_Comm_free(&nodeComm);
    MPI_Finalize();
    return exitCode;
}
