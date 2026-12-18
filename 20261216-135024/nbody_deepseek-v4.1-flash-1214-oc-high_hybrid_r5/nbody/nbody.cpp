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

constexpr int TILE = 256;
constexpr int THREADS = 256;
constexpr int WARPS_PER_BLOCK = THREADS / 32;

template <int B>
__global__ void __launch_bounds__(THREADS) nbodyKernel(
    const double* __restrict__ px,
    const double* __restrict__ py,
    const double* __restrict__ pz,
    double* __restrict__ vx,
    double* __restrict__ vy,
    double* __restrict__ vz,
    double* __restrict__ nx,
    double* __restrict__ ny,
    double* __restrict__ nz,
    int count,
    int globalOffset,
    int n,
    double dt,
    double softening) {
    __shared__ double sx[TILE];
    __shared__ double sy[TILE];
    __shared__ double sz[TILE];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int blockBase = blockIdx.x * WARPS_PER_BLOCK * B;
    if (blockBase >= count) {
        return;
    }

    int idx[B];
    bool active[B];
    double xi[B], yi[B], zi[B];
    double Fx[B], Fy[B], Fz[B];

    for (int b = 0; b < B; ++b) {
        idx[b] = blockBase + warp * B + b;
        active[b] = idx[b] < count;
        if (active[b]) {
            const int gi = globalOffset + idx[b];
            xi[b] = px[gi];
            yi[b] = py[gi];
            zi[b] = pz[gi];
        } else {
            xi[b] = 0.0;
            yi[b] = 0.0;
            zi[b] = 0.0;
        }
        Fx[b] = 0.0;
        Fy[b] = 0.0;
        Fz[b] = 0.0;
    }

    for (int base = 0; base < n; base += TILE) {
        __syncthreads();
        const int tilesz = (n - base < TILE) ? (n - base) : TILE;
        for (int t = tid; t < tilesz; t += THREADS) {
            const int j = base + t;
            sx[t] = px[j];
            sy[t] = py[j];
            sz[t] = pz[j];
        }
        __syncthreads();

        for (int t = lane; t < tilesz; t += 32) {
            const double jx = sx[t];
            const double jy = sy[t];
            const double jz = sz[t];
            for (int b = 0; b < B; ++b) {
                if (active[b]) {
                    const double dx = jx - xi[b];
                    const double dy = jy - yi[b];
                    const double dz = jz - zi[b];
                    const double distSqr = dx * dx + dy * dy + dz * dz + softening;
                    const double invDist = 1.0 / sqrt(distSqr);
                    const double invDist3 = invDist * invDist * invDist;
                    Fx[b] += dx * invDist3;
                    Fy[b] += dy * invDist3;
                    Fz[b] += dz * invDist3;
                }
            }
        }
    }

    for (int b = 0; b < B; ++b) {
        if (!active[b]) {
            continue;
        }
        double fx = Fx[b];
        double fy = Fy[b];
        double fz = Fz[b];
        for (int offset = 16; offset > 0; offset >>= 1) {
            fx += __shfl_down_sync(0xffffffffu, fx, offset);
            fy += __shfl_down_sync(0xffffffffu, fy, offset);
            fz += __shfl_down_sync(0xffffffffu, fz, offset);
        }
        if (lane == 0) {
            const int li = idx[b];
            const double nvx = vx[li] + dt * fx;
            const double nvy = vy[li] + dt * fy;
            const double nvz = vz[li] + dt * fz;
            vx[li] = nvx;
            vy[li] = nvy;
            vz[li] = nvz;
            nx[li] = xi[b] + nvx * dt;
            ny[li] = yi[b] + nvy * dt;
            nz[li] = zi[b] + nvz * dt;
        }
    }
}

struct GpuContext {
    int device = 0;
    int count = 0;
    int offset = 0;
    double* px = nullptr;
    double* py = nullptr;
    double* pz = nullptr;
    double* vx = nullptr;
    double* vy = nullptr;
    double* vz = nullptr;
    double* nx = nullptr;
    double* ny = nullptr;
    double* nz = nullptr;
};

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank = 0;
    int worldSize = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &worldSize);

    int hostThreads = omp_get_max_threads();
    if (hostThreads > 8) {
        hostThreads = 8;
    }
    if (hostThreads < 1) {
        hostThreads = 1;
    }
    omp_set_num_threads(hostThreads);

    int numBodies = 1024;
    int numSteps = 10;
    bool validate = false;
    bool printResults = false;
    bool badOption = false;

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
            if (rank == 0) {
                printf("Usage: %s [options]\n", argv[0]);
                printf("Options:\n");
                printf("  -n <num>     Number of bodies (default: 1024)\n");
                printf("  -s <num>     Number of simulation steps (default: 10)\n");
                printf("  -v           Enable validation (checks energy conservation)\n");
                printf("  -r           Print results for external validation\n");
                printf("  -h           Show this help message\n");
            }
            MPI_Finalize();
            return 0;
        } else {
            if (rank == 0) {
                printf("Unknown option: %s\n", argv[i]);
                printf("Usage: %s [options]\n", argv[0]);
                printf("Options:\n");
                printf("  -n <num>     Number of bodies (default: 1024)\n");
                printf("  -s <num>     Number of simulation steps (default: 10)\n");
                printf("  -v           Enable validation (checks energy conservation)\n");
                printf("  -r           Print results for external validation\n");
                printf("  -h           Show this help message\n");
            }
            badOption = true;
        }
    }
    if (badOption) {
        MPI_Finalize();
        return 1;
    }
    if (numBodies < 0) {
        numBodies = 0;
    }
    if (numSteps < 0) {
        numSteps = 0;
    }

    if (rank == 0) {
        printf("N-Body Simulation\n");
        printf("Number of bodies: %d\n", numBodies);
        printf("Number of steps: %d\n", numSteps);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    const size_t n = static_cast<size_t>(numBodies);
    const int start = static_cast<int>((static_cast<long long>(n) * rank) / worldSize);
    const int end = static_cast<int>((static_cast<long long>(n) * (rank + 1)) / worldSize);
    const int localCount = end - start;

    std::vector<Body> bodies(n);
    randomizeBodies(bodies);

    std::vector<double> allX(n), allY(n), allZ(n);
    std::vector<double> localVelX(localCount), localVelY(localCount), localVelZ(localCount);

    #pragma omp parallel for schedule(static)
    for (long long i = 0; i < static_cast<long long>(n); ++i) {
        allX[i] = bodies[i].pos.x;
        allY[i] = bodies[i].pos.y;
        allZ[i] = bodies[i].pos.z;
    }
    #pragma omp parallel for schedule(static)
    for (long long i = 0; i < static_cast<long long>(localCount); ++i) {
        const Body& b = bodies[start + i];
        localVelX[i] = b.vel.x;
        localVelY[i] = b.vel.y;
        localVelZ[i] = b.vel.z;
    }

    int nodeRank = 0;
    int nodeSize = 1;
    MPI_Comm nodeComm = MPI_COMM_WORLD;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &nodeComm);
    MPI_Comm_rank(nodeComm, &nodeRank);
    MPI_Comm_size(nodeComm, &nodeSize);

    int deviceCount = 0;
    cudaError_t cudaErr = cudaGetDeviceCount(&deviceCount);
    if (cudaErr != cudaSuccess || deviceCount <= 0) {
        if (rank == 0) {
            printf("CUDA device unavailable: %s\n", cudaGetErrorString(cudaErr));
        }
        MPI_Comm_free(&nodeComm);
        MPI_Finalize();
        return 1;
    }

    std::vector<int> gpuIds;
    if (nodeSize <= deviceCount) {
        const int base = deviceCount / nodeSize;
        const int rem = deviceCount % nodeSize;
        const int myCount = base + (nodeRank < rem ? 1 : 0);
        const int myStart = nodeRank * base + (nodeRank < rem ? nodeRank : rem);
        for (int g = 0; g < myCount; ++g) {
            gpuIds.push_back(myStart + g);
        }
    } else {
        gpuIds.push_back(nodeRank % deviceCount);
    }
    const int numGpus = static_cast<int>(gpuIds.size());

    std::vector<GpuContext> ctxs(numGpus);
    for (int g = 0; g < numGpus; ++g) {
        GpuContext& ctx = ctxs[g];
        ctx.device = gpuIds[g];
        ctx.offset = (localCount * g) / numGpus;
        const int chunkEnd = (localCount * (g + 1)) / numGpus;
        ctx.count = chunkEnd - ctx.offset;
        cudaSetDevice(ctx.device);
        if (n > 0) {
            cudaMalloc(&ctx.px, n * sizeof(double));
            cudaMalloc(&ctx.py, n * sizeof(double));
            cudaMalloc(&ctx.pz, n * sizeof(double));
            cudaMemcpy(ctx.px, allX.data(), n * sizeof(double), cudaMemcpyHostToDevice);
            cudaMemcpy(ctx.py, allY.data(), n * sizeof(double), cudaMemcpyHostToDevice);
            cudaMemcpy(ctx.pz, allZ.data(), n * sizeof(double), cudaMemcpyHostToDevice);
        }
        if (ctx.count > 0) {
            const size_t bytes = static_cast<size_t>(ctx.count) * sizeof(double);
            cudaMalloc(&ctx.vx, bytes);
            cudaMalloc(&ctx.vy, bytes);
            cudaMalloc(&ctx.vz, bytes);
            cudaMalloc(&ctx.nx, bytes);
            cudaMalloc(&ctx.ny, bytes);
            cudaMalloc(&ctx.nz, bytes);
            cudaMemcpy(ctx.vx, localVelX.data() + ctx.offset, bytes, cudaMemcpyHostToDevice);
            cudaMemcpy(ctx.vy, localVelY.data() + ctx.offset, bytes, cudaMemcpyHostToDevice);
            cudaMemcpy(ctx.vz, localVelZ.data() + ctx.offset, bytes, cudaMemcpyHostToDevice);
        }
    }

    std::vector<double> newX(localCount), newY(localCount), newZ(localCount);
    std::vector<double> sendBuf(static_cast<size_t>(localCount) * 3);
    std::vector<double> recvBuf(n * 3);
    std::vector<int> recvCounts(worldSize), displs(worldSize);
    for (int r = 0; r < worldSize; ++r) {
        const int rs = static_cast<int>((static_cast<long long>(n) * r) / worldSize);
        const int re = static_cast<int>((static_cast<long long>(n) * (r + 1)) / worldSize);
        recvCounts[r] = (re - rs) * 3;
        displs[r] = rs * 3;
    }

    MPI_Barrier(MPI_COMM_WORLD);
    auto startTime = std::chrono::high_resolution_clock::now();

    for (int step = 0; step < numSteps; ++step) {
        #pragma omp parallel for num_threads(numGpus) schedule(static, 1)
        for (int g = 0; g < numGpus; ++g) {
            GpuContext& ctx = ctxs[g];
            if (ctx.count <= 0 || n == 0) {
                continue;
            }
            cudaSetDevice(ctx.device);
            const int bodiesPerBlockBase = WARPS_PER_BLOCK;
            int blocks = 0;
            if (ctx.count >= 2048) {
                const int bodiesPerBlock = bodiesPerBlockBase * 2;
                blocks = (ctx.count + bodiesPerBlock - 1) / bodiesPerBlock;
                nbodyKernel<2><<<blocks, THREADS>>>(
                    ctx.px, ctx.py, ctx.pz, ctx.vx, ctx.vy, ctx.vz, ctx.nx, ctx.ny, ctx.nz,
                    ctx.count, start + ctx.offset, numBodies, DT, SOFTENING);
            } else {
                const int bodiesPerBlock = bodiesPerBlockBase;
                blocks = (ctx.count + bodiesPerBlock - 1) / bodiesPerBlock;
                nbodyKernel<1><<<blocks, THREADS>>>(
                    ctx.px, ctx.py, ctx.pz, ctx.vx, ctx.vy, ctx.vz, ctx.nx, ctx.ny, ctx.nz,
                    ctx.count, start + ctx.offset, numBodies, DT, SOFTENING);
            }
            const size_t bytes = static_cast<size_t>(ctx.count) * sizeof(double);
            cudaMemcpy(newX.data() + ctx.offset, ctx.nx, bytes, cudaMemcpyDeviceToHost);
            cudaMemcpy(newY.data() + ctx.offset, ctx.ny, bytes, cudaMemcpyDeviceToHost);
            cudaMemcpy(newZ.data() + ctx.offset, ctx.nz, bytes, cudaMemcpyDeviceToHost);
        }

        #pragma omp parallel for schedule(static)
        for (long long i = 0; i < static_cast<long long>(localCount); ++i) {
            sendBuf[i * 3 + 0] = newX[i];
            sendBuf[i * 3 + 1] = newY[i];
            sendBuf[i * 3 + 2] = newZ[i];
        }

        if (worldSize > 1) {
            MPI_Allgatherv(sendBuf.data(), localCount * 3, MPI_DOUBLE,
                           recvBuf.data(), recvCounts.data(), displs.data(), MPI_DOUBLE,
                           MPI_COMM_WORLD);
        } else if (localCount > 0) {
            std::memcpy(recvBuf.data(), sendBuf.data(), static_cast<size_t>(localCount) * 3 * sizeof(double));
        }

        #pragma omp parallel for schedule(static)
        for (long long i = 0; i < static_cast<long long>(n); ++i) {
            allX[i] = recvBuf[i * 3 + 0];
            allY[i] = recvBuf[i * 3 + 1];
            allZ[i] = recvBuf[i * 3 + 2];
        }

        if (step + 1 < numSteps && n > 0) {
            #pragma omp parallel for num_threads(numGpus) schedule(static, 1)
            for (int g = 0; g < numGpus; ++g) {
                GpuContext& ctx = ctxs[g];
                cudaSetDevice(ctx.device);
                cudaMemcpy(ctx.px, allX.data(), n * sizeof(double), cudaMemcpyHostToDevice);
                cudaMemcpy(ctx.py, allY.data(), n * sizeof(double), cudaMemcpyHostToDevice);
                cudaMemcpy(ctx.pz, allZ.data(), n * sizeof(double), cudaMemcpyHostToDevice);
            }
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    auto endTime = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(endTime - startTime);
    long localDurationMs = duration.count();
    long maxDurationMs = 0;
    MPI_Reduce(&localDurationMs, &maxDurationMs, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

    #pragma omp parallel for num_threads(numGpus) schedule(static, 1)
    for (int g = 0; g < numGpus; ++g) {
        GpuContext& ctx = ctxs[g];
        if (ctx.count <= 0) {
            continue;
        }
        cudaSetDevice(ctx.device);
        const size_t bytes = static_cast<size_t>(ctx.count) * sizeof(double);
        cudaMemcpy(localVelX.data() + ctx.offset, ctx.vx, bytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(localVelY.data() + ctx.offset, ctx.vy, bytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(localVelZ.data() + ctx.offset, ctx.vz, bytes, cudaMemcpyDeviceToHost);
    }

    std::vector<double> globalVelX(n), globalVelY(n), globalVelZ(n);
    if (worldSize > 1) {
        std::vector<int> vcounts(worldSize), vdispls(worldSize);
        for (int r = 0; r < worldSize; ++r) {
            const int rs = static_cast<int>((static_cast<long long>(n) * r) / worldSize);
            const int re = static_cast<int>((static_cast<long long>(n) * (r + 1)) / worldSize);
            vcounts[r] = re - rs;
            vdispls[r] = rs;
        }
        MPI_Gatherv(localVelX.data(), localCount, MPI_DOUBLE,
                    globalVelX.data(), vcounts.data(), vdispls.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Gatherv(localVelY.data(), localCount, MPI_DOUBLE,
                    globalVelY.data(), vcounts.data(), vdispls.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Gatherv(localVelZ.data(), localCount, MPI_DOUBLE,
                    globalVelZ.data(), vcounts.data(), vdispls.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
    } else {
        globalVelX = localVelX;
        globalVelY = localVelY;
        globalVelZ = localVelZ;
    }

    for (int g = 0; g < numGpus; ++g) {
        GpuContext& ctx = ctxs[g];
        cudaSetDevice(ctx.device);
        if (ctx.px) cudaFree(ctx.px);
        if (ctx.py) cudaFree(ctx.py);
        if (ctx.pz) cudaFree(ctx.pz);
        if (ctx.vx) cudaFree(ctx.vx);
        if (ctx.vy) cudaFree(ctx.vy);
        if (ctx.vz) cudaFree(ctx.vz);
        if (ctx.nx) cudaFree(ctx.nx);
        if (ctx.ny) cudaFree(ctx.ny);
        if (ctx.nz) cudaFree(ctx.nz);
    }
    MPI_Comm_free(&nodeComm);

    if (rank == 0) {
        std::vector<Body> finalBodies(n);
        #pragma omp parallel for schedule(static)
        for (long long i = 0; i < static_cast<long long>(n); ++i) {
            finalBodies[i].pos.x = allX[i];
            finalBodies[i].pos.y = allY[i];
            finalBodies[i].pos.z = allZ[i];
            finalBodies[i].vel.x = globalVelX[i];
            finalBodies[i].vel.y = globalVelY[i];
            finalBodies[i].vel.z = globalVelZ[i];
        }

        printf("Simulation time: %ld ms\n", maxDurationMs);

        if (printResults) {
            std::vector<double> bodyData;
            bodyData.reserve(n * 6);
            for (const auto& body : finalBodies) {
                bodyData.push_back(body.pos.x);
                bodyData.push_back(body.pos.y);
                bodyData.push_back(body.pos.z);
                bodyData.push_back(body.vel.x);
                bodyData.push_back(body.vel.y);
                bodyData.push_back(body.vel.z);
            }
            print_results(bodyData, "Bodies");
        }

        if (validate) {
            printf("Validating simulation results...\n");
            bool ok = true;
            for (const auto& body : finalBodies) {
                if (!std::isfinite(body.pos.x) || !std::isfinite(body.pos.y) || !std::isfinite(body.pos.z) ||
                    !std::isfinite(body.vel.x) || !std::isfinite(body.vel.y) || !std::isfinite(body.vel.z)) {
                    printf("Validation failed: found NaN or Inf value in body state\n");
                    ok = false;
                    break;
                }
                const double maxPos = 1e6;
                const double maxVel = 1e6;
                if (std::abs(body.pos.x) > maxPos || std::abs(body.pos.y) > maxPos || std::abs(body.pos.z) > maxPos) {
                    printf("Validation failed: body position exceeds reasonable bounds\n");
                    ok = false;
                    break;
                }
                if (std::abs(body.vel.x) > maxVel || std::abs(body.vel.y) > maxVel || std::abs(body.vel.z) > maxVel) {
                    printf("Validation failed: body velocity exceeds reasonable bounds\n");
                    ok = false;
                    break;
                }
            }
            if (ok) {
                double kinetic = 0.0;
                #pragma omp parallel for reduction(+:kinetic) schedule(static)
                for (long long i = 0; i < static_cast<long long>(n); ++i) {
                    const Body& body = finalBodies[i];
                    kinetic += 0.5 * (body.vel.x * body.vel.x +
                                      body.vel.y * body.vel.y +
                                      body.vel.z * body.vel.z);
                }
                double potential = 0.0;
                #pragma omp parallel for reduction(+:potential) schedule(static)
                for (long long i = 0; i < static_cast<long long>(n); ++i) {
                    double localPotential = 0.0;
                    const Body& bi = finalBodies[i];
                    for (long long j = i + 1; j < static_cast<long long>(n); ++j) {
                        const Body& bj = finalBodies[j];
                        const double dx = bj.pos.x - bi.pos.x;
                        const double dy = bj.pos.y - bi.pos.y;
                        const double dz = bj.pos.z - bi.pos.z;
                        const double dist = std::sqrt(dx * dx + dy * dy + dz * dz + SOFTENING);
                        localPotential -= 1.0 / dist;
                    }
                    potential += localPotential;
                }
                const double finalEnergy = kinetic + potential;
                printf("Final energy: %.6f\n", finalEnergy);
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
                MPI_Finalize();
                return 1;
            }
        }
    }

    MPI_Finalize();
    return 0;
}
