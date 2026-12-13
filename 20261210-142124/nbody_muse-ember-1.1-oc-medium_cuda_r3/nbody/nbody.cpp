#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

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

// ---------------------------------------------------------------------------
// CUDA kernel: one fused step (forces + integration).
//
// Semantics match the original CPU code exactly in double precision:
//   * forces for body i use positions from the start of the step, summed
//     over j in increasing order (tiles are visited sequentially, and
//     within a tile j increases), with the same SOFTENING / sqrt formula;
//   * vel[i] += DT * F[i], then pos[i] += vel[i] * DT.
// Race freedom: forces read only posIn while the new positions are written
// to the distinct ping-pong buffer posOut; each thread owns its bodies'
// vel/posOut entries exclusively.  Velocities therefore behave exactly as
// in computeForces()+integrateBodies() on the CPU.
//
// Data layout is structure-of-arrays (separate x/y/z planes) so both the
// per-thread loads and the tile loads into shared memory are fully
// coalesced.  Positions are staged through shared memory in BLOCK-sized
// tiles: each tile is loaded once per block and reused by every thread in
// the block (broadcast from shared memory), instead of every thread
// streaming all N positions from global memory.  ITEMS bodies per thread
// (strided by BLOCK, keeping accesses coalesced) reuse each shared tile
// ITEMS times, raising arithmetic intensity for large N.
// ---------------------------------------------------------------------------

constexpr int NBODY_BLOCK = 512;

template <int ITEMS>
__global__ void __launch_bounds__(NBODY_BLOCK)
nbodyStepKernel(const double* __restrict__ posInX, const double* __restrict__ posInY,
                const double* __restrict__ posInZ,
                double* __restrict__ posOutX, double* __restrict__ posOutY,
                double* __restrict__ posOutZ,
                double* __restrict__ velX, double* __restrict__ velY,
                double* __restrict__ velZ, int n) {
    __shared__ double tileX[NBODY_BLOCK];
    __shared__ double tileY[NBODY_BLOCK];
    __shared__ double tileZ[NBODY_BLOCK];

    const int tid = threadIdx.x;
    const int base = blockIdx.x * (NBODY_BLOCK * ITEMS) + tid;

    double px[ITEMS], py[ITEMS], pz[ITEMS];
    double vx[ITEMS], vy[ITEMS], vz[ITEMS];
    double fx[ITEMS], fy[ITEMS], fz[ITEMS];
    bool active[ITEMS];

#pragma unroll
    for (int k = 0; k < ITEMS; ++k) {
        const int i = base + k * NBODY_BLOCK;
        active[k] = (i < n);
        if (active[k]) {
            px[k] = posInX[i];
            py[k] = posInY[i];
            pz[k] = posInZ[i];
            vx[k] = velX[i];
            vy[k] = velY[i];
            vz[k] = velZ[i];
        }
        fx[k] = 0.0;
        fy[k] = 0.0;
        fz[k] = 0.0;
    }

    for (int tileStart = 0; tileStart < n; tileStart += NBODY_BLOCK) {
        const int j = tileStart + tid;
        if (j < n) {
            tileX[tid] = posInX[j];
            tileY[tid] = posInY[j];
            tileZ[tid] = posInZ[j];
        }
        __syncthreads();

        const int tileSize = min(NBODY_BLOCK, n - tileStart);
#pragma unroll 4
        for (int t = 0; t < tileSize; ++t) {
            const double tx = tileX[t];
            const double ty = tileY[t];
            const double tz = tileZ[t];
#pragma unroll
            for (int k = 0; k < ITEMS; ++k) {
                if (!active[k]) continue;
                const double dx = tx - px[k];
                const double dy = ty - py[k];
                const double dz = tz - pz[k];
                const double distSqr = dx * dx + dy * dy + dz * dz + SOFTENING;
                const double invDist = 1.0 / sqrt(distSqr);
                const double invDist3 = invDist * invDist * invDist;
                fx[k] += dx * invDist3;
                fy[k] += dy * invDist3;
                fz[k] += dz * invDist3;
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int k = 0; k < ITEMS; ++k) {
        if (!active[k]) continue;
        const int i = base + k * NBODY_BLOCK;
        vx[k] += DT * fx[k];
        vy[k] += DT * fy[k];
        vz[k] += DT * fz[k];
        velX[i] = vx[k];
        velY[i] = vy[k];
        velZ[i] = vz[k];
        posOutX[i] = px[k] + vx[k] * DT;
        posOutY[i] = py[k] + vy[k] * DT;
        posOutZ[i] = pz[k] + vz[k] * DT;
    }
}

// Small-N path: one thread block per body.  With one thread per body a
// small N would launch only a handful of blocks and leave most SMs idle;
// here all BLOCK threads of a block cooperate on one body's force (each
// accumulating a strided subset of j), followed by a block reduction.
// Same ping-pong / race-freedom argument as above.
constexpr int NBODY_SMALL_BLOCK = 256;

__global__ void __launch_bounds__(NBODY_SMALL_BLOCK)
nbodyStepBlockPerBodyKernel(const double* __restrict__ posInX,
                            const double* __restrict__ posInY,
                            const double* __restrict__ posInZ,
                            double* __restrict__ posOutX,
                            double* __restrict__ posOutY,
                            double* __restrict__ posOutZ,
                            double* __restrict__ velX,
                            double* __restrict__ velY,
                            double* __restrict__ velZ, int n) {
    const int i = blockIdx.x;
    const int tid = threadIdx.x;
    if (i >= n) return;
    const double px = posInX[i];
    const double py = posInY[i];
    const double pz = posInZ[i];

    double fx = 0.0, fy = 0.0, fz = 0.0;
    for (int j = tid; j < n; j += NBODY_SMALL_BLOCK) {
        const double dx = posInX[j] - px;
        const double dy = posInY[j] - py;
        const double dz = posInZ[j] - pz;
        const double distSqr = dx * dx + dy * dy + dz * dz + SOFTENING;
        const double invDist = 1.0 / sqrt(distSqr);
        const double invDist3 = invDist * invDist * invDist;
        fx += dx * invDist3;
        fy += dy * invDist3;
        fz += dz * invDist3;
    }

    // Block reduction (tree) of the three partial sums.
    __shared__ double shX[NBODY_SMALL_BLOCK];
    __shared__ double shY[NBODY_SMALL_BLOCK];
    __shared__ double shZ[NBODY_SMALL_BLOCK];
    shX[tid] = fx;
    shY[tid] = fy;
    shZ[tid] = fz;
    __syncthreads();
    for (int s = NBODY_SMALL_BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shX[tid] += shX[tid + s];
            shY[tid] += shY[tid + s];
            shZ[tid] += shZ[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        const double nvx = velX[i] + DT * shX[0];
        const double nvy = velY[i] + DT * shY[0];
        const double nvz = velZ[i] + DT * shZ[0];
        velX[i] = nvx;
        velY[i] = nvy;
        velZ[i] = nvz;
        posOutX[i] = px + nvx * DT;
        posOutY[i] = py + nvy * DT;
        posOutZ[i] = pz + nvz * DT;
    }
}

__global__ void warmupKernel() {}

#define CUDA_CHECK(expr)                                                          \
    do {                                                                          \
        cudaError_t err_ = (expr);                                                \
        if (err_ != cudaSuccess) {                                                \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                         cudaGetErrorString(err_));                              \
            std::exit(1);                                                         \
        }                                                                         \
    } while (0)

double computeTotalEnergy(const std::vector<Body>& bodies) {
    double energy = 0.0;
    const size_t n = bodies.size();

    // Kinetic energy (assuming unit mass)
    for (const auto& body : bodies) {
        energy += 0.5 * (body.vel.x * body.vel.x +
                        body.vel.y * body.vel.y +
                        body.vel.z * body.vel.z);
    }

    // Potential energy (assuming unit mass for all bodies)
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = i + 1; j < n; ++j) {
            const double dx = bodies[j].pos.x - bodies[i].pos.x;
            const double dy = bodies[j].pos.y - bodies[i].pos.y;
            const double dz = bodies[j].pos.z - bodies[i].pos.z;
            const double dist = std::sqrt(dx * dx + dy * dy + dz * dz + SOFTENING);
            energy -= 1.0 / dist;
        }
    }

    return energy;
}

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

int main(int argc, char** argv) {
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
            printUsage(argv[0]);
            return 0;
        } else {
            printf("Unknown option: %s\n", argv[i]);
            printUsage(argv[0]);
            return 1;
        }
    }

    printf("N-Body Simulation\n");
    printf("Number of bodies: %d\n", numBodies);
    printf("Number of steps: %d\n", numSteps);
    printf("Validation: %s\n", validate ? "enabled" : "disabled");

    // Initialize bodies
    std::vector<Body> bodies(numBodies > 0 ? numBodies : 0);
    randomizeBodies(bodies);

    if (numBodies > 0 && numSteps > 0) {
        CUDA_CHECK(cudaSetDevice(0));

        const size_t n = static_cast<size_t>(numBodies);
        const size_t bytes = n * sizeof(double);

        // Host structure-of-arrays staging buffers.
        std::vector<double> hPos(3 * n), hVel(3 * n);
        for (size_t i = 0; i < n; ++i) {
            hPos[i] = bodies[i].pos.x;
            hPos[n + i] = bodies[i].pos.y;
            hPos[2 * n + i] = bodies[i].pos.z;
            hVel[i] = bodies[i].vel.x;
            hVel[n + i] = bodies[i].vel.y;
            hVel[2 * n + i] = bodies[i].vel.z;
        }

        // Two ping-pong position buffers (3 planes each) + velocity buffer.
        double* dPos[2] = {nullptr, nullptr};
        double* dVel = nullptr;
        CUDA_CHECK(cudaMalloc(&dPos[0], 3 * bytes));
        CUDA_CHECK(cudaMalloc(&dPos[1], 3 * bytes));
        CUDA_CHECK(cudaMalloc(&dVel, 3 * bytes));
        CUDA_CHECK(cudaMemcpy(dPos[0], hPos.data(), 3 * bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dVel, hVel.data(), 3 * bytes, cudaMemcpyHostToDevice));

        // Warm up the CUDA context / module load so it is not charged to
        // the timed simulation loop.
        warmupKernel<<<1, 1>>>();
        CUDA_CHECK(cudaDeviceSynchronize());

        // Kernel selection by problem size (tuned on RTX 3090):
        //  * N <= 262144: one block per body.  This maximizes occupancy
        //    (one thread per body would launch far too few threads to
        //    hide FP64 sqrt/div latency), and the repeated position
        //    streams are served by L1/L2 cache.  Measured fastest at
        //    every size tested up to 200k bodies.
        //  * larger N: shared-memory tiled kernel with 4 bodies per
        //    thread, so each position tile is loaded from global memory
        //    once per block instead of once per body.
        const bool smallN = numBodies <= 262144;
        int items = 4;
        const int blocks = (numBodies + NBODY_BLOCK * items - 1) / (NBODY_BLOCK * items);

        int cur = 0;  // buffer holding positions at the start of the step

        auto launchStep = [&](int inBuf) {
            double* in = dPos[inBuf];
            double* out = dPos[1 - inBuf];
            if (smallN) {
                nbodyStepBlockPerBodyKernel<<<numBodies, NBODY_SMALL_BLOCK>>>(
                    in, in + n, in + 2 * n, out, out + n, out + 2 * n,
                    dVel, dVel + n, dVel + 2 * n, numBodies);
                return;
            }
            switch (items) {
                case 4:
                    nbodyStepKernel<4><<<blocks, NBODY_BLOCK>>>(
                        in, in + n, in + 2 * n, out, out + n, out + 2 * n,
                        dVel, dVel + n, dVel + 2 * n, numBodies);
                    break;
                case 2:
                    nbodyStepKernel<2><<<blocks, NBODY_BLOCK>>>(
                        in, in + n, in + 2 * n, out, out + n, out + 2 * n,
                        dVel, dVel + n, dVel + 2 * n, numBodies);
                    break;
                default:
                    nbodyStepKernel<1><<<blocks, NBODY_BLOCK>>>(
                        in, in + n, in + 2 * n, out, out + n, out + 2 * n,
                        dVel, dVel + n, dVel + 2 * n, numBodies);
                    break;
            }
        };

        // Run simulation (timed, as in the original code; synchronize so
        // the reported time covers completion of all steps).
        auto start = std::chrono::high_resolution_clock::now();
        for (int step = 0; step < numSteps; ++step) {
            launchStep(cur);
            cur = 1 - cur;
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
        printf("Simulation time: %ld ms\n", duration.count());

        // Copy final state back to the host bodies.
        CUDA_CHECK(cudaMemcpy(hPos.data(), dPos[cur], 3 * bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hVel.data(), dVel, 3 * bytes, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < n; ++i) {
            bodies[i].pos.x = hPos[i];
            bodies[i].pos.y = hPos[n + i];
            bodies[i].pos.z = hPos[2 * n + i];
            bodies[i].vel.x = hVel[i];
            bodies[i].vel.y = hVel[n + i];
            bodies[i].vel.z = hVel[2 * n + i];
        }

        CUDA_CHECK(cudaFree(dPos[0]));
        CUDA_CHECK(cudaFree(dPos[1]));
        CUDA_CHECK(cudaFree(dVel));
    } else {
        auto start = std::chrono::high_resolution_clock::now();
        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
        printf("Simulation time: %ld ms\n", (numBodies > 0 || numSteps > 0) ? duration.count() : 0L);
        if (numSteps == 0 && numBodies > 0) {
            // Nothing to simulate; state is the initial state.
        }
    }

    // Print results for external validation
    if (printResults) {
        // Serialize body positions and velocities for hashing
        std::vector<double> bodyData;
        bodyData.reserve(static_cast<size_t>(numBodies > 0 ? numBodies : 0) * 6);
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
            double finalEnergy = computeTotalEnergy(bodies);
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
