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

// One body per thread. Positions are ping-ponged between in/out buffers so
// no thread observes another body's already-updated position within a step
// (matching the serial semantics). Velocities are updated in place because
// they are never read by the force computation. Tiles of positions are
// staged through shared memory so each tile is loaded from global memory
// once per block instead of once per thread.
__global__ void __launch_bounds__(256)
stepKernel(const double* __restrict__ pxIn, const double* __restrict__ pyIn,
           const double* __restrict__ pzIn,
           double* __restrict__ pxOut, double* __restrict__ pyOut,
           double* __restrict__ pzOut,
           double* __restrict__ vx, double* __restrict__ vy,
           double* __restrict__ vz, const int n,
           const double dt, const double softening) {
    __shared__ double shX[256];
    __shared__ double shY[256];
    __shared__ double shZ[256];

    const int tid = threadIdx.x;
    const int i = blockIdx.x * blockDim.x + tid;
    const bool active = i < n;

    double xi = 0.0, yi = 0.0, zi = 0.0;
    if (active) {
        xi = pxIn[i];
        yi = pyIn[i];
        zi = pzIn[i];
    }

    double Fx = 0.0, Fy = 0.0, Fz = 0.0;

    for (int tileStart = 0; tileStart < n; tileStart += 256) {
        const int jIdx = tileStart + tid;
        if (jIdx < n) {
            shX[tid] = pxIn[jIdx];
            shY[tid] = pyIn[jIdx];
            shZ[tid] = pzIn[jIdx];
        }
        __syncthreads();

        const int tileEnd = min(tileStart + 256, n);
        if (active) {
            for (int j = tileStart; j < tileEnd; ++j) {
                const int s = j - tileStart;
                const double dx = shX[s] - xi;
                const double dy = shY[s] - yi;
                const double dz = shZ[s] - zi;
                const double distSqr = dx * dx + dy * dy + dz * dz + softening;
                const double invDist = rsqrt(distSqr);
                const double invDist3 = invDist * invDist * invDist;
                Fx += dx * invDist3;
                Fy += dy * invDist3;
                Fz += dz * invDist3;
            }
        }
        __syncthreads();
    }

    if (active) {
        const double nvx = vx[i] + dt * Fx;
        const double nvy = vy[i] + dt * Fy;
        const double nvz = vz[i] + dt * Fz;
        vx[i] = nvx;
        vy[i] = nvy;
        vz[i] = nvz;
        pxOut[i] = xi + nvx * dt;
        pyOut[i] = yi + nvy * dt;
        pzOut[i] = zi + nvz * dt;
    }
}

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

    // Initialize bodies on host (identical seeding to serial code)
    std::vector<Body> bodies(numBodies > 0 ? numBodies : 0);
    randomizeBodies(bodies);

    const int n = numBodies;
    if (n > 0 && numSteps > 0) {
        // Single device allocation: [px, py, pz, vx, vy, vz, px2, py2, pz2]
        const size_t nn = static_cast<size_t>(n);
        double* dbuf = nullptr;
        if (cudaMalloc(&dbuf, 9 * nn * sizeof(double)) != cudaSuccess) {
            printf("CUDA allocation failed\n");
            return 1;
        }
        double* px = dbuf;
        double* py = px + nn;
        double* pz = py + nn;
        double* vx = pz + nn;
        double* vy = vx + nn;
        double* vz = vy + nn;
        double* px2 = vz + nn;
        double* py2 = px2 + nn;
        double* pz2 = py2 + nn;

        // Warm up (loads kernel module) before the timed region; buffers
        // are overwritten with real data below.
        stepKernel<<<1, 256>>>(px, py, pz, px2, py2, pz2, vx, vy, vz, 1, DT, SOFTENING);

        // Pack host state into SoA layout and upload once.
        {
            std::vector<double> host(6 * nn);
            double* hpx = host.data();
            double* hpy = hpx + nn;
            double* hpz = hpy + nn;
            double* hvx = hpz + nn;
            double* hvy = hvx + nn;
            double* hvz = hvy + nn;
            for (size_t k = 0; k < nn; ++k) {
                hpx[k] = bodies[k].pos.x;
                hpy[k] = bodies[k].pos.y;
                hpz[k] = bodies[k].pos.z;
                hvx[k] = bodies[k].vel.x;
                hvy[k] = bodies[k].vel.y;
                hvz[k] = bodies[k].vel.z;
            }
            cudaMemcpy(dbuf, host.data(), 6 * nn * sizeof(double),
                       cudaMemcpyHostToDevice);
        }

        const int threads = 256;
        const int blocks = (n + threads - 1) / threads;
        double* curX = px;  double* curY = py;  double* curZ = pz;
        double* nxtX = px2; double* nxtY = py2; double* nxtZ = pz2;

        auto start = std::chrono::high_resolution_clock::now();

        for (int step = 0; step < numSteps; ++step) {
            stepKernel<<<blocks, threads>>>(curX, curY, curZ, nxtX, nxtY, nxtZ,
                                             vx, vy, vz, n, DT, SOFTENING);
            // Ping-pong position buffers for the next step.
            std::swap(curX, nxtX);
            std::swap(curY, nxtY);
            std::swap(curZ, nxtZ);
        }
        cudaDeviceSynchronize();

        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
        printf("Simulation time: %ld ms\n", duration.count());

        // Copy final state back to host bodies.
        {
            std::vector<double> host(6 * nn);
            double* devSeg[6] = {curX, curY, curZ, vx, vy, vz};
            for (int s = 0; s < 6; ++s) {
                cudaMemcpy(host.data() + s * nn, devSeg[s], nn * sizeof(double),
                           cudaMemcpyDeviceToHost);
            }
            double* hpx = host.data();
            double* hpy = hpx + nn;
            double* hpz = hpy + nn;
            double* hvx = hpz + nn;
            double* hvy = hvx + nn;
            double* hvz = hvy + nn;
            for (size_t k = 0; k < nn; ++k) {
                bodies[k].pos.x = hpx[k];
                bodies[k].pos.y = hpy[k];
                bodies[k].pos.z = hpz[k];
                bodies[k].vel.x = hvx[k];
                bodies[k].vel.y = hvy[k];
                bodies[k].vel.z = hvz[k];
            }
        }
        cudaFree(dbuf);
    } else {
        printf("Simulation time: 0 ms\n");
    }

    // Print results for external validation
    if (printResults) {
        // Serialize body positions and velocities for hashing
        std::vector<double> bodyData;
        bodyData.reserve(numBodies > 0 ? numBodies * 6 : 0);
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
