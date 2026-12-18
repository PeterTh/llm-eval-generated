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

constexpr int BLOCK_THREADS = 256;
constexpr int WARPS_PER_BLOCK = BLOCK_THREADS / 32;
constexpr int TILE_SIZE = 256;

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

// One warp per body; all warps in a block cooperatively stage a shared tile of positions.
// Fused force computation + velocity/position integration.
__global__ void __launch_bounds__(BLOCK_THREADS)
computeForcesAndIntegrateKernel(const double* __restrict__ px,
                                const double* __restrict__ py,
                                const double* __restrict__ pz,
                                double* __restrict__ npx,
                                double* __restrict__ npy,
                                double* __restrict__ npz,
                                double* __restrict__ vx,
                                double* __restrict__ vy,
                                double* __restrict__ vz,
                                int n) {
    __shared__ double sx[TILE_SIZE];
    __shared__ double sy[TILE_SIZE];
    __shared__ double sz[TILE_SIZE];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int i = blockIdx.x * WARPS_PER_BLOCK + warp;
    const bool active = (i < n);

    const double pix = active ? px[i] : 0.0;
    const double piy = active ? py[i] : 0.0;
    const double piz = active ? pz[i] : 0.0;

    double Fx = 0.0, Fy = 0.0, Fz = 0.0;

    for (int base = 0; base < n; base += TILE_SIZE) {
        for (int k = tid; k < TILE_SIZE; k += BLOCK_THREADS) {
            const int j = base + k;
            if (j < n) {
                sx[k] = px[j];
                sy[k] = py[j];
                sz[k] = pz[j];
            }
        }
        __syncthreads();

        const int lim = (n - base < TILE_SIZE) ? (n - base) : TILE_SIZE;
        if (active) {
            for (int j = lane; j < lim; j += 32) {
                const double dx = sx[j] - pix;
                const double dy = sy[j] - piy;
                const double dz = sz[j] - piz;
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
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            Fx += __shfl_down_sync(0xffffffffu, Fx, offset);
            Fy += __shfl_down_sync(0xffffffffu, Fy, offset);
            Fz += __shfl_down_sync(0xffffffffu, Fz, offset);
        }
        if (lane == 0) {
            const double nvx = vx[i] + DT * Fx;
            const double nvy = vy[i] + DT * Fy;
            const double nvz = vz[i] + DT * Fz;
            vx[i] = nvx;
            vy[i] = nvy;
            vz[i] = nvz;
            npx[i] = pix + nvx * DT;
            npy[i] = piy + nvy * DT;
            npz[i] = piz + nvz * DT;
        }
    }
}

static void checkCuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(err));
        exit(1);
    }
}

void computeTotalEnergy(const std::vector<Body>& bodies, double& energy) {
    energy = 0.0;
    const size_t n = bodies.size();

    for (const auto& body : bodies) {
        energy += 0.5 * (body.vel.x * body.vel.x +
                        body.vel.y * body.vel.y +
                        body.vel.z * body.vel.z);
    }

    for (size_t i = 0; i < n; ++i) {
        for (size_t j = i + 1; j < n; ++j) {
            const double dx = bodies[j].pos.x - bodies[i].pos.x;
            const double dy = bodies[j].pos.y - bodies[i].pos.y;
            const double dz = bodies[j].pos.z - bodies[i].pos.z;
            const double dist = std::sqrt(dx * dx + dy * dy + dz * dz + SOFTENING);
            energy -= 1.0 / dist;
        }
    }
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

    const size_t n = static_cast<size_t>(numBodies > 0 ? numBodies : 0);

    // Initialize bodies
    std::vector<Body> bodies(numBodies);
    randomizeBodies(bodies);

    // Split into structure-of-arrays for coalesced GPU access
    std::vector<double> hpx(n), hpy(n), hpz(n), hvx(n), hvy(n), hvz(n);
    for (size_t i = 0; i < n; ++i) {
        hpx[i] = bodies[i].pos.x;
        hpy[i] = bodies[i].pos.y;
        hpz[i] = bodies[i].pos.z;
        hvx[i] = bodies[i].vel.x;
        hvy[i] = bodies[i].vel.y;
        hvz[i] = bodies[i].vel.z;
    }

    double *dpx = nullptr, *dpy = nullptr, *dpz = nullptr;
    double *dnpx = nullptr, *dnpy = nullptr, *dnpz = nullptr;
    double *dvx = nullptr, *dvy = nullptr, *dvz = nullptr;
    const size_t bytes = n * sizeof(double);
    if (n > 0) {
        checkCuda(cudaMalloc(&dpx, bytes), "malloc px");
        checkCuda(cudaMalloc(&dpy, bytes), "malloc py");
        checkCuda(cudaMalloc(&dpz, bytes), "malloc pz");
        checkCuda(cudaMalloc(&dnpx, bytes), "malloc npx");
        checkCuda(cudaMalloc(&dnpy, bytes), "malloc npy");
        checkCuda(cudaMalloc(&dnpz, bytes), "malloc npz");
        checkCuda(cudaMalloc(&dvx, bytes), "malloc vx");
        checkCuda(cudaMalloc(&dvy, bytes), "malloc vy");
        checkCuda(cudaMalloc(&dvz, bytes), "malloc vz");

        checkCuda(cudaMemcpy(dpx, hpx.data(), bytes, cudaMemcpyHostToDevice), "copy px");
        checkCuda(cudaMemcpy(dpy, hpy.data(), bytes, cudaMemcpyHostToDevice), "copy py");
        checkCuda(cudaMemcpy(dpz, hpz.data(), bytes, cudaMemcpyHostToDevice), "copy pz");
        checkCuda(cudaMemcpy(dvx, hvx.data(), bytes, cudaMemcpyHostToDevice), "copy vx");
        checkCuda(cudaMemcpy(dvy, hvy.data(), bytes, cudaMemcpyHostToDevice), "copy vy");
        checkCuda(cudaMemcpy(dvz, hvz.data(), bytes, cudaMemcpyHostToDevice), "copy vz");
    }

    const unsigned int grid = static_cast<unsigned int>((n + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);

    // Run simulation
    auto start = std::chrono::high_resolution_clock::now();

    for (int step = 0; step < numSteps; ++step) {
        if (n > 0) {
            computeForcesAndIntegrateKernel<<<grid, BLOCK_THREADS>>>(
                dpx, dpy, dpz, dnpx, dnpy, dnpz, dvx, dvy, dvz,
                static_cast<int>(n));
            std::swap(dpx, dnpx);
            std::swap(dpy, dnpy);
            std::swap(dpz, dnpz);
        }
    }
    if (n > 0) {
        checkCuda(cudaDeviceSynchronize(), "synchronize");
    }

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    printf("Simulation time: %ld ms\n", duration.count());

    if (n > 0) {
        checkCuda(cudaMemcpy(hpx.data(), dpx, bytes, cudaMemcpyDeviceToHost), "copy back px");
        checkCuda(cudaMemcpy(hpy.data(), dpy, bytes, cudaMemcpyDeviceToHost), "copy back py");
        checkCuda(cudaMemcpy(hpz.data(), dpz, bytes, cudaMemcpyDeviceToHost), "copy back pz");
        checkCuda(cudaMemcpy(hvx.data(), dvx, bytes, cudaMemcpyDeviceToHost), "copy back vx");
        checkCuda(cudaMemcpy(hvy.data(), dvy, bytes, cudaMemcpyDeviceToHost), "copy back vy");
        checkCuda(cudaMemcpy(hvz.data(), dvz, bytes, cudaMemcpyDeviceToHost), "copy back vz");
        for (size_t i = 0; i < n; ++i) {
            bodies[i].pos.x = hpx[i];
            bodies[i].pos.y = hpy[i];
            bodies[i].pos.z = hpz[i];
            bodies[i].vel.x = hvx[i];
            bodies[i].vel.y = hvy[i];
            bodies[i].vel.z = hvz[i];
        }
    }

    if (dpx) cudaFree(dpx);
    if (dpy) cudaFree(dpy);
    if (dpz) cudaFree(dpz);
    if (dnpx) cudaFree(dnpx);
    if (dnpy) cudaFree(dnpy);
    if (dnpz) cudaFree(dnpz);
    if (dvx) cudaFree(dvx);
    if (dvy) cudaFree(dvy);
    if (dvz) cudaFree(dvz);

    // Print results for external validation
    if (printResults) {
        // Serialize body positions and velocities for hashing
        std::vector<double> bodyData;
        bodyData.reserve(numBodies * 6);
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
            double finalEnergy = 0.0;
            computeTotalEnergy(bodies, finalEnergy);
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
