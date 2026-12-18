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

constexpr int BLOCK_SIZE = 256;

__device__ constexpr double D_SOFTENING = SOFTENING;
__device__ constexpr double D_DT = DT;

// One thread per body. Positions are staged through shared memory in tiles,
// preserving the exact sequential accumulation order over j for every body.
__global__ void nbodyStep(const double* __restrict__ px,
                          const double* __restrict__ py,
                          const double* __restrict__ pz,
                          double* __restrict__ vx,
                          double* __restrict__ vy,
                          double* __restrict__ vz,
                          double* __restrict__ npx,
                          double* __restrict__ npy,
                          double* __restrict__ npz,
                          int n) {
    __shared__ double sx[BLOCK_SIZE];
    __shared__ double sy[BLOCK_SIZE];
    __shared__ double sz[BLOCK_SIZE];

    const int tx = threadIdx.x;
    const int i = blockIdx.x * blockDim.x + tx;

    double myx = 0.0, myy = 0.0, myz = 0.0;
    if (i < n) {
        myx = px[i];
        myy = py[i];
        myz = pz[i];
    }

    double Fx = 0.0, Fy = 0.0, Fz = 0.0;

    for (int tile = 0; tile < n; tile += BLOCK_SIZE) {
        const int j = tile + tx;
        if (j < n) {
            sx[tx] = px[j];
            sy[tx] = py[j];
            sz[tx] = pz[j];
        }
        __syncthreads();

        const int cnt = min(BLOCK_SIZE, n - tile);
        #pragma unroll 4
        for (int k = 0; k < cnt; ++k) {
            const double dx = __dsub_rn(sx[k], myx);
            const double dy = __dsub_rn(sy[k], myy);
            const double dz = __dsub_rn(sz[k], myz);
            const double dy2 = __dmul_rn(dy, dy);
            const double dxy2 = __fma_rn(dx, dx, dy2);
            const double d2 = __fma_rn(dz, dz, dxy2);
            const double distSqr = __dadd_rn(d2, D_SOFTENING);
            const double invDist = __ddiv_rn(1.0, __dsqrt_rn(distSqr));
            const double invDist3 = __dmul_rn(__dmul_rn(invDist, invDist), invDist);

            Fx = __fma_rn(dx, invDist3, Fx);
            Fy = __fma_rn(dy, invDist3, Fy);
            Fz = __fma_rn(dz, invDist3, Fz);
        }
        __syncthreads();
    }

    if (i < n) {
        const double nvx = __dadd_rn(vx[i], __dmul_rn(D_DT, Fx));
        const double nvy = __dadd_rn(vy[i], __dmul_rn(D_DT, Fy));
        const double nvz = __dadd_rn(vz[i], __dmul_rn(D_DT, Fz));
        vx[i] = nvx;
        vy[i] = nvy;
        vz[i] = nvz;
        npx[i] = __fma_rn(D_DT, nvx, myx);
        npy[i] = __fma_rn(D_DT, nvy, myy);
        npz[i] = __fma_rn(D_DT, nvz, myz);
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

static bool checkCuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(err));
        return false;
    }
    return true;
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

    if (numBodies < 0) numBodies = 0;

    printf("N-Body Simulation\n");
    printf("Number of bodies: %d\n", numBodies);
    printf("Number of steps: %d\n", numSteps);
    printf("Validation: %s\n", validate ? "enabled" : "disabled");

    // Initialize bodies
    std::vector<Body> bodies(numBodies);
    randomizeBodies(bodies);

    const size_t n = static_cast<size_t>(numBodies);
    const size_t bytes = n * sizeof(double);

    std::vector<double> h_px(n), h_py(n), h_pz(n), h_vx(n), h_vy(n), h_vz(n);
    for (size_t i = 0; i < n; ++i) {
        h_px[i] = bodies[i].pos.x;
        h_py[i] = bodies[i].pos.y;
        h_pz[i] = bodies[i].pos.z;
        h_vx[i] = bodies[i].vel.x;
        h_vy[i] = bodies[i].vel.y;
        h_vz[i] = bodies[i].vel.z;
    }

    double *d_px = nullptr, *d_py = nullptr, *d_pz = nullptr;
    double *d_vx = nullptr, *d_vy = nullptr, *d_vz = nullptr;
    double *d_npx = nullptr, *d_npy = nullptr, *d_npz = nullptr;

    if (n > 0) {
        if (!checkCuda(cudaMalloc(&d_px, bytes), "malloc px") ||
            !checkCuda(cudaMalloc(&d_py, bytes), "malloc py") ||
            !checkCuda(cudaMalloc(&d_pz, bytes), "malloc pz") ||
            !checkCuda(cudaMalloc(&d_vx, bytes), "malloc vx") ||
            !checkCuda(cudaMalloc(&d_vy, bytes), "malloc vy") ||
            !checkCuda(cudaMalloc(&d_vz, bytes), "malloc vz") ||
            !checkCuda(cudaMalloc(&d_npx, bytes), "malloc npx") ||
            !checkCuda(cudaMalloc(&d_npy, bytes), "malloc npy") ||
            !checkCuda(cudaMalloc(&d_npz, bytes), "malloc npz")) {
            return 1;
        }

        if (!checkCuda(cudaMemcpy(d_px, h_px.data(), bytes, cudaMemcpyHostToDevice), "copy px") ||
            !checkCuda(cudaMemcpy(d_py, h_py.data(), bytes, cudaMemcpyHostToDevice), "copy py") ||
            !checkCuda(cudaMemcpy(d_pz, h_pz.data(), bytes, cudaMemcpyHostToDevice), "copy pz") ||
            !checkCuda(cudaMemcpy(d_vx, h_vx.data(), bytes, cudaMemcpyHostToDevice), "copy vx") ||
            !checkCuda(cudaMemcpy(d_vy, h_vy.data(), bytes, cudaMemcpyHostToDevice), "copy vy") ||
            !checkCuda(cudaMemcpy(d_vz, h_vz.data(), bytes, cudaMemcpyHostToDevice), "copy vz")) {
            return 1;
        }
    }

    double *cur_px = d_px, *cur_py = d_py, *cur_pz = d_pz;
    double *nxt_px = d_npx, *nxt_py = d_npy, *nxt_pz = d_npz;

    // Run simulation
    auto start = std::chrono::high_resolution_clock::now();

    if (n > 0) {
        const int grid = static_cast<int>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
        for (int step = 0; step < numSteps; ++step) {
            nbodyStep<<<grid, BLOCK_SIZE>>>(cur_px, cur_py, cur_pz,
                                            d_vx, d_vy, d_vz,
                                            nxt_px, nxt_py, nxt_pz,
                                            numBodies);
            double *tp = cur_px; cur_px = nxt_px; nxt_px = tp;
            tp = cur_py; cur_py = nxt_py; nxt_py = tp;
            tp = cur_pz; cur_pz = nxt_pz; nxt_pz = tp;
        }
        if (!checkCuda(cudaGetLastError(), "kernel launch") ||
            !checkCuda(cudaDeviceSynchronize(), "kernel sync")) {
            return 1;
        }
    }

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    if (n > 0) {
        if (!checkCuda(cudaMemcpy(h_px.data(), cur_px, bytes, cudaMemcpyDeviceToHost), "copy back px") ||
            !checkCuda(cudaMemcpy(h_py.data(), cur_py, bytes, cudaMemcpyDeviceToHost), "copy back py") ||
            !checkCuda(cudaMemcpy(h_pz.data(), cur_pz, bytes, cudaMemcpyDeviceToHost), "copy back pz") ||
            !checkCuda(cudaMemcpy(h_vx.data(), d_vx, bytes, cudaMemcpyDeviceToHost), "copy back vx") ||
            !checkCuda(cudaMemcpy(h_vy.data(), d_vy, bytes, cudaMemcpyDeviceToHost), "copy back vy") ||
            !checkCuda(cudaMemcpy(h_vz.data(), d_vz, bytes, cudaMemcpyDeviceToHost), "copy back vz")) {
            return 1;
        }
        for (size_t i = 0; i < n; ++i) {
            bodies[i].pos.x = h_px[i];
            bodies[i].pos.y = h_py[i];
            bodies[i].pos.z = h_pz[i];
            bodies[i].vel.x = h_vx[i];
            bodies[i].vel.y = h_vy[i];
            bodies[i].vel.z = h_vz[i];
        }
    }

    if (d_px) cudaFree(d_px);
    if (d_py) cudaFree(d_py);
    if (d_pz) cudaFree(d_pz);
    if (d_vx) cudaFree(d_vx);
    if (d_vy) cudaFree(d_vy);
    if (d_vz) cudaFree(d_vz);
    if (d_npx) cudaFree(d_npx);
    if (d_npy) cudaFree(d_npy);
    if (d_npz) cudaFree(d_npz);

    printf("Simulation time: %ld ms\n", duration.count());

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
