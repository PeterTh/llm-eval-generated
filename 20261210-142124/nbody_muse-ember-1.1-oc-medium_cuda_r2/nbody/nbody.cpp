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
// CUDA kernels
//
// Fused force computation + velocity update + position integration.
// One thread owns one body (kept in registers) and loops over every source
// body j in the original order 0..n-1, so each body's force summation order
// matches the serial code, using the same IEEE double sqrt/divide.  (Faster
// approximations such as rsqrt()/float change trajectories chaotically.)
// Positions use structure-of-arrays storage and read through the read-only
// cache (__ldg): all threads in a warp read the same j simultaneously,
// which the hardware broadcasts.  Self-interaction (j == i) contributes
// exactly zero, as in the serial code.
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(128) nbodyStepKernel(
        double* __restrict__ px, double* __restrict__ py, double* __restrict__ pz,
        double* __restrict__ vx, double* __restrict__ vy, double* __restrict__ vz,
        int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const double xi = px[i];
    const double yi = py[i];
    const double zi = pz[i];

    double Fx = 0.0, Fy = 0.0, Fz = 0.0;
    for (int j = 0; j < n; ++j) {
        const double dx = __ldg(px + j) - xi;
        const double dy = __ldg(py + j) - yi;
        const double dz = __ldg(pz + j) - zi;
        const double distSqr = dx * dx + dy * dy + dz * dz + SOFTENING;
        const double invDist = 1.0 / sqrt(distSqr);
        const double invDist3 = invDist * invDist * invDist;
        Fx += dx * invDist3;
        Fy += dy * invDist3;
        Fz += dz * invDist3;
    }

    const double nvx = vx[i] + DT * Fx;
    const double nvy = vy[i] + DT * Fy;
    const double nvz = vz[i] + DT * Fz;
    vx[i] = nvx; vy[i] = nvy; vz[i] = nvz;
    px[i] = xi + nvx * DT;
    py[i] = yi + nvy * DT;
    pz[i] = zi + nvz * DT;
}

__device__ __forceinline__ double blockReduceSum(double val, double* shared) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        val += __shfl_down_sync(0xffffffffu, val, offset);
    if (lane == 0) shared[warp] = val;
    __syncthreads();
    if (warp == 0) {
        const int nwarp = (blockDim.x + 31) >> 5;
        val = (lane < nwarp) ? shared[lane] : 0.0;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            val += __shfl_down_sync(0xffffffffu, val, offset);
        if (lane == 0) shared[0] = val;
    }
    __syncthreads();
    return shared[0];
}

// Per-block partial sums of kinetic + potential (i<j) energy.
__global__ void __launch_bounds__(128) energyKernel(
        const double* __restrict__ px, const double* __restrict__ py, const double* __restrict__ pz,
        const double* __restrict__ vx, const double* __restrict__ vy, const double* __restrict__ vz,
        int n, double* __restrict__ partials) {
    __shared__ double shared[8];
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    double e = 0.0;
    if (i < n) {
        e += 0.5 * (vx[i] * vx[i] + vy[i] * vy[i] + vz[i] * vz[i]);
        const double xi = px[i], yi = py[i], zi = pz[i];
        for (int j = i + 1; j < n; ++j) {
            const double dx = __ldg(px + j) - xi;
            const double dy = __ldg(py + j) - yi;
            const double dz = __ldg(pz + j) - zi;
            e -= 1.0 / sqrt(dx * dx + dy * dy + dz * dz + SOFTENING);
        }
    }
    e = blockReduceSum(e, shared);
    if (threadIdx.x == 0) partials[blockIdx.x] = e;
}

__global__ void reduceKernel(const double* __restrict__ partials, int nblocks, double* __restrict__ out) {
    double val = 0.0;
    for (int b = 0; b < nblocks; ++b) val += partials[b];
    if (threadIdx.x == 0 && blockIdx.x == 0) *out = val;
}

// Validate that simulation produces finite, reasonable values
bool validateSimulation(const std::vector<Body>& bodies) {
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

    std::vector<Body> bodies(numBodies);
    randomizeBodies(bodies);

    // Device data (structure of arrays, single allocation):
    // px | py | pz | vx | vy | vz
    const int n = numBodies;
    constexpr int BLOCK = 128;
    const unsigned blocks = (unsigned)((n + BLOCK - 1) / BLOCK);
    double* d_data = nullptr;
    double* d_partials = nullptr;
    double* d_energy = nullptr;
    auto dptr = [&](int which) { return d_data + (size_t)which * (size_t)n; };

    if (n > 0) {
        if (cudaMalloc(&d_data, (size_t)6 * (size_t)n * sizeof(double)) != cudaSuccess ||
            cudaMalloc(&d_partials, (size_t)blocks * sizeof(double)) != cudaSuccess ||
            cudaMalloc(&d_energy, sizeof(double)) != cudaSuccess) {
            fprintf(stderr, "CUDA allocation failed\n");
            return 1;
        }
        std::vector<double> h_data((size_t)6 * (size_t)n);
        for (int i = 0; i < n; ++i) {
            h_data[i]                 = bodies[i].pos.x;
            h_data[(size_t)n + i]     = bodies[i].pos.y;
            h_data[2 * (size_t)n + i] = bodies[i].pos.z;
            h_data[3 * (size_t)n + i] = bodies[i].vel.x;
            h_data[4 * (size_t)n + i] = bodies[i].vel.y;
            h_data[5 * (size_t)n + i] = bodies[i].vel.z;
        }
        cudaMemcpy(d_data, h_data.data(), (size_t)6 * (size_t)n * sizeof(double),
                   cudaMemcpyHostToDevice);
    }

    auto start = std::chrono::high_resolution_clock::now();

    for (int step = 0; step < numSteps; ++step) {
        if (n > 0)
            nbodyStepKernel<<<blocks, BLOCK>>>(dptr(0), dptr(1), dptr(2), dptr(3), dptr(4), dptr(5), n);
    }
    if (n > 0) cudaDeviceSynchronize();

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    printf("Simulation time: %ld ms\n", duration.count());

    // Copy final state back to the host layout.
    if (n > 0) {
        std::vector<double> h_data((size_t)6 * (size_t)n);
        cudaMemcpy(h_data.data(), d_data, (size_t)6 * (size_t)n * sizeof(double),
                   cudaMemcpyDeviceToHost);
        for (int i = 0; i < n; ++i) {
            bodies[i].pos.x = h_data[i];
            bodies[i].pos.y = h_data[(size_t)n + i];
            bodies[i].pos.z = h_data[2 * (size_t)n + i];
            bodies[i].vel.x = h_data[3 * (size_t)n + i];
            bodies[i].vel.y = h_data[4 * (size_t)n + i];
            bodies[i].vel.z = h_data[5 * (size_t)n + i];
        }
    }

    if (printResults) {
        std::vector<double> bodyData;
        bodyData.reserve((size_t)n * 6);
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

    if (validate) {
        printf("Validating simulation results...\n");

        if (validateSimulation(bodies)) {
            double finalEnergy = 0.0;
            if (n > 0) {
                energyKernel<<<blocks, BLOCK>>>(dptr(0), dptr(1), dptr(2), dptr(3), dptr(4), dptr(5), n, d_partials);
                reduceKernel<<<1, 1>>>(d_partials, (int)blocks, d_energy);
                cudaMemcpy(&finalEnergy, d_energy, sizeof(double), cudaMemcpyDeviceToHost);
            }
            printf("Final energy: %.6f\n", finalEnergy);
            printf("Validation: PASSED\n");
            if (d_data) { cudaFree(d_partials); cudaFree(d_energy); cudaFree(d_data); }
            return 0;
        } else {
            printf("Validation: FAILED\n");
            if (d_data) { cudaFree(d_partials); cudaFree(d_energy); cudaFree(d_data); }
            return 1;
        }
    }

    if (d_data) {
        cudaFree(d_partials);
        cudaFree(d_energy);
        cudaFree(d_data);
    }
    return 0;
}
