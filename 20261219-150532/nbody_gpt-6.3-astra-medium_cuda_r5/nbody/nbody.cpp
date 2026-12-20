#include <cuda_runtime.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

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

void checkCuda(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

__device__ inline double inverseDistance(double x, double y, double z) {
    const double squared = fma(z, z, fma(x, x, y * y)) + SOFTENING;
    return __drcp_rn(__dsqrt_rn(squared));
}

// Each thread owns one target. All threads, including the last partial
// block, cooperate in loading tiles of source positions in index order.
constexpr int tileSize = 32;  // One warp per block, even for small simulations.
__global__ void advance(const Body* __restrict__ current, Body* __restrict__ next, int n) {
    __shared__ double3 tile[tileSize];
    const int lane = threadIdx.x;
    const int i = blockIdx.x * tileSize + lane;
    const Vec3 pos = current[i < n ? i : 0].pos;
    double fx = 0, fy = 0, fz = 0;

    for (int base = 0; base < n; base += tileSize) {
        if (base + lane < n) {
            const Vec3 src = current[base + lane].pos;
            tile[lane] = make_double3(src.x, src.y, src.z);
        }
        __syncwarp();
        const int count = min(tileSize, n - base);
        #pragma unroll 8
        for (int j = 0; j < count; ++j) {
            const double dx = tile[j].x - pos.x;
            const double dy = tile[j].y - pos.y;
            const double dz = tile[j].z - pos.z;
            const double inv = inverseDistance(dx, dy, dz);
            const double scale = inv * inv * inv;
            fx = fma(dx, scale, fx);
            fy = fma(dy, scale, fy);
            fz = fma(dz, scale, fz);
        }
        __syncwarp();
    }

    if (i < n) {
        // Match the separate multiply and add in the original velocity update.
        Vec3 vel = current[i].vel;
        vel.x += __dmul_rn(DT, fx);
        vel.y += __dmul_rn(DT, fy);
        vel.z += __dmul_rn(DT, fz);
        next[i].vel = vel;
        next[i].pos.x = fma(vel.x, DT, pos.x);
        next[i].pos.y = fma(vel.y, DT, pos.y);
        next[i].pos.z = fma(vel.z, DT, pos.z);
    }
}

// One warp per row of the upper triangle counts each pair once.
__global__ void potentialEnergy(const Body* bodies, double* rows, int n) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (i >= n) return;
    const int lane = threadIdx.x % 32;
    const Vec3 p = bodies[i].pos;
    double sum = 0;
    for (int j = i + 1 + lane; j < n; j += 32) {
        const Vec3 q = bodies[j].pos;
        sum += inverseDistance(q.x - p.x, q.y - p.y, q.z - p.z);
    }
    for (int offset = 16; offset; offset /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    if (lane == 0) rows[i] = sum;
}

double computeTotalEnergy(const std::vector<Body>& bodies, const Body* current, double* scratch) {
    const int n = bodies.size();
    if (!n) return 0;
    potentialEnergy<<<(n + 3) / 4, 128>>>(current, scratch, n);
    checkCuda(cudaGetLastError());
    std::vector<double> rows(n);
    double energy = 0;
    for (const auto& body : bodies) {
        energy += 0.5 * (body.vel.x * body.vel.x +
                         body.vel.y * body.vel.y +
                         body.vel.z * body.vel.z);
    }
    checkCuda(cudaMemcpy(rows.data(), scratch, n * sizeof(double), cudaMemcpyDeviceToHost));
    for (double row : rows) energy -= row;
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
    std::vector<Body> bodies(numBodies);
    randomizeBodies(bodies);
    
    // Ping-pong buffers keep all reads on the same time step, allowing
    // force calculation and integration to share a single kernel launch.
    const size_t bytes = bodies.size() * sizeof(Body);
    Body *current = nullptr, *next = nullptr;
    if (numBodies) {
        checkCuda(cudaMalloc(&current, bytes));
        checkCuda(cudaMalloc(&next, bytes));
        checkCuda(cudaMemcpy(current, bodies.data(), bytes, cudaMemcpyHostToDevice));
    }
    checkCuda(cudaDeviceSynchronize());
    const int blocks = (bodies.size() + tileSize - 1) / tileSize;
    auto start = std::chrono::high_resolution_clock::now();
    for (int step = 0; step < numSteps && numBodies; ++step) {
        advance<<<blocks, tileSize>>>(current, next, numBodies);
        checkCuda(cudaGetLastError());
        std::swap(current, next);
    }
    checkCuda(cudaDeviceSynchronize());
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    
    printf("Simulation time: %ld ms\n", duration.count());
    
    if (numBodies && (printResults || validate))
        checkCuda(cudaMemcpy(bodies.data(), current, bytes, cudaMemcpyDeviceToHost));

    // Print results for external validation
    if (printResults) {
        // Serialize body positions and velocities for hashing
        std::vector<double> bodyData;
        bodyData.reserve(bodies.size() * 6);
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
    int result = 0;
    if (validate) {
        printf("Validating simulation results...\n");
        
        if (validateSimulation(bodies)) {
            // Reuse the inactive device buffer for one energy sum per body.
            double finalEnergy = computeTotalEnergy(bodies, current, reinterpret_cast<double*>(next));
            printf("Final energy: %.6f\n", finalEnergy);
            printf("Validation: PASSED\n");
        } else {
            printf("Validation: FAILED\n");
            result = 1;
        }
    }
    checkCuda(cudaFree(next));
    checkCuda(cudaFree(current));
    return result;
}
