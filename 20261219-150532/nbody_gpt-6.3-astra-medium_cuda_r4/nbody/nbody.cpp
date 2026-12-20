#include <cuda_runtime.h>
#include <chrono>
#include <utility>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

// Each block reuses a tile of source positions across all its targets.
constexpr int threads = 32;

__global__ void advance(const Body* __restrict__ current, Body* __restrict__ next, int n) {
    __shared__ double3 tile[threads];
    const int i = blockIdx.x * threads + threadIdx.x;
    // Inactive targets still load sources and participate in both warp barriers.
    const Body body = current[i < n ? i : 0];
    double fx = 0.0, fy = 0.0, fz = 0.0;
    for (int base = 0; base < n; base += threads) {
        const int source = base + threadIdx.x;
        if (source < n) {
            const Vec3 p = current[source].pos;
            tile[threadIdx.x] = make_double3(p.x, p.y, p.z);
        }
        __syncwarp();
        const int count = min(threads, n - base);
        #pragma unroll 8
        for (int j = 0; j < count; ++j) {
            const double dx = tile[j].x - body.pos.x;
            const double dy = tile[j].y - body.pos.y;
            const double dz = tile[j].z - body.pos.z;
            const double r2 = fma(dz, dz, fma(dx, dx, dy * dy)) + SOFTENING;
            const double invDist = __drcp_rn(__dsqrt_rn(r2));
            const double invDist3 = invDist * invDist * invDist;
            fx = fma(dx, invDist3, fx);
            fy = fma(dy, invDist3, fy);
            fz = fma(dz, invDist3, fz);
        }
        __syncwarp();
    }
    if (i >= n) return;

    // Match the separate rounding of the velocity increments in the CPU loop.
    const double vx = body.vel.x + __dmul_rn(DT, fx);
    const double vy = body.vel.y + __dmul_rn(DT, fy);
    const double vz = body.vel.z + __dmul_rn(DT, fz);
    next[i].vel.x = vx;
    next[i].vel.y = vy;
    next[i].vel.z = vz;
    next[i].pos.x = fma(vx, DT, body.pos.x);
    next[i].pos.y = fma(vy, DT, body.pos.y);
    next[i].pos.z = fma(vz, DT, body.pos.z);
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
    
    // Initialize bodies
    std::vector<Body> bodies(numBodies);
    randomizeBodies(bodies);
    
    const size_t bytes = bodies.size() * sizeof(Body);
    Body *current = nullptr, *next = nullptr;
    if (numBodies > 0) {
        checkCuda(cudaMalloc(&current, bytes));
        checkCuda(cudaMalloc(&next, bytes));
        checkCuda(cudaMemcpy(current, bodies.data(), bytes, cudaMemcpyHostToDevice));
    }

    // Stream ordering makes each completed state visible to the next step.
    const int blocks = numBodies > 0 ? 1 + (numBodies - 1) / threads : 0;
    auto start = std::chrono::high_resolution_clock::now();
    if (blocks > 0) {
        for (int step = 0; step < numSteps; ++step) {
            advance<<<blocks, threads>>>(current, next, numBodies);
            checkCuda(cudaGetLastError());
            std::swap(current, next);
        }
        checkCuda(cudaDeviceSynchronize());
    }
    auto end = std::chrono::high_resolution_clock::now();
    if (numBodies > 0) {
        checkCuda(cudaMemcpy(bodies.data(), current, bytes, cudaMemcpyDeviceToHost));
        checkCuda(cudaFree(next));
        checkCuda(cudaFree(current));
    }
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    
    printf("Simulation time: %ld ms\n", duration.count());
    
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
