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

__device__ inline double inverseDistance(double dx, double dy, double dz) {
    const double r2 = fma(dz, dz, fma(dx, dx, dy * dy)) + SOFTENING;
    return __drcp_rn(__dsqrt_rn(r2));
}

// Small grids have too few targets to occupy the GPU. Compute a tile of
// pair weights per block and transpose it to reuse each symmetric pair.
constexpr int tile = 32;
constexpr int maxCachedBodies = 4096;  // Limit weight storage to 128 MiB.

// Store all sources for one warp of targets together, in source order.
__device__ inline int weightIndex(int target, int source, int n) {
    return (target / tile * n + source) * tile + target % tile;
}

__global__ void pairWeights(const Body* bodies, double* weights, int n) {
    if (blockIdx.x > blockIdx.y) return;
    __shared__ double scales[tile][tile + 1];
    const int x = threadIdx.x;
    const int i = blockIdx.x * tile + x;
    const int base = blockIdx.y * tile;
    if (i < n) {
        const Vec3 p = bodies[i].pos;
        for (int y = threadIdx.y; y < tile; y += blockDim.y) {
            const int j = base + y;
            if (j < n) {
                const Vec3 q = bodies[j].pos;
                const double inv = inverseDistance(q.x - p.x, q.y - p.y, q.z - p.z);
                const double scale = inv * inv * inv;
                weights[weightIndex(i, j, n)] = scale;
                scales[y][x] = scale;
            }
        }
    }
    if (blockIdx.x == blockIdx.y) return;
    __syncthreads();
    for (int y = threadIdx.y; y < tile; y += blockDim.y) {
        const int j = blockIdx.x * tile + y;
        if (j < n && base + x < n)
            weights[weightIndex(base + x, j, n)] = scales[x][y];
    }
}

// Each thread owns one target. All lanes read the same source at each
// iteration, allowing the cache to broadcast it without block barriers.
template<bool cached>
__global__ void advance(const Body* __restrict__ current, Body* __restrict__ next,
                        const double* __restrict__ weights, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    Body body = current[i];
    double fx = 0.0, fy = 0.0, fz = 0.0;
    constexpr int unrollFactor = cached ? 8 : 4;
    #pragma unroll unrollFactor
    for (int j = 0; j < n; ++j) {
        const double dx = current[j].pos.x - body.pos.x;
        const double dy = current[j].pos.y - body.pos.y;
        const double dz = current[j].pos.z - body.pos.z;
        double scale;
        if constexpr (cached) {
            scale = weights[weightIndex(i, j, n)];
        } else {
            const double inv = inverseDistance(dx, dy, dz);
            scale = inv * inv * inv;
        }
        fx = fma(dx, scale, fx);
        fy = fma(dy, scale, fy);
        fz = fma(dz, scale, fz);
    }

    // Round the velocity increments before addition, as in the CPU build.
    body.vel.x += __dmul_rn(DT, fx);
    body.vel.y += __dmul_rn(DT, fy);
    body.vel.z += __dmul_rn(DT, fz);
    body.pos.x = fma(body.vel.x, DT, body.pos.x);
    body.pos.y = fma(body.vel.y, DT, body.pos.y);
    body.pos.z = fma(body.vel.z, DT, body.pos.z);
    next[i] = body;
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
    double* weights = nullptr;
    Body *current = nullptr, *next = nullptr;
    if (numBodies > 0) {
        if (numBodies <= maxCachedBodies) {
            const int padded = (numBodies + tile - 1) / tile * tile;
            checkCuda(cudaMalloc(&weights, bodies.size() * padded * sizeof(double)));
        }
        checkCuda(cudaMalloc(&current, bytes));
        checkCuda(cudaMalloc(&next, bytes));
        checkCuda(cudaMemcpy(current, bodies.data(), bytes, cudaMemcpyHostToDevice));
    }

    // Stream ordering makes the complete new state visible to the next step.
    auto start = std::chrono::high_resolution_clock::now();
    if (numBodies > 0) {
        const int threads = numBodies >= 32768 ? 128 : tile;
        const int blocks = (numBodies - 1) / threads + 1;
        for (int step = 0; step < numSteps; ++step) {
            if (weights) {
                pairWeights<<<dim3(blocks, blocks), dim3(tile, 8)>>>(current, weights, numBodies);
                checkCuda(cudaGetLastError());
                advance<true><<<blocks, threads>>>(current, next, weights, numBodies);
            } else {
                advance<false><<<blocks, threads>>>(current, next, nullptr, numBodies);
            }
            checkCuda(cudaGetLastError());
            std::swap(current, next);
        }
        checkCuda(cudaDeviceSynchronize());
    }
    auto end = std::chrono::high_resolution_clock::now();
    if (numBodies > 0) {
        if (printResults || validate)
            checkCuda(cudaMemcpy(bodies.data(), current, bytes, cudaMemcpyDeviceToHost));
        if (weights) checkCuda(cudaFree(weights));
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
