#include <cuda_runtime.h>

#include <chrono>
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
    __host__ __device__ constexpr Vec3(const double x = 0, const double y = 0, const double z = 0) noexcept : x(x), y(y), z(z) {}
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

__device__ double interactionWeight(double dx, double dy, double dz) {
    const double distSqr = fma(dz, dz, fma(dx, dx, dy * dy)) + SOFTENING;
    const double invDist = 1.0 / sqrt(distSqr);
    return invDist * invDist * invDist;
}

// For small systems there are too few targets to occupy the GPU. Compute
// symmetric pairs in parallel and transpose each tile for coalesced writes.
constexpr int tile = 32;
constexpr int tileRows = 8;

// Store all rows for one warp consecutively so the force loop streams memory.
__device__ int weightIndex(int target, int source, int n) {
    return (target / tile * n + source) * tile + target % tile;
}

__global__ void pairWeights(const Body* bodies, double* weights, int n) {
    if (blockIdx.x > blockIdx.y) return;
    __shared__ double values[tile][tile + 1];
    const int x = blockIdx.x * tile + threadIdx.x;
    const int y = blockIdx.y * tile + threadIdx.y;
    const Vec3 p = x < n ? bodies[x].pos : Vec3{};
    #pragma unroll
    for (int k = 0; k < tile; k += tileRows) {
        if (x < n && y + k < n) {
            const Vec3 q = bodies[y + k].pos;
            const double w = interactionWeight(q.x - p.x, q.y - p.y, q.z - p.z);
            weights[weightIndex(x, y + k, n)] = w;
            values[threadIdx.y + k][threadIdx.x] = w;
        }
    }
    if (blockIdx.x == blockIdx.y) return;
    __syncthreads();
    const int row = blockIdx.x * tile + threadIdx.y;
    const int col = blockIdx.y * tile + threadIdx.x;
    #pragma unroll
    for (int k = 0; k < tile; k += tileRows) {
        if (col < n && row + k < n)
            weights[weightIndex(col, row + k, n)] = values[threadIdx.x][threadIdx.y + k];
    }
}

// One warp reads the same source positions for 32 independent targets.
// Keep the original accumulation order even when unrolling the interactions.
template<bool precomputed>
__global__ void advance(const Body* __restrict__ current, Body* __restrict__ next, int n,
                        const double* __restrict__ weights) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    Body body = current[i];
    Vec3 force;
    #pragma unroll 16
    for (int j = 0; j < n; ++j) {
        const double dx = current[j].pos.x - body.pos.x;
        const double dy = current[j].pos.y - body.pos.y;
        const double dz = current[j].pos.z - body.pos.z;
        const double invDist3 = precomputed ? weights[weightIndex(i, j, n)] : interactionWeight(dx, dy, dz);
        force.x = fma(dx, invDist3, force.x);
        force.y = fma(dy, invDist3, force.y);
        force.z = fma(dz, invDist3, force.z);
    }

    // Round the velocity increments before adding, as in the CPU benchmark.
    body.vel.x += __dmul_rn(DT, force.x);
    body.vel.y += __dmul_rn(DT, force.y);
    body.vel.z += __dmul_rn(DT, force.z);
    body.pos.x = fma(body.vel.x, DT, body.pos.x);
    body.pos.y = fma(body.vel.y, DT, body.pos.y);
    body.pos.z = fma(body.vel.z, DT, body.pos.z);
    next[i] = body;
}

std::chrono::milliseconds simulate(std::vector<Body>& bodies, int numSteps, bool copyResults) {
    if (bodies.empty() || numSteps <= 0) return std::chrono::milliseconds::zero();
    const int numBodies = static_cast<int>(bodies.size());
    // Separate snapshots let each thread integrate immediately after computing
    // its force. Stream ordering makes the full new snapshot visible next step.
    const size_t bytes = bodies.size() * sizeof(Body);
    Body *current, *next;
    checkCuda(cudaMalloc(&current, bytes));
    checkCuda(cudaMalloc(&next, bytes));
    checkCuda(cudaMemcpy(current, bodies.data(), bytes, cudaMemcpyHostToDevice));

    const int blocks = 1 + (numBodies - 1) / tile;
    double* weights = nullptr;
    // Bound temporary storage to 512 MiB. Larger problems compute weights inline.
    if (numBodies <= 8192) {
        const size_t weightBytes = blocks * tile * bodies.size() * sizeof(double);
        const cudaError_t status = cudaMalloc(&weights, weightBytes);
        if (status == cudaErrorMemoryAllocation) {
            // The direct CUDA kernel needs no auxiliary storage.
            cudaGetLastError();
            weights = nullptr;
        } else {
            checkCuda(status);
        }
    }

    auto start = std::chrono::high_resolution_clock::now();
    for (int step = 0; step < numSteps; ++step) {
        if (weights) {
            pairWeights<<<dim3(blocks, blocks), dim3(tile, tileRows)>>>(current, weights, numBodies);
            checkCuda(cudaGetLastError());
            advance<true><<<blocks, tile>>>(current, next, numBodies, weights);
        } else {
            advance<false><<<blocks, tile>>>(current, next, numBodies, nullptr);
        }
        checkCuda(cudaGetLastError());
        std::swap(current, next);
    }
    checkCuda(cudaDeviceSynchronize());
    auto end = std::chrono::high_resolution_clock::now();
    if (copyResults) {
        checkCuda(cudaMemcpy(bodies.data(), current, bytes, cudaMemcpyDeviceToHost));
    }
    checkCuda(cudaFree(weights));
    checkCuda(cudaFree(next));
    checkCuda(cudaFree(current));
    return std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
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
    
    const auto duration = simulate(bodies, numSteps, printResults || validate);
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
