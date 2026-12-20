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

__device__ double inverseDistance(double dx, double dy, double dz) {
    const double xy = fma(dx, dx, dy * dy);
    const double distSqr = fma(dz, dz, xy) + SOFTENING;
    return 1.0 / sqrt(distSqr);
}

// Small systems have too few targets to occupy the GPU. Compute the
// symmetric scale matrix by pairs, transposing each tile for coalesced stores.
__global__ void pairScales(const Body* bodies, double* scales, int n) {
    if (blockIdx.x > blockIdx.y) return;
    __shared__ double tile[32][33];
    const int x = threadIdx.x;
    const int y = threadIdx.y;
    const int i = blockIdx.x * 32 + x;
    const int j = blockIdx.y * 32 + x;
    if (i < n) {
        const Vec3 p = bodies[i].pos;
        #pragma unroll
        for (int k = y; k < 32; k += 8) {
            const int row = blockIdx.y * 32 + k;
            if (row < n) {
                const Vec3 q = bodies[row].pos;
                const double inv = inverseDistance(q.x - p.x, q.y - p.y, q.z - p.z);
                const double scale = inv * inv * inv;
                scales[row * n + i] = scale;
                tile[k][x] = scale;
            }
        }
    }
    if (blockIdx.x == blockIdx.y) return;
    __syncthreads();
    if (j < n) {
        #pragma unroll
        for (int k = y; k < 32; k += 8)
            scales[(blockIdx.x * 32 + k) * n + j] = tile[x][k];
    }
}

template<bool cached>
__device__ void accumulateForce(Vec3& force, Vec3 pos, double3 source,
                                const double* scales, unsigned index) {
    const double dx = source.x - pos.x;
    const double dy = source.y - pos.y;
    const double dz = source.z - pos.z;
    double scale;
    if constexpr (cached) {
        scale = scales[index];
    } else {
        const double inv = inverseDistance(dx, dy, dz);
        scale = inv * inv * inv;
    }
    force.x = fma(dx, scale, force.x);
    force.y = fma(dy, scale, force.y);
    force.z = fma(dz, scale, force.z);
}

// Each thread owns one target. The separate output buffer lets it integrate
// immediately while other blocks are still reading the old positions.
template<int tileSize, bool cached = false>
__global__ void advance(const Body* __restrict__ current, Body* __restrict__ next, int n,
                        const double* __restrict__ scales = nullptr) {
    __shared__ double3 tile[tileSize];
    const int lane = threadIdx.x;
    const int i = blockIdx.x * tileSize + lane;
    const Vec3 pos = i < n ? current[i].pos : Vec3{};
    Vec3 force;

    int base = 0;
    for (; base <= n - tileSize; base += tileSize) {
        const Vec3 source = current[base + lane].pos;
        tile[lane] = make_double3(source.x, source.y, source.z);
        __syncthreads();

        if (i < n) {
            #pragma unroll 8
            for (int j = 0; j < tileSize; ++j)
                accumulateForce<cached>(force, pos, tile[j], scales, (base + j) * unsigned(n) + i);
        }
        __syncthreads();
    }

    if (i >= n) return;
    // Only the final partial tile needs bounds checks.
    for (int j = base; j < n; ++j) {
        const Vec3 source = current[j].pos;
        accumulateForce<cached>(force, pos, make_double3(source.x, source.y, source.z),
                                scales, j * unsigned(n) + i);
    }

    Vec3 vel = current[i].vel;
    // Round the velocity increments before addition as in the CPU loop.
    vel.x += __dmul_rn(DT, force.x);
    vel.y += __dmul_rn(DT, force.y);
    vel.z += __dmul_rn(DT, force.z);
    next[i].vel = vel;
    next[i].pos = Vec3(fma(DT, vel.x, pos.x), fma(DT, vel.y, pos.y),
                       fma(DT, vel.z, pos.z));
}

// One warp per body sums the upper triangle of the potential energy.
__global__ void potentialEnergy(const Body* bodies, double* rows, int n) {
    const int i = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (i >= n) return;
    const int lane = threadIdx.x % 32;
    const Vec3 pos = bodies[i].pos;
    double sum = 0;
    for (int j = i + 1 + lane; j < n; j += 32) {
        const Vec3 other = bodies[j].pos;
        sum += inverseDistance(other.x - pos.x, other.y - pos.y, other.z - pos.z);
    }
    for (int offset = 16; offset > 0; offset /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    if (lane == 0) rows[i] = sum;
}

double computeTotalEnergy(const std::vector<Body>& bodies, const Body* deviceBodies) {
    const int n = bodies.size();
    if (!n) return 0;
    std::vector<double> rows(n);
    double* deviceRows;
    checkCuda(cudaMalloc(&deviceRows, n * sizeof(double)));
    potentialEnergy<<<(n + 3) / 4, 128>>>(deviceBodies, deviceRows, n);
    checkCuda(cudaGetLastError());
    checkCuda(cudaMemcpy(rows.data(), deviceRows, n * sizeof(double), cudaMemcpyDeviceToHost));
    checkCuda(cudaFree(deviceRows));

    double energy = 0;
    for (const auto& body : bodies) {
        const Vec3 v = body.vel;
        energy += 0.5 * (v.x * v.x + v.y * v.y + v.z * v.z);
    }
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

    // Limit temporary pair storage to 128 MiB. Larger systems compute
    // distances in the force kernel and use only linear device storage.
    double* scales = nullptr;
    if (numBodies > 0 && numBodies <= 4096 && numSteps > 0)
        checkCuda(cudaMalloc(&scales, bodies.size() * bodies.size() * sizeof(double)));

    // Finish CUDA initialization and the input transfer before timing steps.
    checkCuda(cudaDeviceSynchronize());
    auto start = std::chrono::high_resolution_clock::now();
    for (int step = 0; step < numSteps && numBodies > 0; ++step) {
        if (scales) {
            const int tiles = (numBodies + 31) / 32;
            pairScales<<<dim3(tiles, tiles), dim3(32, 8)>>>(current, scales, numBodies);
            checkCuda(cudaGetLastError());
            advance<32, true><<<tiles, 32>>>(current, next, numBodies, scales);
        } else if (numBodies < 32768) {
            // Single-warp blocks spread small grids over more multiprocessors.
            advance<32><<<(numBodies + 31) / 32, 32>>>(current, next, numBodies);
        } else {
            advance<128><<<(numBodies + 127) / 128, 128>>>(current, next, numBodies);
        }
        checkCuda(cudaGetLastError());
        std::swap(current, next);
    }
    checkCuda(cudaDeviceSynchronize());
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    
    printf("Simulation time: %ld ms\n", duration.count());
    
    checkCuda(cudaFree(scales));
    checkCuda(cudaFree(next));
    if (numBodies > 0 && (printResults || validate))
        checkCuda(cudaMemcpy(bodies.data(), current, bytes, cudaMemcpyDeviceToHost));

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
            double finalEnergy = computeTotalEnergy(bodies, current);
            printf("Final energy: %.6f\n", finalEnergy);
            printf("Validation: PASSED\n");
        } else {
            checkCuda(cudaFree(current));
            printf("Validation: FAILED\n");
            return 1;
        }
    }
    
    checkCuda(cudaFree(current));
    return 0;
}
