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

__device__ constexpr double DEV_SOFTENING = 1e-9;
__device__ constexpr double DEV_DT = 0.01;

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

// One thread per body: computes forces sequentially over j (preserving the
// original summation order) and fuses velocity/position integration.
__global__ void nbodyStepKernel(
    const double* __restrict__ px,
    const double* __restrict__ py,
    const double* __restrict__ pz,
    const double* __restrict__ vx,
    const double* __restrict__ vy,
    const double* __restrict__ vz,
    double* __restrict__ npx,
    double* __restrict__ npy,
    double* __restrict__ npz,
    double* __restrict__ nvx,
    double* __restrict__ nvy,
    double* __restrict__ nvz,
    int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const double pxi = px[i];
    const double pyi = py[i];
    const double pzi = pz[i];

    double Fx = 0.0, Fy = 0.0, Fz = 0.0;

    #pragma unroll 4
    for (int j = 0; j < n; ++j) {
        const double dx = px[j] - pxi;
        const double dy = py[j] - pyi;
        const double dz = pz[j] - pzi;
        const double distSqr = dx * dx + dy * dy + dz * dz + DEV_SOFTENING;
        const double invDist = 1.0 / sqrt(distSqr);
        const double invDist3 = invDist * invDist * invDist;

        Fx += dx * invDist3;
        Fy += dy * invDist3;
        Fz += dz * invDist3;
    }

    const double nvxi = vx[i] + DEV_DT * Fx;
    const double nvyi = vy[i] + DEV_DT * Fy;
    const double nvzi = vz[i] + DEV_DT * Fz;

    nvx[i] = nvxi;
    nvy[i] = nvyi;
    nvz[i] = nvzi;
    npx[i] = pxi + nvxi * DEV_DT;
    npy[i] = pyi + nvyi * DEV_DT;
    npz[i] = pzi + nvzi * DEV_DT;
}

void computeForces(std::vector<Body>& bodies) {
    const size_t n = bodies.size();
    
    for (size_t i = 0; i < n; ++i) {
        double Fx = 0.0, Fy = 0.0, Fz = 0.0;
        
        for (size_t j = 0; j < n; ++j) {
            const double dx = bodies[j].pos.x - bodies[i].pos.x;
            const double dy = bodies[j].pos.y - bodies[i].pos.y;
            const double dz = bodies[j].pos.z - bodies[i].pos.z;
            const double distSqr = dx * dx + dy * dy + dz * dz + SOFTENING;
            const double invDist = 1.0 / std::sqrt(distSqr);
            const double invDist3 = invDist * invDist * invDist;
            
            Fx += dx * invDist3;
            Fy += dy * invDist3;
            Fz += dz * invDist3;
        }
        
        bodies[i].vel.x += DT * Fx;
        bodies[i].vel.y += DT * Fy;
        bodies[i].vel.z += DT * Fz;
    }
}

void integrateBodies(std::vector<Body>& bodies) {
    for (auto& body : bodies) {
        body.pos.x += body.vel.x * DT;
        body.pos.y += body.vel.y * DT;
        body.pos.z += body.vel.z * DT;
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
    
    // Initialize bodies
    std::vector<Body> bodies(numBodies);
    randomizeBodies(bodies);
    
    const size_t n = bodies.size();
    const size_t bufferFloats = 6 * n;
    const size_t totalFloats = 2 * bufferFloats;
    double* dmem = nullptr;

    // Pack bodies into SoA layout for coalesced access on the GPU.
    std::vector<double> hostData(totalFloats, 0.0);
    for (size_t i = 0; i < n; ++i) {
        hostData[0 * n + i] = bodies[i].pos.x;
        hostData[1 * n + i] = bodies[i].pos.y;
        hostData[2 * n + i] = bodies[i].pos.z;
        hostData[3 * n + i] = bodies[i].vel.x;
        hostData[4 * n + i] = bodies[i].vel.y;
        hostData[5 * n + i] = bodies[i].vel.z;
    }

    if (n > 0 && numSteps > 0) {
        if (cudaMalloc(&dmem, totalFloats * sizeof(double)) != cudaSuccess) {
            fprintf(stderr, "CUDA error: failed to allocate device memory\n");
            return 1;
        }
        if (cudaMemcpy(dmem, hostData.data(), bufferFloats * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess) {
            fprintf(stderr, "CUDA error: failed to copy input data to device\n");
            cudaFree(dmem);
            return 1;
        }
    }

    const int threadsPerBlock = 32;
    const int numBlocks = static_cast<int>((n + threadsPerBlock - 1) / threadsPerBlock);

    // Run simulation
    auto start = std::chrono::high_resolution_clock::now();
    
    for (int step = 0; step < numSteps && n > 0; ++step) {
        const double* src = dmem + (step % 2) * bufferFloats;
        double* dst = dmem + ((step + 1) % 2) * bufferFloats;

        nbodyStepKernel<<<numBlocks, threadsPerBlock>>>(
            src + 0 * n, src + 1 * n, src + 2 * n,
            src + 3 * n, src + 4 * n, src + 5 * n,
            dst + 0 * n, dst + 1 * n, dst + 2 * n,
            dst + 3 * n, dst + 4 * n, dst + 5 * n,
            static_cast<int>(n));
    }

    if (n > 0 && numSteps > 0) {
        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) {
            fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
            cudaFree(dmem);
            return 1;
        }
        const size_t finalBuffer = static_cast<size_t>(numSteps % 2) * bufferFloats;
        err = cudaMemcpy(hostData.data(), dmem + finalBuffer, bufferFloats * sizeof(double), cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) {
            fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
            cudaFree(dmem);
            return 1;
        }
        cudaFree(dmem);
    }
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    
    if (n > 0 && numSteps > 0) {
        for (size_t i = 0; i < n; ++i) {
            bodies[i].pos.x = hostData[0 * n + i];
            bodies[i].pos.y = hostData[1 * n + i];
            bodies[i].pos.z = hostData[2 * n + i];
            bodies[i].vel.x = hostData[3 * n + i];
            bodies[i].vel.y = hostData[4 * n + i];
            bodies[i].vel.z = hostData[5 * n + i];
        }
    }
    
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
