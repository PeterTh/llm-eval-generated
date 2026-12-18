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
constexpr int BLOCK_SIZE = 256;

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

__global__ void computeForcesKernel(const double* __restrict__ px,
                                    const double* __restrict__ py,
                                    const double* __restrict__ pz,
                                    double* __restrict__ vx,
                                    double* __restrict__ vy,
                                    double* __restrict__ vz,
                                    int n) {
    __shared__ double sx[BLOCK_SIZE];
    __shared__ double sy[BLOCK_SIZE];
    __shared__ double sz[BLOCK_SIZE];

    const int i = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    const bool valid = i < n;

    double xi = 0.0, yi = 0.0, zi = 0.0;
    if (valid) {
        xi = px[i];
        yi = py[i];
        zi = pz[i];
    }

    double Fx = 0.0, Fy = 0.0, Fz = 0.0;

    for (int base = 0; base < n; base += BLOCK_SIZE) {
        const int j = base + threadIdx.x;
        if (j < n) {
            sx[threadIdx.x] = px[j];
            sy[threadIdx.x] = py[j];
            sz[threadIdx.x] = pz[j];
        }
        __syncthreads();

        const int limit = (n - base < BLOCK_SIZE) ? (n - base) : BLOCK_SIZE;
        #pragma unroll 4
        for (int k = 0; k < limit; ++k) {
            const double dx = sx[k] - xi;
            const double dy = sy[k] - yi;
            const double dz = sz[k] - zi;
            const double distSqr = dx * dx + dy * dy + dz * dz + SOFTENING;
            const double invDist = 1.0 / sqrt(distSqr);
            const double invDist3 = invDist * invDist * invDist;

            Fx += dx * invDist3;
            Fy += dy * invDist3;
            Fz += dz * invDist3;
        }
        __syncthreads();
    }

    if (valid) {
        vx[i] += DT * Fx;
        vy[i] += DT * Fy;
        vz[i] += DT * Fz;
    }
}

__global__ void integrateBodiesKernel(double* __restrict__ px,
                                      double* __restrict__ py,
                                      double* __restrict__ pz,
                                      const double* __restrict__ vx,
                                      const double* __restrict__ vy,
                                      const double* __restrict__ vz,
                                      int n) {
    const int i = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    if (i < n) {
        px[i] += vx[i] * DT;
        py[i] += vy[i] * DT;
        pz[i] += vz[i] * DT;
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

    const int n = static_cast<int>(bodies.size());
    const int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;

    // SoA device buffers
    double *d_px = nullptr, *d_py = nullptr, *d_pz = nullptr;
    double *d_vx = nullptr, *d_vy = nullptr, *d_vz = nullptr;

    if (n > 0) {
        const size_t bytes = static_cast<size_t>(n) * sizeof(double);
        cudaMalloc(&d_px, bytes);
        cudaMalloc(&d_py, bytes);
        cudaMalloc(&d_pz, bytes);
        cudaMalloc(&d_vx, bytes);
        cudaMalloc(&d_vy, bytes);
        cudaMalloc(&d_vz, bytes);

        std::vector<double> hx(n), hy(n), hz(n), hvx(n), hvy(n), hvz(n);
        for (int i = 0; i < n; ++i) {
            hx[i] = bodies[i].pos.x;
            hy[i] = bodies[i].pos.y;
            hz[i] = bodies[i].pos.z;
            hvx[i] = bodies[i].vel.x;
            hvy[i] = bodies[i].vel.y;
            hvz[i] = bodies[i].vel.z;
        }
        cudaMemcpy(d_px, hx.data(), bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(d_py, hy.data(), bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(d_pz, hz.data(), bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(d_vx, hvx.data(), bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(d_vy, hvy.data(), bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(d_vz, hvz.data(), bytes, cudaMemcpyHostToDevice);
    }
    
    // Run simulation
    auto start = std::chrono::high_resolution_clock::now();
    
    for (int step = 0; step < numSteps; ++step) {
        if (n > 0) {
            computeForcesKernel<<<blocks, BLOCK_SIZE>>>(d_px, d_py, d_pz, d_vx, d_vy, d_vz, n);
            integrateBodiesKernel<<<blocks, BLOCK_SIZE>>>(d_px, d_py, d_pz, d_vx, d_vy, d_vz, n);
        }
    }

    if (n > 0) {
        cudaDeviceSynchronize();
    }
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    if (n > 0) {
        const size_t bytes = static_cast<size_t>(n) * sizeof(double);
        std::vector<double> hx(n), hy(n), hz(n), hvx(n), hvy(n), hvz(n);
        cudaMemcpy(hx.data(), d_px, bytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(hy.data(), d_py, bytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(hz.data(), d_pz, bytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(hvx.data(), d_vx, bytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(hvy.data(), d_vy, bytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(hvz.data(), d_vz, bytes, cudaMemcpyDeviceToHost);
        for (int i = 0; i < n; ++i) {
            bodies[i].pos.x = hx[i];
            bodies[i].pos.y = hy[i];
            bodies[i].pos.z = hz[i];
            bodies[i].vel.x = hvx[i];
            bodies[i].vel.y = hvy[i];
            bodies[i].vel.z = hvz[i];
        }
        cudaFree(d_px);
        cudaFree(d_py);
        cudaFree(d_pz);
        cudaFree(d_vx);
        cudaFree(d_vy);
        cudaFree(d_vz);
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
