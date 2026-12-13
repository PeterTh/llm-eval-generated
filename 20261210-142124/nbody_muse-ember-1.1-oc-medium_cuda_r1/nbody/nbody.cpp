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
// CUDA n-body step.
//
// One thread per body. Positions are ping-ponged between two device buffers:
// the kernel reads positions from the input buffer (the snapshot at the start
// of the step, exactly as the serial code does) and writes the updated
// positions to the output buffer, so no thread can observe another body's
// new position while forces are still being computed. Velocities are updated
// in place (they are not read by the force loop). This fuses the original
// computeForces() + integrateBodies() into a single kernel launch per step
// with no intra-step race.
//
// Data layout on the device is Structure-of-Arrays (separate x/y/z arrays for
// position and velocity) so that the cooperative tile loads and the per-body
// loads/stores are fully coalesced.
//
// Force accumulation for body i visits j = 0..n-1 in the same sequential order
// and with the same double-precision expression as the serial implementation,
// preserving its summation semantics.
//
// Positions for a tile of bodies are staged in shared memory: each block
// cooperatively loads a tile once and every thread in the block reuses it for
// its own force accumulation (a shared-memory broadcast read).
// ---------------------------------------------------------------------------

// The block (tile) size is selected at launch time: small blocks spread
// work over more SMs when n is small, larger blocks are marginally better
// for very large n. Both instantiations compute identical per-body sums.
template <int BLOCK>
__global__ void __launch_bounds__(BLOCK)
nbodyStepKernel(const double* __restrict__ pxIn,
                const double* __restrict__ pyIn,
                const double* __restrict__ pzIn,
                double* __restrict__ pxOut,
                double* __restrict__ pyOut,
                double* __restrict__ pzOut,
                double* __restrict__ vx,
                double* __restrict__ vy,
                double* __restrict__ vz,
                const int n)
{
    __shared__ double sx[BLOCK];
    __shared__ double sy[BLOCK];
    __shared__ double sz[BLOCK];

    const int tid = threadIdx.x;
    const int i = blockIdx.x * BLOCK + tid;
    const bool active = (i < n);

    double myx = 0.0, myy = 0.0, myz = 0.0;
    double myvx = 0.0, myvy = 0.0, myvz = 0.0;
    if (active) {
        myx = pxIn[i];
        myy = pyIn[i];
        myz = pzIn[i];
        myvx = vx[i];
        myvy = vy[i];
        myvz = vz[i];
    }

    double Fx = 0.0, Fy = 0.0, Fz = 0.0;

    for (int tileStart = 0; tileStart < n; tileStart += BLOCK) {
        const int idx = tileStart + tid;
        if (idx < n) {
            sx[tid] = pxIn[idx];
            sy[tid] = pyIn[idx];
            sz[tid] = pzIn[idx];
        }
        __syncthreads();

        const int tileEnd = min(tileStart + BLOCK, n);
#pragma unroll 8
        for (int j = tileStart; j < tileEnd; ++j) {
            const int tj = j - tileStart;
            const double dx = sx[tj] - myx;
            const double dy = sy[tj] - myy;
            const double dz = sz[tj] - myz;
            const double distSqr = dx * dx + dy * dy + dz * dz + SOFTENING;
            const double invDist = rsqrt(distSqr);
            const double invDist3 = invDist * invDist * invDist;

            Fx += dx * invDist3;
            Fy += dy * invDist3;
            Fz += dz * invDist3;
        }
        __syncthreads();
    }

    if (active) {
        myvx += DT * Fx;
        myvy += DT * Fy;
        myvz += DT * Fz;

        vx[i] = myvx;
        vy[i] = myvy;
        vz[i] = myvz;

        pxOut[i] = myx + myvx * DT;
        pyOut[i] = myy + myvy * DT;
        pzOut[i] = myz + myvz * DT;
    }
}

__global__ void warmupKernel() {}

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

#define CUDA_CHECK(expr)                                                       \
    do {                                                                       \
        const cudaError_t err_ = (expr);                                       \
        if (err_ != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,   \
                    cudaGetErrorString(err_));                                 \
            return 1;                                                          \
        }                                                                      \
    } while (0)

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

    if (numBodies < 0 || numSteps < 0) {
        fprintf(stderr, "Invalid negative argument\n");
        return 1;
    }
    const int n = numBodies;

    // Initialize bodies (identical initial conditions to the serial code)
    std::vector<Body> bodies(numBodies);
    randomizeBodies(bodies);

    if (n > 0) {
        // ---- Set up the (unconditional) CUDA execution -------------------
        // Deterministically use the first device; also avoids enumerating
        // every GPU in the system during runtime initialisation.
        setenv("CUDA_VISIBLE_DEVICES", "0", 0);
        int deviceCount = 0;
        CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
        if (deviceCount == 0) {
            fprintf(stderr, "No CUDA-capable device found\n");
            return 1;
        }
        CUDA_CHECK(cudaSetDevice(0));

        // Structure-of-Arrays host staging buffers.
        std::vector<double> hx(n), hy(n), hz(n), hvx(n), hvy(n), hvz(n);
        for (int i = 0; i < n; ++i) {
            hx[i]  = bodies[i].pos.x;
            hy[i]  = bodies[i].pos.y;
            hz[i]  = bodies[i].pos.z;
            hvx[i] = bodies[i].vel.x;
            hvy[i] = bodies[i].vel.y;
            hvz[i] = bodies[i].vel.z;
        }

        // One device allocation holding: posIn(3) + posOut(3) + vel(3) arrays.
        const size_t count = static_cast<size_t>(n);
        double* dBase = nullptr;
        CUDA_CHECK(cudaMalloc(&dBase, 9 * count * sizeof(double)));
        double* const dPxIn  = dBase + 0 * count;
        double* const dPyIn  = dBase + 1 * count;
        double* const dPzIn  = dBase + 2 * count;
        double* const dPxOut = dBase + 3 * count;
        double* const dPyOut = dBase + 4 * count;
        double* const dPzOut = dBase + 5 * count;
        double* const dVx    = dBase + 6 * count;
        double* const dVy    = dBase + 7 * count;
        double* const dVz    = dBase + 8 * count;

        CUDA_CHECK(cudaMemcpy(dPxIn, hx.data(),  count * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dPyIn, hy.data(),  count * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dPzIn, hz.data(),  count * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dVx,   hvx.data(), count * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dVy,   hvy.data(), count * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dVz,   hvz.data(), count * sizeof(double), cudaMemcpyHostToDevice));

        // Load the module / initialise the context before the timed region.
        warmupKernel<<<1, 1>>>();
        CUDA_CHECK(cudaDeviceSynchronize());

        // Ping-pong position buffers.
        double* pxIn = dPxIn;  double* pyIn = dPyIn;  double* pzIn = dPzIn;
        double* pxOut = dPxOut; double* pyOut = dPyOut; double* pzOut = dPzOut;

        // Run simulation
        auto start = std::chrono::high_resolution_clock::now();

        for (int step = 0; step < numSteps; ++step) {
            if (n <= 16384) {
                const int blocks = (n + 31) / 32;
                nbodyStepKernel<32><<<blocks, 32>>>(
                    pxIn, pyIn, pzIn, pxOut, pyOut, pzOut, dVx, dVy, dVz, n);
            } else {
                const int blocks = (n + 63) / 64;
                nbodyStepKernel<64><<<blocks, 64>>>(
                    pxIn, pyIn, pzIn, pxOut, pyOut, pzOut, dVx, dVy, dVz, n);
            }
            // Swap input/output position buffers for the next step.
            double* tmp;
            tmp = pxIn; pxIn = pxOut; pxOut = tmp;
            tmp = pyIn; pyIn = pyOut; pyOut = tmp;
            tmp = pzIn; pzIn = pzOut; pzOut = tmp;
        }

        CUDA_CHECK(cudaDeviceSynchronize());

        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

        printf("Simulation time: %ld ms\n", duration.count());

        // Copy final state back to the host AoS array used for reporting.
        CUDA_CHECK(cudaMemcpy(hx.data(),  pxIn, count * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hy.data(),  pyIn, count * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hz.data(),  pzIn, count * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hvx.data(), dVx,  count * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hvy.data(), dVy,  count * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hvz.data(), dVz,  count * sizeof(double), cudaMemcpyDeviceToHost));

        for (int i = 0; i < n; ++i) {
            bodies[i].pos.x = hx[i];
            bodies[i].pos.y = hy[i];
            bodies[i].pos.z = hz[i];
            bodies[i].vel.x = hvx[i];
            bodies[i].vel.y = hvy[i];
            bodies[i].vel.z = hvz[i];
        }

        CUDA_CHECK(cudaFree(dBase));
    } else {
        printf("Simulation time: 0 ms\n");
    }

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
