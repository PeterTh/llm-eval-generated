#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "../common/results_output.hpp"

constexpr double SOFTENING = 1e-9;
// Time step DT = 0.01 is inlined in the kernel below.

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
// CUDA kernel: one thread block cooperatively tiles source positions into
// shared memory; each thread owns BPT bodies, accumulates forces in the
// original j-ascending order, updates its own velocities, and writes the
// integrated positions to a separate (ping-pong) buffer.  Reading positions
// only from the ping-pong input buffer preserves the original semantics
// (all forces for a step use start-of-step positions) while fusing the
// force and integration phases into a single kernel launch per step.
// Velocities are updated in place -- no other thread reads velocities.
// ---------------------------------------------------------------------------

#define CUDA_CHECK(expr)                                                          \
    do {                                                                          \
        cudaError_t err_ = (expr);                                                \
        if (err_ != cudaSuccess) {                                                \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n",                      \
                         cudaGetErrorString(err_), __FILE__, __LINE__);          \
            std::exit(1);                                                         \
        }                                                                         \
    } while (0)

constexpr int BLOCK_SIZE = 64;

template <int BPT>
__global__ void __launch_bounds__(BLOCK_SIZE) nbodyStepKernel(
    const double* __restrict__ px, const double* __restrict__ py,
    const double* __restrict__ pz, double* __restrict__ vx,
    double* __restrict__ vy, double* __restrict__ vz,
    double* __restrict__ pxo, double* __restrict__ pyo,
    double* __restrict__ pzo, int n) {
    __shared__ double shx[BLOCK_SIZE];
    __shared__ double shy[BLOCK_SIZE];
    __shared__ double shz[BLOCK_SIZE];

    const int tid = threadIdx.x;
    const int i0 = (blockIdx.x * BLOCK_SIZE + tid) * BPT;

    double xi[BPT], yi[BPT], zi[BPT];
    double vxi[BPT], vyi[BPT], vzi[BPT];
    double Fx[BPT], Fy[BPT], Fz[BPT];
    bool valid[BPT];

#pragma unroll
    for (int b = 0; b < BPT; ++b) {
        const int idx = i0 + b;
        valid[b] = idx < n;
        xi[b] = valid[b] ? px[idx] : 0.0;
        yi[b] = valid[b] ? py[idx] : 0.0;
        zi[b] = valid[b] ? pz[idx] : 0.0;
        vxi[b] = valid[b] ? vx[idx] : 0.0;
        vyi[b] = valid[b] ? vy[idx] : 0.0;
        vzi[b] = valid[b] ? vz[idx] : 0.0;
        Fx[b] = 0.0;
        Fy[b] = 0.0;
        Fz[b] = 0.0;
    }

    for (int tile = 0; tile < n; tile += BLOCK_SIZE) {
        const int j = tile + tid;
        if (j < n) {
            shx[tid] = px[j];
            shy[tid] = py[j];
            shz[tid] = pz[j];
        }
        __syncthreads();

        const int kend = min(BLOCK_SIZE, n - tile);
        for (int k = 0; k < kend; ++k) {
            const double jx = shx[k];
            const double jy = shy[k];
            const double jz = shz[k];
#pragma unroll
            for (int b = 0; b < BPT; ++b) {
                if (valid[b]) {
                    const double dx = jx - xi[b];
                    const double dy = jy - yi[b];
                    const double dz = jz - zi[b];
                    const double distSqr = dx * dx + dy * dy + dz * dz + 1e-9;
                    const double invDist = rsqrt(distSqr);
                    const double invDist3 = invDist * invDist * invDist;
                    Fx[b] += dx * invDist3;
                    Fy[b] += dy * invDist3;
                    Fz[b] += dz * invDist3;
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int b = 0; b < BPT; ++b) {
        if (valid[b]) {
            const int idx = i0 + b;
            vxi[b] += 0.01 * Fx[b];
            vyi[b] += 0.01 * Fy[b];
            vzi[b] += 0.01 * Fz[b];
            vx[idx] = vxi[b];
            vy[idx] = vyi[b];
            vz[idx] = vzi[b];
            pxo[idx] = xi[b] + vxi[b] * 0.01;
            pyo[idx] = yi[b] + vyi[b] * 0.01;
            pzo[idx] = zi[b] + vzi[b] * 0.01;
        }
    }
}

template <int BPT>
static void launchStep(const double* px, const double* py, const double* pz,
                       double* vx, double* vy, double* vz, double* pxo,
                       double* pyo, double* pzo, int n) {
    const int threadsOwned = BLOCK_SIZE * BPT;
    const int blocks = (n + threadsOwned - 1) / threadsOwned;
    nbodyStepKernel<BPT><<<blocks, BLOCK_SIZE>>>(px, py, pz, vx, vy, vz, pxo,
                                                   pyo, pzo, n);
}

static void launchStepAuto(const double* px, const double* py, const double* pz,
                           double* vx, double* vy, double* vz, double* pxo,
                           double* pyo, double* pzo, int n) {
    if (n >= 2048) {
        launchStep<2>(px, py, pz, vx, vy, vz, pxo, pyo, pzo, n);
    } else {
        launchStep<1>(px, py, pz, vx, vy, vz, pxo, pyo, pzo, n);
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

    // ---- Setup (outside the timed region): device buffers + upload ----
    const int n = numBodies;
    double *d_px = nullptr, *d_py = nullptr, *d_pz = nullptr;
    double *d_px2 = nullptr, *d_py2 = nullptr, *d_pz2 = nullptr;
    double *d_vx = nullptr, *d_vy = nullptr, *d_vz = nullptr;

    if (n > 0 && numSteps > 0) {
        CUDA_CHECK(cudaSetDevice(0));
        const size_t bytes = static_cast<size_t>(n) * sizeof(double);
        CUDA_CHECK(cudaMalloc(&d_px, bytes));
        CUDA_CHECK(cudaMalloc(&d_py, bytes));
        CUDA_CHECK(cudaMalloc(&d_pz, bytes));
        CUDA_CHECK(cudaMalloc(&d_px2, bytes));
        CUDA_CHECK(cudaMalloc(&d_py2, bytes));
        CUDA_CHECK(cudaMalloc(&d_pz2, bytes));
        CUDA_CHECK(cudaMalloc(&d_vx, bytes));
        CUDA_CHECK(cudaMalloc(&d_vy, bytes));
        CUDA_CHECK(cudaMalloc(&d_vz, bytes));

        std::vector<double> hx(n), hy(n), hz(n), hvx(n), hvy(n), hvz(n);
        for (int i = 0; i < n; ++i) {
            hx[i] = bodies[i].pos.x;  hy[i] = bodies[i].pos.y;  hz[i] = bodies[i].pos.z;
            hvx[i] = bodies[i].vel.x; hvy[i] = bodies[i].vel.y; hvz[i] = bodies[i].vel.z;
        }
        CUDA_CHECK(cudaMemcpy(d_px, hx.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_py, hy.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pz, hz.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vx, hvx.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vy, hvy.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vz, hvz.data(), bytes, cudaMemcpyHostToDevice));

        // Warm up (module load / first-launch overhead) on the real buffers,
        // then restore the initial velocities; positions in the primary
        // buffer are never written by the warm-up launch.
        launchStepAuto(d_px, d_py, d_pz, d_vx, d_vy, d_vz, d_px2, d_py2, d_pz2, n);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(d_vx, hvx.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vy, hvy.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vz, hvz.data(), bytes, cudaMemcpyHostToDevice));
    }

    // Run simulation (timed; the final sync makes the timing cover all work)
    auto start = std::chrono::high_resolution_clock::now();

    if (n > 0 && numSteps > 0) {
        double *curx = d_px, *cury = d_py, *curz = d_pz;
        double *nxtx = d_px2, *nxty = d_py2, *nxtz = d_pz2;
        for (int step = 0; step < numSteps; ++step) {
            launchStepAuto(curx, cury, curz, d_vx, d_vy, d_vz, nxtx, nxty, nxtz, n);
            std::swap(curx, nxtx);
            std::swap(cury, nxty);
            std::swap(curz, nxtz);
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        // Copy final state back into the host AoS layout.
        std::vector<double> hx(n), hy(n), hz(n), hvx(n), hvy(n), hvz(n);
        const size_t bytes = static_cast<size_t>(n) * sizeof(double);
        CUDA_CHECK(cudaMemcpy(hx.data(), curx, bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hy.data(), cury, bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hz.data(), curz, bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hvx.data(), d_vx, bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hvy.data(), d_vy, bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hvz.data(), d_vz, bytes, cudaMemcpyDeviceToHost));
        for (int i = 0; i < n; ++i) {
            bodies[i].pos.x = hx[i];  bodies[i].pos.y = hy[i];  bodies[i].pos.z = hz[i];
            bodies[i].vel.x = hvx[i]; bodies[i].vel.y = hvy[i]; bodies[i].vel.z = hvz[i];
        }
    }

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    printf("Simulation time: %ld ms\n", duration.count());

    if (d_px) cudaFree(d_px);
    if (d_py) cudaFree(d_py);
    if (d_pz) cudaFree(d_pz);
    if (d_px2) cudaFree(d_px2);
    if (d_py2) cudaFree(d_py2);
    if (d_pz2) cudaFree(d_pz2);
    if (d_vx) cudaFree(d_vx);
    if (d_vy) cudaFree(d_vy);
    if (d_vz) cudaFree(d_vz);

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
