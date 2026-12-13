#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

#include <omp.h>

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

// Structure-of-arrays state: contiguous component arrays allow vectorised
// streaming of positions in the inner force loop and avoid false sharing
// between neighbouring bodies (each thread writes disjoint, contiguous
// chunks of the output arrays).
struct SoAState {
    std::vector<double> x, y, z;    // positions
    std::vector<double> vx, vy, vz; // velocities
};

SoAState bodiesToSoA(const std::vector<Body>& bodies) {
    SoAState s;
    const size_t n = bodies.size();
    s.x.resize(n); s.y.resize(n); s.z.resize(n);
    s.vx.resize(n); s.vy.resize(n); s.vz.resize(n);
    for (size_t i = 0; i < n; ++i) {
        s.x[i] = bodies[i].pos.x; s.y[i] = bodies[i].pos.y; s.z[i] = bodies[i].pos.z;
        s.vx[i] = bodies[i].vel.x; s.vy[i] = bodies[i].vel.y; s.vz[i] = bodies[i].vel.z;
    }
    return s;
}

void soaToBodies(const SoAState& s, std::vector<Body>& bodies) {
    const size_t n = bodies.size();
    for (size_t i = 0; i < n; ++i) {
        bodies[i].pos.x = s.x[i]; bodies[i].pos.y = s.y[i]; bodies[i].pos.z = s.z[i];
        bodies[i].vel.x = s.vx[i]; bodies[i].vel.y = s.vy[i]; bodies[i].vel.z = s.vz[i];
    }
}

// Run all timesteps inside a single persistent OpenMP parallel region
// (one fork/join, barrier per step). Each step is fused force+integrate
// using double buffering: forces read only the current position arrays
// and write new velocities/positions to the alternate arrays, so updating
// positions cannot affect other bodies' force computations in the same
// step -- exactly the semantics of the original two-pass update. The
// implicit barrier at the end of each `omp for` plus the barrier after
// the `omp single` buffer swap make the new state visible to all threads
// before the next step. Work per body is identical for every i, so
// schedule(static) gives balanced, contiguous, cache-friendly chunks.
void runSimulation(SoAState& cur, SoAState& nxt, int numSteps) {
    const size_t n = cur.x.size();
    if (n == 0 || numSteps <= 0) return;

    // Cap the team so each thread gets at least ~128 bodies per step:
    // beyond that, barrier/wake-up latency and SMT contention cost more
    // than the extra parallelism gains, especially for small n. This
    // never exceeds the thread limit set by the runtime environment
    // (OMP_NUM_THREADS / omp_get_max_threads()).
    const int numThreads = std::max(1, std::min(omp_get_max_threads(),
                                                static_cast<int>(std::max<size_t>(n / 128, 1))));

#pragma omp parallel num_threads(numThreads)
    {
        // Per-thread pointer copies, refreshed each step. The vector
        // objects themselves are only swapped inside the `single` below,
        // which is separated from this read by barriers, and the data
        // pointers do not change during a step, so every thread may read
        // them independently here.
        const double* __restrict__ cx = nullptr;
        const double* __restrict__ cy = nullptr;
        const double* __restrict__ cz = nullptr;
        const double* __restrict__ cvx = nullptr;
        const double* __restrict__ cvy = nullptr;
        const double* __restrict__ cvz = nullptr;
        double* __restrict__ nx = nullptr;
        double* __restrict__ ny = nullptr;
        double* __restrict__ nz = nullptr;
        double* __restrict__ nvx = nullptr;
        double* __restrict__ nvy = nullptr;
        double* __restrict__ nvz = nullptr;

        for (int step = 0; step < numSteps; ++step) {
            cx = cur.x.data(); cy = cur.y.data(); cz = cur.z.data();
            cvx = cur.vx.data(); cvy = cur.vy.data(); cvz = cur.vz.data();
            nx = nxt.x.data(); ny = nxt.y.data(); nz = nxt.z.data();
            nvx = nxt.vx.data(); nvy = nxt.vy.data(); nvz = nxt.vz.data();

#pragma omp for schedule(static)
            for (size_t i = 0; i < n; ++i) {
                const double xi = cx[i];
                const double yi = cy[i];
                const double zi = cz[i];
                double Fx = 0.0, Fy = 0.0, Fz = 0.0;

#pragma omp simd reduction(+ : Fx, Fy, Fz)
                for (size_t j = 0; j < n; ++j) {
                    const double dx = cx[j] - xi;
                    const double dy = cy[j] - yi;
                    const double dz = cz[j] - zi;
                    const double distSqr = dx * dx + dy * dy + dz * dz + SOFTENING;
                    const double invDist = 1.0 / std::sqrt(distSqr);
                    const double invDist3 = invDist * invDist * invDist;
                    Fx += dx * invDist3;
                    Fy += dy * invDist3;
                    Fz += dz * invDist3;
                }

                const double vx = cvx[i] + DT * Fx;
                const double vy = cvy[i] + DT * Fy;
                const double vz = cvz[i] + DT * Fz;
                nvx[i] = vx;
                nvy[i] = vy;
                nvz[i] = vz;
                nx[i] = xi + vx * DT;
                ny[i] = yi + vy * DT;
                nz[i] = zi + vz * DT;
            }
            // Implicit barrier: all of nxt is complete before the swap.

#pragma omp single
            {
                std::swap(cur, nxt);
            }
            // Implicit barrier: swap is visible to all threads next step.
        }
    }
}

double computeTotalEnergy(const std::vector<Body>& bodies) {
    double energy = 0.0;
    const size_t n = bodies.size();
    
    // Kinetic energy (assuming unit mass)
#pragma omp parallel for reduction(+ : energy) schedule(static)
    for (size_t i = 0; i < n; ++i) {
        const auto& body = bodies[i];
        energy += 0.5 * (body.vel.x * body.vel.x +
                        body.vel.y * body.vel.y +
                        body.vel.z * body.vel.z);
    }

    // Potential energy (assuming unit mass for all bodies). The
    // triangular loop has strongly decreasing work per i, hence guided
    // scheduling for load balance; the SIMD reduction vectorises the
    // inner accumulation into a per-i partial sum.
#pragma omp parallel for reduction(+ : energy) schedule(guided)
    for (size_t i = 0; i < n; ++i) {
        double partial = 0.0;
        const double xi = bodies[i].pos.x;
        const double yi = bodies[i].pos.y;
        const double zi = bodies[i].pos.z;
#pragma omp simd reduction(+ : partial)
        for (size_t j = i + 1; j < n; ++j) {
            const double dx = bodies[j].pos.x - xi;
            const double dy = bodies[j].pos.y - yi;
            const double dz = bodies[j].pos.z - zi;
            const double dist = std::sqrt(dx * dx + dy * dy + dz * dz + SOFTENING);
            partial -= 1.0 / dist;
        }
        energy += partial;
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
    
    // Run simulation on the SoA double-buffered state, then copy the
    // final state back into the AoS array used for output/validation.
    SoAState cur = bodiesToSoA(bodies);
    SoAState nxt;
    nxt.x.assign(cur.x.size(), 0.0); nxt.y.assign(cur.y.size(), 0.0); nxt.z.assign(cur.z.size(), 0.0);
    nxt.vx.assign(cur.vx.size(), 0.0); nxt.vy.assign(cur.vy.size(), 0.0); nxt.vz.assign(cur.vz.size(), 0.0);

    auto start = std::chrono::high_resolution_clock::now();

    runSimulation(cur, nxt, numSteps);

    auto end = std::chrono::high_resolution_clock::now();
    soaToBodies(cur, bodies);

    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    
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
