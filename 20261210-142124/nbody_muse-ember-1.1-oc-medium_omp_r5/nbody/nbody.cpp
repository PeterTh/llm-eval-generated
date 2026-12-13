#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <omp.h>

#include "../common/results_output.hpp"

constexpr double SOFTENING = 1e-9;
constexpr double DT = 0.01;

// Structure-of-arrays layout: positions/velocities of successive bodies are
// contiguous, so the inner force loop streams them and each thread writes
// only its own contiguous chunk of velocities.
struct Bodies {
    std::vector<double> x, y, z;    // positions
    std::vector<double> vx, vy, vz; // velocities
    Bodies() = default;
    explicit Bodies(size_t n) : x(n), y(n), z(n), vx(n), vy(n), vz(n) {}
    size_t size() const { return x.size(); }
};

// Team size for the O(n^2) loops: keep roughly >= 32 bodies (hence >= 32*n
// inner iterations) per thread so barrier costs stay negligible relative to
// work, while never exceeding the threads available via OpenMP's runtime
// (OMP_NUM_THREADS / online CPUs). The parallel region is always entered;
// only its team is sized to the problem.
int teamSizeFor(size_t n) {
    const int maxThreads = omp_get_max_threads();
    size_t desired = n / 32;
    if (desired < 1) desired = 1;
    if (desired > static_cast<size_t>(maxThreads)) desired = static_cast<size_t>(maxThreads);
    return static_cast<int>(desired);
}

void randomizeBodies(Bodies& bodies, unsigned int seed = 42) {
    // Kept serial: rand_r consumes one shared seed sequence, so the order
    // (x,y,z,vx,vy,vz per body) reproduces the original initialization exactly.
    const size_t n = bodies.size();
    for (size_t i = 0; i < n; ++i) {
        bodies.x[i]  = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        bodies.y[i]  = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        bodies.z[i]  = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        bodies.vx[i] = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        bodies.vy[i] = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        bodies.vz[i] = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
    }
}

// Must be called inside an OpenMP parallel region (once per step). Each
// thread owns a disjoint range of bodies i: it writes only vel[i] and only
// reads positions, which are not modified during this phase. The inner loop
// over j stays sequential and in the original order, so every body's force
// sum is accumulated identically regardless of thread count (bit-exact).
// The implicit barrier at the end of the worksharing loop separates this
// phase from position updates.
// Tree vectorization is disabled for this function only: with the SoA layout
// the compiler would otherwise vectorize the j-loop and reassociate the
// Fx/Fy/Fz sums across lanes, changing results in the last bits. Keeping the
// loop scalar preserves the original accumulation order exactly; parallelism
// comes from the outer loop over bodies.
#pragma GCC push_options
#pragma GCC optimize("no-tree-vectorize")
void computeForces(Bodies& bodies) {
    const size_t n = bodies.size();
    const double* __restrict__ px = bodies.x.data();
    const double* __restrict__ py = bodies.y.data();
    const double* __restrict__ pz = bodies.z.data();
    double* __restrict__ vx = bodies.vx.data();
    double* __restrict__ vy = bodies.vy.data();
    double* __restrict__ vz = bodies.vz.data();

#pragma omp for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        const double xi = px[i], yi = py[i], zi = pz[i];
        double Fx = 0.0, Fy = 0.0, Fz = 0.0;

        for (size_t j = 0; j < n; ++j) {
            const double dx = px[j] - xi;
            const double dy = py[j] - yi;
            const double dz = pz[j] - zi;
            const double distSqr = dx * dx + dy * dy + dz * dz + SOFTENING;
            const double invDist = 1.0 / std::sqrt(distSqr);
            const double invDist3 = invDist * invDist * invDist;

            Fx += dx * invDist3;
            Fy += dy * invDist3;
            Fz += dz * invDist3;
        }

        vx[i] += DT * Fx;
        vy[i] += DT * Fy;
        vz[i] += DT * Fz;
    }
}
#pragma GCC pop_options

// Must be called inside the same parallel region, after computeForces.
// Element-wise and disjoint per body; the implicit barrier at the end
// guarantees all positions are updated before the next step reads them.
void integrateBodies(Bodies& bodies) {
    const size_t n = bodies.size();
    double* __restrict__ px = bodies.x.data();
    double* __restrict__ py = bodies.y.data();
    double* __restrict__ pz = bodies.z.data();
    const double* __restrict__ vx = bodies.vx.data();
    const double* __restrict__ vy = bodies.vy.data();
    const double* __restrict__ vz = bodies.vz.data();

#pragma omp for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        px[i] += vx[i] * DT;
        py[i] += vy[i] * DT;
        pz[i] += vz[i] * DT;
    }
}

double computeTotalEnergy(const Bodies& bodies) {
    double energy = 0.0;
    const size_t n = bodies.size();
    const double* __restrict__ px = bodies.x.data();
    const double* __restrict__ py = bodies.y.data();
    const double* __restrict__ pz = bodies.z.data();
    const double* __restrict__ vx = bodies.vx.data();
    const double* __restrict__ vy = bodies.vy.data();
    const double* __restrict__ vz = bodies.vz.data();

    const int teams = teamSizeFor(n);

    // Kinetic energy (assuming unit mass)
#pragma omp parallel for num_threads(teams) reduction(+:energy) schedule(static)
    for (size_t i = 0; i < n; ++i) {
        energy += 0.5 * (vx[i] * vx[i] + vy[i] * vy[i] + vz[i] * vz[i]);
    }

    // Potential energy (assuming unit mass for all bodies); each (i,j)
    // pair is visited exactly once, so the reduction only reorders addition.
#pragma omp parallel for num_threads(teams) reduction(+:energy) schedule(static)
    for (size_t i = 0; i < n; ++i) {
        const double xi = px[i], yi = py[i], zi = pz[i];
        double pairEnergy = 0.0;
        for (size_t j = i + 1; j < n; ++j) {
            const double dx = px[j] - xi;
            const double dy = py[j] - yi;
            const double dz = pz[j] - zi;
            const double dist = std::sqrt(dx * dx + dy * dy + dz * dz + SOFTENING);
            pairEnergy -= 1.0 / dist;
        }
        energy += pairEnergy;
    }

    return energy;
}

// Validate that simulation produces finite, reasonable values
bool validateSimulation(const Bodies& bodies) {
    const size_t n = bodies.size();
    for (size_t i = 0; i < n; ++i) {
        // Check for NaN or Inf values
        if (!std::isfinite(bodies.x[i]) || !std::isfinite(bodies.y[i]) || !std::isfinite(bodies.z[i]) ||
            !std::isfinite(bodies.vx[i]) || !std::isfinite(bodies.vy[i]) || !std::isfinite(bodies.vz[i])) {
            printf("Validation failed: found NaN or Inf value in body state\n");
            return false;
        }

        // Check for extreme values (bodies shouldn't fly off to infinity)
        const double maxPos = 1e6;
        const double maxVel = 1e6;
        if (std::abs(bodies.x[i]) > maxPos || std::abs(bodies.y[i]) > maxPos || std::abs(bodies.z[i]) > maxPos) {
            printf("Validation failed: body position exceeds reasonable bounds\n");
            return false;
        }
        if (std::abs(bodies.vx[i]) > maxVel || std::abs(bodies.vy[i]) > maxVel || std::abs(bodies.vz[i]) > maxVel) {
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
    Bodies bodies(static_cast<size_t>(numBodies));
    randomizeBodies(bodies);

    // Run simulation. A single persistent parallel region spans all steps:
    // worksharing barriers between computeForces and integrateBodies (and
    // between steps) preserve the original phase semantics -- all forces
    // are computed from the positions at the start of the step before any
    // position is updated -- without re-forking threads each step.
    // schedule(static) is used throughout: every body costs the same inner
    // loop, so static partitioning is balanced with minimal overhead.
    auto start = std::chrono::high_resolution_clock::now();

#pragma omp parallel num_threads(teamSizeFor(bodies.size()))
    {
        for (int step = 0; step < numSteps; ++step) {
            computeForces(bodies);
            integrateBodies(bodies);
        }
    }

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    printf("Simulation time: %ld ms\n", duration.count());

    // Print results for external validation
    if (printResults) {
        // Serialize body positions and velocities for hashing
        std::vector<double> bodyData;
        bodyData.reserve(static_cast<size_t>(numBodies) * 6);
        for (size_t i = 0; i < bodies.size(); ++i) {
            bodyData.push_back(bodies.x[i]);
            bodyData.push_back(bodies.y[i]);
            bodyData.push_back(bodies.z[i]);
            bodyData.push_back(bodies.vx[i]);
            bodyData.push_back(bodies.vy[i]);
            bodyData.push_back(bodies.vz[i]);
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
