#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <string>
#include <vector>

#include <omp.h>
#include <sched.h>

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

// Parallelised over i only. During this phase positions are read-only and
// each thread writes only velocities[i] for its own i, so there are no races.
// schedule(static) gives every thread an equal-work contiguous chunk, keeps
// the same chunk (hence the same cache/NUMA locality) across all steps, and
// avoids an atomic scheduling counter. The implicit barrier at the end of
// the omp for preserves the original semantics: all velocities are updated
// from the positions at the start of the step before any position changes.
// The floating-point expressions and their order are intentionally left
// exactly as in the original code: each body's force is then bitwise
// identical for any thread count (this chaotic system amplifies even 1-ulp
// reassociation differences over steps, which would change the result
// hash). Must be called by all threads of the enclosing parallel region.
void computeForces(std::vector<Body>& bodies) {
    const size_t n = bodies.size();
    #pragma omp for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        double Fx = 0.0, Fy = 0.0, Fz = 0.0;
        for (size_t j = 0; j < n; ++j) {
            if (j + 32 < n) __builtin_prefetch(&bodies[j + 32].pos.x, 0, 3);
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
    #pragma omp for schedule(static)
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
    
    // Potential energy (assuming unit mass for all bodies). Each (i,j) pair
    // contributes -1/dist exactly once; parallelised over i with a reduction
    // (and a SIMD reduction over j within each row).
    #pragma omp parallel for reduction(+ : energy) schedule(static)
    for (size_t i = 0; i < n; ++i) {
        double pairEnergy = 0.0;
        const double xi = bodies[i].pos.x;
        const double yi = bodies[i].pos.y;
        const double zi = bodies[i].pos.z;
        #pragma omp simd reduction(+ : pairEnergy)
        for (size_t j = i + 1; j < n; ++j) {
            const double dx = bodies[j].pos.x - xi;
            const double dy = bodies[j].pos.y - yi;
            const double dz = bodies[j].pos.z - zi;
            const double dist = std::sqrt(dx * dx + dy * dy + dz * dz + SOFTENING);
            pairEnergy -= 1.0 / dist;
        }
        energy += pairEnergy;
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

// Number of physical cores among the CPUs this process may run on (SMT
// siblings share a core_id and are de-duplicated). Falls back to the logical
// count if topology information is unavailable. Running more threads than
// physical cores only adds barrier cost and FP-unit contention here, since
// the kernel is bound by sqrt/div throughput.
int physicalCoresAvailable(int logicalCount) {
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof(set), &set) != 0) {
        return logicalCount;
    }
    std::set<long long> cores;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, &set)) continue;
        const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/";
        auto readId = [](const std::string& path, long long& value) {
            std::ifstream in(path);
            return in && (in >> value);
        };
        long long pkg = 0, core = 0;
        if (readId(base + "physical_package_id", pkg) && readId(base + "core_id", core)) {
            cores.insert(pkg * 1000003LL + core);
        }
    }
    if (cores.empty()) {
        return logicalCount;
    }
    return std::min(logicalCount, static_cast<int>(cores.size()));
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
    
    // Run simulation. One persistent team for the whole run avoids repeated
    // fork/join overhead per step -- significant for small body counts where
    // a step is only a few ms serially. The omp for constructs inside
    // computeForces/integrateBodies are encountered uniformly by all threads.
    int numThreads = std::min(omp_get_max_threads(), physicalCoresAvailable(omp_get_max_threads()));
    // Cap the team so each thread still gets enough O(n^2) work to amortise
    // barrier costs (never above what the user requested via OMP_NUM_THREADS).
    const long long interactions = static_cast<long long>(numBodies) * numBodies;
    while (numThreads > 1 && interactions / numThreads < 32768) {
        --numThreads;
    }

    auto start = std::chrono::high_resolution_clock::now();

    #pragma omp parallel num_threads(numThreads) proc_bind(spread)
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
