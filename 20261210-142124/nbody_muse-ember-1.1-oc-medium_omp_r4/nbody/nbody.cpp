#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <omp.h>
#include <sched.h>

#include "../common/results_output.hpp"

constexpr double SOFTENING = 1e-9;
constexpr double DT = 0.01;

// Structure-of-arrays state. SoA keeps the three position components (the
// hot, read-only inner-loop data) in three dense streams instead of a
// 48-byte-strided array-of-structs, which improves cache-line utilisation,
// hardware prefetching and SIMD vectorisation of the force loop.
struct Bodies {
    std::unique_ptr<double[]> px, py, pz;  // positions
    std::unique_ptr<double[]> vx, vy, vz;  // velocities
    size_t n = 0;
};

// Choose the OpenMP team size for a problem of n bodies (O(n^2) work per
// step).  The parallel constructs are always used; this only sizes the
// team: never more than the runtime/affinity limit, never more than the
// number of physical cores (SMT siblings share the sqrt/divide ports this
// kernel is bound by, and a team spanning SMT siblings has much higher
// barrier latency here), and not so many threads that each gets too little
// work to amortise a barrier (n^2/T >= 2^16 inner iterations per step).
int chooseThreadCount(size_t n) {
    // System part (runtime limit, affinity, physical cores) is fixed for
    // the process; compute it once so /proc/cpuinfo parsing never happens
    // inside a timed region.
    static const long long systemCap = [] {
        long long threads = omp_get_max_threads();
        if (threads < 1) threads = 1;

        cpu_set_t set;
        if (sched_getaffinity(0, sizeof(set), &set) == 0) {
            const int aff = CPU_COUNT(&set);
            if (aff > 0 && aff < threads) threads = aff;
        }

        // Distinct physical cores from /proc/cpuinfo (best effort, Linux).
        {
            std::ifstream cpuinfo("/proc/cpuinfo");
            std::set<std::pair<long, long>> cores;
            long phys = -1, core = -1;
            std::string line;
            while (std::getline(cpuinfo, line)) {
                if (line.rfind("physical id", 0) == 0) {
                    const auto pos = line.find(':');
                    if (pos != std::string::npos) phys = std::atol(line.c_str() + pos + 1);
                } else if (line.rfind("core id", 0) == 0) {
                    const auto pos = line.find(':');
                    if (pos != std::string::npos) core = std::atol(line.c_str() + pos + 1);
                } else if (line.rfind("processor", 0) == 0) {
                    if (phys >= 0 && core >= 0) cores.emplace(phys, core);
                    phys = core = -1;
                }
            }
            if (phys >= 0 && core >= 0) cores.emplace(phys, core);
            if (!cores.empty() && static_cast<long long>(cores.size()) < threads)
                threads = static_cast<long long>(cores.size());
        }
        return threads;
    }();

    long long threads = systemCap;
    const __int128 work = static_cast<__int128>(n) * static_cast<__int128>(n);
    long long byWork = static_cast<long long>(work / 65536);
    if (byWork < 1) byWork = 1;
    if (byWork < threads) threads = byWork;
    return static_cast<int>(threads);
}

void randomizeBodies(Bodies& bodies, unsigned int seed = 42) {
    const size_t n = bodies.n;
    // Generate the random stream serially first, in exactly the same
    // rand_r() order as the original code, so initial conditions are
    // bit-identical.  Scattering into the (still uninitialised) SoA
    // arrays in parallel afterwards also gives good NUMA first-touch
    // placement: each thread first-touches the pages it will own.
    std::vector<double> rnd(6 * n);
    for (size_t i = 0; i < n; ++i) {
        rnd[6 * i + 0] = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        rnd[6 * i + 1] = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        rnd[6 * i + 2] = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        rnd[6 * i + 3] = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        rnd[6 * i + 4] = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        rnd[6 * i + 5] = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
    }

    double* __restrict__ px = bodies.px.get();
    double* __restrict__ py = bodies.py.get();
    double* __restrict__ pz = bodies.pz.get();
    double* __restrict__ vx = bodies.vx.get();
    double* __restrict__ vy = bodies.vy.get();
    double* __restrict__ vz = bodies.vz.get();
    const double* __restrict__ r = rnd.data();

#pragma omp parallel for schedule(static) num_threads(chooseThreadCount(n))
    for (size_t i = 0; i < n; ++i) {
        px[i] = r[6 * i + 0];
        py[i] = r[6 * i + 1];
        pz[i] = r[6 * i + 2];
        vx[i] = r[6 * i + 3];
        vy[i] = r[6 * i + 4];
        vz[i] = r[6 * i + 5];
    }
}

// All steps run inside a single persistent parallel region, removing
// repeated fork/join overhead.  Within each step the force loop and the
// integration loop are separated by the omp-for implicit barrier, exactly
// as in the serial code: every force must be computed from the positions
// at the start of the step before any position is updated.  (Integrating
// a body inside the force loop would corrupt the positions other threads
// are still reading forces from.)
//
// Parallelisation is over i (one independent force sum per body) with a
// static schedule: work per body is uniform (exactly n inner iterations),
// static contiguous chunks keep each thread's vel/pos slice in its local
// cache/NUMA node across steps and minimise false sharing to chunk
// boundaries only.  Each body updates only its own velocity, so there are
// no races and no atomics/reductions over bodies.
void simulate(Bodies& bodies, int numSteps) {
    const size_t n = bodies.n;
    double* __restrict__ px = bodies.px.get();
    double* __restrict__ py = bodies.py.get();
    double* __restrict__ pz = bodies.pz.get();
    double* __restrict__ vx = bodies.vx.get();
    double* __restrict__ vy = bodies.vy.get();
    double* __restrict__ vz = bodies.vz.get();
    const long long nll = static_cast<long long>(n);
    const int numThreads = chooseThreadCount(n);

#pragma omp parallel num_threads(numThreads)
    {
        for (int step = 0; step < numSteps; ++step) {
#pragma omp for schedule(static)
            for (long long i = 0; i < nll; ++i) {
                const double xi = px[i];
                const double yi = py[i];
                const double zi = pz[i];

                double Fx = 0.0, Fy = 0.0, Fz = 0.0;

#pragma omp simd reduction(+ : Fx, Fy, Fz)
                for (long long j = 0; j < nll; ++j) {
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
            // Implicit barrier: all forces computed from the positions at
            // the start of this step before any position is updated.

#pragma omp for schedule(static)
            for (long long i = 0; i < nll; ++i) {
                px[i] += vx[i] * DT;
                py[i] += vy[i] * DT;
                pz[i] += vz[i] * DT;
            }
            // Implicit barrier: all positions updated before next step.
        }
    }
}

double computeTotalEnergy(const Bodies& bodies) {
    const size_t n = bodies.n;
    const double* __restrict__ px = bodies.px.get();
    const double* __restrict__ py = bodies.py.get();
    const double* __restrict__ pz = bodies.pz.get();
    const double* __restrict__ vx = bodies.vx.get();
    const double* __restrict__ vy = bodies.vy.get();
    const double* __restrict__ vz = bodies.vz.get();
    const long long nll = static_cast<long long>(n);

    double energy = 0.0;
#pragma omp parallel for reduction(+ : energy) schedule(static) num_threads(chooseThreadCount(n))
    for (long long i = 0; i < nll; ++i) {
        // Kinetic energy (assuming unit mass)
        double local = 0.5 * (vx[i] * vx[i] + vy[i] * vy[i] + vz[i] * vz[i]);

        // Potential energy (assuming unit mass for all bodies)
        const double xi = px[i];
        const double yi = py[i];
        const double zi = pz[i];
        double pot = 0.0;
#pragma omp simd reduction(+ : pot)
        for (long long j = i + 1; j < nll; ++j) {
            const double dx = px[j] - xi;
            const double dy = py[j] - yi;
            const double dz = pz[j] - zi;
            const double dist = std::sqrt(dx * dx + dy * dy + dz * dz + SOFTENING);
            pot -= 1.0 / dist;
        }
        energy += local + pot;
    }
    return energy;
}

// Validate that simulation produces finite, reasonable values
bool validateSimulation(const Bodies& bodies) {
    const size_t n = bodies.n;
    const double* px = bodies.px.get();
    const double* py = bodies.py.get();
    const double* pz = bodies.pz.get();
    const double* vx = bodies.vx.get();
    const double* vy = bodies.vy.get();
    const double* vz = bodies.vz.get();
    for (size_t i = 0; i < n; ++i) {
        // Check for NaN or Inf values
        if (!std::isfinite(px[i]) || !std::isfinite(py[i]) || !std::isfinite(pz[i]) ||
            !std::isfinite(vx[i]) || !std::isfinite(vy[i]) || !std::isfinite(vz[i])) {
            printf("Validation failed: found NaN or Inf value in body state\n");
            return false;
        }

        // Check for extreme values (bodies shouldn't fly off to infinity)
        const double maxPos = 1e6;
        const double maxVel = 1e6;
        if (std::abs(px[i]) > maxPos || std::abs(py[i]) > maxPos || std::abs(pz[i]) > maxPos) {
            printf("Validation failed: body position exceeds reasonable bounds\n");
            return false;
        }
        if (std::abs(vx[i]) > maxVel || std::abs(vy[i]) > maxVel || std::abs(vz[i]) > maxVel) {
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

    // Initialize bodies (uninitialised allocation; first-touch happens
    // in parallel inside randomizeBodies)
    Bodies bodies;
    bodies.n = numBodies > 0 ? static_cast<size_t>(numBodies) : 0;
    bodies.px.reset(new double[bodies.n]);
    bodies.py.reset(new double[bodies.n]);
    bodies.pz.reset(new double[bodies.n]);
    bodies.vx.reset(new double[bodies.n]);
    bodies.vy.reset(new double[bodies.n]);
    bodies.vz.reset(new double[bodies.n]);
    randomizeBodies(bodies);

    // Run simulation
    auto start = std::chrono::high_resolution_clock::now();

    simulate(bodies, numSteps);

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    printf("Simulation time: %ld ms\n", duration.count());

    // Print results for external validation
    if (printResults) {
        // Serialize body positions and velocities for hashing, in the
        // original body order.
        std::vector<double> bodyData;
        bodyData.reserve(bodies.n * 6);
        for (size_t i = 0; i < bodies.n; ++i) {
            bodyData.push_back(bodies.px[i]);
            bodyData.push_back(bodies.py[i]);
            bodyData.push_back(bodies.pz[i]);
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
