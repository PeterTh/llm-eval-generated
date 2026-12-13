#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <omp.h>

#include "../common/results_output.hpp"

constexpr double SOFTENING = 1e-9;
constexpr double DT = 0.01;

// ---------------------------------------------------------------------------
// Structure-of-arrays storage.
// Separate, 64-byte-aligned contiguous x/y/z arrays for positions and
// velocities let the inner force loop stream unit-stride data and vectorize,
// unlike the original AoS Body layout (stride-48B loads of pos fields).
// Positions are double-buffered: step k reads buffer (k&1) and writes
// buffer (k&1)^1, so a body can be integrated (vel+pos update) inside the
// same parallel loop that computed its force -- the old positions of all
// bodies stay intact until the implicit barrier of the `omp for` at the
// end of the step, exactly like the original two-phase semantics.
// ---------------------------------------------------------------------------
struct SoA {
    // pos[2] = {initial/current, scratch-for-next-step}; vel is updated in place.
    double* pos[2][3];
    double* vel[3];
    size_t n = 0;

    SoA() = default;
    explicit SoA(size_t n_) { init(n_); }
    SoA(const SoA&) = delete;
    SoA& operator=(const SoA&) = delete;
    ~SoA() {
        for (auto& p : pos) for (double* a : p) std::free(a);
        for (double* a : vel) std::free(a);
    }

    static double* alloc(size_t n_) {
        // Round byte size up to a multiple of 64 for aligned_alloc.
        size_t bytes = ((n_ * sizeof(double)) + 63) & ~size_t(63);
        if (bytes == 0) bytes = 64;
        double* p = static_cast<double*>(std::aligned_alloc(64, bytes));
        if (!p) { std::fprintf(stderr, "allocation failed\n"); std::exit(1); }
        return p;
    }

    void init(size_t n_) {
        n = n_;
        for (auto& p : pos) for (double*& a : p) a = alloc(n_);
        for (double*& a : vel) a = alloc(n_);
    }
};

// Number of worker threads: honour the OpenMP runtime setting (env
// OMP_NUM_THREADS / omp_set_num_threads), but don't spawn far more threads
// than useful work -- at least ~64 bodies per thread (below that a step's
// work per thread is comparable to barrier latency, especially once
// hyperthread siblings / second sockets are involved).
static int chooseThreads(size_t n) {
    int maxT = omp_get_max_threads();
    if (maxT < 1) maxT = 1;
    size_t want = n / 64;
    if (want == 0) want = 1;
    if (want > static_cast<size_t>(maxT)) want = static_cast<size_t>(maxT);
    return static_cast<int>(want);
}

// Generate the initial state with exactly the original rand_r sequence
// (same seed, same per-body call order) into a temporary buffer, then
// scatter it into the SoA arrays in parallel. The scatter is the first
// touch of the SoA pages, so with schedule(static) each NUMA node places
// the pages for the chunk its threads will own -- important at high core
// counts. The extra O(n) pass is negligible next to the O(n^2) steps.
static void randomizeBodies(SoA& s, unsigned int seed = 42) {
    const size_t n = s.n;
    std::vector<double> tmp(6 * n);
    for (size_t i = 0; i < n; ++i) {
        double* t = &tmp[6 * i];
        t[0] = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;  // pos.x
        t[1] = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;  // pos.y
        t[2] = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;  // pos.z
        t[3] = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;  // vel.x
        t[4] = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;  // vel.y
        t[5] = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;  // vel.z
    }
    const int threads = chooseThreads(n);
    double* __restrict__ px0 = s.pos[0][0];
    double* __restrict__ py0 = s.pos[0][1];
    double* __restrict__ pz0 = s.pos[0][2];
    double* __restrict__ px1 = s.pos[1][0];
    double* __restrict__ py1 = s.pos[1][1];
    double* __restrict__ pz1 = s.pos[1][2];
    double* __restrict__ vx = s.vel[0];
    double* __restrict__ vy = s.vel[1];
    double* __restrict__ vz = s.vel[2];
    const double* __restrict__ t = tmp.data();
#pragma omp parallel for schedule(static) num_threads(threads)
    for (size_t i = 0; i < n; ++i) {
        px0[i] = t[6 * i + 0];
        py0[i] = t[6 * i + 1];
        pz0[i] = t[6 * i + 2];
        vx[i]  = t[6 * i + 3];
        vy[i]  = t[6 * i + 4];
        vz[i]  = t[6 * i + 5];
        // First-touch the alternate position buffer on this thread's node.
        px1[i] = px0[i];
        py1[i] = py0[i];
        pz1[i] = pz0[i];
    }
}

// Time-stepping loop, run inside ONE persistent parallel region for all
// steps: no team creation per step, and exactly one barrier per step (the
// implicit barrier of `omp for`) between reading the old positions and
// reading the newly written ones in the next step. Each thread owns a
// static contiguous chunk of bodies; it reads the shared read-only source
// positions (which become resident in every core's cache) and writes only
// its own velocities / destination positions -- no atomics, no critical
// sections, no cross-thread false sharing except at chunk boundaries.
// The per-body summation order over j is unchanged from the original code;
// only the compiler's SIMD lane partial sums in the reduction differ.
static void runSimulation(SoA& s, int numSteps) {
    const size_t n = s.n;
    const int threads = chooseThreads(n);

#pragma omp parallel num_threads(threads)
    {
        for (int step = 0; step < numSteps; ++step) {
            const int src = step & 1;
            const int dst = src ^ 1;
            const double* __restrict__ spx = s.pos[src][0];
            const double* __restrict__ spy = s.pos[src][1];
            const double* __restrict__ spz = s.pos[src][2];
            double* __restrict__ dpx = s.pos[dst][0];
            double* __restrict__ dpy = s.pos[dst][1];
            double* __restrict__ dpz = s.pos[dst][2];
            double* __restrict__ vx = s.vel[0];
            double* __restrict__ vy = s.vel[1];
            double* __restrict__ vz = s.vel[2];

#pragma omp for schedule(static)
            for (size_t i = 0; i < n; ++i) {
                const double xi = spx[i];
                const double yi = spy[i];
                const double zi = spz[i];
                double Fx = 0.0, Fy = 0.0, Fz = 0.0;

#pragma omp simd reduction(+:Fx,Fy,Fz) aligned(spx,spy,spz:64)
                for (size_t j = 0; j < n; ++j) {
                    const double dx = spx[j] - xi;
                    const double dy = spy[j] - yi;
                    const double dz = spz[j] - zi;
                    const double distSqr = dx * dx + dy * dy + dz * dz + SOFTENING;
                    const double invDist = 1.0 / std::sqrt(distSqr);
                    const double invDist3 = invDist * invDist * invDist;
                    Fx += dx * invDist3;
                    Fy += dy * invDist3;
                    Fz += dz * invDist3;
                }

                const double nvx = vx[i] + DT * Fx;
                const double nvy = vy[i] + DT * Fy;
                const double nvz = vz[i] + DT * Fz;
                vx[i] = nvx;
                vy[i] = nvy;
                vz[i] = nvz;
                dpx[i] = xi + nvx * DT;
                dpy[i] = yi + nvy * DT;
                dpz[i] = zi + nvz * DT;
            }
            // Implicit barrier: all threads have finished reading the
            // source positions before the next step reads the new ones.
        }
    }
}

static int currentPosBuffer(int numSteps) {
    // After k steps positions live in buffer (k-1)&1 for k>=1; step parity
    // in runSimulation: step s writes buffer (s&1)^1, so after numSteps
    // steps the current buffer is numSteps&1 (buffer 0 = initial state).
    return numSteps > 0 ? (numSteps & 1) : 0;
}

static double computeTotalEnergy(const SoA& s, int posBuf) {
    const size_t n = s.n;
    const double* __restrict__ px = s.pos[posBuf][0];
    const double* __restrict__ py = s.pos[posBuf][1];
    const double* __restrict__ pz = s.pos[posBuf][2];
    const double* __restrict__ vx = s.vel[0];
    const double* __restrict__ vy = s.vel[1];
    const double* __restrict__ vz = s.vel[2];
    double energy = 0.0;

    // Kinetic energy (assuming unit mass)
#pragma omp parallel for reduction(+:energy) schedule(static)
    for (size_t i = 0; i < n; ++i) {
        energy += 0.5 * (vx[i] * vx[i] + vy[i] * vy[i] + vz[i] * vz[i]);
    }

    // Potential energy (assuming unit mass for all bodies)
#pragma omp parallel for reduction(+:energy) schedule(static)
    for (size_t i = 0; i < n; ++i) {
        const double xi = px[i], yi = py[i], zi = pz[i];
        double e = 0.0;
#pragma omp simd reduction(+:e) aligned(px,py,pz:64)
        for (size_t j = i + 1; j < n; ++j) {
            const double dx = px[j] - xi;
            const double dy = py[j] - yi;
            const double dz = pz[j] - zi;
            const double dist = std::sqrt(dx * dx + dy * dy + dz * dz + SOFTENING);
            e -= 1.0 / dist;
        }
        energy += e;
    }

    return energy;
}

// Validate that simulation produces finite, reasonable values
static bool validateSimulation(const SoA& s, int posBuf) {
    const size_t n = s.n;
    const double* px = s.pos[posBuf][0];
    const double* py = s.pos[posBuf][1];
    const double* pz = s.pos[posBuf][2];
    const double* vx = s.vel[0];
    const double* vy = s.vel[1];
    const double* vz = s.vel[2];
    const double maxPos = 1e6;
    const double maxVel = 1e6;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(px[i]) || !std::isfinite(py[i]) || !std::isfinite(pz[i]) ||
            !std::isfinite(vx[i]) || !std::isfinite(vy[i]) || !std::isfinite(vz[i])) {
            printf("Validation failed: found NaN or Inf value in body state\n");
            return false;
        }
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

static void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -n <num>     Number of bodies (default: 1024)\n");
    printf("  -s <num>     Number of simulation steps (default: 10)\n");
    printf("  -v           Enable validation (checks energy conservation)\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

int main(int argc, char** argv) {
    // If the caller did not specify affinity placement, pin threads to
    // cores spread across sockets (set before the first parallel region,
    // when libgomp reads these variables). Caller-provided settings win.
    if (!std::getenv("OMP_PLACES")) setenv("OMP_PLACES", "cores", 0);
    if (!std::getenv("OMP_PROC_BIND")) setenv("OMP_PROC_BIND", "spread", 0);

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
    SoA bodies(numBodies > 0 ? static_cast<size_t>(numBodies) : 0);
    randomizeBodies(bodies);

    // Run simulation
    auto start = std::chrono::high_resolution_clock::now();

    runSimulation(bodies, numSteps);

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    printf("Simulation time: %ld ms\n", duration.count());

    const int posBuf = currentPosBuffer(numSteps);
    const double* __restrict__ px = bodies.pos[posBuf][0];
    const double* __restrict__ py = bodies.pos[posBuf][1];
    const double* __restrict__ pz = bodies.pos[posBuf][2];
    const double* __restrict__ vx = bodies.vel[0];
    const double* __restrict__ vy = bodies.vel[1];
    const double* __restrict__ vz = bodies.vel[2];

    // Print results for external validation
    if (printResults) {
        // Serialize body positions and velocities for hashing
        std::vector<double> bodyData;
        bodyData.reserve(static_cast<size_t>(numBodies > 0 ? numBodies : 0) * 6);
        for (int i = 0; i < numBodies; ++i) {
            bodyData.push_back(px[i]);
            bodyData.push_back(py[i]);
            bodyData.push_back(pz[i]);
            bodyData.push_back(vx[i]);
            bodyData.push_back(vy[i]);
            bodyData.push_back(vz[i]);
        }
        print_results(bodyData, "Bodies");
    }

    // Validation: check that simulation produces finite, reasonable values
    if (validate) {
        printf("Validating simulation results...\n");

        if (validateSimulation(bodies, posBuf)) {
            // Report final energy for reference
            double finalEnergy = computeTotalEnergy(bodies, posBuf);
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
