#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <mpi.h>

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

// Generate only this rank's contiguous chunk of bodies.
//
// The original code drew 6 rand_r() values per body from a single shared
// seed stream, in body order.  Skipping the first 6*start draws reproduces
// exactly the same initial conditions (bit-for-bit) on every rank, without
// materialising (or communicating) the full initial state on one rank.
inline void randomizeLocalBodies(std::vector<Body>& bodies, size_t start) {
    unsigned int seed = 42;
    const size_t skip = 6 * start;
    for (size_t k = 0; k < skip; ++k) {
        (void)rand_r(&seed);
    }
    for (auto& body : bodies) {
        body.pos.x = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        body.pos.y = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        body.pos.z = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        body.vel.x = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        body.vel.y = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        body.vel.z = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
    }
}

// Accumulate gravitational forces on this rank's local bodies from the
// (all-gathered) position of every body.
//
// This loop is intentionally identical in structure and ordering to the
// serial kernel (source bodies j = 0..n-1, same expressions), so each
// body's force sum is accumulated in exactly the same order and the
// results are bit-identical to the serial program for any number of
// ranks.  Only the innermost field accesses differ: sources are read from
// the replicated allBodies array, targets from the local slice.
inline void computeForcesLocal(std::vector<Body>& bodies,
                               const std::vector<Body>& allBodies) {
    const size_t n = allBodies.size();

    for (size_t i = 0; i < bodies.size(); ++i) {
        double Fx = 0.0, Fy = 0.0, Fz = 0.0;

        for (size_t j = 0; j < n; ++j) {
            const double dx = allBodies[j].pos.x - bodies[i].pos.x;
            const double dy = allBodies[j].pos.y - bodies[i].pos.y;
            const double dz = allBodies[j].pos.z - bodies[i].pos.z;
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

inline void integrateBodies(std::vector<Body>& bodies) {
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
    MPI_Init(&argc, &argv);
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    const bool isRoot = (rank == 0);

    int numBodies = 1024;
    int numSteps = 10;
    bool validate = false;
    bool printResults = false;

    // Parse command line arguments (identical on every rank)
    int exitCode = -1;  // -1: continue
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
            if (isRoot) printUsage(argv[0]);
            exitCode = 0;
            break;
        } else {
            if (isRoot) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            exitCode = 1;
            break;
        }
    }
    if (exitCode >= 0) {
        MPI_Finalize();
        return exitCode;
    }
    if (numBodies < 0) {
        if (isRoot) printf("Invalid number of bodies: %d\n", numBodies);
        MPI_Finalize();
        return 1;
    }

    const size_t n = static_cast<size_t>(numBodies);

    // Contiguous, balanced partitioning of bodies over ranks: the first
    // (n % size) ranks own one extra body.  Works also when size > n
    // (some ranks own zero bodies).
    const size_t baseCount = n / static_cast<size_t>(size);
    const size_t rem = n % static_cast<size_t>(size);
    std::vector<int> counts(size), displs(size);
    // MPI counts are in doubles (xyz triples); body counts are small
    // relative to INT_MAX in any feasible run.
    std::vector<int> recvCounts3(size), recvDispls3(size);
    size_t offset = 0;
    for (int r = 0; r < size; ++r) {
        const size_t c = baseCount + (static_cast<size_t>(r) < rem ? 1 : 0);
        counts[r] = static_cast<int>(c);
        displs[r] = static_cast<int>(offset);
        recvCounts3[r] = static_cast<int>(3 * c);
        recvDispls3[r] = static_cast<int>(3 * offset);
        offset += c;
    }
    const size_t start = static_cast<size_t>(displs[rank]);
    const size_t nLocal = static_cast<size_t>(counts[rank]);
    const bool equalCounts = (rem == 0);

    if (isRoot) {
        printf("N-Body Simulation\n");
        printf("Number of bodies: %d\n", numBodies);
        printf("Number of steps: %d\n", numSteps);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // Distributed state: this rank's slice of bodies, a replicated full
    // (position) array assembled by the all-gather each step, and packed
    // xyz triples used as the contiguous send/receive buffers.
    std::vector<Body> localBodies(nLocal);
    std::vector<Body> allBodies(n);
    std::vector<Vec3> localPosPacked(nLocal), allPosPacked(n);
    randomizeLocalBodies(localBodies, start);

    // One all-gather of positions per step.  Forces on the local bodies
    // cost O((n/size)*n) work while communication is O(n) per rank, so
    // the method is compute-bound and scales ~linearly for large n.
    // MPI_Allgather is used when the partition is even, Allgatherv
    // otherwise; both run unconditionally (also for a single rank).
    const auto gatherPositions = [&]() {
        if (n == 0) return;
        for (size_t i = 0; i < nLocal; ++i) localPosPacked[i] = localBodies[i].pos;
        if (equalCounts) {
            MPI_Allgather(localPosPacked.data(), static_cast<int>(3 * nLocal), MPI_DOUBLE,
                          allPosPacked.data(), static_cast<int>(3 * nLocal), MPI_DOUBLE,
                          MPI_COMM_WORLD);
        } else {
            MPI_Allgatherv(localPosPacked.data(), static_cast<int>(3 * nLocal), MPI_DOUBLE,
                           allPosPacked.data(), recvCounts3.data(), recvDispls3.data(),
                           MPI_DOUBLE, MPI_COMM_WORLD);
        }
        for (size_t i = 0; i < n; ++i) allBodies[i].pos = allPosPacked[i];
    };

    MPI_Barrier(MPI_COMM_WORLD);
    auto tStart = std::chrono::high_resolution_clock::now();

    for (int step = 0; step < numSteps; ++step) {
        gatherPositions();
        computeForcesLocal(localBodies, allBodies);
        integrateBodies(localBodies);
    }

    auto tEnd = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(tEnd - tStart);

    long localDurationMs = duration.count();
    long maxDurationMs = 0;
    MPI_Reduce(&localDurationMs, &maxDurationMs, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

    if (isRoot) {
        printf("Simulation time: %ld ms\n", maxDurationMs);
    }

    // Assembly of the full state is needed only for output/validation,
    // which (as in the serial code) run outside the timed region.
    if ((printResults || validate) && n > 0) {
        gatherPositions();
        std::vector<Vec3> localVelPacked(nLocal), allVelPacked(n);
        for (size_t i = 0; i < nLocal; ++i) localVelPacked[i] = localBodies[i].vel;
        if (equalCounts) {
            MPI_Allgather(localVelPacked.data(), static_cast<int>(3 * nLocal), MPI_DOUBLE,
                          allVelPacked.data(), static_cast<int>(3 * nLocal), MPI_DOUBLE,
                          MPI_COMM_WORLD);
        } else {
            MPI_Allgatherv(localVelPacked.data(), static_cast<int>(3 * nLocal), MPI_DOUBLE,
                           allVelPacked.data(), recvCounts3.data(), recvDispls3.data(),
                           MPI_DOUBLE, MPI_COMM_WORLD);
        }

        if (isRoot) {
            std::vector<Body> bodies(n);
            for (size_t i = 0; i < n; ++i) {
                bodies[i].pos = allPosPacked[i];
                bodies[i].vel = allVelPacked[i];
            }

            if (printResults) {
                std::vector<double> bodyData;
                bodyData.reserve(n * 6);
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

            if (validate) {
                printf("Validating simulation results...\n");
                if (validateSimulation(bodies)) {
                    double finalEnergy = computeTotalEnergy(bodies);
                    printf("Final energy: %.6f\n", finalEnergy);
                    printf("Validation: PASSED\n");
                } else {
                    printf("Validation: FAILED\n");
                    MPI_Finalize();
                    return 1;
                }
            }
        }
    } else if (n == 0 && isRoot) {
        if (printResults) {
            std::vector<double> bodyData;
            print_results(bodyData, "Bodies");
        }
        if (validate) {
            printf("Validating simulation results...\n");
            printf("Final energy: %.6f\n", 0.0);
            printf("Validation: PASSED\n");
        }
    }

    MPI_Finalize();
    return 0;
}
