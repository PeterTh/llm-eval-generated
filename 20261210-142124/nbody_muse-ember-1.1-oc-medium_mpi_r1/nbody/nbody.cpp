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

// Parallel layout: bodies are block-distributed as evenly as possible over
// ranks. Every rank holds a full replica of the body array (positions are
// refreshed each step by one MPI_Allgatherv of the local positions), but
// only computes forces / integrates for its own slice [lo, hi) and only
// ever updates velocities in that slice, so velocities never need to be
// exchanged during the time loop. The per-body force loop is the original
// serial loop restricted to the local slice: it still visits j = 0..n-1
// in the original order, making results bitwise identical to serial.

void computeForces(std::vector<Body>& bodies, size_t lo, size_t hi) {
    const size_t n = bodies.size();

    for (size_t i = lo; i < hi; ++i) {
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

void integrateBodies(std::vector<Body>& bodies, size_t lo, size_t hi) {
    for (size_t i = lo; i < hi; ++i) {
        bodies[i].pos.x += bodies[i].vel.x * DT;
        bodies[i].pos.y += bodies[i].vel.y * DT;
        bodies[i].pos.z += bodies[i].vel.z * DT;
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
    const bool isMaster = (rank == 0);

    int numBodies = 1024;
    int numSteps = 10;
    bool validate = false;
    bool printResults = false;

    // Parse command line arguments (identical on every rank)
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
            if (isMaster) printUsage(argv[0]);
            MPI_Finalize();
            return 0;
        } else {
            if (isMaster) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 1;
        }
    }

    const size_t n = numBodies > 0 ? static_cast<size_t>(numBodies) : 0;

    // Block distribution: first (n % size) ranks own one extra body.
    const size_t base = size > 0 ? n / static_cast<size_t>(size) : n;
    const size_t rem = size > 0 ? n % static_cast<size_t>(size) : 0;
    const size_t nLocal = base + (static_cast<size_t>(rank) < rem ? 1 : 0);
    const size_t offset = static_cast<size_t>(rank) * base +
                          (static_cast<size_t>(rank) < rem ? static_cast<size_t>(rank) : rem);

    if (isMaster) {
        printf("N-Body Simulation\n");
        printf("Number of bodies: %d\n", numBodies);
        printf("Number of steps: %d\n", numSteps);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // Initialize bodies. Every rank runs the identical rand_r sequence
    // (same seed/order as the serial code), so the global initial state
    // (the full replica held by each rank) is identical everywhere.
    std::vector<Body> bodies(n);
    randomizeBodies(bodies);

    // Per-rank element counts / displacements (in doubles) for collectives.
    std::vector<int> recvCounts(size), recvDispls(size);
    for (int r = 0; r < size; ++r) {
        const size_t cnt = base + (static_cast<size_t>(r) < rem ? 1 : 0);
        const size_t off = static_cast<size_t>(r) * base +
                           (static_cast<size_t>(r) < rem ? static_cast<size_t>(r) : rem);
        recvCounts[r] = static_cast<int>(3 * cnt);
        recvDispls[r] = static_cast<int>(3 * off);
    }

    // Reused communication buffers, allocated once outside the time loop:
    // sendPos packs this rank's local positions (or velocities at the end);
    // recvPos receives every rank's packed positions in global body order.
    std::vector<double> sendPos(3 * nLocal);
    std::vector<double> recvPos(3 * n);

    MPI_Barrier(MPI_COMM_WORLD);
    const auto start = std::chrono::high_resolution_clock::now();

    for (int step = 0; step < numSteps; ++step) {
        computeForces(bodies, offset, offset + nLocal);
        integrateBodies(bodies, offset, offset + nLocal);

        // Exchange updated positions: one collective per step. Pack the
        // local slice, all-gather into global-order recvPos, unpack into
        // the replica. Pack/unpack are O(nLocal)/O(n), negligible against
        // the O(n^2/size) force work per step. Skip only if n == 0.
        if (n > 0) {
            for (size_t i = 0; i < nLocal; ++i) {
                sendPos[3 * i + 0] = bodies[offset + i].pos.x;
                sendPos[3 * i + 1] = bodies[offset + i].pos.y;
                sendPos[3 * i + 2] = bodies[offset + i].pos.z;
            }
            MPI_Allgatherv(sendPos.data(), static_cast<int>(3 * nLocal), MPI_DOUBLE,
                           recvPos.data(), recvCounts.data(), recvDispls.data(),
                           MPI_DOUBLE, MPI_COMM_WORLD);
            for (size_t i = 0; i < n; ++i) {
                bodies[i].pos.x = recvPos[3 * i + 0];
                bodies[i].pos.y = recvPos[3 * i + 1];
                bodies[i].pos.z = recvPos[3 * i + 2];
            }
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    const auto end = std::chrono::high_resolution_clock::now();

    long duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    long maxDuration = 0;
    MPI_Reduce(&duration, &maxDuration, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    if (isMaster) {
        printf("Simulation time: %ld ms\n", maxDuration);
    }

    // Reassemble the full state on rank 0 only when it is needed for
    // output/validation (kept serial there, exactly as in the original):
    // positions are already complete in rank 0's replica, velocities of
    // non-local bodies are gathered from their owners.
    int exitCode = 0;
    if (printResults || validate) {
        if (n > 0) {
            for (size_t i = 0; i < nLocal; ++i) {
                sendPos[3 * i + 0] = bodies[offset + i].vel.x;
                sendPos[3 * i + 1] = bodies[offset + i].vel.y;
                sendPos[3 * i + 2] = bodies[offset + i].vel.z;
            }
            MPI_Gatherv(sendPos.data(), static_cast<int>(3 * nLocal), MPI_DOUBLE,
                        isMaster ? recvPos.data() : nullptr,
                        recvCounts.data(), recvDispls.data(),
                        MPI_DOUBLE, 0, MPI_COMM_WORLD);
        }

        if (isMaster) {
            for (size_t i = 0; i < n; ++i) {
                bodies[i].vel.x = recvPos[3 * i + 0];
                bodies[i].vel.y = recvPos[3 * i + 1];
                bodies[i].vel.z = recvPos[3 * i + 2];
            }

            // Print results for external validation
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

            // Validation: check that simulation produces finite, reasonable values
            if (validate) {
                printf("Validating simulation results...\n");

                if (validateSimulation(bodies)) {
                    double finalEnergy = computeTotalEnergy(bodies);
                    printf("Final energy: %.6f\n", finalEnergy);
                    printf("Validation: PASSED\n");
                } else {
                    printf("Validation: FAILED\n");
                    exitCode = 1;
                }
            }
        }
    }

    MPI_Bcast(&exitCode, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Finalize();
    return exitCode;
}
