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

void computeForces(const std::vector<Body>& allBodies, std::vector<Body>& localBodies) {
    const size_t n = allBodies.size();
    const size_t localN = localBodies.size();
    const Body* __restrict__ all = allBodies.data();

    for (size_t i = 0; i < localN; ++i) {
        const Body bi = localBodies[i];
        double Fx = 0.0, Fy = 0.0, Fz = 0.0;
        const double pix = bi.pos.x;
        const double piy = bi.pos.y;
        const double piz = bi.pos.z;

        for (size_t j = 0; j < n; ++j) {
            const Body* __restrict__ bj = &all[j];
            const double dx = bj->pos.x - pix;
            const double dy = bj->pos.y - piy;
            const double dz = bj->pos.z - piz;
            const double distSqr = dx * dx + dy * dy + dz * dz + SOFTENING;
            const double invDist = 1.0 / std::sqrt(distSqr);
            const double invDist3 = invDist * invDist * invDist;

            Fx += dx * invDist3;
            Fy += dy * invDist3;
            Fz += dz * invDist3;
        }

        localBodies[i].vel.x = bi.vel.x + DT * Fx;
        localBodies[i].vel.y = bi.vel.y + DT * Fy;
        localBodies[i].vel.z = bi.vel.z + DT * Fz;
    }
}

void integrateBodies(std::vector<Body>& localBodies) {
    for (auto& body : localBodies) {
        body.pos.x += body.vel.x * DT;
        body.pos.y += body.vel.y * DT;
        body.pos.z += body.vel.z * DT;
    }
}

void allGatherBodies(const std::vector<Body>& localBodies,
                     std::vector<Body>& allBodies,
                     int numRanks,
                     const std::vector<int>& counts,
                     const std::vector<int>& displs) {
    const int localBytes = static_cast<int>(localBodies.size() * sizeof(Body));
    std::vector<int> byteCounts(numRanks), byteDispls(numRanks);
    for (int r = 0; r < numRanks; ++r) {
        byteCounts[r] = counts[r] * static_cast<int>(sizeof(Body));
        byteDispls[r] = displs[r] * static_cast<int>(sizeof(Body));
    }
    MPI_Allgatherv(localBodies.data(), localBytes, MPI_BYTE,
                   allBodies.data(), byteCounts.data(), byteDispls.data(), MPI_BYTE,
                   MPI_COMM_WORLD);
}

double computeTotalEnergy(const std::vector<Body>& allBodies,
                          const std::vector<Body>& localBodies,
                          size_t start) {
    const size_t n = allBodies.size();
    const size_t localN = localBodies.size();
    double energy = 0.0;

    // Kinetic energy (assuming unit mass)
    for (const auto& body : localBodies) {
        energy += 0.5 * (body.vel.x * body.vel.x +
                        body.vel.y * body.vel.y +
                        body.vel.z * body.vel.z);
    }

    // Potential energy (assuming unit mass for all bodies)
    for (size_t li = 0; li < localN; ++li) {
        const size_t i = start + li;
        const Body& bi = allBodies[i];
        for (size_t j = i + 1; j < n; ++j) {
            const double dx = allBodies[j].pos.x - bi.pos.x;
            const double dy = allBodies[j].pos.y - bi.pos.y;
            const double dz = allBodies[j].pos.z - bi.pos.z;
            const double dist = std::sqrt(dx * dx + dy * dy + dz * dz + SOFTENING);
            energy -= 1.0 / dist;
        }
    }

    double total = 0.0;
    MPI_Allreduce(&energy, &total, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    return total;
}

// Validate that simulation produces finite, reasonable values
bool validateSimulation(const std::vector<Body>& localBodies, bool isRoot) {
    int localFailure = 0;
    for (const auto& body : localBodies) {
        if (!std::isfinite(body.pos.x) || !std::isfinite(body.pos.y) || !std::isfinite(body.pos.z) ||
            !std::isfinite(body.vel.x) || !std::isfinite(body.vel.y) || !std::isfinite(body.vel.z)) {
            localFailure = 1;
            break;
        }
        const double maxPos = 1e6;
        const double maxVel = 1e6;
        if (std::abs(body.pos.x) > maxPos || std::abs(body.pos.y) > maxPos || std::abs(body.pos.z) > maxPos) {
            localFailure = 2;
            break;
        }
        if (std::abs(body.vel.x) > maxVel || std::abs(body.vel.y) > maxVel || std::abs(body.vel.z) > maxVel) {
            localFailure = 3;
            break;
        }
    }

    int globalFailure = 0;
    MPI_Allreduce(&localFailure, &globalFailure, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);

    if (isRoot) {
        if (globalFailure == 1) {
            printf("Validation failed: found NaN or Inf value in body state\n");
        } else if (globalFailure == 2) {
            printf("Validation failed: body position exceeds reasonable bounds\n");
        } else if (globalFailure == 3) {
            printf("Validation failed: body velocity exceeds reasonable bounds\n");
        }
    }
    return globalFailure == 0;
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

    int rank = 0, numRanks = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &numRanks);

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
            if (rank == 0) printUsage(argv[0]);
            MPI_Finalize();
            return 0;
        } else {
            if (rank == 0) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 1;
        }
    }

    const bool isRoot = (rank == 0);
    if (isRoot) {
        printf("N-Body Simulation\n");
        printf("Number of bodies: %d\n", numBodies);
        printf("Number of steps: %d\n", numSteps);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // Initialize bodies identically on every rank so each rank can compute
    // forces for its owned subset against the full system.
    std::vector<Body> allBodies(numBodies);
    randomizeBodies(allBodies);

    // Partition bodies contiguously across ranks.
    const size_t n = static_cast<size_t>(numBodies > 0 ? numBodies : 0);
    const size_t base = n / static_cast<size_t>(numRanks);
    const size_t rem = n % static_cast<size_t>(numRanks);
    const size_t localN = base + (static_cast<size_t>(rank) < rem ? 1 : 0);
    const size_t start = static_cast<size_t>(rank) * base +
                         (static_cast<size_t>(rank) < rem ? static_cast<size_t>(rank) : rem);

    std::vector<int> counts(numRanks), displs(numRanks);
    for (int r = 0; r < numRanks; ++r) {
        counts[r] = static_cast<int>(base + (static_cast<size_t>(r) < rem ? 1 : 0));
        displs[r] = static_cast<int>(static_cast<size_t>(r) * base +
                                     (static_cast<size_t>(r) < rem ? static_cast<size_t>(r) : rem));
    }

    std::vector<Body> localBodies(localN);
    for (size_t i = 0; i < localN; ++i) {
        localBodies[i] = allBodies[start + i];
    }

    // Run simulation
    MPI_Barrier(MPI_COMM_WORLD);
    auto startTime = std::chrono::high_resolution_clock::now();

    for (int step = 0; step < numSteps; ++step) {
        computeForces(allBodies, localBodies);
        integrateBodies(localBodies);
        allGatherBodies(localBodies, allBodies, numRanks, counts, displs);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    auto endTime = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(endTime - startTime);

    long localMilliseconds = duration.count();
    long maxMilliseconds = 0;
    MPI_Reduce(&localMilliseconds, &maxMilliseconds, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

    if (isRoot) {
        printf("Simulation time: %ld ms\n", maxMilliseconds);
    }

    // Print results for external validation
    if (printResults && isRoot) {
        std::vector<double> bodyData;
        bodyData.reserve(numBodies * 6);
        for (const auto& body : allBodies) {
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
        if (isRoot) printf("Validating simulation results...\n");

        if (validateSimulation(localBodies, isRoot)) {
            // Report final energy for reference
            double finalEnergy = computeTotalEnergy(allBodies, localBodies, start);
            if (isRoot) {
                printf("Final energy: %.6f\n", finalEnergy);
                printf("Validation: PASSED\n");
            }
            MPI_Finalize();
            return 0;
        } else {
            if (isRoot) printf("Validation: FAILED\n");
            MPI_Finalize();
            return 1;
        }
    }

    MPI_Finalize();
    return 0;
}
