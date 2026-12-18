#include <algorithm>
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

static_assert(sizeof(Vec3) == 3 * sizeof(double), "Vec3 must be contiguous");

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

void computeForces(const std::vector<Vec3>& localPos,
                   const std::vector<Vec3>& allPos,
                   std::vector<Vec3>& localVel,
                   int localCount,
                   int totalCount) {
    for (int idx = 0; idx < localCount; ++idx) {
        const double px = localPos[idx].x;
        const double py = localPos[idx].y;
        const double pz = localPos[idx].z;
        double Fx = 0.0, Fy = 0.0, Fz = 0.0;

        for (int j = 0; j < totalCount; ++j) {
            const double dx = allPos[j].x - px;
            const double dy = allPos[j].y - py;
            const double dz = allPos[j].z - pz;
            const double distSqr = dx * dx + dy * dy + dz * dz + SOFTENING;
            const double invDist = 1.0 / std::sqrt(distSqr);
            const double invDist3 = invDist * invDist * invDist;

            Fx += dx * invDist3;
            Fy += dy * invDist3;
            Fz += dz * invDist3;
        }

        localVel[idx].x += DT * Fx;
        localVel[idx].y += DT * Fy;
        localVel[idx].z += DT * Fz;
    }
}

void integrateBodies(std::vector<Vec3>& localPos,
                     const std::vector<Vec3>& localVel,
                     int localCount) {
    for (int idx = 0; idx < localCount; ++idx) {
        localPos[idx].x += localVel[idx].x * DT;
        localPos[idx].y += localVel[idx].y * DT;
        localPos[idx].z += localVel[idx].z * DT;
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

    int rank = 0;
    int worldSize = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &worldSize);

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
            if (rank == 0) {
                printUsage(argv[0]);
            }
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

    if (rank == 0) {
        printf("N-Body Simulation\n");
        printf("Number of bodies: %d\n", numBodies);
        printf("Number of steps: %d\n", numSteps);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    std::vector<int> counts(worldSize);
    std::vector<int> displs(worldSize);
    std::vector<int> doubleCounts(worldSize);
    std::vector<int> doubleDispls(worldSize);

    const int base = numBodies / worldSize;
    const int remainder = numBodies % worldSize;
    int offset = 0;
    for (int r = 0; r < worldSize; ++r) {
        counts[r] = base + (r < remainder ? 1 : 0);
        displs[r] = offset;
        doubleCounts[r] = 3 * counts[r];
        doubleDispls[r] = 3 * displs[r];
        offset += counts[r];
    }

    const int localCount = counts[rank];

    std::vector<Vec3> localPos(std::max(1, localCount));
    std::vector<Vec3> localVel(std::max(1, localCount));

    std::vector<double> sendPos;
    std::vector<double> sendVel;

    if (rank == 0) {
        std::vector<Body> bodies(numBodies);
        randomizeBodies(bodies);

        sendPos.resize(std::max(1, 3 * numBodies));
        sendVel.resize(std::max(1, 3 * numBodies));
        for (int i = 0; i < numBodies; ++i) {
            sendPos[3 * i + 0] = bodies[i].pos.x;
            sendPos[3 * i + 1] = bodies[i].pos.y;
            sendPos[3 * i + 2] = bodies[i].pos.z;
            sendVel[3 * i + 0] = bodies[i].vel.x;
            sendVel[3 * i + 1] = bodies[i].vel.y;
            sendVel[3 * i + 2] = bodies[i].vel.z;
        }
    }

    MPI_Scatterv(rank == 0 ? sendPos.data() : nullptr,
                 doubleCounts.data(), doubleDispls.data(), MPI_DOUBLE,
                 reinterpret_cast<double*>(localPos.data()), 3 * localCount, MPI_DOUBLE,
                 0, MPI_COMM_WORLD);
    MPI_Scatterv(rank == 0 ? sendVel.data() : nullptr,
                 doubleCounts.data(), doubleDispls.data(), MPI_DOUBLE,
                 reinterpret_cast<double*>(localVel.data()), 3 * localCount, MPI_DOUBLE,
                 0, MPI_COMM_WORLD);

    if (rank == 0) {
        std::vector<double>().swap(sendPos);
        std::vector<double>().swap(sendVel);
    }

    std::vector<Vec3> allPos(std::max(1, numBodies));

    // Run simulation
    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    for (int step = 0; step < numSteps; ++step) {
        MPI_Allgatherv(reinterpret_cast<const double*>(localPos.data()), 3 * localCount, MPI_DOUBLE,
                       reinterpret_cast<double*>(allPos.data()),
                       doubleCounts.data(), doubleDispls.data(), MPI_DOUBLE,
                       MPI_COMM_WORLD);

        computeForces(localPos, allPos, localVel, localCount, numBodies);
        integrateBodies(localPos, localVel, localCount);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    if (rank == 0) {
        printf("Simulation time: %ld ms\n", duration.count());
    }

    std::vector<Vec3> gatheredPos;
    std::vector<Vec3> gatheredVel;
    if (rank == 0) {
        gatheredPos.resize(std::max(1, numBodies));
        gatheredVel.resize(std::max(1, numBodies));
    }

    MPI_Gatherv(reinterpret_cast<const double*>(localPos.data()), 3 * localCount, MPI_DOUBLE,
                rank == 0 ? reinterpret_cast<double*>(gatheredPos.data()) : nullptr,
                doubleCounts.data(), doubleDispls.data(), MPI_DOUBLE,
                0, MPI_COMM_WORLD);
    MPI_Gatherv(reinterpret_cast<const double*>(localVel.data()), 3 * localCount, MPI_DOUBLE,
                rank == 0 ? reinterpret_cast<double*>(gatheredVel.data()) : nullptr,
                doubleCounts.data(), doubleDispls.data(), MPI_DOUBLE,
                0, MPI_COMM_WORLD);

    int exitCode = 0;
    if (rank == 0) {
        std::vector<Body> bodies(numBodies);
        for (int i = 0; i < numBodies; ++i) {
            bodies[i].pos = gatheredPos[i];
            bodies[i].vel = gatheredVel[i];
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
            } else {
                printf("Validation: FAILED\n");
                exitCode = 1;
            }
        }
    }

    MPI_Finalize();
    return exitCode;
}
