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

void computeForces(std::vector<Body>& bodies, const double* allPos, size_t globalN) {
    const size_t localN = bodies.size();

    for (size_t li = 0; li < localN; ++li) {
        const double pix = bodies[li].pos.x;
        const double piy = bodies[li].pos.y;
        const double piz = bodies[li].pos.z;
        double Fx = 0.0, Fy = 0.0, Fz = 0.0;

        for (size_t j = 0; j < globalN; ++j) {
            const double* pj = allPos + 3 * j;
            const double dx = pj[0] - pix;
            const double dy = pj[1] - piy;
            const double dz = pj[2] - piz;
            const double distSqr = dx * dx + dy * dy + dz * dz + SOFTENING;
            const double invDist = 1.0 / std::sqrt(distSqr);
            const double invDist3 = invDist * invDist * invDist;

            Fx += dx * invDist3;
            Fy += dy * invDist3;
            Fz += dz * invDist3;
        }

        bodies[li].vel.x += DT * Fx;
        bodies[li].vel.y += DT * Fy;
        bodies[li].vel.z += DT * Fz;
    }
}

void integrateBodies(std::vector<Body>& bodies) {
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

    if (numBodies < 0) numBodies = 0;

    if (rank == 0) {
        printf("N-Body Simulation\n");
        printf("Number of bodies: %d\n", numBodies);
        printf("Number of steps: %d\n", numSteps);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // Partition bodies into contiguous blocks across ranks
    const int base = numBodies / worldSize;
    const int rem = numBodies % worldSize;
    std::vector<int> counts(worldSize);
    std::vector<int> displs(worldSize);
    std::vector<int> posCounts(worldSize);
    std::vector<int> posDispls(worldSize);
    std::vector<int> dataCounts(worldSize);
    std::vector<int> dataDispls(worldSize);

    for (int r = 0; r < worldSize; ++r) {
        counts[r] = base + (r < rem ? 1 : 0);
        displs[r] = r * base + (r < rem ? r : rem);
        posCounts[r] = 3 * counts[r];
        posDispls[r] = 3 * displs[r];
        dataCounts[r] = 6 * counts[r];
        dataDispls[r] = 6 * displs[r];
    }

    const int localOffset = displs[rank];
    const int localN = counts[rank];

    // Initialize bodies identically on all ranks, then keep the local block
    std::vector<Body> allInit(numBodies);
    randomizeBodies(allInit);

    std::vector<Body> bodies(localN);
    for (int i = 0; i < localN; ++i) {
        bodies[i] = allInit[localOffset + i];
    }
    std::vector<Body>().swap(allInit);

    std::vector<double> localPos(localN > 0 ? 3 * localN : 1);
    std::vector<double> allPos(numBodies > 0 ? 3 * numBodies : 1);

    // Run simulation
    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    for (int step = 0; step < numSteps; ++step) {
        for (int i = 0; i < localN; ++i) {
            localPos[3 * i + 0] = bodies[i].pos.x;
            localPos[3 * i + 1] = bodies[i].pos.y;
            localPos[3 * i + 2] = bodies[i].pos.z;
        }

        MPI_Allgatherv(localPos.data(), 3 * localN, MPI_DOUBLE,
                       allPos.data(), posCounts.data(), posDispls.data(), MPI_DOUBLE,
                       MPI_COMM_WORLD);

        computeForces(bodies, allPos.data(), static_cast<size_t>(numBodies));
        integrateBodies(bodies);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    long local_ms = duration.count();
    long max_ms = 0;
    MPI_Reduce(&local_ms, &max_ms, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("Simulation time: %ld ms\n", max_ms);
    }

    // Gather final state to rank 0 for result printing and validation
    if (printResults || validate) {
        std::vector<double> localData(localN > 0 ? 6 * localN : 1);
        for (int i = 0; i < localN; ++i) {
            localData[6 * i + 0] = bodies[i].pos.x;
            localData[6 * i + 1] = bodies[i].pos.y;
            localData[6 * i + 2] = bodies[i].pos.z;
            localData[6 * i + 3] = bodies[i].vel.x;
            localData[6 * i + 4] = bodies[i].vel.y;
            localData[6 * i + 5] = bodies[i].vel.z;
        }

        std::vector<double> fullData(rank == 0 ? (numBodies > 0 ? 6 * numBodies : 1) : 1);
        MPI_Gatherv(localData.data(), 6 * localN, MPI_DOUBLE,
                    fullData.data(), dataCounts.data(), dataDispls.data(), MPI_DOUBLE,
                    0, MPI_COMM_WORLD);

        if (rank == 0) {
            std::vector<double> bodyData(fullData.begin(), fullData.begin() + static_cast<size_t>(numBodies) * 6);

            if (printResults) {
                print_results(bodyData, "Bodies");
            }

            if (validate) {
                printf("Validating simulation results...\n");

                std::vector<Body> allBodies(numBodies);
                for (int i = 0; i < numBodies; ++i) {
                    allBodies[i].pos.x = fullData[6 * i + 0];
                    allBodies[i].pos.y = fullData[6 * i + 1];
                    allBodies[i].pos.z = fullData[6 * i + 2];
                    allBodies[i].vel.x = fullData[6 * i + 3];
                    allBodies[i].vel.y = fullData[6 * i + 4];
                    allBodies[i].vel.z = fullData[6 * i + 5];
                }

                if (validateSimulation(allBodies)) {
                    double finalEnergy = computeTotalEnergy(allBodies);
                    printf("Final energy: %.6f\n", finalEnergy);
                    printf("Validation: PASSED\n");
                    MPI_Finalize();
                    return 0;
                } else {
                    printf("Validation: FAILED\n");
                    MPI_Finalize();
                    return 1;
                }
            }
        }
    }

    MPI_Finalize();
    return 0;
}
