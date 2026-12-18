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

void computeForces(std::vector<Body>& localBodies, size_t localStart,
                   const std::vector<double>& allPos) {
    const size_t n = allPos.size() / 3;
    const size_t localCount = localBodies.size();

    for (size_t li = 0; li < localCount; ++li) {
        const double px = allPos[(localStart + li) * 3 + 0];
        const double py = allPos[(localStart + li) * 3 + 1];
        const double pz = allPos[(localStart + li) * 3 + 2];

        double Fx = 0.0, Fy = 0.0, Fz = 0.0;

        const double* p = allPos.data();
        for (size_t j = 0; j < n; ++j) {
            const double dx = p[0] - px;
            const double dy = p[1] - py;
            const double dz = p[2] - pz;
            p += 3;
            const double distSqr = dx * dx + dy * dy + dz * dz + SOFTENING;
            const double invDist = 1.0 / std::sqrt(distSqr);
            const double invDist3 = invDist * invDist * invDist;

            Fx += dx * invDist3;
            Fy += dy * invDist3;
            Fz += dz * invDist3;
        }

        localBodies[li].vel.x += DT * Fx;
        localBodies[li].vel.y += DT * Fy;
        localBodies[li].vel.z += DT * Fz;
    }
}

void integrateBodies(std::vector<Body>& localBodies) {
    for (auto& body : localBodies) {
        body.pos.x += body.vel.x * DT;
        body.pos.y += body.vel.y * DT;
        body.pos.z += body.vel.z * DT;
    }
}

double computeTotalEnergy(const std::vector<Body>& bodies) {
    double energy = 0.0;
    const size_t n = bodies.size();

    for (const auto& body : bodies) {
        energy += 0.5 * (body.vel.x * body.vel.x +
                        body.vel.y * body.vel.y +
                        body.vel.z * body.vel.z);
    }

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

bool validateSimulation(const std::vector<Body>& bodies) {
    for (const auto& body : bodies) {
        if (!std::isfinite(body.pos.x) || !std::isfinite(body.pos.y) || !std::isfinite(body.pos.z) ||
            !std::isfinite(body.vel.x) || !std::isfinite(body.vel.y) || !std::isfinite(body.vel.z)) {
            printf("Validation failed: found NaN or Inf value in body state\n");
            return false;
        }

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

static void computeDecomposition(int n, int size, std::vector<int>& counts,
                                 std::vector<int>& displs) {
    counts.resize(size);
    displs.resize(size);
    const int base = n / size;
    const int rem = n % size;
    int offset = 0;
    for (int r = 0; r < size; ++r) {
        const int c = base + (r < rem ? 1 : 0);
        counts[r] = c;
        displs[r] = offset;
        offset += c;
    }
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int numBodies = 1024;
    int numSteps = 10;
    bool validate = false;
    bool printResults = false;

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

    if (rank == 0) {
        printf("N-Body Simulation\n");
        printf("Number of bodies: %d\n", numBodies);
        printf("Number of steps: %d\n", numSteps);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    std::vector<int> counts, displs;
    computeDecomposition(numBodies, size, counts, displs);

    std::vector<int> bodySendCounts(size), bodyDispls(size);
    std::vector<int> posCounts(size), posDispls(size);
    for (int r = 0; r < size; ++r) {
        bodySendCounts[r] = counts[r] * static_cast<int>(sizeof(Body) / sizeof(double));
        bodyDispls[r] = displs[r] * static_cast<int>(sizeof(Body) / sizeof(double));
        posCounts[r] = counts[r] * 3;
        posDispls[r] = displs[r] * 3;
    }

    const int localStart = displs[rank];
    const int localCount = counts[rank];
    std::vector<Body> localBodies(localCount);

    std::vector<Body> allBodies;
    if (rank == 0) {
        allBodies.resize(numBodies);
        randomizeBodies(allBodies);
    }

    MPI_Scatterv(allBodies.empty() ? nullptr : reinterpret_cast<const double*>(allBodies.data()),
                 bodySendCounts.data(), bodyDispls.data(), MPI_DOUBLE,
                 localBodies.empty() ? nullptr : reinterpret_cast<double*>(localBodies.data()),
                 localCount * static_cast<int>(sizeof(Body) / sizeof(double)),
                 MPI_DOUBLE, 0, MPI_COMM_WORLD);

    std::vector<double> allPos(numBodies * 3);
    std::vector<double> sendPos(localCount * 3);

    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    for (int step = 0; step < numSteps; ++step) {
        for (int k = 0; k < localCount; ++k) {
            sendPos[k * 3 + 0] = localBodies[k].pos.x;
            sendPos[k * 3 + 1] = localBodies[k].pos.y;
            sendPos[k * 3 + 2] = localBodies[k].pos.z;
        }
        MPI_Allgatherv(sendPos.empty() ? nullptr : sendPos.data(), localCount * 3, MPI_DOUBLE,
                       allPos.empty() ? nullptr : allPos.data(),
                       posCounts.data(), posDispls.data(), MPI_DOUBLE, MPI_COMM_WORLD);

        computeForces(localBodies, static_cast<size_t>(localStart), allPos);
        integrateBodies(localBodies);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();

    long duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    long maxDuration = 0;
    MPI_Reduce(&duration, &maxDuration, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        printf("Simulation time: %ld ms\n", maxDuration);
    }

    if (printResults || validate) {
        std::vector<Body> gathered;
        if (rank == 0) gathered.resize(numBodies);

        MPI_Gatherv(localBodies.empty() ? nullptr : reinterpret_cast<const double*>(localBodies.data()),
                    localCount * static_cast<int>(sizeof(Body) / sizeof(double)),
                    MPI_DOUBLE,
                    (rank == 0 && !gathered.empty()) ? reinterpret_cast<double*>(gathered.data()) : nullptr,
                    bodySendCounts.data(), bodyDispls.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);

        if (rank == 0) {
            if (printResults) {
                std::vector<double> bodyData;
                bodyData.reserve(numBodies * 6);
                for (const auto& body : gathered) {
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
                if (validateSimulation(gathered)) {
                    double finalEnergy = computeTotalEnergy(gathered);
                    printf("Final energy: %.6f\n", finalEnergy);
                    printf("Validation: PASSED\n");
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
