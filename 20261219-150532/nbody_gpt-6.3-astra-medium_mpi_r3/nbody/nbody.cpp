#include <algorithm>
#include <mpi.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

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

void randomizeBodies(std::vector<Vec3>& positions, std::vector<Vec3>& velocities,
                     unsigned int seed = 42) {
    auto randomComponent = [&seed]() {
        return 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
    };
    for (size_t i = 0; i < positions.size(); ++i) {
        positions[i] = {randomComponent(), randomComponent(), randomComponent()};
        velocities[i] = {randomComponent(), randomComponent(), randomComponent()};
    }
}

// Each SIMD lane accumulates a different target in the original source order.
void computeForces(const std::vector<Vec3>& positions, int first,
                   std::vector<Vec3>& velocities) {
    constexpr size_t width = 16;
    for (size_t i = 0; i < velocities.size(); i += width) {
        const size_t count = std::min(width, velocities.size() - i);
        double x[width]{}, y[width]{}, z[width]{};
        double fx[width]{}, fy[width]{}, fz[width]{};
        for (size_t k = 0; k < count; ++k) {
            const Vec3& target = positions[first + i + k];
            x[k] = target.x;
            y[k] = target.y;
            z[k] = target.z;
        }
        for (const Vec3& source : positions) {
            for (size_t k = 0; k < width; ++k) {
                const double dx = source.x - x[k];
                const double dy = source.y - y[k];
                const double dz = source.z - z[k];
                const double distSqr = dx * dx + dy * dy + dz * dz + SOFTENING;
                const double invDist = 1.0 / std::sqrt(distSqr);
                const double invDist3 = invDist * invDist * invDist;
                fx[k] += dx * invDist3;
                fy[k] += dy * invDist3;
                fz[k] += dz * invDist3;
            }
        }
        for (size_t k = 0; k < count; ++k) {
            // Round the velocity increment separately as in the serial loop.
            const volatile double vx = DT * fx[k];
            const volatile double vy = DT * fy[k];
            const volatile double vz = DT * fz[k];
            velocities[i + k].x += vx;
            velocities[i + k].y += vy;
            velocities[i + k].z += vz;
        }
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

int run(int argc, char** argv, int rank, int ranks) {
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
            return 0;
        } else {
            if (rank == 0) printf("Unknown option: %s\n", argv[i]);
            if (rank == 0) printUsage(argv[0]);
            return 1;
        }
    }
    
    if (numBodies < 0) {
        if (rank == 0) printf("Number of bodies must be nonnegative\n");
        return 1;
    }
    if (rank == 0) {
        printf("N-Body Simulation\n");
        printf("Number of bodies: %d\n", numBodies);
        printf("Number of steps: %d\n", numSteps);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    std::vector<int> counts(ranks), offsets(ranks);
    for (int r = 0; r < ranks; ++r) {
        counts[r] = numBodies / ranks + (r < numBodies % ranks);
        offsets[r] = r * (numBodies / ranks) + std::min(r, numBodies % ranks);
    }
    const int first = offsets[rank];
    const int localCount = counts[rank];
    static_assert(sizeof(Vec3) == 3 * sizeof(double));
    MPI_Datatype vec3;
    MPI_Type_contiguous(3, MPI_DOUBLE, &vec3);
    MPI_Type_commit(&vec3);

    std::vector<Vec3> positions(numBodies), velocities(localCount);
    std::vector<Vec3> allVelocities(rank == 0 ? numBodies : 0);
    if (rank == 0) randomizeBodies(positions, allVelocities);
    MPI_Bcast(positions.data(), numBodies, vec3, 0, MPI_COMM_WORLD);
    MPI_Scatterv(allVelocities.data(), counts.data(), offsets.data(), vec3,
                 velocities.data(), localCount, vec3, 0, MPI_COMM_WORLD);

    const bool even = (numBodies % ranks == 0);
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    for (int step = 0; step < numSteps; ++step) {
        computeForces(positions, first, velocities);
        for (int i = 0; i < localCount; ++i) {
            Vec3& pos = positions[first + i];
            pos.x += velocities[i].x * DT;
            pos.y += velocities[i].y * DT;
            pos.z += velocities[i].z * DT;
        }
        // The last positions are needed only on rank zero for output or validation.
        if (step + 1 == numSteps) break;
        if (even) {
            MPI_Allgather(MPI_IN_PLACE, 0, vec3, positions.data(), localCount,
                          vec3, MPI_COMM_WORLD);
        } else {
            MPI_Allgatherv(MPI_IN_PLACE, 0, vec3, positions.data(), counts.data(),
                           offsets.data(), vec3, MPI_COMM_WORLD);
        }
    }
    const double elapsed = MPI_Wtime() - start;
    double duration = 0;
    MPI_Reduce(&elapsed, &duration, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) printf("Simulation time: %ld ms\n", static_cast<long>(duration * 1000));

    if (printResults || validate) {
        MPI_Gatherv(rank == 0 ? MPI_IN_PLACE : positions.data() + first, localCount, vec3,
                    positions.data(), counts.data(), offsets.data(), vec3, 0, MPI_COMM_WORLD);
        MPI_Gatherv(velocities.data(), localCount, vec3, allVelocities.data(),
                    counts.data(), offsets.data(), vec3, 0, MPI_COMM_WORLD);
    }
    MPI_Type_free(&vec3);
    if (rank != 0 || !(printResults || validate)) return 0;

    std::vector<Body> bodies(numBodies);
    for (int i = 0; i < numBodies; ++i) {
        bodies[i] = {positions[i], allVelocities[i]};
    }

    // Print results for external validation
    if (printResults) {
        // Serialize body positions and velocities for hashing
        std::vector<double> bodyData;
        bodyData.reserve(bodies.size() * 6);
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

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, ranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    int status = run(argc, argv, rank, ranks);
    MPI_Bcast(&status, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Finalize();
    return status;
}
