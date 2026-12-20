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

// Keep each rank's targets contiguous, including when some ranks have no work.
struct Partition {
    std::vector<int> counts, offsets;

    Partition(int n, int ranks) : counts(ranks), offsets(ranks) {
        for (int r = 0; r < ranks; ++r) {
            counts[r] = n / ranks + (r < n % ranks);
            offsets[r] = r * (n / ranks) + std::min(r, n % ranks);
        }
    }
};

void randomizeBodies(std::vector<Vec3>& positions, std::vector<Vec3>& velocities) {
    unsigned int seed = 42;
    auto sample = [&]() { return 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0; };
    for (size_t i = 0; i < positions.size(); ++i) {
        positions[i] = {sample(), sample(), sample()};
        velocities[i] = {sample(), sample(), sample()};
    }
}

// Vectorize across independent targets. Each lane sees the same sequence of
// sources as the serial loop, with no horizontal reduction or reassociation.
constexpr int Width = 8;

void accelerate(const std::vector<Vec3>& positions, int first, Vec3* velocities, int active) {
    double x[Width], y[Width], z[Width];
    double fx[Width]{}, fy[Width]{}, fz[Width]{};
    for (int k = 0; k < Width; ++k) {
        const auto& p = positions[first + std::min(k, active - 1)];
        x[k] = p.x;
        y[k] = p.y;
        z[k] = p.z;
    }
    for (const auto& source : positions) {
        #pragma GCC unroll 1
        for (int k = 0; k < Width; ++k) {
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
    for (int k = 0; k < active; ++k) {
        // Round the velocity increments before adding them, as in the serial kernel.
        const volatile double vx = DT * fx[k], vy = DT * fy[k], vz = DT * fz[k];
        velocities[k].x += vx;
        velocities[k].y += vy;
        velocities[k].z += vz;
    }
}

void advance(std::vector<Vec3>& positions, int first, std::vector<Vec3>& velocities) {
    const int count = velocities.size();
    for (int i = 0; i < count; ) {
        // Repeat the last target in unused lanes of a partial batch.
        const int active = std::min(Width, count - i);
        accelerate(positions, first + i, velocities.data() + i, active);
        i += active;
    }

    // All local forces must read the old positions before any are replaced.
    for (int i = 0; i < count; ++i) {
        auto& p = positions[first + i];
        p.x += velocities[i].x * DT;
        p.y += velocities[i].y * DT;
        p.z += velocities[i].z * DT;
    }
}

double computeTotalEnergy(const std::vector<Vec3>& positions, const std::vector<Vec3>& velocities) {
    double energy = 0.0;
    const size_t n = positions.size();
    
    // Kinetic energy (assuming unit mass)
    for (size_t i = 0; i < positions.size(); ++i) {
        energy += 0.5 * (velocities[i].x * velocities[i].x + 
                        velocities[i].y * velocities[i].y + 
                        velocities[i].z * velocities[i].z);
    }
    
    // Potential energy (assuming unit mass for all bodies)
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = i + 1; j < n; ++j) {
            const double dx = positions[j].x - positions[i].x;
            const double dy = positions[j].y - positions[i].y;
            const double dz = positions[j].z - positions[i].z;
            const double dist = std::sqrt(dx * dx + dy * dy + dz * dz + SOFTENING);
            energy -= 1.0 / dist;
        }
    }
    
    return energy;
}

// Validate that simulation produces finite, reasonable values
bool validateSimulation(const std::vector<Vec3>& positions, const std::vector<Vec3>& velocities) {
    for (size_t i = 0; i < positions.size(); ++i) {
        // Check for NaN or Inf values
        if (!std::isfinite(positions[i].x) || !std::isfinite(positions[i].y) || !std::isfinite(positions[i].z) ||
            !std::isfinite(velocities[i].x) || !std::isfinite(velocities[i].y) || !std::isfinite(velocities[i].z)) {
            printf("Validation failed: found NaN or Inf value in body state\n");
            return false;
        }
        
        // Check for extreme values (bodies shouldn't fly off to infinity)
        const double maxPos = 1e6;
        const double maxVel = 1e6;
        if (std::abs(positions[i].x) > maxPos || std::abs(positions[i].y) > maxPos || std::abs(positions[i].z) > maxPos) {
            printf("Validation failed: body position exceeds reasonable bounds\n");
            return false;
        }
        if (std::abs(velocities[i].x) > maxVel || std::abs(velocities[i].y) > maxVel || std::abs(velocities[i].z) > maxVel) {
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
        if (rank == 0) fprintf(stderr, "Number of bodies must be nonnegative\n");
        return 1;
    }
    if (rank == 0) {
        printf("N-Body Simulation\n");
        printf("Number of bodies: %d\n", numBodies);
        printf("Number of steps: %d\n", numSteps);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    static_assert(sizeof(Vec3) == 3 * sizeof(double));
    MPI_Datatype vec3;
    MPI_Type_contiguous(3, MPI_DOUBLE, &vec3);
    MPI_Type_commit(&vec3);
    const Partition part(numBodies, ranks);
    const int count = part.counts[rank];
    std::vector<Vec3> positions(numBodies), localVelocities(count);
    std::vector<Vec3> velocities(rank == 0 ? numBodies : 0);
    if (rank == 0) randomizeBodies(positions, velocities);
    MPI_Bcast(positions.data(), numBodies, vec3, 0, MPI_COMM_WORLD);
    MPI_Scatterv(velocities.data(), part.counts.data(), part.offsets.data(), vec3,
                 localVelocities.data(), count, vec3, 0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    for (int step = 0; step < numSteps; ++step) {
        advance(positions, part.offsets[rank], localVelocities);
        // Only positions are needed by other ranks for the next step.
        if (step + 1 == numSteps) break;
        if (part.counts.front() == part.counts.back()) {
            MPI_Allgather(MPI_IN_PLACE, 0, vec3, positions.data(), count, vec3, MPI_COMM_WORLD);
        } else {
            MPI_Allgatherv(MPI_IN_PLACE, 0, vec3, positions.data(), part.counts.data(),
                           part.offsets.data(), vec3, MPI_COMM_WORLD);
        }
    }
    const double elapsed = MPI_Wtime() - start;
    double duration = 0;
    MPI_Reduce(&elapsed, &duration, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) printf("Simulation time: %ld ms\n", static_cast<long>(duration * 1000));

    if ((printResults || validate) && numSteps > 0) {
        MPI_Gatherv(rank == 0 ? MPI_IN_PLACE : positions.data() + part.offsets[rank],
                    count, vec3, positions.data(), part.counts.data(), part.offsets.data(),
                    vec3, 0, MPI_COMM_WORLD);
        MPI_Gatherv(localVelocities.data(), count, vec3, velocities.data(),
                    part.counts.data(), part.offsets.data(), vec3, 0, MPI_COMM_WORLD);
    }
    MPI_Type_free(&vec3);
    if (rank != 0) return 0;

    // Print results for external validation
    if (printResults) {
        // Serialize body positions and velocities for hashing
        std::vector<double> bodyData;
        bodyData.reserve(positions.size() * 6);
        for (size_t i = 0; i < positions.size(); ++i) {
            bodyData.push_back(positions[i].x);
            bodyData.push_back(positions[i].y);
            bodyData.push_back(positions[i].z);
            bodyData.push_back(velocities[i].x);
            bodyData.push_back(velocities[i].y);
            bodyData.push_back(velocities[i].z);
        }
        print_results(bodyData, "Bodies");
    }
    
    // Validation: check that simulation produces finite, reasonable values
    if (validate) {
        printf("Validating simulation results...\n");
        
        if (validateSimulation(positions, velocities)) {
            // Report final energy for reference
            double finalEnergy = computeTotalEnergy(positions, velocities);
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
    const int status = run(argc, argv, rank, ranks);
    MPI_Finalize();
    return status;
}
