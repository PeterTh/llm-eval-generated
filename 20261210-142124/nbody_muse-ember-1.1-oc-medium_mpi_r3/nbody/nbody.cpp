#include <mpi.h>

#include <algorithm>
#include <chrono>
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

// Generate the initial state exactly as the serial code did (same rand_r
// sequence on rank 0), packed as [pos.xyz, vel.xyz] per body.
std::vector<double> randomizeBodiesPacked(int numBodies) {
    std::vector<double> data(static_cast<size_t>(std::max(numBodies, 0)) * 6);
    unsigned int seed = 42;
    for (size_t i = 0; i < static_cast<size_t>(std::max(numBodies, 0)); ++i) {
        double* b = &data[i * 6];
        b[0] = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        b[1] = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        b[2] = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        b[3] = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        b[4] = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        b[5] = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
    }
    return data;
}

// Total energy over packed [pos.xyz, vel.xyz] bodies, summed in the same
// order (and with the same arithmetic) as the serial implementation.
double computeTotalEnergyPacked(const std::vector<double>& bodies) {
    double energy = 0.0;
    const size_t n = bodies.size() / 6;

    for (size_t i = 0; i < n; ++i) {
        const double* b = &bodies[i * 6];
        energy += 0.5 * (b[3] * b[3] + b[4] * b[4] + b[5] * b[5]);
    }

    for (size_t i = 0; i < n; ++i) {
        const double* bi = &bodies[i * 6];
        for (size_t j = i + 1; j < n; ++j) {
            const double* bj = &bodies[j * 6];
            const double dx = bj[0] - bi[0];
            const double dy = bj[1] - bi[1];
            const double dz = bj[2] - bi[2];
            const double dist = std::sqrt(dx * dx + dy * dy + dz * dz + SOFTENING);
            energy -= 1.0 / dist;
        }
    }

    return energy;
}

// Validate packed bodies; identical checks/order to the serial code.
bool validateSimulationPacked(const std::vector<double>& bodies) {
    const size_t n = bodies.size() / 6;
    for (size_t i = 0; i < n; ++i) {
        const double* b = &bodies[i * 6];
        if (!std::isfinite(b[0]) || !std::isfinite(b[1]) || !std::isfinite(b[2]) ||
            !std::isfinite(b[3]) || !std::isfinite(b[4]) || !std::isfinite(b[5])) {
            printf("Validation failed: found NaN or Inf value in body state\n");
            return false;
        }
        const double maxPos = 1e6;
        const double maxVel = 1e6;
        if (std::abs(b[0]) > maxPos || std::abs(b[1]) > maxPos || std::abs(b[2]) > maxPos) {
            printf("Validation failed: body position exceeds reasonable bounds\n");
            return false;
        }
        if (std::abs(b[3]) > maxVel || std::abs(b[4]) > maxVel || std::abs(b[5]) > maxVel) {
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

    int rank = 0, worldSize = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &worldSize);
    const bool isRoot = (rank == 0);

    int numBodies = 1024;
    int numSteps = 10;
    bool validate = false;
    bool printResults = false;

    // Parse command line arguments (identical on every rank)
    int parseResult = -1;  // -1 = continue, otherwise exit code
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
            parseResult = 0;
            break;
        } else {
            if (isRoot) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            parseResult = 1;
            break;
        }
    }
    if (parseResult >= 0) {
        MPI_Finalize();
        return parseResult;
    }

    const int N = std::max(numBodies, 0);

    if (isRoot) {
        printf("N-Body Simulation\n");
        printf("Number of bodies: %d\n", numBodies);
        printf("Number of steps: %d\n", numSteps);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // Contiguous balanced partition of bodies over ranks.
    const int base = (worldSize > 0) ? N / worldSize : N;
    const int rem = (worldSize > 0) ? N % worldSize : 0;
    std::vector<int> counts(worldSize), displs(worldSize);
    std::vector<int> counts6(worldSize), displs6(worldSize);
    int offset = 0;
    for (int r = 0; r < worldSize; ++r) {
        counts[r] = base + (r < rem ? 1 : 0);
        displs[r] = offset;
        counts6[r] = counts[r] * 6;
        displs6[r] = offset * 6;
        offset += counts[r];
    }
    const int nlocal = counts[rank];
    const int localStart = displs[rank];

    // Distributed state: each rank owns [localStart, localStart+nlocal).
    // Buffers are sized >=1 so MPI always gets valid pointers (zero-count
    // ranks, incl. worldSize > N, are handled by the collectives).
    std::vector<Vec3> localPos(static_cast<size_t>(std::max(nlocal, 1)));
    std::vector<Vec3> localVel(static_cast<size_t>(std::max(nlocal, 1)));
    std::vector<Vec3> allPos(static_cast<size_t>(std::max(N, 1)));
    // Replicated snapshot in the serial Body layout. Keeping this layout
    // (and the serial loop form below) preserves the serial floating-point
    // contraction/summation behaviour bit-for-bit.
    std::vector<Body> allBodies(static_cast<size_t>(std::max(N, 1)));

    // Initial state: generated once on rank 0 with the serial rand_r
    // sequence, then scattered (once, O(N) total) to the owners.
    {
        std::vector<double> initPacked;
        const double* sendBuf = nullptr;
        if (isRoot) {
            initPacked = randomizeBodiesPacked(N);
            sendBuf = initPacked.data();
        }
        std::vector<double> localInit(static_cast<size_t>(std::max(nlocal * 6, 1)));
        MPI_Scatterv(const_cast<double*>(sendBuf), counts6.data(), displs6.data(), MPI_DOUBLE,
                     localInit.data(), nlocal * 6, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        for (int i = 0; i < nlocal; ++i) {
            const double* b = &localInit[static_cast<size_t>(i) * 6];
            localPos[i] = Vec3(b[0], b[1], b[2]);
            localVel[i] = Vec3(b[3], b[4], b[5]);
        }
    }

    // Datatype for one position (3 contiguous doubles) for the allgather.
    MPI_Datatype vec3Type;
    MPI_Type_contiguous(3, MPI_DOUBLE, &vec3Type);
    MPI_Type_commit(&vec3Type);

    MPI_Barrier(MPI_COMM_WORLD);
    const auto start = std::chrono::high_resolution_clock::now();

    const int nGlobal = N;

    for (int step = 0; step < numSteps; ++step) {
        // One collective per step: every rank receives all updated
        // positions (bandwidth-optimal allgather of 24 bytes/body).
        MPI_Allgatherv(localPos.data(), nlocal, vec3Type,
                       allPos.data(), counts.data(), displs.data(), vec3Type,
                       MPI_COMM_WORLD);

        // Materialize this step's position snapshot in the serial Body
        // layout (O(N) copy, negligible against the O(N*nlocal) forces),
        // with owned velocities placed in their global slots.
        for (int j = 0; j < nGlobal; ++j) {
            allBodies[j].pos = allPos[j];
        }
        for (int i = 0; i < nlocal; ++i) {
            allBodies[localStart + i].vel = localVel[i];
        }

        // Forces for owned bodies against every body, in global index
        // order j = 0..N-1 with the serial arithmetic and loop form, so
        // each body's update is bit-identical to the serial code
        // regardless of the partition. Forces read only the snapshot
        // (allBodies positions), never the updated localPos.
        for (int i = 0; i < nlocal; ++i) {
            const int gi = localStart + i;
            double Fx = 0.0, Fy = 0.0, Fz = 0.0;

            for (int j = 0; j < nGlobal; ++j) {
                const double dx = allBodies[j].pos.x - allBodies[gi].pos.x;
                const double dy = allBodies[j].pos.y - allBodies[gi].pos.y;
                const double dz = allBodies[j].pos.z - allBodies[gi].pos.z;
                const double distSqr = dx * dx + dy * dy + dz * dz + SOFTENING;
                const double invDist = 1.0 / std::sqrt(distSqr);
                const double invDist3 = invDist * invDist * invDist;

                Fx += dx * invDist3;
                Fy += dy * invDist3;
                Fz += dz * invDist3;
            }

            allBodies[gi].vel.x += DT * Fx;
            allBodies[gi].vel.y += DT * Fy;
            allBodies[gi].vel.z += DT * Fz;
            localVel[i] = allBodies[gi].vel;
        }

        for (int i = 0; i < nlocal; ++i) {
            Vec3& vel = localVel[i];
            Vec3& pos = localPos[i];
            pos.x += vel.x * DT;
            pos.y += vel.y * DT;
            pos.z += vel.z * DT;
        }
    }

    const auto end = std::chrono::high_resolution_clock::now();
    const double localSeconds =
        std::chrono::duration_cast<std::chrono::duration<double>>(end - start).count();

    double maxSeconds = 0.0;
    MPI_Reduce(&localSeconds, &maxSeconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (isRoot) {
        printf("Simulation time: %ld ms\n", static_cast<long>(maxSeconds * 1000.0));
    }

    int exitCode = 0;

    if (printResults || validate) {
        // Gather the full state (original body order) on rank 0, once.
        std::vector<double> localPacked(static_cast<size_t>(std::max(nlocal * 6, 1)));
        for (int i = 0; i < nlocal; ++i) {
            double* b = &localPacked[static_cast<size_t>(i) * 6];
            b[0] = localPos[i].x;
            b[1] = localPos[i].y;
            b[2] = localPos[i].z;
            b[3] = localVel[i].x;
            b[4] = localVel[i].y;
            b[5] = localVel[i].z;
        }

        std::vector<double> fullPacked;
        double* recvBuf = nullptr;
        std::vector<double> dummy(1, 0.0);
        if (isRoot) {
            fullPacked.resize(static_cast<size_t>(N) * 6);
            recvBuf = fullPacked.data();
        }
        MPI_Gatherv(localPacked.data(), nlocal * 6, MPI_DOUBLE,
                    recvBuf ? recvBuf : dummy.data(),
                    counts6.data(), displs6.data(), MPI_DOUBLE,
                    0, MPI_COMM_WORLD);

        if (isRoot) {
            if (printResults) {
                print_results(fullPacked, "Bodies");
            }
            if (validate) {
                printf("Validating simulation results...\n");
                if (validateSimulationPacked(fullPacked)) {
                    double finalEnergy = computeTotalEnergyPacked(fullPacked);
                    printf("Final energy: %.6f\n", finalEnergy);
                    printf("Validation: PASSED\n");
                    exitCode = 0;
                } else {
                    printf("Validation: FAILED\n");
                    exitCode = 1;
                }
            }
        }
        if (validate) {
            MPI_Bcast(&exitCode, 1, MPI_INT, 0, MPI_COMM_WORLD);
        }
    }

    MPI_Type_free(&vec3Type);
    MPI_Finalize();
    return exitCode;
}
