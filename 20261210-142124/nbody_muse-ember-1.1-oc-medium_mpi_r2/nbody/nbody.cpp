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

// ---------------------------------------------------------------------------
// MPI-parallel N-body simulation.
//
// Data distribution: bodies are partitioned into contiguous, nearly equal
// blocks, one block per MPI rank.  Each rank stores its local positions
// (packed as three contiguous SoA segments: x[Nloc], y[Nloc], z[Nloc]) and
// its local velocities (vx, vy, vz).
//
// Per step each rank needs every body's position to compute the forces on
// its own bodies.  This is satisfied with a single MPI_Allgatherv of the
// packed local positions into a globally blocked buffer:
//   block r = [ x of rank r | y of rank r | z of rank r ]
// Blocks appear in rank order, so iterating blocks in order visits bodies
// in exactly the original global index order.  Together with evaluating
// each body's force sum in the original order with the original arithmetic,
// the per-body results are bitwise identical to the serial code for any
// number of ranks.
//
// Forces are computed only for local bodies and only local bodies are
// integrated, so work per rank is O(N^2 / P) and communication per step is
// a single Allgatherv of 3N doubles (bandwidth-optimal).  No other
// communication occurs inside the timed loop.
// ---------------------------------------------------------------------------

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

    // Parse command line arguments (identical on every rank).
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
            MPI_Finalize();
            return 0;
        } else {
            if (isRoot) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 1;
        }
    }

    if (numBodies < 0 || numSteps < 0) {
        if (isRoot) printf("Invalid arguments: -n and -s must be non-negative\n");
        MPI_Finalize();
        return 1;
    }

    const int N = numBodies;

    // Contiguous balanced partition (first `rem` ranks take one extra body).
    const int base = (size > 0) ? N / size : N;
    const int rem = (size > 0) ? N % size : 0;
    const int localN = base + (rank < rem ? 1 : 0);
    const int offset = rank * base + std::min(rank, rem);  // first global index

    // Per-rank body counts / offsets, for Allgatherv/Gatherv bookkeeping.
    std::vector<int> counts(size), offsets(size);
    for (int r = 0; r < size; ++r) {
        counts[r] = base + (r < rem ? 1 : 0);
        offsets[r] = r * base + std::min(r, rem);
    }
    // Allgatherv operates on the packed position buffer: 3 doubles per body.
    // Block r occupies a contiguous chunk of 3*counts[r] doubles.
    std::vector<int> recvCounts(size), recvDispls(size);
    for (int r = 0; r < size; ++r) {
        recvCounts[r] = 3 * counts[r];
        recvDispls[r] = 3 * offsets[r];
    }

    if (isRoot) {
        printf("N-Body Simulation\n");
        printf("Number of bodies: %d\n", N);
        printf("Number of steps: %d\n", numSteps);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        fflush(stdout);
    }

    // Local state, SoA.  localPos is a single packed buffer laid out as
    // [x(localN) | y(localN) | z(localN)] so it can go into Allgatherv
    // without copying.  At least one element is allocated so that data()
    // is never null for zero-count ranks.
    std::vector<double> localPos(std::max<size_t>(1, 3 * static_cast<size_t>(localN)));
    std::vector<double> velX(localN), velY(localN), velZ(localN);
    double* __restrict__ lx = localPos.data();
    double* __restrict__ ly = lx + localN;
    double* __restrict__ lz = ly + localN;

    // Initialize the local slice with the exact same random sequence as the
    // serial code (seed 42, six rand_r draws per body in global order) by
    // skipping the draws belonging to preceding blocks.  This costs no
    // communication and keeps memory O(N/P) per rank.
    {
        unsigned int seed = 42;
        for (int i = 0; i < offset; ++i) {
            for (int c = 0; c < 6; ++c) (void)rand_r(&seed);
        }
        for (int i = 0; i < localN; ++i) {
            lx[i] = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
            ly[i] = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
            lz[i] = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
            velX[i] = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
            velY[i] = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
            velZ[i] = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        }
    }

    // Globally gathered positions in Blocked SoA form (see header comment).
    std::vector<double> allPos(std::max<size_t>(1, 3 * static_cast<size_t>(N)));
    double* __restrict__ all = allPos.data();
    const int sendCount = 3 * localN;

    double* __restrict__ vx = velX.data();
    double* __restrict__ vy = velY.data();
    double* __restrict__ vz = velZ.data();

    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    for (int step = 0; step < numSteps; ++step) {
        // One collective per step: gather every position on every rank.
        MPI_Allgatherv(localPos.data(), sendCount, MPI_DOUBLE,
                       allPos.data(), recvCounts.data(), recvDispls.data(),
                       MPI_DOUBLE, MPI_COMM_WORLD);

        // Forces on local bodies only, in original global j order, with the
        // original arithmetic.  Integrate local bodies in place.
        for (int i = 0; i < localN; ++i) {
            const double xi = lx[i], yi = ly[i], zi = lz[i];
            double Fx = 0.0, Fy = 0.0, Fz = 0.0;

            for (int r = 0; r < size; ++r) {
                const int cnt = counts[r];
                if (cnt == 0) continue;
                const double* __restrict__ bx = all + recvDispls[r];
                const double* __restrict__ by = bx + cnt;
                const double* __restrict__ bz = by + cnt;
                for (int k = 0; k < cnt; ++k) {
                    const double dx = bx[k] - xi;
                    const double dy = by[k] - yi;
                    const double dz = bz[k] - zi;
                    const double distSqr = dx * dx + dy * dy + dz * dz + SOFTENING;
                    const double invDist = 1.0 / std::sqrt(distSqr);
                    const double invDist3 = invDist * invDist * invDist;

                    Fx += dx * invDist3;
                    Fy += dy * invDist3;
                    Fz += dz * invDist3;
                }
            }

            vx[i] += DT * Fx;
            vy[i] += DT * Fy;
            vz[i] += DT * Fz;
        }

        for (int i = 0; i < localN; ++i) {
            lx[i] += vx[i] * DT;
            ly[i] += vy[i] * DT;
            lz[i] += vz[i] * DT;
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    if (isRoot) printf("Simulation time: %ld ms\n", duration.count());

    int exitCode = 0;

    // Print results for external validation: gather local bodies, in global
    // order and per-body (pos, vel) interleaving exactly as the serial code,
    // onto rank 0.
    if (printResults) {
        std::vector<double> send(static_cast<size_t>(6) * localN);
        for (int i = 0; i < localN; ++i) {
            send[6 * i + 0] = lx[i];
            send[6 * i + 1] = ly[i];
            send[6 * i + 2] = lz[i];
            send[6 * i + 3] = vx[i];
            send[6 * i + 4] = vy[i];
            send[6 * i + 5] = vz[i];
        }
        std::vector<double> bodyData;
        if (isRoot) bodyData.resize(static_cast<size_t>(6) * N);
        std::vector<int> gCounts(size), gDispls(size);
        for (int r = 0; r < size; ++r) {
            gCounts[r] = 6 * counts[r];
            gDispls[r] = 6 * offsets[r];
        }
        MPI_Gatherv(send.data(), 6 * localN, MPI_DOUBLE,
                    isRoot ? bodyData.data() : nullptr,
                    isRoot ? gCounts.data() : nullptr,
                    isRoot ? gDispls.data() : nullptr,
                    MPI_DOUBLE, 0, MPI_COMM_WORLD);
        if (isRoot) print_results(bodyData, "Bodies");
    }

    // Validation: finite / bounded ranges on local bodies, then a global
    // reduction.  Energy is likewise accumulated locally (kinetic from
    // local bodies, potential over pairs i<j assigned to the owner of i)
    // and reduced with a single MPI_Allreduce.
    if (validate) {
        if (isRoot) printf("Validating simulation results...\n");

        bool localOk = true;
        if (localN > 0) {
            const double maxPos = 1e6;
            const double maxVel = 1e6;
            for (int i = 0; i < localN; ++i) {
                const double px = lx[i], py = ly[i], pz = lz[i];
                const double qx = vx[i], qy = vy[i], qz = vz[i];
                if (localOk && (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz) ||
                                !std::isfinite(qx) || !std::isfinite(qy) || !std::isfinite(qz))) {
                    if (isRoot) printf("Validation failed: found NaN or Inf value in body state\n");
                    localOk = false;
                } else if (localOk && (std::abs(px) > maxPos || std::abs(py) > maxPos || std::abs(pz) > maxPos)) {
                    if (isRoot) printf("Validation failed: body position exceeds reasonable bounds\n");
                    localOk = false;
                } else if (localOk && (std::abs(qx) > maxVel || std::abs(qy) > maxVel || std::abs(qz) > maxVel)) {
                    if (isRoot) printf("Validation failed: body velocity exceeds reasonable bounds\n");
                    localOk = false;
                }
            }
        }
        // Even ranks that see a failure must call the reduction.
        // (Scanning continues above regardless; only localOk matters.)
        int okInt = localOk ? 1 : 0;
        int globalOk = 0;
        MPI_Allreduce(&okInt, &globalOk, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);

        if (globalOk) {
            // Fresh positions are already in localPos.  If numSteps == 0
            // `all` was never filled, so gather once before the potential sum.
            if (numSteps == 0) {
                MPI_Allgatherv(localPos.data(), sendCount, MPI_DOUBLE,
                               allPos.data(), recvCounts.data(), recvDispls.data(),
                               MPI_DOUBLE, MPI_COMM_WORLD);
            }
            double energy = 0.0;
            for (int i = 0; i < localN; ++i) {
                energy += 0.5 * (vx[i] * vx[i] + vy[i] * vy[i] + vz[i] * vz[i]);
            }
            for (int i = 0; i < localN; ++i) {
                const double xi = lx[i], yi = ly[i], zi = lz[i];
                for (int r = rank; r < size; ++r) {
                    const int cnt = counts[r];
                    if (cnt == 0) continue;
                    const double* __restrict__ bx = all + recvDispls[r];
                    const double* __restrict__ by = bx + cnt;
                    const double* __restrict__ bz = by + cnt;
                    const int k0 = (r == rank) ? (i + 1) : 0;
                    for (int k = k0; k < cnt; ++k) {
                        const double dx = bx[k] - xi;
                        const double dy = by[k] - yi;
                        const double dz = bz[k] - zi;
                        const double dist = std::sqrt(dx * dx + dy * dy + dz * dz + SOFTENING);
                        energy -= 1.0 / dist;
                    }
                }
            }
            double totalEnergy = 0.0;
            MPI_Allreduce(&energy, &totalEnergy, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            if (isRoot) {
                printf("Final energy: %.6f\n", totalEnergy);
                printf("Validation: PASSED\n");
            }
            exitCode = 0;
        } else {
            if (isRoot) printf("Validation: FAILED\n");
            exitCode = 1;
        }
    }

    MPI_Finalize();
    return exitCode;
}
