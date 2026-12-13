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

// Identical sequential initialization to the original code: the global
// rand_r sequence (seed 42) is generated in body order, then scattered.
static void randomizeBodies(std::vector<Body>& bodies, unsigned int seed = 42) {
    for (auto& body : bodies) {
        body.pos.x = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        body.pos.y = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        body.pos.z = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        body.vel.x = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        body.vel.y = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        body.vel.z = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
    }
}

// Contiguous block partition: sizes differ by at most one body.
static inline int localCount(int n, int size, int rank) {
    return n / size + (rank < n % size ? 1 : 0);
}
static inline int localOffset(int n, int size, int rank) {
    const int base = n / size, rem = n % size;
    return rank * base + (rank < rem ? rank : rem);
}

// Forces on local bodies + fused integration. The summation over j runs
// in the original sequential order with the original expressions; the
// no-tree-vectorize pragma (mirrored by a CMake flag) keeps scalar FP
// codegen, which reproduces the serial contraction pattern bit-for-bit
// at any rank count. Velocities never feed back into forces within a
// step and forces read only the replicated position snapshot, so fusing
// the velocity/position update per body is exact.
#pragma GCC push_options
#pragma GCC optimize("no-tree-vectorize")
static void computeLocalForcesAndIntegrate(
        const double* __restrict__ gx, const double* __restrict__ gy,
        const double* __restrict__ gz, int nGlobal, int localOffsetN,
        double* __restrict__ lx, double* __restrict__ ly, double* __restrict__ lz,
        double* __restrict__ vx, double* __restrict__ vy, double* __restrict__ vz,
        int myN) {
    for (int i = 0; i < myN; ++i) {
        const double xi = gx[localOffsetN + i];
        const double yi = gy[localOffsetN + i];
        const double zi = gz[localOffsetN + i];
        double Fx = 0.0, Fy = 0.0, Fz = 0.0;
        for (int j = 0; j < nGlobal; ++j) {
            const double dx = gx[j] - xi;
            const double dy = gy[j] - yi;
            const double dz = gz[j] - zi;
            const double distSqr = dx * dx + dy * dy + dz * dz + SOFTENING;
            const double invDist = 1.0 / std::sqrt(distSqr);
            const double invDist3 = invDist * invDist * invDist;
            Fx += dx * invDist3;
            Fy += dy * invDist3;
            Fz += dz * invDist3;
        }
        vx[i] += DT * Fx;
        vy[i] += DT * Fy;
        vz[i] += DT * Fz;
        lx[i] += vx[i] * DT;
        ly[i] += vy[i] * DT;
        lz[i] += vz[i] * DT;
    }
}
#pragma GCC pop_options

static void printUsage(const char* progName) {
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
    if (numBodies < 0) numBodies = 0;
    const int N = numBodies;
    const int myN = localCount(N, size, rank);
    const int myOff = localOffset(N, size, rank);

    if (isRoot) {
        printf("N-Body Simulation\n");
        printf("Number of bodies: %d\n", numBodies);
        printf("Number of steps: %d\n", numSteps);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // ---- Partition bookkeeping (element counts, in MPI_DOUBLE units) ----
    std::vector<int> posCounts(size), posDispls(size), bodyCounts(size), bodyDispls(size);
    for (int r = 0; r < size; ++r) {
        const int c = localCount(N, size, r);
        const int o = localOffset(N, size, r);
        posCounts[r] = c * 3;   posDispls[r] = o * 3;
        bodyCounts[r] = c * 6;  bodyDispls[r] = o * 6;
    }

    // ---- Initialize: rank 0 generates the exact original sequence, scatter ----
    // Local state in structure-of-arrays layout (sequential streams).
    std::vector<double> lx(myN), ly(myN), lz(myN), vx(myN), vy(myN), vz(myN);
    {
        std::vector<double> sendBuf;
        const double* sendPtr = nullptr;
        if (isRoot) {
            std::vector<Body> bodies(N);
            randomizeBodies(bodies);
            sendBuf.resize((size_t)N * 6);
            for (int i = 0; i < N; ++i) {
                double* d = &sendBuf[(size_t)i * 6];
                d[0] = bodies[i].pos.x; d[1] = bodies[i].pos.y; d[2] = bodies[i].pos.z;
                d[3] = bodies[i].vel.x; d[4] = bodies[i].vel.y; d[5] = bodies[i].vel.z;
            }
            sendPtr = sendBuf.data();
        }
        std::vector<double> recvBuf((size_t)myN * 6);
        MPI_Scatterv(sendPtr, bodyCounts.data(), bodyDispls.data(), MPI_DOUBLE,
                     recvBuf.data(), myN * 6, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        for (int i = 0; i < myN; ++i) {
            const double* d = &recvBuf[(size_t)i * 6];
            lx[i] = d[0]; ly[i] = d[1]; lz[i] = d[2];
            vx[i] = d[3]; vy[i] = d[4]; vz[i] = d[5];
        }
    }

    // Replicated global positions. Packed (xyz-interleaved) buffer is the
    // target of a single Allgatherv per step; gx/gy/gz are its SoA form.
    std::vector<double> gPacked((size_t)N * 3);
    std::vector<double> gx(N), gy(N), gz(N);
    std::vector<double> lPacked((size_t)myN * 3);

    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    const double* __restrict__ gx_p = gx.data();
    const double* __restrict__ gy_p = gy.data();
    const double* __restrict__ gz_p = gz.data();

    for (int step = 0; step < numSteps; ++step) {
        // Pack local positions and exchange with one collective per step.
        for (int i = 0; i < myN; ++i) {
            double* d = &lPacked[(size_t)i * 3];
            d[0] = lx[i]; d[1] = ly[i]; d[2] = lz[i];
        }
        if (size > 1) {
            MPI_Allgatherv(lPacked.data(), myN * 3, MPI_DOUBLE,
                           gPacked.data(), posCounts.data(), posDispls.data(),
                           MPI_DOUBLE, MPI_COMM_WORLD);
        } else {
            gPacked = lPacked;
        }
        // De-interleave into SoA global arrays (original body order).
        for (int j = 0; j < N; ++j) {
            gx[j] = gPacked[(size_t)j * 3 + 0];
            gy[j] = gPacked[(size_t)j * 3 + 1];
            gz[j] = gPacked[(size_t)j * 3 + 2];
        }

        computeLocalForcesAndIntegrate(gx.data(), gy.data(), gz.data(), N, myOff,
                                       lx.data(), ly.data(), lz.data(),
                                       vx.data(), vy.data(), vz.data(), myN);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    long localElapsedMs = duration.count();
    long maxElapsedMs = 0;
    MPI_Reduce(&localElapsedMs, &maxElapsedMs, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    if (isRoot) printf("Simulation time: %ld ms\n", maxElapsedMs);

    // ---- Results: gather local bodies to rank 0 in original order ----
    if (printResults) {
        std::vector<double> packed((size_t)myN * 6);
        for (int i = 0; i < myN; ++i) {
            double* d = &packed[(size_t)i * 6];
            d[0] = lx[i]; d[1] = ly[i]; d[2] = lz[i];
            d[3] = vx[i]; d[4] = vy[i]; d[5] = vz[i];
        }
        std::vector<double> bodyData;
        if (isRoot) bodyData.resize((size_t)N * 6);
        if (N > 0) {
            MPI_Gatherv(packed.data(), myN * 6, MPI_DOUBLE,
                        bodyData.data(), bodyCounts.data(), bodyDispls.data(),
                        MPI_DOUBLE, 0, MPI_COMM_WORLD);
        }
        if (isRoot) print_results(bodyData, "Bodies");
    }

    // ---- Validation: local checks + parallel energy reduction ----
    if (validate) {
        if (isRoot) printf("Validating simulation results...\n");

        // 0 = ok, 1 = non-finite, 2 = position bound, 3 = velocity bound
        int localCode = 0;
        const double maxPos = 1e6, maxVel = 1e6;
        for (int i = 0; i < myN && localCode == 0; ++i) {
            if (!std::isfinite(lx[i]) || !std::isfinite(ly[i]) || !std::isfinite(lz[i]) ||
                !std::isfinite(vx[i]) || !std::isfinite(vy[i]) || !std::isfinite(vz[i])) {
                localCode = 1;
            } else if (std::abs(lx[i]) > maxPos || std::abs(ly[i]) > maxPos || std::abs(lz[i]) > maxPos) {
                localCode = 2;
            } else if (std::abs(vx[i]) > maxVel || std::abs(vy[i]) > maxVel || std::abs(vz[i]) > maxVel) {
                localCode = 3;
            }
        }
        int failCode = 0;
        MPI_Allreduce(&localCode, &failCode, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);

        if (failCode != 0) {
            if (isRoot) {
                if (failCode == 1)
                    printf("Validation failed: found NaN or Inf value in body state\n");
                else if (failCode == 2)
                    printf("Validation failed: body position exceeds reasonable bounds\n");
                else
                    printf("Validation failed: body velocity exceeds reasonable bounds\n");
                printf("Validation: FAILED\n");
            }
            MPI_Finalize();
            return 1;
        }

        // Energy: kinetic over local bodies; potential over pairs (i,j),
        // i<j, with i local (global positions are replicated, so refresh
        // them once from the final local positions).
        for (int i = 0; i < myN; ++i) {
            double* d = &lPacked[(size_t)i * 3];
            d[0] = lx[i]; d[1] = ly[i]; d[2] = lz[i];
        }
        if (size > 1) {
            MPI_Allgatherv(lPacked.data(), myN * 3, MPI_DOUBLE,
                           gPacked.data(), posCounts.data(), posDispls.data(),
                           MPI_DOUBLE, MPI_COMM_WORLD);
        } else {
            gPacked = lPacked;
        }
        for (int j = 0; j < N; ++j) {
            gx[j] = gPacked[(size_t)j * 3 + 0];
            gy[j] = gPacked[(size_t)j * 3 + 1];
            gz[j] = gPacked[(size_t)j * 3 + 2];
        }

        double localEnergy = 0.0;
        for (int i = 0; i < myN; ++i) {
            localEnergy += 0.5 * (vx[i] * vx[i] + vy[i] * vy[i] + vz[i] * vz[i]);
        }
        double localPotential = 0.0;
        for (int i = 0; i < myN; ++i) {
            const int gi = myOff + i;
            const double xi = gx_p[gi], yi = gy_p[gi], zi = gz_p[gi];
            for (int j = gi + 1; j < N; ++j) {
                const double dx = gx_p[j] - xi;
                const double dy = gy_p[j] - yi;
                const double dz = gz_p[j] - zi;
                const double dist = std::sqrt(dx * dx + dy * dy + dz * dz + SOFTENING);
                localPotential -= 1.0 / dist;
            }
        }
        double totalEnergy = 0.0;
        const double localTotal = localEnergy + localPotential;
        MPI_Allreduce(&localTotal, &totalEnergy, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

        if (isRoot) {
            printf("Final energy: %.6f\n", totalEnergy);
            printf("Validation: PASSED\n");
        }
    }

    MPI_Finalize();
    return 0;
}
