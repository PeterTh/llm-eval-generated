#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>
#include <mpi.h>
#include <omp.h>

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

template <int TILE>
__global__ void computeForcesKernel(const double* __restrict__ px,
                                    const double* __restrict__ py,
                                    const double* __restrict__ pz,
                                    double* __restrict__ vx,
                                    double* __restrict__ vy,
                                    double* __restrict__ vz,
                                    double* __restrict__ ox,
                                    double* __restrict__ oy,
                                    double* __restrict__ oz,
                                    int n, int i0, int m) {
    __shared__ double sx[TILE];
    __shared__ double sy[TILE];
    __shared__ double sz[TILE];

    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const bool active = t < m;

    double xi = 0.0, yi = 0.0, zi = 0.0;
    if (active) {
        const int gi = i0 + t;
        xi = px[gi];
        yi = py[gi];
        zi = pz[gi];
    }

    double fx = 0.0, fy = 0.0, fz = 0.0;

    for (int jb = 0; jb < n; jb += TILE) {
        const int j = jb + threadIdx.x;
        if (j < n) {
            sx[threadIdx.x] = px[j];
            sy[threadIdx.x] = py[j];
            sz[threadIdx.x] = pz[j];
        }
        __syncthreads();

        if (active) {
            int lim = n - jb;
            if (lim > TILE) lim = TILE;
#pragma unroll 4
            for (int k = 0; k < lim; ++k) {
                const double dx = sx[k] - xi;
                const double dy = sy[k] - yi;
                const double dz = sz[k] - zi;
                const double distSqr = dx * dx + dy * dy + dz * dz + SOFTENING;
                const double invDist = rsqrt(distSqr);
                const double invDist3 = invDist * invDist * invDist;

                fx += dx * invDist3;
                fy += dy * invDist3;
                fz += dz * invDist3;
            }
        }
        __syncthreads();
    }

    if (active) {
        const double nvx = vx[t] + DT * fx;
        const double nvy = vy[t] + DT * fy;
        const double nvz = vz[t] + DT * fz;
        vx[t] = nvx;
        vy[t] = nvy;
        vz[t] = nvz;
        ox[t] = xi + nvx * DT;
        oy[t] = yi + nvy * DT;
        oz[t] = zi + nvz * DT;
    }
}

void computeForcesOnDevice(const double* d_px, const double* d_py, const double* d_pz,
                           double* d_vx, double* d_vy, double* d_vz,
                           double* d_ox, double* d_oy, double* d_oz,
                           int n, int i0, int m) {
    if (m <= 0) return;
    constexpr int BLOCK = 256;
    const int blocks = (m + BLOCK - 1) / BLOCK;
    computeForcesKernel<BLOCK><<<blocks, BLOCK>>>(d_px, d_py, d_pz, d_vx, d_vy, d_vz,
                                                  d_ox, d_oy, d_oz, n, i0, m);
}

double computeTotalEnergy(const std::vector<Body>& bodies) {
    double energy = 0.0;
    const size_t n = bodies.size();

    // Kinetic energy (assuming unit mass)
    double kinetic = 0.0;
#pragma omp parallel for reduction(+ : kinetic) schedule(static)
    for (size_t i = 0; i < n; ++i) {
        const Body& body = bodies[i];
        kinetic += 0.5 * (body.vel.x * body.vel.x +
                          body.vel.y * body.vel.y +
                          body.vel.z * body.vel.z);
    }
    energy += kinetic;

    // Potential energy (assuming unit mass for all bodies)
    double potential = 0.0;
#pragma omp parallel for reduction(+ : potential) schedule(dynamic, 16)
    for (size_t i = 0; i < n; ++i) {
        const double xi = bodies[i].pos.x;
        const double yi = bodies[i].pos.y;
        const double zi = bodies[i].pos.z;
        double local = 0.0;
        for (size_t j = i + 1; j < n; ++j) {
            const double dx = bodies[j].pos.x - xi;
            const double dy = bodies[j].pos.y - yi;
            const double dz = bodies[j].pos.z - zi;
            const double dist = std::sqrt(dx * dx + dy * dy + dz * dz + SOFTENING);
            local -= 1.0 / dist;
        }
        potential += local;
    }
    energy += potential;

    return energy;
}

// Validate that simulation produces finite, reasonable values
bool validateSimulation(const std::vector<Body>& bodies) {
    int valid = 1;
    int reason = 0; // 1 = NaN/Inf, 2 = bounds
#pragma omp parallel for reduction(& : valid) reduction(max : reason)
    for (size_t i = 0; i < bodies.size(); ++i) {
        const Body& body = bodies[i];
        int ok = 1;
        if (!std::isfinite(body.pos.x) || !std::isfinite(body.pos.y) || !std::isfinite(body.pos.z) ||
            !std::isfinite(body.vel.x) || !std::isfinite(body.vel.y) || !std::isfinite(body.vel.z)) {
            ok = 0;
            if (reason < 1) reason = 1;
        }
        const double maxPos = 1e6;
        const double maxVel = 1e6;
        if (std::abs(body.pos.x) > maxPos || std::abs(body.pos.y) > maxPos || std::abs(body.pos.z) > maxPos) {
            ok = 0;
            if (reason < 2) reason = 2;
        }
        if (std::abs(body.vel.x) > maxVel || std::abs(body.vel.y) > maxVel || std::abs(body.vel.z) > maxVel) {
            ok = 0;
            if (reason < 2) reason = 2;
        }
        valid &= ok;
    }
    if (!valid) {
        if (reason == 1) {
            printf("Validation failed: found NaN or Inf value in body state\n");
        } else {
            printf("Validation failed: body position or velocity exceeds reasonable bounds\n");
        }
        return false;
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
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    int rank = 0, worldSize = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &worldSize);

    // Map each rank on a node to a local GPU.
    int localRank = 0;
    MPI_Comm shmComm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &shmComm);
    MPI_Comm_rank(shmComm, &localRank);
    MPI_Comm_free(&shmComm);

    int deviceCount = 0;
    cudaGetDeviceCount(&deviceCount);
    if (deviceCount <= 0) {
        if (rank == 0) printf("CUDA device not found\n");
        MPI_Finalize();
        return 1;
    }
    int device = localRank % deviceCount;
    cudaSetDevice(device);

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

    if (numBodies < 0) numBodies = 0;

    if (rank == 0) {
        printf("N-Body Simulation\n");
        printf("Number of bodies: %d\n", numBodies);
        printf("Number of steps: %d\n", numSteps);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // Contiguous domain decomposition across MPI ranks.
    const int base = numBodies / worldSize;
    const int rem = numBodies % worldSize;
    const int m = base + (rank < rem ? 1 : 0);
    const int i0 = rank * base + (rank < rem ? rank : rem);

    std::vector<int> counts(worldSize), displs(worldSize);
    for (int r = 0; r < worldSize; ++r) {
        counts[r] = base + (r < rem ? 1 : 0);
        displs[r] = r * base + (r < rem ? r : rem);
    }

    std::vector<double> lpx(m), lpy(m), lpz(m);
    std::vector<double> lvx(m), lvy(m), lvz(m);

    // Root generates the exact serial initial state, then scatters it.
    if (rank == 0) {
        std::vector<Body> bodies(numBodies);
        randomizeBodies(bodies);

        std::vector<double> fpx(numBodies), fpy(numBodies), fpz(numBodies);
        std::vector<double> fvx(numBodies), fvy(numBodies), fvz(numBodies);
#pragma omp parallel for schedule(static)
        for (int i = 0; i < numBodies; ++i) {
            fpx[i] = bodies[i].pos.x;
            fpy[i] = bodies[i].pos.y;
            fpz[i] = bodies[i].pos.z;
            fvx[i] = bodies[i].vel.x;
            fvy[i] = bodies[i].vel.y;
            fvz[i] = bodies[i].vel.z;
        }
        MPI_Scatterv(fpx.data(), counts.data(), displs.data(), MPI_DOUBLE, lpx.data(), m, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Scatterv(fpy.data(), counts.data(), displs.data(), MPI_DOUBLE, lpy.data(), m, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Scatterv(fpz.data(), counts.data(), displs.data(), MPI_DOUBLE, lpz.data(), m, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Scatterv(fvx.data(), counts.data(), displs.data(), MPI_DOUBLE, lvx.data(), m, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Scatterv(fvy.data(), counts.data(), displs.data(), MPI_DOUBLE, lvy.data(), m, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Scatterv(fvz.data(), counts.data(), displs.data(), MPI_DOUBLE, lvz.data(), m, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    } else {
        MPI_Scatterv(nullptr, nullptr, nullptr, MPI_DOUBLE, lpx.data(), m, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Scatterv(nullptr, nullptr, nullptr, MPI_DOUBLE, lpy.data(), m, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Scatterv(nullptr, nullptr, nullptr, MPI_DOUBLE, lpz.data(), m, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Scatterv(nullptr, nullptr, nullptr, MPI_DOUBLE, lvx.data(), m, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Scatterv(nullptr, nullptr, nullptr, MPI_DOUBLE, lvy.data(), m, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Scatterv(nullptr, nullptr, nullptr, MPI_DOUBLE, lvz.data(), m, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    }

    // Global position arrays (replicated on every rank) used as force sources.
    std::vector<double> px(numBodies), py(numBodies), pz(numBodies);
    MPI_Allgatherv(lpx.data(), m, MPI_DOUBLE, px.data(), counts.data(), displs.data(), MPI_DOUBLE, MPI_COMM_WORLD);
    MPI_Allgatherv(lpy.data(), m, MPI_DOUBLE, py.data(), counts.data(), displs.data(), MPI_DOUBLE, MPI_COMM_WORLD);
    MPI_Allgatherv(lpz.data(), m, MPI_DOUBLE, pz.data(), counts.data(), displs.data(), MPI_DOUBLE, MPI_COMM_WORLD);

    // Device buffers.
    double* d_px = nullptr;
    double* d_py = nullptr;
    double* d_pz = nullptr;
    double* d_vx = nullptr;
    double* d_vy = nullptr;
    double* d_vz = nullptr;
    double* d_ox = nullptr;
    double* d_oy = nullptr;
    double* d_oz = nullptr;

    const size_t nGlobalBytes = static_cast<size_t>(numBodies) * sizeof(double);
    const size_t nLocalBytes = static_cast<size_t>(m) * sizeof(double);

    if (numBodies > 0) {
        cudaMalloc(&d_px, nGlobalBytes);
        cudaMalloc(&d_py, nGlobalBytes);
        cudaMalloc(&d_pz, nGlobalBytes);
        cudaMemcpy(d_px, px.data(), nGlobalBytes, cudaMemcpyHostToDevice);
        cudaMemcpy(d_py, py.data(), nGlobalBytes, cudaMemcpyHostToDevice);
        cudaMemcpy(d_pz, pz.data(), nGlobalBytes, cudaMemcpyHostToDevice);
    }
    if (m > 0) {
        cudaMalloc(&d_vx, nLocalBytes);
        cudaMalloc(&d_vy, nLocalBytes);
        cudaMalloc(&d_vz, nLocalBytes);
        cudaMalloc(&d_ox, nLocalBytes);
        cudaMalloc(&d_oy, nLocalBytes);
        cudaMalloc(&d_oz, nLocalBytes);
        cudaMemcpy(d_vx, lvx.data(), nLocalBytes, cudaMemcpyHostToDevice);
        cudaMemcpy(d_vy, lvy.data(), nLocalBytes, cudaMemcpyHostToDevice);
        cudaMemcpy(d_vz, lvz.data(), nLocalBytes, cudaMemcpyHostToDevice);
    }

    // Run simulation
    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    for (int step = 0; step < numSteps; ++step) {
        computeForcesOnDevice(d_px, d_py, d_pz, d_vx, d_vy, d_vz, d_ox, d_oy, d_oz,
                              numBodies, i0, m);

        if (m > 0) {
            cudaMemcpy(lpx.data(), d_ox, nLocalBytes, cudaMemcpyDeviceToHost);
            cudaMemcpy(lpy.data(), d_oy, nLocalBytes, cudaMemcpyDeviceToHost);
            cudaMemcpy(lpz.data(), d_oz, nLocalBytes, cudaMemcpyDeviceToHost);
        }

        MPI_Allgatherv(lpx.data(), m, MPI_DOUBLE, px.data(), counts.data(), displs.data(), MPI_DOUBLE, MPI_COMM_WORLD);
        MPI_Allgatherv(lpy.data(), m, MPI_DOUBLE, py.data(), counts.data(), displs.data(), MPI_DOUBLE, MPI_COMM_WORLD);
        MPI_Allgatherv(lpz.data(), m, MPI_DOUBLE, pz.data(), counts.data(), displs.data(), MPI_DOUBLE, MPI_COMM_WORLD);

        if (numBodies > 0) {
            cudaMemcpy(d_px, px.data(), nGlobalBytes, cudaMemcpyHostToDevice);
            cudaMemcpy(d_py, py.data(), nGlobalBytes, cudaMemcpyHostToDevice);
            cudaMemcpy(d_pz, pz.data(), nGlobalBytes, cudaMemcpyHostToDevice);
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    if (rank == 0) {
        printf("Simulation time: %ld ms\n", duration.count());
    }

    int returnCode = 0;

    if (printResults || validate) {
        std::vector<double> fullPx, fullPy, fullPz, fullVx, fullVy, fullVz;
        if (rank == 0) {
            fullPx.resize(numBodies);
            fullPy.resize(numBodies);
            fullPz.resize(numBodies);
            fullVx.resize(numBodies);
            fullVy.resize(numBodies);
            fullVz.resize(numBodies);
        }
        MPI_Gatherv(lpx.data(), m, MPI_DOUBLE, rank == 0 ? fullPx.data() : nullptr,
                    counts.data(), displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Gatherv(lpy.data(), m, MPI_DOUBLE, rank == 0 ? fullPy.data() : nullptr,
                    counts.data(), displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Gatherv(lpz.data(), m, MPI_DOUBLE, rank == 0 ? fullPz.data() : nullptr,
                    counts.data(), displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Gatherv(lvx.data(), m, MPI_DOUBLE, rank == 0 ? fullVx.data() : nullptr,
                    counts.data(), displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Gatherv(lvy.data(), m, MPI_DOUBLE, rank == 0 ? fullVy.data() : nullptr,
                    counts.data(), displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Gatherv(lvz.data(), m, MPI_DOUBLE, rank == 0 ? fullVz.data() : nullptr,
                    counts.data(), displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);

        if (rank == 0) {
            std::vector<Body> bodies(numBodies);
#pragma omp parallel for schedule(static)
            for (int i = 0; i < numBodies; ++i) {
                bodies[i].pos.x = fullPx[i];
                bodies[i].pos.y = fullPy[i];
                bodies[i].pos.z = fullPz[i];
                bodies[i].vel.x = fullVx[i];
                bodies[i].vel.y = fullVy[i];
                bodies[i].vel.z = fullVz[i];
            }

            if (printResults) {
                std::vector<double> bodyData(static_cast<size_t>(numBodies) * 6);
#pragma omp parallel for schedule(static)
                for (int i = 0; i < numBodies; ++i) {
                    const size_t b = static_cast<size_t>(i) * 6;
                    bodyData[b + 0] = bodies[i].pos.x;
                    bodyData[b + 1] = bodies[i].pos.y;
                    bodyData[b + 2] = bodies[i].pos.z;
                    bodyData[b + 3] = bodies[i].vel.x;
                    bodyData[b + 4] = bodies[i].vel.y;
                    bodyData[b + 5] = bodies[i].vel.z;
                }
                print_results(bodyData, "Bodies");
            }

            if (validate) {
                printf("Validating simulation results...\n");
                if (validateSimulation(bodies)) {
                    double finalEnergy = computeTotalEnergy(bodies);
                    printf("Final energy: %.6f\n", finalEnergy);
                    printf("Validation: PASSED\n");
                } else {
                    printf("Validation: FAILED\n");
                    returnCode = 1;
                }
            }
        }
    }

    if (numBodies > 0) {
        cudaFree(d_px);
        cudaFree(d_py);
        cudaFree(d_pz);
    }
    if (m > 0) {
        cudaFree(d_vx);
        cudaFree(d_vy);
        cudaFree(d_vz);
        cudaFree(d_ox);
        cudaFree(d_oy);
        cudaFree(d_oz);
    }

    MPI_Finalize();
    return returnCode;
}
