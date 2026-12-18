#include <algorithm>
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
constexpr int FORCE_BLOCK = 32;

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err = (call);                                               \
        if (err != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,    \
                    cudaGetErrorString(err));                                   \
            MPI_Abort(MPI_COMM_WORLD, 1);                                       \
        }                                                                       \
    } while (0)

__global__ void computeForcesKernel(const double* __restrict__ px,
                                    const double* __restrict__ py,
                                    const double* __restrict__ pz,
                                    double* __restrict__ vx,
                                    double* __restrict__ vy,
                                    double* __restrict__ vz,
                                    int n, int begin, int end) {
    __shared__ double sx[FORCE_BLOCK];
    __shared__ double sy[FORCE_BLOCK];
    __shared__ double sz[FORCE_BLOCK];

    const int idx = begin + blockIdx.x * blockDim.x + threadIdx.x;
    const bool active = idx < end;

    double pix = 0.0, piy = 0.0, piz = 0.0;
    if (active) {
        pix = px[idx];
        piy = py[idx];
        piz = pz[idx];
    }

    double Fx = 0.0, Fy = 0.0, Fz = 0.0;
    const int bdim = blockDim.x;
    for (int jbase = 0; jbase < n; jbase += bdim) {
        const int j = jbase + threadIdx.x;
        if (j < n) {
            sx[threadIdx.x] = px[j];
            sy[threadIdx.x] = py[j];
            sz[threadIdx.x] = pz[j];
        }
        __syncwarp();

        const int jcount = (n - jbase < bdim) ? (n - jbase) : bdim;
        if (active) {
            for (int jt = 0; jt < jcount; ++jt) {
                const double dx = sx[jt] - pix;
                const double dy = sy[jt] - piy;
                const double dz = sz[jt] - piz;
                const double dy2 = __dmul_rn(dy, dy);
                double distSqr = __fma_rn(dx, dx, dy2);
                distSqr = __fma_rn(dz, dz, distSqr);
                distSqr = __dadd_rn(distSqr, SOFTENING);
                const double invDist = __ddiv_rn(1.0, sqrt(distSqr));
                const double invDist3 = __dmul_rn(__dmul_rn(invDist, invDist), invDist);

                Fx = __fma_rn(dx, invDist3, Fx);
                Fy = __fma_rn(dy, invDist3, Fy);
                Fz = __fma_rn(dz, invDist3, Fz);
            }
        }
        __syncwarp();
    }

    if (active) {
        vx[idx] = __dadd_rn(vx[idx], __dmul_rn(DT, Fx));
        vy[idx] = __dadd_rn(vy[idx], __dmul_rn(DT, Fy));
        vz[idx] = __dadd_rn(vz[idx], __dmul_rn(DT, Fz));
    }
}

void randomizeBodies(double* px, double* py, double* pz,
                     double* vx, double* vy, double* vz,
                     int n, unsigned int seed = 42) {
    for (int i = 0; i < n; ++i) {
        px[i] = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        py[i] = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        pz[i] = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        vx[i] = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        vy[i] = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        vz[i] = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
    }
}

double computeTotalEnergy(const double* px, const double* py, const double* pz,
                          const double* vx, const double* vy, const double* vz,
                          int n) {
    double kinetic = 0.0;
#pragma omp parallel for schedule(static) reduction(+ : kinetic)
    for (int i = 0; i < n; ++i) {
        kinetic += 0.5 * (vx[i] * vx[i] + vy[i] * vy[i] + vz[i] * vz[i]);
    }

    double potential = 0.0;
#pragma omp parallel for schedule(static) reduction(+ : potential)
    for (int i = 0; i < n; ++i) {
        const double xi = px[i];
        const double yi = py[i];
        const double zi = pz[i];
        double local = 0.0;
        for (int j = i + 1; j < n; ++j) {
            const double dx = px[j] - xi;
            const double dy = py[j] - yi;
            const double dz = pz[j] - zi;
            const double dist = std::sqrt(dx * dx + dy * dy + dz * dz + SOFTENING);
            local -= 1.0 / dist;
        }
        potential += local;
    }

    return kinetic + potential;
}

bool validateSimulation(const double* px, const double* py, const double* pz,
                        const double* vx, const double* vy, const double* vz,
                        int n) {
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(px[i]) || !std::isfinite(py[i]) || !std::isfinite(pz[i]) ||
            !std::isfinite(vx[i]) || !std::isfinite(vy[i]) || !std::isfinite(vz[i])) {
            printf("Validation failed: found NaN or Inf value in body state\n");
            return false;
        }

        const double maxPos = 1e6;
        const double maxVel = 1e6;
        if (std::abs(px[i]) > maxPos || std::abs(py[i]) > maxPos || std::abs(pz[i]) > maxPos) {
            printf("Validation failed: body position exceeds reasonable bounds\n");
            return false;
        }
        if (std::abs(vx[i]) > maxVel || std::abs(vy[i]) > maxVel || std::abs(vz[i]) > maxVel) {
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
    bool showHelp = false;
    bool badArg = false;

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
            showHelp = true;
        } else {
            if (rank == 0) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            badArg = true;
        }
    }

    if (badArg) {
        MPI_Finalize();
        return 1;
    }
    if (showHelp) {
        if (rank == 0) printUsage(argv[0]);
        MPI_Finalize();
        return 0;
    }
    if (numBodies < 0) numBodies = 0;

    if (rank == 0) {
        printf("N-Body Simulation\n");
        printf("Number of bodies: %d\n", numBodies);
        printf("Number of steps: %d\n", numSteps);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    MPI_Comm nodeComm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &nodeComm);
    int localRank = 0;
    MPI_Comm_rank(nodeComm, &localRank);

    int deviceCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    if (deviceCount <= 0) {
        if (rank == 0) fprintf(stderr, "No CUDA device available\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    const int device = localRank % deviceCount;
    CUDA_CHECK(cudaSetDevice(device));

    const int base = (worldSize > 0) ? (numBodies / worldSize) : 0;
    const int rem = (worldSize > 0) ? (numBodies % worldSize) : 0;
    const int begin = rank * base + std::min(rank, rem);
    const int count = base + (rank < rem ? 1 : 0);

    std::vector<int> counts(worldSize), displs(worldSize);
    for (int r = 0; r < worldSize; ++r) {
        const int c = base + (r < rem ? 1 : 0);
        counts[r] = c;
        displs[r] = r * base + std::min(r, rem);
    }

    std::vector<double> hpx(numBodies), hpy(numBodies), hpz(numBodies);
    std::vector<double> hvx(numBodies), hvy(numBodies), hvz(numBodies);
    randomizeBodies(hpx.data(), hpy.data(), hpz.data(),
                    hvx.data(), hvy.data(), hvz.data(), numBodies);

    const size_t allocElems = std::max<size_t>(1, static_cast<size_t>(numBodies));
    const size_t bytes = allocElems * sizeof(double);
    double *dpx = nullptr, *dpy = nullptr, *dpz = nullptr;
    double *dvx = nullptr, *dvy = nullptr, *dvz = nullptr;
    CUDA_CHECK(cudaMalloc(&dpx, bytes));
    CUDA_CHECK(cudaMalloc(&dpy, bytes));
    CUDA_CHECK(cudaMalloc(&dpz, bytes));
    CUDA_CHECK(cudaMalloc(&dvx, bytes));
    CUDA_CHECK(cudaMalloc(&dvy, bytes));
    CUDA_CHECK(cudaMalloc(&dvz, bytes));

    const size_t hostBytes = static_cast<size_t>(numBodies) * sizeof(double);
    if (hostBytes > 0) {
        CUDA_CHECK(cudaMemcpy(dpx, hpx.data(), hostBytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dpy, hpy.data(), hostBytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dpz, hpz.data(), hostBytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dvx, hvx.data(), hostBytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dvy, hvy.data(), hostBytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dvz, hvz.data(), hostBytes, cudaMemcpyHostToDevice));
    }

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    for (int step = 0; step < numSteps; ++step) {
        if (count > 0) {
            const int blocks = (count + FORCE_BLOCK - 1) / FORCE_BLOCK;
            computeForcesKernel<<<blocks, FORCE_BLOCK, 0, stream>>>(
                dpx, dpy, dpz, dvx, dvy, dvz, numBodies, begin, begin + count);

            const size_t copyBytes = static_cast<size_t>(count) * sizeof(double);
            CUDA_CHECK(cudaMemcpyAsync(hvx.data() + begin, dvx + begin, copyBytes,
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(hvy.data() + begin, dvy + begin, copyBytes,
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(hvz.data() + begin, dvz + begin, copyBytes,
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));

            const int integThreads = std::min(std::max(1, omp_get_max_threads()), 8);
#pragma omp parallel for schedule(static) num_threads(integThreads)
            for (int i = begin; i < begin + count; ++i) {
                hpx[i] = std::fma(hvx[i], DT, hpx[i]);
                hpy[i] = std::fma(hvy[i], DT, hpy[i]);
                hpz[i] = std::fma(hvz[i], DT, hpz[i]);
            }
        }

        if (numBodies > 0) {
            MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DOUBLE, hpx.data(), counts.data(),
                           displs.data(), MPI_DOUBLE, MPI_COMM_WORLD);
            MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DOUBLE, hpy.data(), counts.data(),
                           displs.data(), MPI_DOUBLE, MPI_COMM_WORLD);
            MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DOUBLE, hpz.data(), counts.data(),
                           displs.data(), MPI_DOUBLE, MPI_COMM_WORLD);

            if (step + 1 < numSteps) {
                CUDA_CHECK(cudaMemcpy(dpx, hpx.data(), hostBytes, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(dpy, hpy.data(), hostBytes, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(dpz, hpz.data(), hostBytes, cudaMemcpyHostToDevice));
            }
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    auto finish = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(finish - start);
    long local_ms = duration.count();
    long max_ms = 0;
    MPI_Reduce(&local_ms, &max_ms, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("Simulation time: %ld ms\n", max_ms);
    }

    if (printResults || validate) {
        if (numBodies > 0) {
            MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DOUBLE, hvx.data(), counts.data(),
                           displs.data(), MPI_DOUBLE, MPI_COMM_WORLD);
            MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DOUBLE, hvy.data(), counts.data(),
                           displs.data(), MPI_DOUBLE, MPI_COMM_WORLD);
            MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DOUBLE, hvz.data(), counts.data(),
                           displs.data(), MPI_DOUBLE, MPI_COMM_WORLD);
        }
    }

    int ret = 0;
    if (rank == 0) {
        if (printResults) {
            std::vector<double> bodyData;
            bodyData.reserve(static_cast<size_t>(numBodies) * 6);
            for (int i = 0; i < numBodies; ++i) {
                bodyData.push_back(hpx[i]);
                bodyData.push_back(hpy[i]);
                bodyData.push_back(hpz[i]);
                bodyData.push_back(hvx[i]);
                bodyData.push_back(hvy[i]);
                bodyData.push_back(hvz[i]);
            }
            print_results(bodyData, "Bodies");
        }

        if (validate) {
            printf("Validating simulation results...\n");
            if (validateSimulation(hpx.data(), hpy.data(), hpz.data(),
                                   hvx.data(), hvy.data(), hvz.data(), numBodies)) {
                double finalEnergy = computeTotalEnergy(
                    hpx.data(), hpy.data(), hpz.data(),
                    hvx.data(), hvy.data(), hvz.data(), numBodies);
                printf("Final energy: %.6f\n", finalEnergy);
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
                ret = 1;
            }
        }
    }

    MPI_Bcast(&ret, 1, MPI_INT, 0, MPI_COMM_WORLD);

    cudaStreamDestroy(stream);
    cudaFree(dpx);
    cudaFree(dpy);
    cudaFree(dpz);
    cudaFree(dvx);
    cudaFree(dvy);
    cudaFree(dvz);
    MPI_Comm_free(&nodeComm);
    MPI_Finalize();
    return ret;
}
