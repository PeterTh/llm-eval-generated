// Hybrid MPI + OpenMP + CUDA n-body simulation.
//
// Parallelization scheme (unconditional):
//   * MPI: bodies are partitioned into contiguous chunks, one chunk per
//     rank.  Every step the positions of all bodies are made available to
//     every rank with MPI_Allgatherv, and each rank computes the forces on
//     only the bodies it owns.  Results / energy are reduced with
//     MPI_Gatherv / MPI_Reduce.
//   * CUDA: one GPU per MPI rank (selected by node-local rank).  The
//     O(N^2) force computation for the owned bodies, plus velocity and
//     position updates, runs in a tiled __global__ kernel.  Positions are
//     staged in shared memory in tiles; each thread owns one body and
//     accumulates contributions from j = 0..N-1 in the original order, so
//     the per-body floating-point summation order (and hence the result)
//     matches the serial code.
//   * OpenMP: host-side work on each rank (packing position buffers for
//     MPI, validation and the energy reduction) runs on the CPU cores
//     assigned to that rank.  The number of threads per rank is derived
//     from the number of ranks sharing the node, avoiding oversubscription.
//
// Bodies on the host/device are stored AoS as 6 doubles per body
// (px, py, pz, vx, vy, vz), exactly as in the serial version.  All
// host<->device transfers of the hot loop use pinned memory and a
// per-rank CUDA stream.

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <mpi.h>
#include <omp.h>
#include <cuda_runtime.h>

#include "../common/results_output.hpp"

constexpr double SOFTENING = 1e-9;
constexpr double DT = 0.01;
constexpr int TILE = 256;

struct Vec3 {
    double x, y, z;
    constexpr Vec3(const double x = 0, const double y = 0, const double z = 0) noexcept : x(x), y(y), z(z) {}
};

struct Body {
    Vec3 pos;
    Vec3 vel;
};

// ---------------------------------------------------------------------------
// CUDA kernels
// ---------------------------------------------------------------------------

__global__ void warmupKernel() {}

__global__ void __launch_bounds__(TILE)
forceKernel(const double* __restrict__ fullPos, double* __restrict__ owned,
            const int n, const int localN) {
    // TILE is the j-tile staged in shared memory; the block size (number
    // of i-bodies handled per block) is chosen by the host and may be
    // smaller than TILE, so a tile is loaded cooperatively in rounds.
    __shared__ double sx[TILE];
    __shared__ double sy[TILE];
    __shared__ double sz[TILE];

    const int tid = threadIdx.x;
    const int i = blockIdx.x * blockDim.x + tid;
    const bool active = (i < localN);

    double xi = 0.0, yi = 0.0, zi = 0.0;
    if (active) {
        xi = owned[6 * i + 0];
        yi = owned[6 * i + 1];
        zi = owned[6 * i + 2];
    }

    double Fx = 0.0, Fy = 0.0, Fz = 0.0;

    for (int tileStart = 0; tileStart < n; tileStart += TILE) {
        const int tileEnd = min(tileStart + TILE, n);
        for (int j = tileStart + tid; j < tileEnd; j += blockDim.x) {
            sx[j - tileStart] = fullPos[3 * j + 0];
            sy[j - tileStart] = fullPos[3 * j + 1];
            sz[j - tileStart] = fullPos[3 * j + 2];
        }
        __syncthreads();

        const int tileN = min(TILE, n - tileStart);
        // Serial accumulation over j in the original order.
        for (int k = 0; k < tileN; ++k) {
            const double dx = sx[k] - xi;
            const double dy = sy[k] - yi;
            const double dz = sz[k] - zi;
            const double distSqr = dx * dx + dy * dy + dz * dz + SOFTENING;
            const double invDist = 1.0 / sqrt(distSqr);
            const double invDist3 = invDist * invDist * invDist;
            Fx += dx * invDist3;
            Fy += dy * invDist3;
            Fz += dz * invDist3;
        }
        __syncthreads();
    }

    if (active) {
        double* const vel = owned + 6 * i + 3;
        vel[0] += DT * Fx;
        vel[1] += DT * Fy;
        vel[2] += DT * Fz;
        owned[6 * i + 0] += vel[0] * DT;
        owned[6 * i + 1] += vel[1] * DT;
        owned[6 * i + 2] += vel[2] * DT;
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

void cudaFail(const char* what, const char* file, int line) {
    const cudaError_t err = cudaGetLastError();
    fprintf(stderr, "CUDA error (%s) at %s:%d: %s\n", what, file, line,
            cudaGetErrorString(err));
    MPI_Abort(MPI_COMM_WORLD, 1);
}

#define CUDA_CHECK(expr) do { (expr); if (cudaGetLastError() != cudaSuccess) cudaFail(#expr, __FILE__, __LINE__); } while (0)

// Fill `bodies` (6 doubles per body, AoS) exactly as the serial code did:
// same rand_r sequence, same per-body component order.
void randomizeBodies(std::vector<double>& bodies, unsigned int seed = 42) {
    for (size_t b = 0; b * 6 < bodies.size(); ++b) {
        double* p = &bodies[b * 6];
        p[0] = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        p[1] = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        p[2] = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        p[3] = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        p[4] = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
        p[5] = 2.0 * (rand_r(&seed) / (double)RAND_MAX) - 1.0;
    }
}

// OpenMP-parallel pack of owned positions (AoS 6*L) into the MPI send
// buffer (AoS 3*L) used by MPI_Allgatherv.
void packPositions(const double* __restrict__ ownedAoS, double* __restrict__ sendBuf,
                   int localN, int nthreads) {
    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int i = 0; i < localN; ++i) {
        sendBuf[3 * i + 0] = ownedAoS[6 * i + 0];
        sendBuf[3 * i + 1] = ownedAoS[6 * i + 1];
        sendBuf[3 * i + 2] = ownedAoS[6 * i + 2];
    }
}

// Number of OpenMP threads sensible for a loop of `iters` iterations on
// this rank: never more than the per-rank core budget, and small loops
// stay serial to avoid thread-team overhead.
int threadsFor(int iters, int budget) {
    if (iters < 4096 || budget <= 1) return 1;
    int t = budget;
    // At least ~1024 iterations per thread.
    const int byWork = iters / 1024;
    if (byWork < t) t = byWork;
    return t < 1 ? 1 : t;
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
    // --- MPI (require at least MPI_THREAD_FUNNELED; all MPI calls are
    // made by the master thread, OpenMP regions do host-side work). ---
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) {
        fprintf(stderr, "MPI implementation does not provide MPI_THREAD_FUNNELED\n");
        MPI_Finalize();
        return 1;
    }
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    const bool isRoot = (rank == 0);

    // Parse command line arguments (identical semantics to the original).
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
    if (numBodies < 0 || numSteps < 0) {
        if (isRoot) printf("Number of bodies/steps must be non-negative\n");
        MPI_Finalize();
        return 1;
    }
    const int n = numBodies;

    // --- Hybrid topology: one MPI rank per GPU on the node, remaining
    // cores of the node split among the local ranks as OpenMP threads. ---
    MPI_Comm nodeComm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &nodeComm);
    int nodeRank = 0, nodeSize = 1;
    MPI_Comm_rank(nodeComm, &nodeRank);
    MPI_Comm_size(nodeComm, &nodeSize);

    int numGPUs = 0;
    CUDA_CHECK(cudaGetDeviceCount(&numGPUs));
    if (numGPUs <= 0) {
        if (isRoot) fprintf(stderr, "No CUDA devices available\n");
        MPI_Finalize();
        return 1;
    }
    const int gpuId = nodeRank % numGPUs;
    CUDA_CHECK(cudaSetDevice(gpuId));

    // Block size for the force kernel: 256 threads by default, shrunk so
    // that the grid has at least ~2 blocks per SM even when a rank owns
    // few bodies (otherwise most SMs would idle).
    int numSMs = 1;
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, gpuId));
    if (numSMs <= 0) numSMs = 1;

    const int coresPerRank = omp_get_num_procs() / (nodeSize > 0 ? nodeSize : 1);
    const int ompBudget = coresPerRank > 0 ? coresPerRank : 1;
    omp_set_num_threads(ompBudget);

    if (isRoot) {
        printf("N-Body Simulation\n");
        printf("Number of bodies: %d\n", n);
        printf("Number of steps: %d\n", numSteps);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // --- Contiguous, near-even partition of the bodies over ranks. ---
    std::vector<int> counts(size), offsets(size);
    {
        const int base = (size > 0) ? n / size : 0;
        const int rem = (size > 0) ? n % size : 0;
        int off = 0;
        for (int r = 0; r < size; ++r) {
            counts[r] = base + (r < rem ? 1 : 0);
            offsets[r] = off;
            off += counts[r];
        }
    }
    const int localN = counts[rank];
    const int myOffset = offsets[rank];

    const size_t fullPosDoubles = n > 0 ? (size_t)3 * (size_t)n : 1;
    const size_t ownedDoubles = localN > 0 ? (size_t)6 * (size_t)localN : 1;
    const size_t localPosDoubles = localN > 0 ? (size_t)3 * (size_t)localN : 1;

    // Pinned host buffers for the hot loop.
    double* h_fullPos = nullptr;   // 3*n, MPI_Allgatherv receive buffer
    double* h_send = nullptr;      // 3*localN, MPI_Allgatherv send buffer
    double* h_owned = nullptr;     // 6*localN, owned bodies (AoS)
    CUDA_CHECK(cudaHostAlloc(&h_fullPos, fullPosDoubles * sizeof(double), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_send, localPosDoubles * sizeof(double), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_owned, ownedDoubles * sizeof(double), cudaHostAllocDefault));

    // Device buffers.
    double* d_fullPos = nullptr;   // 3*n
    double* d_owned = nullptr;     // 6*localN
    CUDA_CHECK(cudaMalloc(&d_fullPos, fullPosDoubles * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_owned, ownedDoubles * sizeof(double)));

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    // --- Initialize owned bodies: generate on rank 0 with the exact
    // serial random sequence, then MPI_Scatterv the owned chunks. ---
    {
        std::vector<double> all;
        const double* sendPtr = nullptr;
        if (isRoot) {
            all.assign(n > 0 ? (size_t)6 * (size_t)n : 1, 0.0);
            if (n > 0) randomizeBodies(all);
            sendPtr = all.data();
        }
        std::vector<int> sendCounts(size), sendDispls(size);
        for (int r = 0; r < size; ++r) {
            sendCounts[r] = 6 * counts[r];
            sendDispls[r] = 6 * offsets[r];
        }
        if (localN > 0) {
            MPI_Scatterv(const_cast<double*>(sendPtr), sendCounts.data(), sendDispls.data(),
                         MPI_DOUBLE, h_owned, 6 * localN, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        } else {
            MPI_Scatterv(const_cast<double*>(sendPtr), sendCounts.data(), sendDispls.data(),
                         MPI_DOUBLE, nullptr, 0, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        }
    }
    if (localN > 0) {
        CUDA_CHECK(cudaMemcpyAsync(d_owned, h_owned, (size_t)6 * (size_t)localN * sizeof(double),
                                   cudaMemcpyHostToDevice, stream));
    }

    // Warm up (module load / first-launch overhead stays out of the timing).
    warmupKernel<<<1, 1, 0, stream>>>();
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // MPI_Allgatherv metadata (in doubles).
    std::vector<int> recvCounts(size), recvDispls(size);
    for (int r = 0; r < size; ++r) {
        recvCounts[r] = 3 * counts[r];
        recvDispls[r] = 3 * offsets[r];
    }

    int blockSize = TILE;
    while (blockSize > 32 && (localN + blockSize - 1) / blockSize < 2 * numSMs) {
        blockSize /= 2;
    }

    // --- Simulation loop. ---
    MPI_Barrier(MPI_COMM_WORLD);
    const auto start = std::chrono::high_resolution_clock::now();

    for (int step = 0; step < numSteps; ++step) {
        // 1) Pack owned positions and gather every body's position.
        packPositions(h_owned, h_send, localN, threadsFor(localN, ompBudget));
        MPI_Allgatherv(h_send, 3 * localN, MPI_DOUBLE,
                       h_fullPos, recvCounts.data(), recvDispls.data(), MPI_DOUBLE,
                       MPI_COMM_WORLD);
        if (n == 0 || localN == 0) continue;

        // 2) Ship all positions to the GPU (pinned host memory, async).
        CUDA_CHECK(cudaMemcpyAsync(d_fullPos, h_fullPos, (size_t)3 * (size_t)n * sizeof(double),
                                   cudaMemcpyHostToDevice, stream));

        // 3) Forces on owned bodies + velocity/position update on the GPU.
        const int blocks = (localN + blockSize - 1) / blockSize;
        forceKernel<<<blocks, blockSize, 0, stream>>>(d_fullPos, d_owned, n, localN);
        CUDA_CHECK(cudaGetLastError());

        // 4) Bring owned bodies back; synchronizing here makes them safe
        //    to pack for the next step's Allgatherv.
        CUDA_CHECK(cudaMemcpyAsync(h_owned, d_owned, (size_t)6 * (size_t)localN * sizeof(double),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    MPI_Barrier(MPI_COMM_WORLD);
    const auto end = std::chrono::high_resolution_clock::now();
    const auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    const long localDurationMs = duration.count();
    long maxDurationMs = 0;
    MPI_Reduce(&localDurationMs, &maxDurationMs, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    if (isRoot) printf("Simulation time: %ld ms\n", maxDurationMs);

    int exitCode = 0;

    // Refresh h_fullPos with the final positions (needed for the energy).
    packPositions(h_owned, h_send, localN, threadsFor(localN, ompBudget));
    MPI_Allgatherv(h_send, 3 * localN, MPI_DOUBLE,
                   h_fullPos, recvCounts.data(), recvDispls.data(), MPI_DOUBLE,
                   MPI_COMM_WORLD);

    // Print results for external validation (global body order).
    if (printResults) {
        std::vector<double> gathered;
        double* recvPtr = nullptr;
        std::vector<int> gCounts(size), gDispls(size);
        for (int r = 0; r < size; ++r) {
            gCounts[r] = 6 * counts[r];
            gDispls[r] = 6 * offsets[r];
        }
        if (isRoot) {
            gathered.assign(n > 0 ? (size_t)6 * (size_t)n : 1, 0.0);
            recvPtr = gathered.data();
        }
        MPI_Gatherv(localN > 0 ? h_owned : nullptr, 6 * localN, MPI_DOUBLE,
                    recvPtr, gCounts.data(), gDispls.data(), MPI_DOUBLE,
                    0, MPI_COMM_WORLD);
        if (isRoot) {
            if (n == 0) gathered.clear();
            print_results(gathered, "Bodies");
        }
    }

    // Validation: finite/reasonable owned bodies + distributed energy.
    if (validate) {
        if (isRoot) printf("Validating simulation results...\n");

        int localValid = 1;
        const double maxPos = 1e6;
        const double maxVel = 1e6;
        #pragma omp parallel for num_threads(threadsFor(localN, ompBudget)) schedule(static) reduction(&&:localValid)
        for (int i = 0; i < localN; ++i) {
            const double* p = h_owned + 6 * i;
            for (int c = 0; c < 6; ++c) {
                if (!std::isfinite(p[c])) { localValid = 0; break; }
            }
            if (std::abs(p[0]) > maxPos || std::abs(p[1]) > maxPos || std::abs(p[2]) > maxPos ||
                std::abs(p[3]) > maxVel || std::abs(p[4]) > maxVel || std::abs(p[5]) > maxVel) {
                localValid = 0;
            }
        }
        int globalValid = 1;
        MPI_Allreduce(&localValid, &globalValid, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        if (!globalValid) {
            if (isRoot) printf("Validation failed: found NaN or Inf value in body state\n");
        }

        if (globalValid) {
            // Kinetic energy of owned bodies (OpenMP reduction).
            double kin = 0.0;
            #pragma omp parallel for num_threads(threadsFor(localN, ompBudget)) schedule(static) reduction(+:kin)
            for (int i = 0; i < localN; ++i) {
                const double* v = h_owned + 6 * i + 3;
                kin += 0.5 * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
            }
            // Potential energy: pairs (i, j), j > i, for owned i.
            double pot = 0.0;
            const int nthreads = threadsFor(localN, ompBudget);
            #pragma omp parallel for num_threads(nthreads) schedule(dynamic, 16) reduction(+:pot)
            for (int li = 0; li < localN; ++li) {
                const int gi = myOffset + li;
                const double xi = h_fullPos[3 * gi + 0];
                const double yi = h_fullPos[3 * gi + 1];
                const double zi = h_fullPos[3 * gi + 2];
                double s = 0.0;
                for (int j = gi + 1; j < n; ++j) {
                    const double dx = h_fullPos[3 * j + 0] - xi;
                    const double dy = h_fullPos[3 * j + 1] - yi;
                    const double dz = h_fullPos[3 * j + 2] - zi;
                    s -= 1.0 / std::sqrt(dx * dx + dy * dy + dz * dz + SOFTENING);
                }
                pot += s;
            }
            double kinTotal = 0.0, potTotal = 0.0;
            MPI_Reduce(&kin, &kinTotal, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
            MPI_Reduce(&pot, &potTotal, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
            if (isRoot) {
                printf("Final energy: %.6f\n", kinTotal + potTotal);
                printf("Validation: PASSED\n");
            }
        } else {
            if (isRoot) printf("Validation: FAILED\n");
            exitCode = 1;
        }
    }

    if (stream) CUDA_CHECK(cudaStreamDestroy(stream));
    if (d_owned) cudaFree(d_owned);
    if (d_fullPos) cudaFree(d_fullPos);
    if (h_owned) cudaFreeHost(h_owned);
    if (h_send) cudaFreeHost(h_send);
    if (h_fullPos) cudaFreeHost(h_fullPos);
    MPI_Comm_free(&nodeComm);
    MPI_Finalize();
    return exitCode;
}
