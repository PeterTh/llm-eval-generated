// Hybrid MPI + OpenMP + CUDA Cahn-Hilliard benchmark.
//
// Parallel structure (used unconditionally):
//   * MPI: 1-D domain decomposition along z. Each rank owns a contiguous
//     slab of z-planes and exchanges one halo plane with each neighbour
//     per Laplacian stage (cold field, then chemical potential). A rank
//     is bound to one GPU (local rank within its shared-memory node,
//     modulo the number of devices on that node).
//   * CUDA: the two stencil kernels (chemical potential and the
//     concentration update) run on the GPU. Each stage is split into an
//     interior launch (planes that need no halo data, overlapped with
//     the halo exchange on a separate copy stream) and boundary-plane
//     launches (issued after the halo planes have arrived).
//   * OpenMP: host-side work -- parallel initialisation of the owned
//     slab and the parallel min/max/NaN validation reduction.
//
// CUDA-aware MPI is not assumed: halo planes are staged through pinned
// host buffers with asynchronous device copies on a dedicated stream.
// The arithmetic expressions (and therefore the results) are identical
// to the original serial code; boundaries remain replicate (clamped).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifndef __CUDA_ARCH__
#include <sched.h>
#include <unistd.h>
#endif

#include <mpi.h>
#include <omp.h>
#include <cuda_runtime.h>

#include "../common/results_output.hpp"

namespace {

#define CUDA_CHECK(expr)                                                       \
    do {                                                                       \
        cudaError_t err_ = (expr);                                             \
        if (err_ != cudaSuccess) {                                             \
            if (rank_g == 0)                                                   \
                std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__,    \
                             __LINE__, cudaGetErrorString(err_));              \
            std::abort();                                                      \
        }                                                                      \
    } while (0)

int rank_g = 0;

// ------------------------------------------------------------------ kernels
// Padded layout: (nz_local + 2) planes of ny*nx doubles; plane 0 and
// plane nz_local+1 are halos, planes 1..nz_local are owned by this rank.
// Kernels process owned planes [zBegin, zEnd) of the padded array. The
// z-neighbours of an owned plane always lie inside the padded array
// (owned neighbour or halo), x/y neighbours use clamped indices, exactly
// as in the original code.

__global__ void __launch_bounds__(256)
chemicalPotentialKernel(const double* __restrict__ c,
                        double* __restrict__ mu,
                        int nx, int ny, int zBegin, int zEnd,
                        double dx2, double dy2, double dz2,
                        double gamma, double e_AA, double e_BB, double e_AB) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= nx || y >= ny) return;
    const int plane = nx * ny;
    const int xm = (x > 0) ? x - 1 : 0;
    const int xp = (x < nx - 1) ? x + 1 : x;
    const int ym = (y > 0) ? y - 1 : 0;
    const int yp = (y < ny - 1) ? y + 1 : y;
    const int dxm = xm - x, dxp = xp - x;
    const int dym = (ym - y) * nx, dyp = (yp - y) * nx;
    for (int z = zBegin; z < zEnd; ++z) {
        const int idx = z * plane + y * nx + x;
        const double cv = c[idx];
        const double cxx = (__ldg(c + idx + dxp) + __ldg(c + idx + dxm) - 2.0 * cv) / dx2;
        const double cyy = (__ldg(c + idx + dyp) + __ldg(c + idx + dym) - 2.0 * cv) / dy2;
        const double czz = (__ldg(c + idx + plane) + __ldg(c + idx - plane) - 2.0 * cv) / dz2;
        const double lap = cxx + cyy + czz;
        mu[idx] = 4.5 * ((cv + 1.0) * e_AA + (cv - 1.0) * e_BB - 2.0 * cv * e_AB)
                  + 3.0 * cv + cv * cv * cv - gamma * lap;
    }
}

__global__ void __launch_bounds__(256)
updateKernel(const double* __restrict__ cold,
             const double* __restrict__ mu,
             double* __restrict__ cnew,
             int nx, int ny, int zBegin, int zEnd,
             double dx2, double dy2, double dz2,
             double D, double dt) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= nx || y >= ny) return;
    const int plane = nx * ny;
    const int xm = (x > 0) ? x - 1 : 0;
    const int xp = (x < nx - 1) ? x + 1 : x;
    const int ym = (y > 0) ? y - 1 : 0;
    const int yp = (y < ny - 1) ? y + 1 : y;
    const int dxm = xm - x, dxp = xp - x;
    const int dym = (ym - y) * nx, dyp = (yp - y) * nx;
    for (int z = zBegin; z < zEnd; ++z) {
        const int idx = z * plane + y * nx + x;
        const double mv = mu[idx];
        const double mxx = (__ldg(mu + idx + dxp) + __ldg(mu + idx + dxm) - 2.0 * mv) / dx2;
        const double myy = (__ldg(mu + idx + dyp) + __ldg(mu + idx + dym) - 2.0 * mv) / dy2;
        const double mzz = (__ldg(mu + idx + plane) + __ldg(mu + idx - plane) - 2.0 * mv) / dz2;
        const double lap = mxx + myy + mzz;
        cnew[idx] = cold[idx] + dt * D * lap;
    }
}

inline dim3 block2d() { return dim3(32, 8, 1); }
inline dim3 grid2d(int nx, int ny) {
    return dim3((nx + 31) / 32, (ny + 7) / 8, 1);
}

// ------------------------------------------------------------- validation
// Same checks / messages as the original, computed with an OpenMP
// reduction (rank 0 only, on the gathered global field).
bool validateResult(const std::vector<double>& c) {
    double minVal = c[0], maxVal = c[0];
    bool bad = false;
    const size_t n = c.size();
#pragma omp parallel for reduction(min : minVal) reduction(max : maxVal) reduction(|| : bad) schedule(static)
    for (size_t i = 0; i < n; ++i) {
        const double val = c[i];
        if (std::isnan(val) || std::isinf(val)) bad = true;
        minVal = std::min(minVal, val);
        maxVal = std::max(maxVal, val);
    }
    if (bad) {
        printf("Validation failed: found NaN or Inf value\n");
        return false;
    }
    printf("Concentration range: [%.6f, %.6f]\n", minVal, maxVal);
    if (maxVal > 10.0 || minVal < -10.0) {
        printf("Validation failed: values out of expected range\n");
        return false;
    }
    return true;
}

void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -x <num>     Grid size in X dimension (default: 64)\n");
    printf("  -y <num>     Grid size in Y dimension (default: same as X)\n");
    printf("  -z <num>     Grid size in Z dimension (default: same as X)\n");
    printf("  -i <num>     Number of time steps (default: 20)\n");
    printf("  -v           Enable validation\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

}  // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int np = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &np);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank_g);
    const int rank = rank_g;

#ifndef __CUDA_ARCH__
    // A launcher binding each rank to a single core (OpenMPI's default
    // bind-to-core) would also pin this rank's OpenMP team to that core.
    // Widen affinity to all online CPUs in that case, and size the
    // per-rank OpenMP team to cores/nranks to avoid oversubscription.
    {
        cpu_set_t cur;
        if (sched_getaffinity(0, sizeof(cur), &cur) == 0 && CPU_COUNT(&cur) == 1) {
            const long online = sysconf(_SC_NPROCESSORS_ONLN);
            if (online > 1) {
                cpu_set_t all;
                CPU_ZERO(&all);
                for (long i = 0; i < online && i < CPU_SETSIZE; ++i) CPU_SET(i, &all);
                sched_setaffinity(0, sizeof(all), &all);
            }
        }
        const int procs = omp_get_num_procs();
        omp_set_num_threads(std::max(1, procs / std::max(1, np)));
    }
#endif

    size_t nx = 64;
    size_t ny = 0;
    size_t nz = 0;
    int iterations = 20;
    bool validate = false;
    bool printResults = false;
    bool showHelp = false;
    const char* badOptionStr = nullptr;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-x") == 0 && i + 1 < argc) {
            nx = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-y") == 0 && i + 1 < argc) {
            ny = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-z") == 0 && i + 1 < argc) {
            nz = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-i") == 0 && i + 1 < argc) {
            iterations = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            printResults = true;
        } else if (strcmp(argv[i], "-h") == 0) {
            showHelp = true;
        } else {
            if (!badOptionStr) badOptionStr = argv[i];
        }
    }
    if (showHelp || badOptionStr) {
        if (rank == 0) {
            if (badOptionStr) printf("Unknown option: %s\n", badOptionStr);
            printUsage(argv[0]);
        }
        MPI_Finalize();
        return showHelp ? 0 : 1;
    }

    if (ny == 0) ny = nx;
    if (nz == 0) nz = nx;

    const double dx = 1.0, dy = 1.0, dz = 1.0;
    const double dt = 0.01;
    const double e_AA = -(2.0 / 9.0);
    const double e_BB = -(2.0 / 9.0);
    const double e_AB = (2.0 / 9.0);
    const double gamma = 0.5;
    const double D = 1.0;
    const double dx2 = dx * dx, dy2 = dy * dy, dz2 = dz * dz;

    const size_t plane = nx * ny;
    const size_t vol = plane * nz;

    // ---- MPI z-slab decomposition -------------------------------------
    const size_t base = nz / static_cast<size_t>(np);
    const size_t rem = nz % static_cast<size_t>(np);
    const size_t nzLocal = base + (static_cast<size_t>(rank) < rem ? 1 : 0);
    const size_t zStart = static_cast<size_t>(rank) * base + std::min(rem, static_cast<size_t>(rank));
    const int dataCount = static_cast<int>(std::min<size_t>(static_cast<size_t>(np), nz));
    const bool hasData = nzLocal > 0;
    const bool hasPrev = hasData && rank > 0;
    const bool hasNext = hasData && (rank + 1 < dataCount);
    const bool isFirstData = hasData && rank == 0;
    const bool isLastData = hasData && (rank == dataCount - 1);

    // ---- one GPU per rank (local rank within the shared-memory node) --
    int localRank = 0;
    {
        MPI_Comm shared;
        MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &shared);
        MPI_Comm_rank(shared, &localRank);
        MPI_Comm_free(&shared);
    }
    int deviceCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    if (deviceCount <= 0) {
        if (rank == 0) std::fprintf(stderr, "No CUDA device available\n");
        MPI_Finalize();
        return 1;
    }
    CUDA_CHECK(cudaSetDevice(localRank % deviceCount));

    cudaStream_t computeStream, commStream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&computeStream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&commStream, cudaStreamNonBlocking));
    cudaEvent_t evDataReady, evMuReady, evHaloReady;
    CUDA_CHECK(cudaEventCreateWithFlags(&evDataReady, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&evMuReady, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&evHaloReady, cudaEventDisableTiming));

    // Padded device arrays: (nzLocal + 2) planes.
    const size_t paddedDoubles = (nzLocal + 2) * plane;
    double *dCold = nullptr, *dCnew = nullptr, *dMu = nullptr;
    CUDA_CHECK(cudaMalloc(&dCold, paddedDoubles * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dCnew, paddedDoubles * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dMu, paddedDoubles * sizeof(double)));

    // Pinned staging buffers for halo exchange (one plane each).
    double *sendBottom = nullptr, *sendTop = nullptr, *recvBottom = nullptr, *recvTop = nullptr;
    if (hasData) {
        CUDA_CHECK(cudaMallocHost(&sendBottom, plane * sizeof(double)));
        CUDA_CHECK(cudaMallocHost(&sendTop, plane * sizeof(double)));
        CUDA_CHECK(cudaMallocHost(&recvBottom, plane * sizeof(double)));
        CUDA_CHECK(cudaMallocHost(&recvTop, plane * sizeof(double)));
    }

    const size_t ownedDoubles = nzLocal * plane;
    const int L = static_cast<int>(nzLocal);

    // Halo exchange for one padded field on the device. On entry the
    // field's owned planes are complete on computeStream (signalled by
    // evReady); on return, the halo planes are complete on commStream
    // (signalled by evHaloReady) and computeStream has been made to wait
    // for them. The host blocks only until the send planes are staged,
    // so the interior kernels keep running meanwhile on computeStream.
    auto exchangeHalo = [&](const double* dField, cudaEvent_t evReady) {
        if (!hasData) return;
        const size_t bytes = plane * sizeof(double);
        CUDA_CHECK(cudaStreamWaitEvent(commStream, evReady, 0));
        if (hasPrev)
            CUDA_CHECK(cudaMemcpyAsync(sendBottom, dField + plane, bytes,
                                       cudaMemcpyDeviceToHost, commStream));
        if (hasNext)
            CUDA_CHECK(cudaMemcpyAsync(sendTop, dField + static_cast<size_t>(L) * plane, bytes,
                                       cudaMemcpyDeviceToHost, commStream));
        // Replicate clamped boundary at the global domain ends.
        if (isFirstData)
            CUDA_CHECK(cudaMemcpyAsync(const_cast<double*>(dField), dField + plane, bytes,
                                       cudaMemcpyDeviceToDevice, commStream));
        if (isLastData)
            CUDA_CHECK(cudaMemcpyAsync(const_cast<double*>(dField) + static_cast<size_t>(L + 1) * plane,
                                       dField + static_cast<size_t>(L) * plane, bytes,
                                       cudaMemcpyDeviceToDevice, commStream));
        if (hasPrev || hasNext) {
            CUDA_CHECK(cudaStreamSynchronize(commStream));
            MPI_Request req[4];
            int nreq = 0;
            // Tags: 301 = upward (to prev / recv from next),
            //       302 = downward (to next / recv from prev).
            if (hasPrev) {
                MPI_Irecv(recvBottom, static_cast<int>(plane), MPI_DOUBLE, rank - 1, 302,
                          MPI_COMM_WORLD, &req[nreq++]);
                MPI_Isend(sendBottom, static_cast<int>(plane), MPI_DOUBLE, rank - 1, 301,
                          MPI_COMM_WORLD, &req[nreq++]);
            }
            if (hasNext) {
                MPI_Irecv(recvTop, static_cast<int>(plane), MPI_DOUBLE, rank + 1, 301,
                          MPI_COMM_WORLD, &req[nreq++]);
                MPI_Isend(sendTop, static_cast<int>(plane), MPI_DOUBLE, rank + 1, 302,
                          MPI_COMM_WORLD, &req[nreq++]);
            }
            MPI_Waitall(nreq, req, MPI_STATUSES_IGNORE);
            if (hasPrev)
                CUDA_CHECK(cudaMemcpyAsync(const_cast<double*>(dField), recvBottom, bytes,
                                           cudaMemcpyHostToDevice, commStream));
            if (hasNext)
                CUDA_CHECK(cudaMemcpyAsync(const_cast<double*>(dField) + static_cast<size_t>(L + 1) * plane,
                                           recvTop, bytes, cudaMemcpyHostToDevice, commStream));
        }
        CUDA_CHECK(cudaEventRecord(evHaloReady, commStream));
        CUDA_CHECK(cudaStreamWaitEvent(computeStream, evHaloReady, 0));
    };

    if (rank == 0) {
        printf("Cahn-Hilliard Phase Separation Benchmark\n");
        printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
        printf("Time steps: %d\n", iterations);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing concentration field...\n");
    }

    // ---- initialisation (OpenMP over the owned slab, then H2D) ---------
    if (hasData) {
        std::vector<double> hostInit(ownedDoubles);
        const uint64_t vol64 = static_cast<uint64_t>(vol);
        const uint64_t offset = static_cast<uint64_t>(zStart * plane);
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < ownedDoubles; ++i) {
            const uint64_t linear_id = offset + static_cast<uint64_t>(i);
            const double pseudo =
                static_cast<double>(((linear_id + 1) * 1299709ULL) % vol64) /
                static_cast<double>(vol64);
            hostInit[i] = -1.0 + 2.0 * pseudo;
        }
        CUDA_CHECK(cudaMemcpyAsync(dCold + plane, hostInit.data(),
                                   ownedDoubles * sizeof(double),
                                   cudaMemcpyHostToDevice, computeStream));
    }

    if (rank == 0) printf("Running Cahn-Hilliard simulation...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    const auto start = std::chrono::high_resolution_clock::now();

    const dim3 blk = block2d();
    const dim3 grd = grid2d(static_cast<int>(nx), static_cast<int>(ny));
    // Interior owned planes (padded indices 2..L-1) need no halo data;
    // the first (1) and last (L) owned planes are the boundary planes.
    const bool hasInterior = L > 2;

    for (int t = 0; t < iterations; ++t) {
        if (!hasData) continue;  // idle rank (np > nz): joins collectives below
        // --- chemical potential from cold ---
        CUDA_CHECK(cudaEventRecord(evDataReady, computeStream));
        if (hasInterior)
            chemicalPotentialKernel<<<grd, blk, 0, computeStream>>>(
                dCold, dMu, static_cast<int>(nx), static_cast<int>(ny), 2, L,
                dx2, dy2, dz2, gamma, e_AA, e_BB, e_AB);
        exchangeHalo(dCold, evDataReady);
        chemicalPotentialKernel<<<grd, blk, 0, computeStream>>>(
            dCold, dMu, static_cast<int>(nx), static_cast<int>(ny), 1, 2,
            dx2, dy2, dz2, gamma, e_AA, e_BB, e_AB);
        if (L > 1)
            chemicalPotentialKernel<<<grd, blk, 0, computeStream>>>(
                dCold, dMu, static_cast<int>(nx), static_cast<int>(ny), L, L + 1,
                dx2, dy2, dz2, gamma, e_AA, e_BB, e_AB);

        // --- concentration update from mu ---
        CUDA_CHECK(cudaEventRecord(evMuReady, computeStream));
        if (hasInterior)
            updateKernel<<<grd, blk, 0, computeStream>>>(
                dCold, dMu, dCnew, static_cast<int>(nx), static_cast<int>(ny), 2, L,
                dx2, dy2, dz2, D, dt);
        exchangeHalo(dMu, evMuReady);
        updateKernel<<<grd, blk, 0, computeStream>>>(
            dCold, dMu, dCnew, static_cast<int>(nx), static_cast<int>(ny), 1, 2,
            dx2, dy2, dz2, D, dt);
        if (L > 1)
            updateKernel<<<grd, blk, 0, computeStream>>>(
                dCold, dMu, dCnew, static_cast<int>(nx), static_cast<int>(ny), L, L + 1,
                dx2, dy2, dz2, D, dt);

        std::swap(dCold, dCnew);
    }

    CUDA_CHECK(cudaStreamSynchronize(computeStream));
    const auto end = std::chrono::high_resolution_clock::now();
    const double localSeconds =
        std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / 1e6;
    const long localMs =
        std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    double globalSeconds = localSeconds;
    long globalMs = localMs;
    MPI_Reduce(&localSeconds, &globalSeconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&localMs, &globalMs, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("Computation time: %ld ms\n", globalMs);
        const double cellUpdates = static_cast<double>(vol) * iterations;
        const double mcups = (globalSeconds > 0.0)
                                 ? cellUpdates / globalSeconds / 1e6
                                 : 0.0;
        printf("Performance: %.3f MCellUpdates/s\n", mcups);
    }

    // ---- gather the global field on rank 0 for results / validation ----
    int exitCode = 0;
    if (printResults || validate) {
        std::vector<double> hostOwned(ownedDoubles);
        if (hasData) {
            CUDA_CHECK(cudaMemcpy(hostOwned.data(), dCold + plane,
                                  ownedDoubles * sizeof(double), cudaMemcpyDeviceToHost));
        }
        std::vector<int> counts(np), displs(np);
        for (int r = 0; r < np; ++r) {
            const size_t c = (base + (static_cast<size_t>(r) < rem ? 1 : 0)) * plane;
            counts[r] = static_cast<int>(c);
            displs[r] = (r == 0) ? 0 : displs[r - 1] + counts[r - 1];
        }
        std::vector<double> globalField;
        if (rank == 0) globalField.assign(vol, 0.0);
        MPI_Gatherv(hostOwned.data(), static_cast<int>(ownedDoubles), MPI_DOUBLE,
                    rank == 0 ? globalField.data() : nullptr, counts.data(),
                    displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);

        if (rank == 0) {
            if (printResults) print_results(globalField, "Concentration");
            if (validate) {
                printf("Validating result...\n");
                const bool valid = validateResult(globalField);
                exitCode = valid ? 0 : 1;
                printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
            }
        }
        MPI_Bcast(&exitCode, 1, MPI_INT, 0, MPI_COMM_WORLD);
    }

    if (sendBottom) cudaFreeHost(sendBottom);
    if (sendTop) cudaFreeHost(sendTop);
    if (recvBottom) cudaFreeHost(recvBottom);
    if (recvTop) cudaFreeHost(recvTop);
    cudaFree(dCold);
    cudaFree(dCnew);
    cudaFree(dMu);
    cudaEventDestroy(evDataReady);
    cudaEventDestroy(evMuReady);
    cudaEventDestroy(evHaloReady);
    cudaStreamDestroy(computeStream);
    cudaStreamDestroy(commStream);

    MPI_Finalize();
    return exitCode;
}
