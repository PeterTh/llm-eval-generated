// Hybrid MPI + OpenMP + CUDA unstructured-mesh benchmark.
//
// Parallelization strategy (applied unconditionally):
//  * MPI: the global NxN element grid is partitioned into contiguous row
//    slabs, one slab per rank (balanced to within one row). Only the two
//    boundary rows cross ranks; each iteration exchanges one ghost row with
//    the neighbouring ranks through pinned host buffers.
//  * CUDA: one GPU per MPI rank (selected by shared-memory "node rank" so
//    multiple ranks on one node, and multiple nodes, each map to a distinct
//    device). All state (energies, fluxes, connectivity in SoA form) lives
//    on the device for the whole run; double buffers are ping-ponged by
//    pointer swap. Interior rows are launched first and overlap with the
//    device->host halo copy and the MPI exchange; the two boundary rows are
//    launched afterwards, once their ghost rows have been refilled.
//  * OpenMP: host threads per rank (capped at cores/size, honouring
//    OMP_NUM_THREADS) build the local connectivity in parallel and perform
//    the host-side hash/validation reductions on the gathered result.
//
// Arithmetic per element is unchanged from the serial code: neighbours are
// visited in the original order (+x,-x,+y,-y) and the flux term is
// (E_nbr - E_self) * transfer_coeff * connection_flux * 0.25. connection
// flux is folded into a per-connection coefficient at build time
// (transfer*flux*0.25); because 0.25 is a power of two and the builder only
// emits unit fluxes, this is bit-identical to the serial expression.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include <mpi.h>
#include <omp.h>
#include <cuda_runtime.h>

#include "../common/results_output.hpp"

using idx_t = uint64_t;
using val_t = double;

constexpr int MAX_CONNECTIONS = 8;  // retained from the serial code (grid uses 4)
constexpr idx_t DEFAULT_MAT_ID = 0;
constexpr idx_t INFLOW_MAT_ID = 1;
constexpr idx_t OUTFLOW_MAT_ID = 2;

struct Material {
    val_t transfer_coeff;
    val_t external_flow;
};

// ---------------------------------------------------------------------------
// CUDA kernel: one thread per owned element, rows [row0,row1) of this rank.
// Dynamic arrays are padded with one ghost row at top and bottom, so a
// neighbour in row (lr-1) of the first owned row reads padded row 0, etc.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
updateKernel(const double* __restrict__ curE,
             const double* __restrict__ curF,
             double* __restrict__ outE,
             double* __restrict__ outF,
             const int* __restrict__ nbr,      // 4 per owned element, padded idx
             const double* __restrict__ coeff, // 4 per owned element (0 = absent)
             const double* __restrict__ ext,   // external flow per owned element
             int row0, int row1, int N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = (row1 - row0) * N;
    if (idx >= total) return;

    const int lr = row0 + idx / N;
    const int y = idx - (idx / N) * N;
    const int self = (lr + 1) * N + y;   // padded index
    const int owned = lr * N + y;        // index into the SoA static arrays

    const double selfE = curE[self];
    double total_flux = ext[owned];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const double cf = coeff[owned * 4 + c];
        if (cf != 0.0) {
            total_flux += (curE[nbr[owned * 4 + c]] - selfE) * cf;
        }
    }
    outE[self] = selfE + total_flux;
    outF[self] = curF[self] + fabs(total_flux);
}

// Boundary rows for a slab: first and last owned rows (one row if height==1).
__global__ void __launch_bounds__(256)
boundaryKernel(const double* __restrict__ curE,
               const double* __restrict__ curF,
               double* __restrict__ outE,
               double* __restrict__ outF,
               const int* __restrict__ nbr,
               const double* __restrict__ coeff,
               const double* __restrict__ ext,
               int localRows, int N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = (localRows > 1 ? 2 : 1) * N;
    if (idx >= total) return;
    const int lr = (idx < N) ? 0 : (localRows - 1);
    const int y = (idx < N) ? idx : idx - N;
    const int self = (lr + 1) * N + y;
    const int owned = lr * N + y;

    const double selfE = curE[self];
    double total_flux = ext[owned];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const double cf = coeff[owned * 4 + c];
        if (cf != 0.0) {
            total_flux += (curE[nbr[owned * 4 + c]] - selfE) * cf;
        }
    }
    outE[self] = selfE + total_flux;
    outF[self] = curF[self] + fabs(total_flux);
}

#define CUDA_CHECK(expr)                                                       \
    do {                                                                       \
        cudaError_t err_ = (expr);                                             \
        if (err_ != cudaSuccess) {                                             \
            fprintf(stderr, "[rank %d] CUDA error at %s:%d: %s\n", rank,       \
                    __FILE__, __LINE__, cudaGetErrorString(err_));             \
            MPI_Abort(MPI_COMM_WORLD, 1);                                      \
        }                                                                      \
    } while (0)

// Validate (rank 0, operates on the gathered global arrays).
bool validateResults(const std::vector<val_t>& energy,
                     const std::vector<val_t>& flux) {
    val_t energy_sum = 0.0, flux_sum = 0.0;
    val_t energy_max = std::numeric_limits<val_t>::lowest();
    val_t energy_min = std::numeric_limits<val_t>::max();

    const size_t n = energy.size();
#pragma omp parallel for reduction(+ : energy_sum, flux_sum) \
    reduction(max : energy_max) reduction(min : energy_min) schedule(static)
    for (size_t i = 0; i < n; ++i) {
        energy_sum += energy[i];
        flux_sum += flux[i];
        energy_max = std::max(energy[i], energy_max);
        energy_min = std::min(energy[i], energy_min);
    }

    printf("Validation results:\n");
    printf("  Energy sum: %.12f\n", energy_sum);
    printf("  Flux sum: %.2f\n", flux_sum);
    printf("  Energy range: [%.6f, %.6f]\n", energy_min, energy_max);

    constexpr val_t energy_epsilon = 1e-8;
    if (!std::isfinite(energy_sum)) {
        printf("  ERROR: Energy sum is not finite\n");
        return false;
    }
    if (std::abs(energy_sum) > energy_epsilon) {
        printf("  WARNING: Energy sum diverged from 0 (expected conservation)\n");
    }
    if (!std::isfinite(flux_sum)) {
        printf("  ERROR: Flux sum is not finite\n");
        return false;
    }
    if (!std::isfinite(energy_max) || !std::isfinite(energy_min)) {
        printf("  ERROR: Energy extrema are not finite\n");
        return false;
    }
    printf("  Validation: PASSED\n");
    return true;
}

// Same hash as the serial code, evaluated on the gathered global arrays.
uint64_t computeHash(const std::vector<val_t>& energy,
                     const std::vector<val_t>& flux) {
    uint64_t hash = 0;
#pragma omp parallel for reduction(^ : hash) schedule(static)
    for (size_t i = 0; i < energy.size(); ++i) {
        const uint64_t e = *reinterpret_cast<const uint64_t*>(&energy[i]);
        const uint64_t f = *reinterpret_cast<const uint64_t*>(&flux[i]);
        const uint64_t he = (e + i) * 0x9e3779b97f4a7c15ULL;
        const uint64_t hf = (f + i) * 0xbf58476d1ce4e5b9ULL;
        hash ^= he;
        hash ^= hf;
    }
    return hash;
}

void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -n <num>     Grid size (NxN elements) (default: 512)\n");
    printf("  -i <num>     Number of simulation iterations (default: 10)\n");
    printf("  -v           Enable validation\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    const bool isRoot = (rank == 0);

    int n_elems_root = 512;
    int n_iters = 10;
    bool validate = false;
    bool printResults = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            n_elems_root = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-i") == 0 && i + 1 < argc) {
            n_iters = atoi(argv[++i]);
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

    if (n_elems_root <= 0 || n_iters < 0) {
        if (isRoot) printf("Invalid grid size / iteration count\n");
        MPI_Finalize();
        return 1;
    }

    const int N = n_elems_root;
    const int64_t n_elems = int64_t(N) * N;

    // OpenMP threads per rank: honour OMP_NUM_THREADS if set, otherwise take
    // an equal share of the cores so ranks do not oversubscribe the node.
    if (!getenv("OMP_NUM_THREADS")) {
        int cores = omp_get_num_procs();
        int per = std::max(1, cores / std::max(1, world_size));
        omp_set_num_threads(per);
    }

    // ---- GPU selection: one device per rank on each node ------------------
    MPI_Comm nodeComm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank,
                        MPI_INFO_NULL, &nodeComm);
    int nodeRank = 0;
    MPI_Comm_rank(nodeComm, &nodeRank);

    int deviceCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    if (deviceCount <= 0) {
        fprintf(stderr, "[rank %d] no CUDA device available\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    CUDA_CHECK(cudaSetDevice(nodeRank % deviceCount));

    cudaStream_t computeStream, commStream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&computeStream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&commStream, cudaStreamNonBlocking));
    cudaEvent_t iterDone;
    CUDA_CHECK(cudaEventCreateWithFlags(&iterDone, cudaEventDisableTiming));

    // ---- Row-slab partition (effective ranks own >= 1 row) ----------------
    const int effRanks = std::min(world_size, std::max(1, N));
    const int baseRows = N / effRanks;
    const int remRows = N % effRanks;
    int r0 = 0, localRows = 0;
    if (rank < effRanks) {
        localRows = baseRows + (rank < remRows ? 1 : 0);
        r0 = rank * baseRows + std::min(rank, remRows);
    }
    const int paddedRows = localRows + 2;
    const int64_t paddedElems = int64_t(paddedRows) * N;
    const int64_t localElems = int64_t(localRows) * N;
    const bool hasPrev = effRanks > 1 && rank > 0;
    const bool hasNext = effRanks > 1 && rank < effRanks - 1;

    if (isRoot) {
        printf("Unstructured Mesh Energy Transfer Benchmark\n");
        printf("============================================\n");
        printf("Grid size: %d x %d = %lld elements\n", N, N,
               (long long)n_elems);
        printf("Iterations: %d\n", n_iters);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("MPI ranks: %d, OpenMP threads/rank: %d, GPUs/node: %d\n",
               world_size, omp_get_max_threads(), deviceCount);
        printf("\n");
        printf("Building unstructured mesh...\n");
        fflush(stdout);
    }

    // ---- Build local slab connectivity (SoA), in parallel -----------------
    Material materials[3] = {{0.8, 0.0}, {0.8, 0.5}, {0.8, -0.5}};
    std::vector<int> nbr(size_t(localElems) * 4);
    std::vector<double> coeff(size_t(localElems) * 4);
    std::vector<double> ext; ext.resize(size_t(localElems));

#pragma omp parallel for schedule(static)
    for (int lr = 0; lr < localRows; ++lr) {
        const int x = r0 + lr;
        for (int y = 0; y < N; ++y) {
            const int64_t owned = int64_t(lr) * N + y;
            const int selfPadded = (lr + 1) * N + y;

            idx_t matId = DEFAULT_MAT_ID;
            if ((x == 0 && y == 0) || (x == N - 1 && y == N - 1))
                matId = INFLOW_MAT_ID;
            else if ((x == 0 && y == N - 1) || (x == N - 1 && y == 0))
                matId = OUTFLOW_MAT_ID;
            const Material& mat = materials[matId];
            ext[size_t(owned)] = mat.external_flow;

            const int offsets[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
            int c = 0;
            for (int k = 0; k < 4; ++k) {
                const int nx = x + offsets[k][0];
                const int ny = y + offsets[k][1];
                int npad = selfPadded;
                double cf = 0.0;
                if (nx >= 0 && nx < N && ny >= 0 && ny < N) {
                    npad = (nx - r0 + 1) * N + ny;
                    cf = mat.transfer_coeff * 1.0 * 0.25;  // unit connection flux
                }
                nbr[size_t(owned) * 4 + c] = npad;
                coeff[size_t(owned) * 4 + c] = cf;
                ++c;
            }
        }
    }

    // ---- Allocate device state (once; persists across iterations) ---------
    double *dE[2] = {nullptr, nullptr}, *dF[2] = {nullptr, nullptr};
    int* dNbr = nullptr;
    double *dCoeff = nullptr, *dExt = nullptr;
    const size_t padBytes = size_t(paddedElems) * sizeof(double);
    CUDA_CHECK(cudaMalloc(&dE[0], padBytes));
    CUDA_CHECK(cudaMalloc(&dE[1], padBytes));
    CUDA_CHECK(cudaMalloc(&dF[0], padBytes));
    CUDA_CHECK(cudaMalloc(&dF[1], padBytes));
    CUDA_CHECK(cudaMemsetAsync(dE[0], 0, padBytes, computeStream));
    CUDA_CHECK(cudaMemsetAsync(dE[1], 0, padBytes, computeStream));
    CUDA_CHECK(cudaMemsetAsync(dF[0], 0, padBytes, computeStream));
    CUDA_CHECK(cudaMemsetAsync(dF[1], 0, padBytes, computeStream));
    if (localElems > 0) {
        CUDA_CHECK(cudaMalloc(&dNbr, size_t(localElems) * 4 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&dCoeff, size_t(localElems) * 4 * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&dExt, size_t(localElems) * sizeof(double)));
        CUDA_CHECK(cudaMemcpyAsync(dNbr, nbr.data(),
                                     size_t(localElems) * 4 * sizeof(int),
                                     cudaMemcpyHostToDevice, computeStream));
        CUDA_CHECK(cudaMemcpyAsync(dCoeff, coeff.data(),
                                     size_t(localElems) * 4 * sizeof(double),
                                     cudaMemcpyHostToDevice, computeStream));
        CUDA_CHECK(cudaMemcpyAsync(dExt, ext.data(),
                                     size_t(localElems) * sizeof(double),
                                     cudaMemcpyHostToDevice, computeStream));
    }
    // Free the (potentially large) host SoA copies; only device copies remain.
    nbr.clear(); nbr.shrink_to_fit();
    coeff.clear(); coeff.shrink_to_fit();
    ext.clear(); ext.shrink_to_fit();

    CUDA_CHECK(cudaEventRecord(iterDone, computeStream));

    // Pinned halo buffers (one row each direction).
    double *sendTop = nullptr, *sendBottom = nullptr;
    double *recvTop = nullptr, *recvBottom = nullptr;
    if (effRanks > 1 && N > 0) {
        CUDA_CHECK(cudaHostAlloc(&sendTop, size_t(N) * sizeof(double),
                                 cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&sendBottom, size_t(N) * sizeof(double),
                                 cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&recvTop, size_t(N) * sizeof(double),
                                 cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&recvBottom, size_t(N) * sizeof(double),
                                 cudaHostAllocDefault));
    }

    if (isRoot) {
        // Sizes identical to the serial report for the full grid.
        const size_t static_mem = size_t(n_elems) * sizeof(idx_t) * 2 +
                                  size_t(n_elems) * MAX_CONNECTIONS *
                                      (sizeof(idx_t) + sizeof(double)) +
                                  size_t(n_elems) * 2 * sizeof(double);
        const size_t dynamic_mem = size_t(n_elems) * sizeof(double) * 2 * 2;
        const size_t total_mem = static_mem + dynamic_mem;
        printf("Memory usage: %.2f MB (static: %.2f MB, dynamic: %.2f MB)\n",
               total_mem / (1024.0 * 1024.0),
               static_mem / (1024.0 * 1024.0),
               dynamic_mem / (1024.0 * 1024.0));
        printf("\n");
        printf("Running simulation...\n");
        fflush(stdout);
    }

    // ---- Kernels launch helper -------------------------------------------
    auto launchUpdate = [&](int row0_, int row1_, const double* curE,
                            const double* curF, double* outE, double* outF) {
        const int total = (row1_ - row0_) * N;
        if (total <= 0) return;
        const int threads = 256;
        const int blocks = (total + threads - 1) / threads;
        updateKernel<<<blocks, threads, 0, computeStream>>>(
            curE, curF, outE, outF, dNbr, dCoeff, dExt, row0_, row1_, N);
    };

    int cur = 0;  // index into dE/dF currently holding the state
    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    for (int iter = 0; iter < n_iters; ++iter) {
        const int nxt = cur ^ 1;
        if (localRows > 0) {
            if (effRanks == 1) {
                launchUpdate(0, localRows, dE[cur], dF[cur], dE[nxt], dF[nxt]);
                CUDA_CHECK(cudaEventRecord(iterDone, computeStream));
                cur ^= 1;
                continue;
            }
            // 1) Interior rows first: they never read ghost rows, so they can
            //    run concurrently with the halo copy + MPI exchange below.
            if (localRows > 2)
                launchUpdate(1, localRows - 1, dE[cur], dF[cur], dE[nxt], dF[nxt]);

            if (effRanks > 1) {
                // Pack reads the buffer written by the previous iteration's
                // boundary kernel: order commStream after it via the event
                // (no host-side synchronisation of computeStream needed).
                CUDA_CHECK(cudaStreamWaitEvent(commStream, iterDone, 0));
                // Pack boundary rows of the *current* state on commStream.
                CUDA_CHECK(cudaMemcpyAsync(
                    sendTop, dE[cur] + size_t(N), size_t(N) * sizeof(double),
                    cudaMemcpyDeviceToHost, commStream));
                CUDA_CHECK(cudaMemcpyAsync(
                    sendBottom, dE[cur] + size_t(localRows) * N,
                    size_t(N) * sizeof(double), cudaMemcpyDeviceToHost,
                    commStream));
                CUDA_CHECK(cudaStreamSynchronize(commStream));

                MPI_Request reqs[4];
                int nreq = 0;
                if (hasNext)
                    MPI_Isend(sendBottom, N, MPI_DOUBLE, rank + 1, 1,
                              MPI_COMM_WORLD, &reqs[nreq++]);
                if (hasPrev)
                    MPI_Irecv(recvTop, N, MPI_DOUBLE, rank - 1, 1,
                              MPI_COMM_WORLD, &reqs[nreq++]);
                if (hasPrev)
                    MPI_Isend(sendTop, N, MPI_DOUBLE, rank - 1, 2,
                              MPI_COMM_WORLD, &reqs[nreq++]);
                if (hasNext)
                    MPI_Irecv(recvBottom, N, MPI_DOUBLE, rank + 1, 2,
                              MPI_COMM_WORLD, &reqs[nreq++]);
                MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE);

                // Refill ghost rows on computeStream (queued after interior).
                if (hasPrev)
                    CUDA_CHECK(cudaMemcpyAsync(
                        dE[cur], recvTop, size_t(N) * sizeof(double),
                        cudaMemcpyHostToDevice, computeStream));
                if (hasNext)
                    CUDA_CHECK(cudaMemcpyAsync(
                        dE[cur] + size_t(localRows + 1) * N, recvBottom,
                        size_t(N) * sizeof(double), cudaMemcpyHostToDevice,
                        computeStream));
            }

            // 2) Boundary rows (first/last owned), after ghost refill.
            const int nb = (localRows > 1 ? 2 : 1) * N;
            const int blocks = (nb + 255) / 256;
            boundaryKernel<<<blocks, 256, 0, computeStream>>>(
                dE[cur], dF[cur], dE[nxt], dF[nxt], dNbr, dCoeff, dExt,
                localRows, N);
            CUDA_CHECK(cudaEventRecord(iterDone, computeStream));
        }
        cur ^= 1;  // ping-pong by pointer swap, no copies
    }

    CUDA_CHECK(cudaStreamSynchronize(computeStream));
    auto end = std::chrono::high_resolution_clock::now();
    MPI_Barrier(MPI_COMM_WORLD);
    auto local_duration_ms = std::chrono::duration<double, std::milli>(end - start).count();
    double duration_ms = 0.0;
    MPI_Reduce(&local_duration_ms, &duration_ms, 1, MPI_DOUBLE, MPI_MAX,
               0, MPI_COMM_WORLD);

    // ---- Copy owned slab back (contiguous rows inside the padded arrays) --
    std::vector<double> localEnergy; localEnergy.resize(size_t(localElems));
    std::vector<double> localFlux; localFlux.resize(size_t(localElems));
    if (localElems > 0) {
        CUDA_CHECK(cudaMemcpy2D(localEnergy.data(), size_t(N) * sizeof(double),
                                dE[cur] + size_t(N),
                                size_t(N) * sizeof(double),
                                size_t(N) * sizeof(double), localRows,
                                cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy2D(localFlux.data(), size_t(N) * sizeof(double),
                                dF[cur] + size_t(N),
                                size_t(N) * sizeof(double),
                                size_t(N) * sizeof(double), localRows,
                                cudaMemcpyDeviceToHost));
    }

    // ---- Gather full result on rank 0 (same order as serial) --------------
    std::vector<double> energyData, fluxData;
    if (isRoot) {
        energyData.assign(size_t(n_elems), 0.0);
        fluxData.assign(size_t(n_elems), 0.0);
    }
    std::vector<int> counts(world_size), displs(world_size);
    for (int r = 0; r < world_size; ++r) {
        int rows_r = 0;
        if (r < effRanks) rows_r = baseRows + (r < remRows ? 1 : 0);
        counts[r] = rows_r * N;
        displs[r] = (r == 0) ? 0 : displs[r - 1] + counts[r - 1];
    }
    MPI_Gatherv(localEnergy.data(), int(localElems), MPI_DOUBLE,
                isRoot ? energyData.data() : nullptr, counts.data(),
                displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Gatherv(localFlux.data(), int(localElems), MPI_DOUBLE,
                isRoot ? fluxData.data() : nullptr, counts.data(),
                displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (isRoot) {
        printf("Computation time: %ld ms\n", (long)llround(duration_ms));
        const int n_measured_iters = std::max(n_iters - 1, 1);
        const double time_per_iter = duration_ms / n_measured_iters;
        const double giga_elems_per_sec =
            duration_ms > 0.0
                ? (double(n_measured_iters) * double(n_elems)) /
                      (duration_ms / 1000.0) / 1e9
                : 0.0;
        const double gflops = giga_elems_per_sec * 22.0;
        printf("Performance:\n");
        printf("  Time per iteration: %.4f ms\n", time_per_iter);
        printf("  Elements/sec: %.4f GigaElements/s\n", giga_elems_per_sec);
        printf("  Performance: %.4f GFLOPS\n", gflops);

        const uint64_t hash = computeHash(energyData, fluxData);
        printf("  Result hash: %016lX\n", (unsigned long)hash);
        printf("\n");

        if (printResults) print_results(energyData, "ElementEnergy");
        if (validate) {
            if (!validateResults(energyData, fluxData)) {
                MPI_Finalize();
                return 1;
            }
        }
    }

    CUDA_CHECK(cudaEventDestroy(iterDone));
    CUDA_CHECK(cudaFree(dE[0])); CUDA_CHECK(cudaFree(dE[1]));
    CUDA_CHECK(cudaFree(dF[0])); CUDA_CHECK(cudaFree(dF[1]));
    if (dNbr) CUDA_CHECK(cudaFree(dNbr));
    if (dCoeff) CUDA_CHECK(cudaFree(dCoeff));
    if (dExt) CUDA_CHECK(cudaFree(dExt));
    if (sendTop) CUDA_CHECK(cudaFreeHost(sendTop));
    if (sendBottom) CUDA_CHECK(cudaFreeHost(sendBottom));
    if (recvTop) CUDA_CHECK(cudaFreeHost(recvTop));
    if (recvBottom) CUDA_CHECK(cudaFreeHost(recvBottom));
    MPI_Comm_free(&nodeComm);
    MPI_Finalize();
    return 0;
}
