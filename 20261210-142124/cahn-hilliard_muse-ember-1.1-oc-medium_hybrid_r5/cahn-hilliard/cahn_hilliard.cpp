// Hybrid MPI + OpenMP + CUDA Cahn-Hilliard benchmark.
//
// Parallelization strategy (unconditional, accelerator-cluster oriented):
//   * MPI: 1-D slab decomposition along Z. Contiguous chunks of z-planes are
//     owned by each rank; the stencil radius is 1, so only one ghost plane is
//     needed on each side of a slab. Halo planes are staged through pinned
//     host buffers (device-to-host on a comm stream, MPI_Isend/Irecv between
//     pinned buffers, host-to-device on the comm stream), which works with
//     any MPI build and across nodes; the interior stencil work queued on
//     the compute stream runs concurrently with the staging.
//   * CUDA: one GPU per MPI rank (local rank within the shared-memory
//     communicator modulo the device count). The two stencil sweeps
//     (chemical potential and concentration update, each containing a
//     Laplacian) run as __global__ kernels on the device. Each sweep is
//     split into an "interior" launch (planes that do not read a ghost
//     plane) and a "boundary" launch (planes adjacent to a ghost plane);
//     the interior part is queued first and the halo exchange happens
//     between the two launches, overlapping communication with compute.
//     Global-domain z boundaries replicate the edge plane into the ghost
//     plane, which is exactly the clamped boundary condition of the
//     sequential code (x/y faces clamp neighbour indices in-kernel).
//   * OpenMP: host-side work that feeds/ drains the GPU and is embarrassingly
//     parallel -- initialization of the owned slab (exact per-cell pseudo
//     random formula of the original code, using the global linear id) and
//     the final NaN/Inf + range validation reductions over the owned slab
//     (combined across ranks with MPI_Allreduce). Kernel launches and MPI
//     calls are issued by the funneled master thread only.
//
// Memory layout: device arrays hold (nz_owned + 2) z-planes, index
//   ((z_local)*ny + y)*nx + x,  z_local = z_owned + 1,
// so a halo plane is a single contiguous nx*ny block and the x-direction
// (fastest) gives coalesced GPU accesses.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include <mpi.h>
#include <omp.h>
#include <cuda_runtime.h>

#include "../common/results_output.hpp"

// ---------------------------------------------------------------------------
// Device helpers / kernels
// ---------------------------------------------------------------------------

// Laplacian with clamped x/y neighbours; z neighbours are taken from the
// padded array (ghost planes already hold edge-replicated / exchanged data,
// which reproduces the clamped z boundary condition).
__device__ __forceinline__ double laplacian_dev(const double* __restrict__ f,
                                                 const int x, const int y, const int zl,
                                                 const int nx, const int ny,
                                                 const double dx, const double dy, const double dz) {
    const int xp = (x < nx - 1) ? x + 1 : x;
    const int xn = (x > 0) ? x - 1 : 0;
    const int yp = (y < ny - 1) ? y + 1 : y;
    const int yn = (y > 0) ? y - 1 : 0;

    const size_t plane = static_cast<size_t>(nx) * static_cast<size_t>(ny);
    const size_t cidx  = static_cast<size_t>(zl) * plane + static_cast<size_t>(y) * nx + x;
    const double c0 = f[cidx];

    const double cxx = (f[cidx - x + xp] + f[cidx - x + xn] - 2.0 * c0) / (dx * dx);
    const double cyy = (f[static_cast<size_t>(static_cast<long long>(cidx) +
                                               static_cast<long long>(yp - y) * nx)] +
                        f[static_cast<size_t>(static_cast<long long>(cidx) +
                                               static_cast<long long>(yn - y) * nx)] -
                        2.0 * c0) / (dy * dy);
    const double czz = (f[cidx + plane] + f[cidx - plane] - 2.0 * c0) / (dz * dz);
    return cxx + cyy + czz;
}

__global__ void muKernel(const double* __restrict__ c, double* __restrict__ mu,
                         const int nx, const int ny,
                         const int zStart, const int zCount,
                         const double dx, const double dy, const double dz,
                         const double gamma, const double e_AA, const double e_BB, const double e_AB) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= nx || y >= ny) return;
    const int zl = (zStart + static_cast<int>(blockIdx.z)) + 1;  // +1 for ghost plane
    const size_t idx = static_cast<size_t>(zl) * (static_cast<size_t>(nx) * ny) +
                       static_cast<size_t>(y) * nx + x;
    const double cv = c[idx];
    const double lap = laplacian_dev(c, x, y, zl, nx, ny, dx, dy, dz);
    mu[idx] = 4.5 * ((cv + 1.0) * e_AA + (cv - 1.0) * e_BB - 2.0 * cv * e_AB)
              + 3.0 * cv + cv * cv * cv
              - gamma * lap;
}

__global__ void updateKernel(double* __restrict__ cnew, const double* __restrict__ cold,
                             const double* __restrict__ mu,
                             const int nx, const int ny,
                             const int zStart,
                             const double D, const double dt,
                             const double dx, const double dy, const double dz) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= nx || y >= ny) return;
    const int zl = (zStart + static_cast<int>(blockIdx.z)) + 1;
    const size_t idx = static_cast<size_t>(zl) * (static_cast<size_t>(nx) * ny) +
                       static_cast<size_t>(y) * nx + x;
    cnew[idx] = cold[idx] + dt * D * laplacian_dev(mu, x, y, zl, nx, ny, dx, dy, dz);
}

// ---------------------------------------------------------------------------
// Host-side helpers
// ---------------------------------------------------------------------------

static void checkCuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(err));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

static void launchMu(const double* c, double* mu, int nx, int ny, int zStart, int zCount,
                     double dx, double dy, double dz, double gamma,
                     double eAA, double eBB, double eAB, cudaStream_t stream) {
    if (zCount <= 0) return;
    const dim3 block(32, 8);
    const dim3 grid((nx + block.x - 1) / block.x, (ny + block.y - 1) / block.y, zCount);
    muKernel<<<grid, block, 0, stream>>>(c, mu, nx, ny, zStart, zCount, dx, dy, dz,
                                         gamma, eAA, eBB, eAB);
}

static void launchUpdate(double* cnew, const double* cold, const double* mu,
                         int nx, int ny, int zStart, int zCount,
                         double D, double dt, double dx, double dy, double dz,
                         cudaStream_t stream) {
    if (zCount <= 0) return;
    const dim3 block(32, 8);
    const dim3 grid((nx + block.x - 1) / block.x, (ny + block.y - 1) / block.y, zCount);
    updateKernel<<<grid, block, 0, stream>>>(cnew, cold, mu, nx, ny, zStart,
                                             D, dt, dx, dy, dz);
}

// Pinned staging buffers for one halo plane in each direction.
struct HaloBuffers {
    double* sendLo = nullptr;
    double* recvLo = nullptr;
    double* sendHi = nullptr;
    double* recvHi = nullptr;
};

// Exchange one ghost plane on each z side of `field` ((nzOwned+2) planes).
// `srcReady` (recorded on the compute stream) gates the reads on the comm
// stream; `ghostReady` (recorded on the comm stream) is awaited by the
// compute stream before the boundary kernels are launched. Global faces
// replicate the edge plane into the ghost plane (clamped boundary).
static void exchangeGhosts(double* field, int planeElems, int nzOwned,
                           int rank, int size, int tagBase,
                           HaloBuffers& hb, cudaStream_t computeStream,
                           cudaStream_t commStream, cudaEvent_t srcReady,
                           cudaEvent_t ghostReady) {
    // `size` is the number of ranks that own at least one plane; ranks
    // beyond it (only possible when nz < world size) take no part.
    if (rank >= size) return;
    const size_t bytes = static_cast<size_t>(planeElems) * sizeof(double);
    double* const bottomGhost = field;
    double* const bottomOwned = field + static_cast<size_t>(planeElems);
    double* const topOwned    = field + static_cast<size_t>(nzOwned) * planeElems;
    double* const topGhost    = field + static_cast<size_t>(nzOwned + 1) * planeElems;

    checkCuda(cudaStreamWaitEvent(commStream, srcReady, 0), "comm wait src");

    if (rank > 0)
        checkCuda(cudaMemcpyAsync(hb.sendLo, bottomOwned, bytes,
                                  cudaMemcpyDeviceToHost, commStream),
                  "halo D2H lo");
    if (rank < size - 1)
        checkCuda(cudaMemcpyAsync(hb.sendHi, topOwned, bytes,
                                  cudaMemcpyDeviceToHost, commStream),
                  "halo D2H hi");
    if (rank == 0)
        checkCuda(cudaMemcpyAsync(bottomGhost, bottomOwned, bytes,
                                  cudaMemcpyDeviceToDevice, commStream),
                  "halo replicate bottom");
    if (rank == size - 1)
        checkCuda(cudaMemcpyAsync(topGhost, topOwned, bytes,
                                  cudaMemcpyDeviceToDevice, commStream),
                  "halo replicate top");

    checkCuda(cudaStreamSynchronize(commStream), "halo staging sync");

    // Post both faces at once: all ranks exchange concurrently instead of
    // propagating a sequential Sendrecv chain across the rank order. Same
    // tag on both sides of an interface (peer rank discriminates); phases
    // are separated by Waitall, so tags cannot cross between phases.
    {
        MPI_Request req[4];
        int nreq = 0;
        if (rank > 0) {
            MPI_Isend(hb.sendLo, planeElems, MPI_DOUBLE, rank - 1, tagBase,
                      MPI_COMM_WORLD, &req[nreq++]);
            MPI_Irecv(hb.recvLo, planeElems, MPI_DOUBLE, rank - 1, tagBase,
                      MPI_COMM_WORLD, &req[nreq++]);
        }
        if (rank < size - 1) {
            MPI_Isend(hb.sendHi, planeElems, MPI_DOUBLE, rank + 1, tagBase,
                      MPI_COMM_WORLD, &req[nreq++]);
            MPI_Irecv(hb.recvHi, planeElems, MPI_DOUBLE, rank + 1, tagBase,
                      MPI_COMM_WORLD, &req[nreq++]);
        }
        if (nreq > 0) MPI_Waitall(nreq, req, MPI_STATUSES_IGNORE);
    }

    if (rank > 0)
        checkCuda(cudaMemcpyAsync(bottomGhost, hb.recvLo, bytes,
                                  cudaMemcpyHostToDevice, commStream),
                  "halo H2D lo");
    if (rank < size - 1)
        checkCuda(cudaMemcpyAsync(topGhost, hb.recvHi, bytes,
                                  cudaMemcpyHostToDevice, commStream),
                  "halo H2D hi");

    checkCuda(cudaEventRecord(ghostReady, commStream), "halo event");
    checkCuda(cudaStreamWaitEvent(computeStream, ghostReady, 0), "compute wait halo");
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

int main(int argc, char** argv) {
    // ---- Parse arguments (semantics identical to the sequential code) ----
    size_t nx = 64;
    size_t ny = 0;
    size_t nz = 0;
    int iterations = 20;
    bool validate = false;
    bool printResults = false;
    bool help = false;
    bool badOption = false;
    const char* badArg = nullptr;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-x") == 0 && i + 1 < argc) {
            nx = static_cast<size_t>(atoi(argv[++i]));
        } else if (strcmp(argv[i], "-y") == 0 && i + 1 < argc) {
            ny = static_cast<size_t>(atoi(argv[++i]));
        } else if (strcmp(argv[i], "-z") == 0 && i + 1 < argc) {
            nz = static_cast<size_t>(atoi(argv[++i]));
        } else if (strcmp(argv[i], "-i") == 0 && i + 1 < argc) {
            iterations = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            printResults = true;
        } else if (strcmp(argv[i], "-h") == 0) {
            help = true;
        } else {
            badOption = true;
            badArg = argv[i];
            break;
        }
    }
    if (ny == 0) ny = nx;
    if (nz == 0) nz = nx;

    // ---- MPI (funneled: only the master thread talks to MPI / CUDA) ----
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    const bool isRoot = (rank == 0);

    if (help) {
        if (isRoot) printUsage(argv[0]);
        MPI_Finalize();
        return 0;
    }
    if (badOption) {
        if (isRoot) {
            printf("Unknown option: %s\n", badArg);
            printUsage(argv[0]);
        }
        MPI_Finalize();
        return 1;
    }

    // ---- One GPU per MPI rank (by local rank on the node) ----
    MPI_Comm sharedComm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &sharedComm);
    int localRank = 0, localSize = 1;
    MPI_Comm_rank(sharedComm, &localRank);
    MPI_Comm_size(sharedComm, &localSize);

    int deviceCount = 0;
    checkCuda(cudaGetDeviceCount(&deviceCount), "cudaGetDeviceCount");
    if (deviceCount <= 0) {
        if (isRoot) fprintf(stderr, "No CUDA device available\n");
        MPI_Finalize();
        return 1;
    }
    const int device = localRank % deviceCount;
    checkCuda(cudaSetDevice(device), "cudaSetDevice");

    cudaStream_t computeStream, commStream;
    checkCuda(cudaStreamCreateWithFlags(&computeStream, cudaStreamNonBlocking), "compute stream");
    checkCuda(cudaStreamCreateWithFlags(&commStream, cudaStreamNonBlocking), "comm stream");
    cudaEvent_t evCReady, evMuReady, evGhostC, evGhostMu;
    checkCuda(cudaEventCreateWithFlags(&evCReady, cudaEventDisableTiming), "event C");
    checkCuda(cudaEventCreateWithFlags(&evMuReady, cudaEventDisableTiming), "event mu");
    checkCuda(cudaEventCreateWithFlags(&evGhostC, cudaEventDisableTiming), "event ghost C");
    checkCuda(cudaEventCreateWithFlags(&evGhostMu, cudaEventDisableTiming), "event ghost mu");

    if (isRoot) {
        printf("Cahn-Hilliard Phase Separation Benchmark\n");
        printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
        printf("Time steps: %d\n", iterations);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("MPI ranks: %d, OpenMP threads/rank: %d, GPUs/node: %d\n",
               size, omp_get_max_threads(), deviceCount);
    }

    // Physical parameters (unchanged)
    const double dx = 1.0;
    const double dy = 1.0;
    const double dz = 1.0;
    const double dt = 0.01;
    const double e_AA = -(2.0 / 9.0);
    const double e_BB = -(2.0 / 9.0);
    const double e_AB = (2.0 / 9.0);
    const double gamma = 0.5;
    const double D = 1.0;

    const size_t vol = nx * ny * nz;
    const int planeElems = static_cast<int>(nx * ny);  // one z-plane

    // ---- Z-slab partition ----
    const int nzInt = static_cast<int>(nz);
    const int base = (size > 0) ? nzInt / size : nzInt;
    const int rem  = (size > 0) ? nzInt % size : 0;
    const int nzOwned = base + (rank < rem ? 1 : 0);
    const int z0 = rank * base + std::min(rank, rem);
    const int effSize = std::min(size, nzInt);  // ranks owning >= 1 plane
    const int nzAlloc = std::max(nzOwned, 1) + 2;  // >=1 owned plane + 2 ghosts

    const size_t allocElems = static_cast<size_t>(nzAlloc) * static_cast<size_t>(planeElems);
    double* dCold = nullptr;
    double* dCnew = nullptr;
    double* dMu = nullptr;
    checkCuda(cudaMalloc(&dCold, allocElems * sizeof(double)), "cudaMalloc cold");
    checkCuda(cudaMalloc(&dCnew, allocElems * sizeof(double)), "cudaMalloc cnew");
    checkCuda(cudaMalloc(&dMu,   allocElems * sizeof(double)), "cudaMalloc mu");

    HaloBuffers halo;
    const size_t planeBytes = static_cast<size_t>(planeElems) * sizeof(double);
    checkCuda(cudaMallocHost(&halo.sendLo, planeBytes), "pinned sendLo");
    checkCuda(cudaMallocHost(&halo.recvLo, planeBytes), "pinned recvLo");
    checkCuda(cudaMallocHost(&halo.sendHi, planeBytes), "pinned sendHi");
    checkCuda(cudaMallocHost(&halo.recvHi, planeBytes), "pinned recvHi");

    // ---- Initialize owned slab on the host with OpenMP, then upload ----
    if (isRoot) printf("Initializing concentration field...\n");
    {
        std::vector<double> hostOwned(static_cast<size_t>(std::max(nzOwned, 1)) *
                                      static_cast<size_t>(planeElems));
        const size_t ownedElems = static_cast<size_t>(std::max(nzOwned, 1)) *
                                  static_cast<size_t>(planeElems);
        // Exact formula of the sequential code, driven by the global id.
#pragma omp parallel for schedule(static)
        for (long long li = 0; li < static_cast<long long>(ownedElems); ++li) {
            const size_t localId = static_cast<size_t>(li);
            const size_t zloc = localId / static_cast<size_t>(planeElems);
            const size_t linear_id = static_cast<size_t>(z0) * planeElems + localId;
            (void)zloc;
            const double pseudo =
                ((((linear_id + 1) * 1299709) % vol) / static_cast<double>(vol));
            hostOwned[localId] = -1.0 + 2.0 * pseudo;
        }
        checkCuda(cudaMemcpyAsync(dCold + planeElems, hostOwned.data(),
                                  ownedElems * sizeof(double),
                                  cudaMemcpyHostToDevice, computeStream),
                  "initial upload");
        checkCuda(cudaStreamSynchronize(computeStream), "initial sync");
    }

    // ---- Time-stepping loop ----
    if (isRoot) printf("Running Cahn-Hilliard simulation...\n");
    double* dCur = dCold;
    double* dNext = dCnew;
    // Warm up one-time costs (kernel module load, MPI peer connections,
    // pinned-buffer setup) before the timed region; the warmup halo
    // exchange is idempotent for the initial field.
    checkCuda(cudaEventRecord(evCReady, computeStream), "initial C ready");
    exchangeGhosts(dCur, planeElems, nzOwned, rank, effSize, 30, halo,
                   computeStream, commStream, evCReady, evGhostC);
    if (nzOwned >= 1) {
        launchMu(dCur, dMu, static_cast<int>(nx), static_cast<int>(ny), 0, nzOwned,
                 dx, dy, dz, gamma, e_AA, e_BB, e_AB, computeStream);
        checkCuda(cudaStreamSynchronize(computeStream), "warmup sync");
    }
    checkCuda(cudaEventRecord(evCReady, computeStream), "C ready after warmup");

    const auto start = std::chrono::high_resolution_clock::now();

    for (int t = 0; t < iterations; ++t) {
        // Interior planes of mu do not read a ghost plane: queue them first
        // on the compute stream, stage/exchange c halos on the comm stream
        // concurrently, then queue the boundary planes (gated by an event).
        const int interiorStart = (nzOwned > 2) ? 1 : nzOwned;
        const int interiorCount = (nzOwned > 2) ? (nzOwned - 2) : 0;
        launchMu(dCur, dMu, static_cast<int>(nx), static_cast<int>(ny),
                 interiorStart, interiorCount, dx, dy, dz, gamma, e_AA, e_BB, e_AB,
                 computeStream);

        exchangeGhosts(dCur, planeElems, nzOwned, rank, effSize, 10, halo,
                       computeStream, commStream, evCReady, evGhostC);

        if (nzOwned >= 1) {
            launchMu(dCur, dMu, static_cast<int>(nx), static_cast<int>(ny),
                     0, 1, dx, dy, dz, gamma, e_AA, e_BB, e_AB, computeStream);
            if (nzOwned > 1)
                launchMu(dCur, dMu, static_cast<int>(nx), static_cast<int>(ny),
                         nzOwned - 1, 1, dx, dy, dz, gamma, e_AA, e_BB, e_AB, computeStream);
        }
        checkCuda(cudaEventRecord(evMuReady, computeStream), "mu ready");

        // Same split for the update: interior from mu, exchange mu halos, edges.
        launchUpdate(dNext, dCur, dMu, static_cast<int>(nx), static_cast<int>(ny),
                     interiorStart, interiorCount, D, dt, dx, dy, dz, computeStream);

        exchangeGhosts(dMu, planeElems, nzOwned, rank, effSize, 20, halo,
                       computeStream, commStream, evMuReady, evGhostMu);

        if (nzOwned >= 1) {
            launchUpdate(dNext, dCur, dMu, static_cast<int>(nx), static_cast<int>(ny),
                         0, 1, D, dt, dx, dy, dz, computeStream);
            if (nzOwned > 1)
                launchUpdate(dNext, dCur, dMu, static_cast<int>(nx), static_cast<int>(ny),
                             nzOwned - 1, 1, D, dt, dx, dy, dz, computeStream);
        }
        checkCuda(cudaEventRecord(evCReady, computeStream), "C ready");

        std::swap(dCur, dNext);
    }

    checkCuda(cudaDeviceSynchronize(), "final device sync");
    const auto end = std::chrono::high_resolution_clock::now();
    const double localSeconds = std::chrono::duration<double>(end - start).count();
    double seconds = 0.0;
    MPI_Reduce(&localSeconds, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    const long long durationMs = static_cast<long long>(seconds * 1000.0);

    if (isRoot) {
        printf("Computation time: %lld ms\n", durationMs);
        double cellUpdates = static_cast<double>(vol) * iterations;
        double mcups = (seconds > 0.0) ? cellUpdates / seconds / 1e6 : 0.0;
        printf("Performance: %.3f MCellUpdates/s\n", mcups);
    }

    // ---- Bring owned slab back to the host (once) ----
    std::vector<double> hostOwned(static_cast<size_t>(std::max(nzOwned, 1)) *
                                  static_cast<size_t>(planeElems));
    if (nzOwned > 0) {
        checkCuda(cudaMemcpy(hostOwned.data(),
                             dCur + planeElems,
                             static_cast<size_t>(nzOwned) * planeElems * sizeof(double),
                             cudaMemcpyDeviceToHost),
                  "result download");
    }

    // ---- Results for external validation (assembled on rank 0) ----
    if (printResults) {
        std::vector<int> counts(size), displs(size);
        for (int r = 0; r < size; ++r) {
            const int ownedR = base + (r < rem ? 1 : 0);
            const int z0r = r * base + std::min(r, rem);
            counts[r] = ownedR * planeElems;
            displs[r] = z0r * planeElems;
        }
        std::vector<double> full(isRoot ? vol : 0);
        MPI_Gatherv(hostOwned.data(), nzOwned * planeElems, MPI_DOUBLE,
                    isRoot ? full.data() : nullptr,
                    counts.data(), displs.data(), MPI_DOUBLE,
                    0, MPI_COMM_WORLD);
        if (isRoot) print_results(full, "Concentration");
    }

    // ---- Validation: OpenMP-local reduction + MPI_Allreduce ----
    bool globalValid = true;
    if (validate) {
        const size_t ownedElems = static_cast<size_t>(nzOwned) * planeElems;
        double lmin = ownedElems ? hostOwned[0] : std::numeric_limits<double>::infinity();
        double lmax = ownedElems ? hostOwned[0] : -std::numeric_limits<double>::infinity();
        int lbad = 0;
#pragma omp parallel for reduction(min:lmin) reduction(max:lmax) reduction(|:lbad) schedule(static)
        for (long long li = 0; li < static_cast<long long>(ownedElems); ++li) {
            const double v = hostOwned[static_cast<size_t>(li)];
            if (std::isnan(v) || std::isinf(v)) lbad = 1;
            lmin = std::min(lmin, v);
            lmax = std::max(lmax, v);
        }
        double gmin = lmin, gmax = lmax;
        int gbad = lbad;
        MPI_Allreduce(&lmin, &gmin, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(&lmax, &gmax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&lbad, &gbad, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);

        if (gbad) {
            if (isRoot) printf("Validation failed: found NaN or Inf value\n");
            globalValid = false;
        } else {
            if (isRoot) printf("Concentration range: [%.6f, %.6f]\n", gmin, gmax);
            if (gmax > 10.0 || gmin < -10.0) {
                if (isRoot) printf("Validation failed: values out of expected range\n");
                globalValid = false;
            }
        }
        if (isRoot) printf("Validation: %s\n", globalValid ? "PASSED" : "FAILED");
    }

    cudaFree(dCold);
    cudaFree(dCnew);
    cudaFree(dMu);
    cudaFreeHost(halo.sendLo);
    cudaFreeHost(halo.recvLo);
    cudaFreeHost(halo.sendHi);
    cudaFreeHost(halo.recvHi);
    cudaEventDestroy(evCReady);
    cudaEventDestroy(evMuReady);
    cudaEventDestroy(evGhostC);
    cudaEventDestroy(evGhostMu);
    cudaStreamDestroy(computeStream);
    cudaStreamDestroy(commStream);
    MPI_Comm_free(&sharedComm);
    MPI_Finalize();
    return (validate && !globalValid) ? 1 : 0;
}
