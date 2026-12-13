// Hybrid MPI + OpenMP + CUDA 3D stencil (7-point averaging).
//
// Parallelisation strategy (accelerator cluster):
//   * MPI:   1D slab decomposition along Z.  Each rank owns a contiguous
//            block of z-planes plus one halo plane on either side.  Halo
//            planes are exchanged with neighbouring ranks every iteration.
//            Slab faces are large contiguous planes, so halo traffic is a
//            small fraction (2/nz_local) of the per-rank work and needs no
//            packing kernels.
//   * CUDA:  one GPU per MPI rank (node-local rank modulo the number of
//            devices on the node, via MPI_Comm_split_type(SHARED)).
//            Initialisation and the stencil itself run in device kernels
//            over the whole local slab (double buffered on the device).
//            Because the MPI library here is not CUDA-aware, halo planes
//            are staged through pinned host memory with asynchronous
//            device<->host copies on a dedicated copy stream, overlapped
//            with the interior-plane stencil work on the compute stream:
//            interior planes (which do not read a halo plane) are computed
//            while the halo exchange is in flight, then the two boundary
//            planes are computed once the halos have arrived.
//   * OpenMP: host-side work that would otherwise serialise the run --
//            touching/prefaulting the pinned staging buffers and the
//            distributed validation scan (min/max/NaN reduction).  MPI
//            calls themselves stay on the initial thread
//            (MPI_THREAD_FUNNELED).
//
// Semantics are unchanged from the sequential code: same initial values
// ((global linear index) % 19), same 7-point average with the same
// summation order on interior points, boundary points copied unchanged,
// same double-buffer ping-pong, same CLI/output.  No fast-math is used,
// so floating-point results are bit-identical to the original.

#include <algorithm>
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

using Real = double;

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t _err = (call);                                              \
        if (_err != cudaSuccess) {                                              \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,  \
                         cudaGetErrorString(_err));                            \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

// ---------------------------------------------------------------------------
// Device kernels
// ---------------------------------------------------------------------------

// Initialise the owned planes of a padded local slab.
// Padded layout: plane 0 = bottom halo, planes 1..nzLocal = owned,
// plane nzLocal+1 = top halo.  Value depends on the *global* linear index,
// exactly as in the sequential code.
__global__ void initKernel(Real* __restrict__ grid, const int nx, const int ny,
                           const int nzLocal, const int gzStart) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int lz = blockIdx.z;  // 0..nzLocal-1 over owned planes
    if (x >= nx || y >= ny || lz >= nzLocal) return;
    const int gz = gzStart + lz;
    const size_t gidx = (static_cast<size_t>(gz) * ny + y) * nx + x;
    const size_t plane = nx * ny;
    grid[(lz + 1) * plane + y * nx + x] = static_cast<Real>(gidx % 19) * 1.0;
}

// Stencil over a range of padded planes [zFirst, zFirst+zCount).
// Interior points: average of the 7 neighbours in the original order.
// Global-boundary points: copied unchanged (branch taken uniformly for
// x/y faces; the z-boundary planes are handled the same way).
__global__ void __launch_bounds__(256)
    stencilKernel(const Real* __restrict__ in, Real* __restrict__ out,
                  const int nx, const int ny, const int gnz,
                  const int zFirst, const int gzOfPadded0) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = zFirst + blockIdx.z;  // padded plane index
    if (x >= nx || y >= ny) return;

    const int plane = nx * ny;
    const int gz = gzOfPadded0 + z;  // global z of this plane
    const int idx = z * plane + y * nx + x;

    if (x == 0 || x == nx - 1 || y == 0 || y == ny - 1 || gz == 0 ||
        gz == gnz - 1) {
        out[idx] = in[idx];
        return;
    }
    const Real center = in[idx];
    const Real left = in[idx - 1];
    const Real right = in[idx + 1];
    const Real front = in[idx - nx];
    const Real back = in[idx + nx];
    const Real bottom = in[idx - plane];
    const Real top = in[idx + plane];
    out[idx] = (center + left + right + front + back + bottom + top) / 7.0;
}

namespace {

struct LocalScan {
    Real minVal;
    Real maxVal;
    int bad;  // number of NaN/Inf values
};

// OpenMP parallel scan of a contiguous host array (validation).
LocalScan scanArray(const Real* data, size_t n) {
    LocalScan r{0.0, 0.0, 0};
    if (n == 0) return r;
    Real mn = data[0], mx = data[0];
    int bad = 0;
#pragma omp parallel for reduction(min : mn) reduction(max : mx) \
    reduction(+ : bad) schedule(static)
    for (size_t i = 0; i < n; ++i) {
        const Real v = data[i];
        if (std::isnan(v) || std::isinf(v)) ++bad;
        // Keep original std::min/std::max semantics for finite values.
        mn = std::min(mn, v);
        mx = std::max(mx, v);
    }
    r.minVal = mn;
    r.maxVal = mx;
    r.bad = bad;
    return r;
}

// Emulate the original validateResult() reporting on a scan result.
bool reportValidation(const LocalScan& s) {
    if (s.bad > 0) {
        printf("Validation failed: found NaN or Inf value\n");
        return false;
    }
    printf("Value range: [%.6f, %.6f]\n", s.minVal, s.maxVal);
    if (s.maxVal > 1e6 || s.minVal < -1e6) {
        printf("Validation failed: values out of expected range\n");
        return false;
    }
    return true;
}

void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -x <num>     Grid size in X dimension (default: 128)\n");
    printf("  -y <num>     Grid size in Y dimension (default: same as X)\n");
    printf("  -z <num>     Grid size in Z dimension (default: same as X)\n");
    printf("  -i <num>     Number of iterations (default: 10)\n");
    printf("  -v           Enable validation\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

}  // namespace

int main(int argc, char** argv) {
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int rank = 0, world = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world);
    const bool isRoot = (rank == 0);

    size_t nx = 128;
    size_t ny = 0;  // Will be set to nx if not specified
    size_t nz = 0;  // Will be set to nx if not specified
    int iterations = 10;
    bool validate = false;
    bool printResults = false;

    // Parse command line arguments (identical on every rank)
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

    if (ny == 0) ny = nx;
    if (nz == 0) nz = nx;

    if (isRoot) {
        printf("3D Stencil Benchmark\n");
        printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
        printf("Iterations: %d\n", iterations);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // ---- MPI slab decomposition along Z ------------------------------------
    // Deterministic on all ranks: first (nz % world) ranks get one extra.
    const int base = static_cast<int>(nz) / world;
    const int rem = static_cast<int>(nz) % world;
    auto nzOfRank = [&](int r) { return base + (r < rem ? 1 : 0); };
    const int nzLocal = nzOfRank(rank);
    const int zStart = rank * base + std::min(rank, rem);  // first owned gz
    const int zEnd = zStart + nzLocal;                     // one past last
    const int rankBelow = rank - 1;
    const int rankAbove = rank + 1;
    const bool hasBelow = rankBelow >= 0 && nzOfRank(rankBelow) > 0 && nzLocal > 0;
    const bool hasAbove = rankAbove < world && nzOfRank(rankAbove) > 0 && nzLocal > 0;
    const bool needBottomHalo = zStart > 0 && hasBelow;
    const bool needTopHalo = zEnd < static_cast<int>(nz) && hasAbove;

    // ---- CUDA device selection (one GPU per rank, node-local) ---------------
    int nodeRank = rank, nodeSize = 1;
    {
        MPI_Comm nodeComm;
        MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank,
                            MPI_INFO_NULL, &nodeComm);
        if (nodeComm != MPI_COMM_NULL) {
            MPI_Comm_rank(nodeComm, &nodeRank);
            MPI_Comm_size(nodeComm, &nodeSize);
            MPI_Comm_free(&nodeComm);
        }
    }
    int numDevices = 0;
    CUDA_CHECK(cudaGetDeviceCount(&numDevices));
    if (numDevices <= 0) {
        if (isRoot) std::fprintf(stderr, "No CUDA devices available\n");
        MPI_Finalize();
        return 1;
    }
    const int dev = ((nodeRank % numDevices) + numDevices) % numDevices;
    CUDA_CHECK(cudaSetDevice(dev));

    cudaStream_t computeStream, copyStream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&computeStream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&copyStream, cudaStreamNonBlocking));
    cudaEvent_t evComputeDone, evHaloReady;
    CUDA_CHECK(cudaEventCreateWithFlags(&evComputeDone, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&evHaloReady, cudaEventDisableTiming));

    // ---- Local padded buffers (halo planes at both ends) --------------------
    const size_t planeSize = nx * ny;
    const size_t localElems = static_cast<size_t>(nzLocal + 2) * planeSize;
    Real* buf[2] = {nullptr, nullptr};
    for (int b = 0; b < 2; ++b)
        CUDA_CHECK(cudaMalloc(&buf[b], std::max<size_t>(localElems, 1) * sizeof(Real)));

    // Pinned staging buffers for the two halo planes.
    Real *sendBot = nullptr, *sendTop = nullptr, *recvBot = nullptr, *recvTop = nullptr;
    const size_t pinBytes = std::max<size_t>(planeSize, 1) * sizeof(Real);
    CUDA_CHECK(cudaHostAlloc(&sendBot, pinBytes, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&sendTop, pinBytes, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&recvBot, pinBytes, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&recvTop, pinBytes, cudaHostAllocDefault));
    // Prefault the pinned pages in parallel with the OpenMP team so the
    // first D2H/H2D transfers do not take page faults.
#pragma omp parallel for schedule(static)
    for (int t = 0; t < 4; ++t) {
        sendBot[t * (planeSize / 4)] = 0.0;
        sendTop[t * (planeSize / 4)] = 0.0;
        recvBot[t * (planeSize / 4)] = 0.0;
        recvTop[t * (planeSize / 4)] = 0.0;
    }

    // Wider blocks along X measured faster on large grids; keep the
    // narrower 32x8 block for narrow grids where it would waste threads.
    const dim3 block = (nx >= 128) ? dim3(128, 2, 1) : dim3(32, 8, 1);
    auto launchStencil = [&](const Real* in, Real* out, int zFirst, int zCount) {
        if (zCount <= 0 || nzLocal <= 0) return;
        dim3 grid((nx + block.x - 1) / block.x, (ny + block.y - 1) / block.y,
                  static_cast<unsigned>(zCount));
        stencilKernel<<<grid, block, 0, computeStream>>>(
            in, out, static_cast<int>(nx), static_cast<int>(ny),
            static_cast<int>(nz), zFirst, zStart - 1);
    };

    // ---- Initialise owned planes on the device ------------------------------
    if (isRoot) printf("Initializing grid...\n");
    if (nzLocal > 0) {
        dim3 grid((nx + block.x - 1) / block.x, (ny + block.y - 1) / block.y,
                  static_cast<unsigned>(nzLocal));
        initKernel<<<grid, block, 0, computeStream>>>(
            buf[0], static_cast<int>(nx), static_cast<int>(ny), nzLocal, zStart);
    }
    CUDA_CHECK(cudaStreamSynchronize(computeStream));

    if (isRoot) printf("Running stencil computation...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    int cur = 0;  // buffer holding the current iterate
    // Padded plane range that does not depend on received halos.
    const int interiorFirst = 1 + (needBottomHalo ? 1 : 0);
    const int interiorEnd = (nzLocal + 1) - (needTopHalo ? 1 : 0);  // exclusive

    for (int iter = 0; iter < iterations; ++iter) {
        const Real* in = buf[cur];
        Real* out = buf[cur ^ 1];
        const bool exchange = (needBottomHalo || needTopHalo) && nzLocal > 0;

        // 1) Interior planes first: no halo dependency, runs concurrently
        //    with the halo staging/exchange below.
        launchStencil(in, out, interiorFirst, interiorEnd - interiorFirst);

        if (exchange) {
            // Input buffer must be fully produced before we stage its
            // boundary planes (matters from the second iteration on).
            if (iter > 0) {
                CUDA_CHECK(cudaEventRecord(evComputeDone, computeStream));
                CUDA_CHECK(cudaStreamWaitEvent(copyStream, evComputeDone, 0));
            }
            // 2) Stage boundary planes device -> pinned.
            if (needBottomHalo)
                CUDA_CHECK(cudaMemcpyAsync(sendBot, in + planeSize,
                                           planeSize * sizeof(Real),
                                           cudaMemcpyDeviceToHost, copyStream));
            if (needTopHalo)
                CUDA_CHECK(cudaMemcpyAsync(sendTop, in + nzLocal * planeSize,
                                           planeSize * sizeof(Real),
                                           cudaMemcpyDeviceToHost, copyStream));
            CUDA_CHECK(cudaStreamSynchronize(copyStream));

            // 3) Exchange halo planes with neighbours (host pinned buffers).
            MPI_Request reqs[4];
            int nreq = 0;
            const int cnt = static_cast<int>(planeSize);
            // Upward transfers (tag 200): a rank's top plane becomes the
            // bottom halo of the rank above.  Downward transfers (tag 201):
            // a rank's bottom plane becomes the top halo of the rank below.
            if (needBottomHalo) {
                MPI_Irecv(recvBot, cnt, MPI_DOUBLE, rankBelow, 200, MPI_COMM_WORLD, &reqs[nreq++]);
                MPI_Isend(sendBot, cnt, MPI_DOUBLE, rankBelow, 201, MPI_COMM_WORLD, &reqs[nreq++]);
            }
            if (needTopHalo) {
                MPI_Irecv(recvTop, cnt, MPI_DOUBLE, rankAbove, 201, MPI_COMM_WORLD, &reqs[nreq++]);
                MPI_Isend(sendTop, cnt, MPI_DOUBLE, rankAbove, 200, MPI_COMM_WORLD, &reqs[nreq++]);
            }
            MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE);

            // 4) Stage received halos into the halo planes of the input.
            if (needBottomHalo)
                CUDA_CHECK(cudaMemcpyAsync(const_cast<Real*>(in), recvBot,
                                           planeSize * sizeof(Real),
                                           cudaMemcpyHostToDevice, copyStream));
            if (needTopHalo)
                CUDA_CHECK(cudaMemcpyAsync(const_cast<Real*>(in + (nzLocal + 1) * planeSize),
                                           recvTop, planeSize * sizeof(Real),
                                           cudaMemcpyHostToDevice, copyStream));
            CUDA_CHECK(cudaEventRecord(evHaloReady, copyStream));
            CUDA_CHECK(cudaStreamWaitEvent(computeStream, evHaloReady, 0));

            // 5) Boundary owned planes (they read the halo planes).
            if (needBottomHalo) launchStencil(in, out, 1, 1);
            if (needTopHalo) launchStencil(in, out, nzLocal, 1);
        }
        cur ^= 1;
    }

    CUDA_CHECK(cudaStreamSynchronize(computeStream));
    CUDA_CHECK(cudaStreamSynchronize(copyStream));
    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();
    auto durationUs =
        std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
    const double localDurationMs = durationUs / 1000.0;
    double maxDurationMs = 0.0;
    MPI_Reduce(&localDurationMs, &maxDurationMs, 1, MPI_DOUBLE, MPI_MAX, 0,
               MPI_COMM_WORLD);

    if (isRoot) {
        printf("Computation time: %ld ms\n", static_cast<long>(maxDurationMs));
        double cellUpdates =
            (nx >= 2 && ny >= 2 && nz >= 2)
                ? static_cast<double>((nx - 2) * (ny - 2) * (nz - 2)) * iterations
                : 0.0;
        double secs = maxDurationMs / 1000.0;
        double mcups = secs > 0.0 ? cellUpdates / secs / 1e6 : 0.0;
        printf("Performance: %.3f MCellUpdates/s\n", mcups);
    }

    int exitCode = 0;

    // ---- Collect the final grid on rank 0 if needed -------------------------
    const size_t globalElems = nx * ny * nz;
    std::vector<Real> fullGrid;
    if (printResults && isRoot) fullGrid.assign(globalElems, 0.0);

    // Copy this rank's owned planes (a contiguous segment of the padded
    // buffer) to a host vector for gather/validation.
    std::vector<Real> localOwned(static_cast<size_t>(nzLocal) * planeSize);
    if (nzLocal > 0) {
        CUDA_CHECK(cudaMemcpy(localOwned.data(), buf[cur] + planeSize,
                              localOwned.size() * sizeof(Real),
                              cudaMemcpyDeviceToHost));
    }

    if (printResults) {
        std::vector<int> recvCounts(world), displs(world);
        for (int r = 0; r < world; ++r) {
            recvCounts[r] = static_cast<int>(nzOfRank(r) * planeSize);
            displs[r] = static_cast<int>(0);
            // displacement in elements from this rank's global z offset;
            // recompute zStart for rank r deterministically.
            int zs_r = r * base + std::min(r, rem);
            displs[r] = static_cast<int>(static_cast<size_t>(zs_r) * planeSize);
        }
        MPI_Gatherv(localOwned.data(), static_cast<int>(localOwned.size()),
                    MPI_DOUBLE, isRoot ? fullGrid.data() : nullptr, recvCounts.data(),
                    displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        if (isRoot) print_results(fullGrid, "Grid");
    }

    // ---- Validation ----------------------------------------------------------
    if (validate) {
        if (isRoot) printf("Validating result...\n");
        LocalScan local = scanArray(localOwned.data(), localOwned.size());
        if (nzLocal == 0) { local.minVal = 0.0; local.maxVal = 0.0; }

        Real gMin = local.minVal, gMax = local.maxVal;
        int gBad = local.bad;
        MPI_Allreduce(&local.minVal, &gMin, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(&local.maxVal, &gMax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&local.bad, &gBad, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        if (world == 1 && nzLocal == 0) { gMin = local.minVal; gMax = local.maxVal; }

        if (isRoot) {
            LocalScan global{gMin, gMax, gBad};
            bool valid = reportValidation(global);
            if (valid) {
                printf("Validation: PASSED\n");
                exitCode = 0;
            } else {
                printf("Validation: FAILED\n");
                exitCode = 1;
            }
        }
        // All ranks must agree on the exit path; propagate via broadcast
        // (root holds the verdict computed from the reduced scan).
        MPI_Bcast(&exitCode, 1, MPI_INT, 0, MPI_COMM_WORLD);
    }

    for (int b = 0; b < 2; ++b) CUDA_CHECK(cudaFree(buf[b]));
    CUDA_CHECK(cudaFreeHost(sendBot));
    CUDA_CHECK(cudaFreeHost(sendTop));
    CUDA_CHECK(cudaFreeHost(recvBot));
    CUDA_CHECK(cudaFreeHost(recvTop));
    CUDA_CHECK(cudaStreamDestroy(computeStream));
    CUDA_CHECK(cudaStreamDestroy(copyStream));
    CUDA_CHECK(cudaEventDestroy(evComputeDone));
    CUDA_CHECK(cudaEventDestroy(evHaloReady));

    MPI_Finalize();
    return exitCode;
}
