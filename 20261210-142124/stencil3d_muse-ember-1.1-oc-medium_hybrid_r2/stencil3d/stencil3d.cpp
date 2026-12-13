// Hybrid MPI + OpenMP + CUDA 3D 7-point stencil.
//
// Parallelization strategy (used unconditionally):
//   * MPI: 1-D slab decomposition along Z.  Each rank owns a contiguous
//     range of XY planes, so the only halo data are single planes
//     (contiguous in memory) exchanged with the neighbouring ranks.
//     One rank is placed per GPU (local rank modulo device count).
//   * CUDA: both ping-pong grids are device-resident.  The stencil
//     kernel runs entirely on the GPU; host<->device traffic occurs
//     only for the initial grid, the per-iteration halo planes staged
//     through pinned host memory (this MPI build has no CUDA-aware
//     support), and the final result.  Interior planes that do not
//     depend on halo data are computed while the halo exchange is
//     in flight; halo-dependent boundary planes are computed after.
//   * OpenMP: host-side parallel initialization and validation
//     reductions (the work that remains on the CPU), with the thread
//     count sized to the cores available per MPI rank on the node.
//
// Semantics match the serial code exactly: initial value
// (global_linear_index % 19), 7-point averaging stencil over interior
// points with the same summation order and division by 7, and
// boundary points retaining their initial values in both buffers
// (both buffers are initialized identically and boundaries are never
// written by the kernel, which is equivalent to the serial copy).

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

using Real = double;

static inline void cudaCheck(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(err));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

// ---------------------------------------------------------------------------
// CUDA stencil kernel: computes centres in buffer planes [planeBegin,
// planeEnd).  Buffer layout includes one halo plane at each end, so owned
// planes are 1..nzLocal.  Only global-interior x/y points are written;
// boundary points keep their initialized values in both ping-pong buffers.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
stencilKernel(const double* __restrict__ in, double* __restrict__ out,
              int nx, int ny, int planeStride, int planeBegin) {
    const int x = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x + 1;
    const int y = (int)blockIdx.y * (int)blockDim.y + (int)threadIdx.y + 1;
    if (x >= nx - 1 || y >= ny - 1) return;

    const int plane = planeBegin + (int)blockIdx.z;
    const size_t base = (size_t)plane * (size_t)planeStride + (size_t)y * (size_t)nx + (size_t)x;

    const double center = __ldg(in + base);
    const double left   = __ldg(in + base - 1);
    const double right  = __ldg(in + base + 1);
    const double front  = __ldg(in + base - nx);
    const double back   = __ldg(in + base + nx);
    const double bottom = __ldg(in + base - planeStride);
    const double top    = __ldg(in + base + planeStride);

    out[base] = (center + left + right + front + back + bottom + top) / 7.0;
}

static void launchPlanes(const double* in, double* out, int nx, int ny,
                         int planeBegin, int planeEnd, cudaStream_t stream) {
    const int planes = planeEnd - planeBegin;
    if (planes <= 0 || nx < 3 || ny < 3) return;
    dim3 block(32, 8, 1);
    dim3 grid((unsigned)((nx - 2 + (int)block.x - 1) / (int)block.x),
              (unsigned)((ny - 2 + (int)block.y - 1) / (int)block.y),
              (unsigned)planes);
    stencilKernel<<<grid, block, 0, stream>>>(in, out, nx, ny, nx * ny, planeBegin);
}

// Serial-equivalent distribution of global z planes over ranks.
static void zRange(int rank, int nranks, int nz, int& zStart, int& nzLocal) {
    const int base = nz / nranks;
    const int rem = nz % nranks;
    nzLocal = base + (rank < rem ? 1 : 0);
    zStart = rank * base + std::min(rank, rem);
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

int main(int argc, char** argv) {
    // MPI_THREAD_FUNNELED: only the main thread calls MPI/CUDA; OpenMP
    // threads never touch MPI or CUDA.
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int rank = 0, nranks = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);
    const bool isRoot = (rank == 0);

    size_t nx = 128;
    size_t ny = 0;
    size_t nz = 0;
    int iterations = 10;
    bool validate = false;
    bool printResults = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-x") == 0 && i + 1 < argc) {
            nx = (size_t)atoi(argv[++i]);
        } else if (strcmp(argv[i], "-y") == 0 && i + 1 < argc) {
            ny = (size_t)atoi(argv[++i]);
        } else if (strcmp(argv[i], "-z") == 0 && i + 1 < argc) {
            nz = (size_t)atoi(argv[++i]);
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

    const int inx = (int)nx, iny = (int)ny, inz = (int)nz;

    // ---- OpenMP thread sizing: share node cores among local MPI ranks
    //      (unless the user explicitly set OMP_NUM_THREADS). -------------
    int localRanks = 1, localRank = 0;
    {
        MPI_Comm sharedComm;
        MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &sharedComm);
        MPI_Comm_size(sharedComm, &localRanks);
        MPI_Comm_rank(sharedComm, &localRank);
        MPI_Comm_free(&sharedComm);
    }
    if (std::getenv("OMP_NUM_THREADS") == nullptr) {
        int threads = omp_get_num_procs() / std::max(1, localRanks);
        omp_set_num_threads(std::max(1, threads));
    }

    // ---- One MPI rank per GPU -------------------------------------------
    int deviceCount = 0;
    cudaCheck(cudaGetDeviceCount(&deviceCount), "cudaGetDeviceCount");
    if (deviceCount <= 0) {
        fprintf(stderr, "No CUDA devices available\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    const int device = localRank % deviceCount;
    cudaCheck(cudaSetDevice(device), "cudaSetDevice");

    if (isRoot) {
        printf("3D Stencil Benchmark\n");
        printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
        printf("Iterations: %d\n", iterations);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("MPI ranks: %d, OpenMP threads/rank: %d, CUDA devices: %d\n",
               nranks, omp_get_max_threads(), deviceCount);
    }

    // ---- This rank's slab ------------------------------------------------
    int zStart = 0, nzLocal = 0;
    zRange(rank, nranks, inz, zStart, nzLocal);
    const bool hasOwned = nzLocal > 0;
    // Neighbouring ranks that actually own planes (skip empty ranks).
    int prevOwner = -1, nextOwner = -1;
    for (int r = rank - 1; r >= 0; --r) {
        int s, n; zRange(r, nranks, inz, s, n);
        if (n > 0) { prevOwner = r; break; }
    }
    for (int r = rank + 1; r < nranks; ++r) {
        int s, n; zRange(r, nranks, inz, s, n);
        if (n > 0) { nextOwner = r; break; }
    }
    const bool hasPrev = hasOwned && prevOwner >= 0;
    const bool hasNext = hasOwned && nextOwner >= 0;

    const size_t planeElems = (size_t)inx * (size_t)iny;
    const size_t planeBytes = planeElems * sizeof(Real);
    const int bufPlanes = nzLocal + 2;  // + bottom/top halo planes

    // ---- Initialize owned slab on host (OpenMP), identical in both buffers
    std::vector<Real> initLocal(hasOwned ? (size_t)nzLocal * planeElems : 0);
    if (hasOwned) {
#pragma omp parallel for collapse(2) schedule(static)
        for (int lz = 0; lz < nzLocal; ++lz) {
            for (int y = 0; y < iny; ++y) {
                const size_t gz = (size_t)(zStart + lz);
                const size_t rowBase = gz * planeElems + (size_t)y * (size_t)inx;
                Real* row = &initLocal[(size_t)lz * planeElems + (size_t)y * (size_t)inx];
                for (int x = 0; x < inx; ++x) {
                    const size_t idx = rowBase + (size_t)x;
                    row[x] = (Real)(idx % 19) * 1.0;
                }
            }
        }
    }

    // ---- Device buffers, streams, pinned halo staging buffers -----------
    double* dev[2] = {nullptr, nullptr};
    for (int b = 0; b < 2; ++b) {
        cudaCheck(cudaMalloc(&dev[b], (size_t)bufPlanes * planeBytes), "cudaMalloc");
        cudaCheck(cudaMemset(dev[b], 0, (size_t)bufPlanes * planeBytes), "cudaMemset");
    }
    if (hasOwned) {
        for (int b = 0; b < 2; ++b) {
            cudaCheck(cudaMemcpy(dev[b] + planeElems, initLocal.data(),
                                 planeBytes * (size_t)nzLocal, cudaMemcpyHostToDevice),
                      "cudaMemcpy init");
        }
    }
    initLocal.clear();
    initLocal.shrink_to_fit();

    cudaStream_t computeStream = nullptr, copyStream = nullptr;
    cudaCheck(cudaStreamCreateWithFlags(&computeStream, cudaStreamNonBlocking), "stream create");
    cudaCheck(cudaStreamCreateWithFlags(&copyStream, cudaStreamNonBlocking), "stream create");
    // Stream-ordered events replace most host synchronizations in the
    // halo pipeline: the host only blocks on the send-staging copy
    // (before MPI can read the pinned buffers) and on MPI_Waitall.
    cudaEvent_t sendDone = nullptr, haloDone = nullptr, computeDone = nullptr;
    cudaCheck(cudaEventCreateWithFlags(&sendDone, cudaEventDisableTiming), "event create");
    cudaCheck(cudaEventCreateWithFlags(&haloDone, cudaEventDisableTiming), "event create");
    cudaCheck(cudaEventCreateWithFlags(&computeDone, cudaEventDisableTiming), "event create");

    double* sendBottom = nullptr; double* sendTop = nullptr;
    double* recvBottom = nullptr; double* recvTop = nullptr;
    cudaCheck(cudaMallocHost(&sendBottom, planeBytes), "pinned alloc");
    cudaCheck(cudaMallocHost(&sendTop, planeBytes), "pinned alloc");
    cudaCheck(cudaMallocHost(&recvBottom, planeBytes), "pinned alloc");
    cudaCheck(cudaMallocHost(&recvTop, planeBytes), "pinned alloc");
    cudaCheck(cudaDeviceSynchronize(), "init sync");

    // Centre-plane ranges (buffer plane indices, halos are 0 and nzLocal+1):
    // owned planes are 1..nzLocal; global-interior centres exclude the
    // global z boundaries.  "Interior" centres do not need halo data.
    const int firstOwnedPlane = 1;
    const int lastOwnedPlane = nzLocal;  // inclusive, valid when hasOwned
    auto gzOf = [&](int bufferPlane) { return zStart + (bufferPlane - 1); };
    const int interiorBegin = firstOwnedPlane + 1;
    const int interiorEnd = lastOwnedPlane;  // exclusive: planes interiorBegin..lastOwnedPlane-1
    // Boundary centres: first/last owned planes if globally interior.

    // ---- Timed iterations -------------------------------------------------
    const int tagFromLower = 201;  // lower neighbour's top plane -> my bottom halo
    const int tagFromUpper = 202;  // upper neighbour's bottom plane -> my top halo

    // Warm up (untimed): load the kernel module and initialize the copy
    // engine / pinned buffers so first-iteration lazy-init costs do not
    // pollute the measurement.  The warmup writes only interior points
    // of the second buffer, which iteration 0 overwrites in full, and
    // the (unused-before-iteration-0) bottom halo plane.
    if (hasOwned) {
        launchPlanes(dev[0], dev[1], inx, iny, interiorBegin, interiorEnd, computeStream);
        cudaCheck(cudaMemcpyAsync(sendBottom, dev[0], planeBytes,
                                  cudaMemcpyDeviceToHost, copyStream), "warmup D2H");
        cudaCheck(cudaMemcpyAsync(dev[0], sendBottom, planeBytes,
                                  cudaMemcpyHostToDevice, copyStream), "warmup H2D");
        cudaCheck(cudaDeviceSynchronize(), "warmup sync");
    }

    cudaCheck(cudaEventRecord(computeDone, computeStream), "initial computeDone");

    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    double* cur = dev[0];
    double* nxt = dev[1];

    for (int iter = 0; iter < iterations; ++iter) {
        if (hasOwned && (hasPrev || hasNext)) {
            // The staging copy on copyStream waits (in stream order) for
            // the previous iteration's kernels on computeStream, which
            // produced `cur`.
            cudaCheck(cudaStreamWaitEvent(copyStream, computeDone, 0), "wait prev compute");

            // Stage boundary planes in pinned host memory.
            if (hasPrev) {
                cudaCheck(cudaMemcpyAsync(sendBottom, cur + planeElems, planeBytes,
                                          cudaMemcpyDeviceToHost, copyStream), "D2H bottom");
            }
            if (hasNext) {
                cudaCheck(cudaMemcpyAsync(sendTop, cur + (size_t)lastOwnedPlane * planeElems,
                                          planeBytes, cudaMemcpyDeviceToHost, copyStream), "D2H top");
            }
            cudaCheck(cudaEventRecord(sendDone, copyStream), "record sendDone");

            // Overlap: enqueue the halo-independent interior planes now,
            // so they run on computeStream concurrently with the staging
            // copy above and with the MPI halo exchange below.
            launchPlanes(cur, nxt, inx, iny, interiorBegin, interiorEnd, computeStream);

            cudaCheck(cudaEventSynchronize(sendDone), "D2H sync");

            // Across the boundary with the lower neighbour: I send my
            // bottom plane and receive its top plane into my bottom
            // halo; mirror image for the upper neighbour.
            MPI_Request reqs[4];
            int nreq = 0;
            if (hasPrev) {
                MPI_Isend(sendBottom, (int)planeElems, MPI_DOUBLE, prevOwner, tagFromUpper,
                          MPI_COMM_WORLD, &reqs[nreq++]);
                MPI_Irecv(recvBottom, (int)planeElems, MPI_DOUBLE, prevOwner, tagFromLower,
                          MPI_COMM_WORLD, &reqs[nreq++]);
            }
            if (hasNext) {
                MPI_Isend(sendTop, (int)planeElems, MPI_DOUBLE, nextOwner, tagFromLower,
                          MPI_COMM_WORLD, &reqs[nreq++]);
                MPI_Irecv(recvTop, (int)planeElems, MPI_DOUBLE, nextOwner, tagFromUpper,
                          MPI_COMM_WORLD, &reqs[nreq++]);
            }

            MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE);

            // Install halos.
            if (hasPrev) {
                cudaCheck(cudaMemcpyAsync(cur, recvBottom, planeBytes,
                                          cudaMemcpyHostToDevice, copyStream), "H2D bottom halo");
            }
            if (hasNext) {
                cudaCheck(cudaMemcpyAsync(cur + (size_t)(nzLocal + 1) * planeElems, recvTop,
                                          planeBytes, cudaMemcpyHostToDevice, copyStream), "H2D top halo");
            }
            // Boundary kernels on computeStream wait (in stream order)
            // for the halo copies above via haloDone, no host sync.
            cudaCheck(cudaEventRecord(haloDone, copyStream), "record haloDone");
            cudaCheck(cudaStreamWaitEvent(computeStream, haloDone, 0), "wait halo");

            // Halo-dependent first/last owned planes.
            const int gzFirst = gzOf(firstOwnedPlane);
            const int gzLast = gzOf(lastOwnedPlane);
            if (gzFirst > 0 && gzFirst < inz - 1) {
                launchPlanes(cur, nxt, inx, iny, firstOwnedPlane, firstOwnedPlane + 1, computeStream);
            }
            if (lastOwnedPlane != firstOwnedPlane && gzLast > 0 && gzLast < inz - 1) {
                launchPlanes(cur, nxt, inx, iny, lastOwnedPlane, lastOwnedPlane + 1, computeStream);
            }
            cudaCheck(cudaEventRecord(computeDone, computeStream), "record computeDone");
        } else if (hasOwned) {
            // Single owner: no halos needed, compute all interior centres.
            const int beginP = (gzOf(firstOwnedPlane) == 0) ? firstOwnedPlane + 1 : firstOwnedPlane;
            int endP = lastOwnedPlane + 1;
            if (gzOf(lastOwnedPlane) == inz - 1) endP = lastOwnedPlane;
            launchPlanes(cur, nxt, inx, iny, beginP, endP, computeStream);
        }
        std::swap(cur, nxt);
    }

    cudaCheck(cudaDeviceSynchronize(), "final sync");
    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();
    // Microsecond resolution internally (the GPU can finish small grids
    // in under a millisecond); report milliseconds rounded up, >= 1 ms.
    auto durationUs = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    const long long localDurationUs = (long long)durationUs.count();
    long long maxDurationUs = 0;
    MPI_Reduce(&localDurationUs, &maxDurationUs, 1, MPI_LONG_LONG_INT, MPI_MAX, 0, MPI_COMM_WORLD);
    const long long msPrint = std::max(1LL, (maxDurationUs + 999) / 1000);
    const double elapsedSec = maxDurationUs / 1e6;

    if (isRoot) {
        printf("Computation time: %lld ms\n", msPrint);
        double cellUpdates = (double)std::max(0, inx - 2) * (double)std::max(0, iny - 2) *
                             (double)std::max(0, inz - 2) * (double)std::max(0, iterations);
        double mcups = (elapsedSec > 0.0) ? cellUpdates / elapsedSec / 1e6 : 0.0;
        printf("Performance: %.3f MCellUpdates/s\n", mcups);
    }

    // ---- Gather final local slab to host (OpenMP-friendly flat copy) -----
    std::vector<Real> finalLocal(hasOwned ? (size_t)nzLocal * planeElems : 0);
    if (hasOwned) {
        cudaCheck(cudaMemcpy(finalLocal.data(), cur + planeElems,
                             planeBytes * (size_t)nzLocal, cudaMemcpyDeviceToHost), "final D2H");
    }

    if (printResults) {
        std::vector<int> counts(nranks), displs(nranks);
        for (int r = 0; r < nranks; ++r) {
            int s, n; zRange(r, nranks, inz, s, n);
            counts[r] = (int)((size_t)n * planeElems);
            displs[r] = (r == 0) ? 0 : displs[r - 1] + counts[r - 1];
        }
        std::vector<Real> fullGrid(isRoot ? (size_t)inx * (size_t)iny * (size_t)inz : 0);
        MPI_Gatherv(finalLocal.data(), (int)finalLocal.size(), MPI_DOUBLE,
                    isRoot ? fullGrid.data() : nullptr, counts.data(), displs.data(),
                    MPI_DOUBLE, 0, MPI_COMM_WORLD);
        if (isRoot) {
            print_results(fullGrid, "Grid");
        }
    }

    int exitCode = 0;
    if (validate) {
        // OpenMP parallel reduction over the local slab, then MPI combine.
        // Empty ranks contribute neutral (+inf/-inf) min/max sentinels.
        long long localBad = 0;
        Real localMin = std::numeric_limits<Real>::infinity();
        Real localMax = -std::numeric_limits<Real>::infinity();
        if (hasOwned && !finalLocal.empty()) {
            localMin = finalLocal[0];
            localMax = finalLocal[0];
        }
#pragma omp parallel for reduction(+:localBad) reduction(min:localMin) reduction(max:localMax) schedule(static)
        for (long long i = 0; i < (long long)finalLocal.size(); ++i) {
            const Real v = finalLocal[(size_t)i];
            if (std::isnan(v) || std::isinf(v)) localBad += 1;
            if (v < localMin) localMin = v;
            if (v > localMax) localMax = v;
        }
        long long bad = 0;
        Real gMin = 0, gMax = 0;
        MPI_Allreduce(&localBad, &bad, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(&localMin, &gMin, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(&localMax, &gMax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

        // gMin/gMax/bad are identical on all ranks after the Allreduces.
        bool valid = true;
        if (bad > 0) {
            valid = false;
        } else if (gMax > 1e6 || gMin < -1e6) {
            valid = false;
        }
        if (isRoot) {
            printf("Validating result...\n");
            if (bad > 0) {
                printf("Validation failed: found NaN or Inf value\n");
            } else {
                printf("Value range: [%.6f, %.6f]\n", (double)gMin, (double)gMax);
                if (!valid) printf("Validation failed: values out of expected range\n");
            }
            printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
        }
        exitCode = valid ? 0 : 1;
    }

    cudaFreeHost(sendBottom); cudaFreeHost(sendTop);
    cudaFreeHost(recvBottom); cudaFreeHost(recvTop);
    for (int b = 0; b < 2; ++b) cudaFree(dev[b]);
    cudaEventDestroy(sendDone); cudaEventDestroy(haloDone); cudaEventDestroy(computeDone);
    cudaStreamDestroy(computeStream);
    cudaStreamDestroy(copyStream);
    MPI_Finalize();
    return exitCode;
}
