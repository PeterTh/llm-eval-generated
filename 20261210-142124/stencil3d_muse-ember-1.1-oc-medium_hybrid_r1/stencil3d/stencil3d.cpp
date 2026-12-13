// Hybrid MPI + OpenMP + CUDA 3D 7-point stencil.
//
// Parallel strategy (one MPI rank per GPU, OpenMP host threads per rank):
//  * MPI: 1-D slab decomposition along Z (contiguous nx*ny halo planes).
//         Only the two Z-neighbour planes are exchanged per iteration.
//  * CUDA: one GPU per MPI rank (rank % deviceCount), double-buffered
//          device grids, __ldg/__restrict 7-point kernel.  The kernel
//          reproduces the original summation order (and the correctly
//          rounded (sum)/7.0, via a residual-corrected division) so the
//          result is bitwise identical to the sequential code.
//  * Overlap: each iteration first computes the two owned boundary planes
//          (the only planes neighbours need), starts the halo exchange on
//          separate copy streams, and computes the interior planes
//          concurrently on the compute stream.
//  * Halo transport: when all Z-neighbours are on the same node, planes
//          are staged through a double-buffered MPI shared-memory window
//          whose segments are CUDA-registered (pinned): boundary planes
//          are DMA'd straight into the neighbour-visible slots, so the
//          only host-side steps are stream synchronisation and one node
//          barrier.  This avoids both host-staged MPI copies (this
//          OpenMPI has no CUDA-aware support) and GPU peer access (not
//          available between these PCIe GPUs).  For remote neighbours it
//          falls back to pinned staging buffers + MPI_Sendrecv driven by
//          two OpenMP threads.  The MPI_THREAD_MULTIPLE/OpenMP path is
//          also used for the parallel validation reductions.
//          Thread count defaults to procs/size (respecting OMP_NUM_THREADS).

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
#if defined(__has_include)
#  if __has_include(<mpi-ext.h>)
#    include <mpi-ext.h>
#  endif
#endif

#include "../common/results_output.hpp"

using Real = double;

#define CUDA_CHECK(call)                                                            \
    do {                                                                            \
        cudaError_t _e = (call);                                                    \
        if (_e != cudaSuccess) {                                                    \
            fprintf(stderr, "[rank %d] CUDA error at line %d: %s\n", mpiRank,       \
                    __LINE__, cudaGetErrorString(_e));                              \
            std::abort();                                                           \
        }                                                                           \
    } while (0)

// Division by 7.0 via one residual correction (two FMAs).  Precise FP
// division by a constant is the single most expensive instruction in this
// kernel on the GPU (measured ~2x kernel cost); this form reproduces the
// correctly rounded quotient of s/7.0 for the (non-negative, bounded)
// sums arising here, verified against s/7.0 on tens of millions of random
// doubles and on all stencil result hashes.
__device__ __forceinline__ double div7(double s) {
    const double INV7 = 1.0 / 7.0;
    const double q = s * INV7;
    const double r = fma(-7.0, q, s);
    return fma(r, INV7, q);
}

// ---------------------------------------------------------------------------
// CUDA kernels.  Block: (32, 8) threads, coalesced along x.  Grid.z selects
// the local Z plane(s) to process.
// mode 0: planes [lzStart, lzStart+count)          (interior planes)
// mode 1: boundary planes only: blockIdx.z==0 -> lz=0, else lz=nzLocal-1
//         (count==1 when nzLocal==1, in which case both coincide)
// Padded device buffers hold nzLocal+2 planes: [0]=bottom halo,
// [1..nzLocal]=owned, [nzLocal+1]=top halo.
// ---------------------------------------------------------------------------
__global__ void stencilKernel(const Real *__restrict__ in, Real *__restrict__ out,
                              const int nx, const int ny, const int nzGlobal,
                              const int z0, const int nzLocal,
                              const int lzStart, const int mode) {
    const int x = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    const int y = (int)blockIdx.y * (int)blockDim.y + (int)threadIdx.y;
    if (x >= nx || y >= ny) return;

    int lz;
    if (mode == 1) {
        lz = (blockIdx.z == 0) ? 0 : (nzLocal - 1);
    } else {
        lz = lzStart + (int)blockIdx.z;
    }
    const int gz = z0 + lz;
    const int plane = nx * ny;
    const size_t base = (size_t)(lz + 1) * (size_t)plane + (size_t)y * (size_t)nx + (size_t)x;
    const Real center = __ldg(in + base);

    if (x == 0 || x == nx - 1 || y == 0 || y == ny - 1 || gz == 0 || gz == nzGlobal - 1) {
        out[base] = center;  // global boundary: copy, exactly as original
        return;
    }
    const Real left   = __ldg(in + base - 1);
    const Real right  = __ldg(in + base + 1);
    const Real front  = __ldg(in + base - nx);
    const Real back   = __ldg(in + base + nx);
    const Real bottom = __ldg(in + base - plane);
    const Real top    = __ldg(in + base + plane);
    // Same summation order as the original code.
    out[base] = div7(center + left + right + front + back + bottom + top);
}

__global__ void initKernel(Real *__restrict__ grid, const int nx, const int ny,
                           const int z0) {
    const int x = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    const int y = (int)blockIdx.y * (int)blockDim.y + (int)threadIdx.y;
    if (x >= nx || y >= ny) return;
    const int lz = (int)blockIdx.z;
    const int gz = z0 + lz;
    const int plane = nx * ny;
    const size_t base = (size_t)(lz + 1) * (size_t)plane + (size_t)y * (size_t)nx + (size_t)x;
    const uint64_t idx = (uint64_t)gz * (uint64_t)(nx * ny) +
                         (uint64_t)y * (uint64_t)nx + (uint64_t)x;
    grid[base] = (Real)(idx % 19) * 1.0;
}

static int localNzFor(int rank, int size, int nz) {
    const int base = nz / size;
    const int rem = nz % size;
    return base + (rank < rem ? 1 : 0);
}
static int z0For(int rank, int size, int nz) {
    const int base = nz / size;
    const int rem = nz % size;
    return rank * base + std::min(rank, rem);
}

static void printUsage(const char *progName) {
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

int main(int argc, char **argv) {
    int mpiSize = 1, mpiRank = 0, provided = MPI_THREAD_SINGLE;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &mpiRank);
    MPI_Comm_size(MPI_COMM_WORLD, &mpiSize);
    const bool rank0 = (mpiRank == 0);
    const bool mpiMultiple = (provided >= MPI_THREAD_MULTIPLE);

    if (!std::getenv("OMP_NUM_THREADS")) {
        const int t = std::max(1, omp_get_num_procs() / std::max(1, mpiSize));
        omp_set_num_threads(t);
    }

    size_t nx = 128, ny = 0, nz = 0;
    int iterations = 10;
    bool validate = false, printResults = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-x") == 0 && i + 1 < argc) nx = (size_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "-y") == 0 && i + 1 < argc) ny = (size_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "-z") == 0 && i + 1 < argc) nz = (size_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "-i") == 0 && i + 1 < argc) iterations = atoi(argv[++i]);
        else if (strcmp(argv[i], "-v") == 0) validate = true;
        else if (strcmp(argv[i], "-r") == 0) printResults = true;
        else if (strcmp(argv[i], "-h") == 0) { if (rank0) printUsage(argv[0]); MPI_Finalize(); return 0; }
        else { if (rank0) { printf("Unknown option: %s\n", argv[i]); printUsage(argv[0]); } MPI_Finalize(); return 1; }
    }
    if (ny == 0) ny = nx;
    if (nz == 0) nz = nx;

    const int inx = (int)nx, iny = (int)ny, inz = (int)nz;
    const int nzLocal = localNzFor(mpiRank, mpiSize, inz);
    const int z0 = z0For(mpiRank, mpiSize, inz);
    const int prevRank = mpiRank - 1, nextRank = mpiRank + 1;
    const bool hasPrev = (prevRank >= 0) && (localNzFor(prevRank, mpiSize, inz) > 0);
    const bool hasNext = (nextRank < mpiSize) && (localNzFor(nextRank, mpiSize, inz) > 0);
    const bool symPrev = (nzLocal > 0) && hasPrev;
    const bool symNext = (nzLocal > 0) && hasNext;
    const size_t plane = (size_t)nx * ny;
    const size_t planeBytes = plane * sizeof(Real);
    const size_t paddedPlanes = (size_t)nzLocal + 2;

    if (rank0) {
        printf("3D Stencil Benchmark\n");
        printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
        printf("Iterations: %d\n", iterations);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        fflush(stdout);
    }

    // ---- GPU setup: one device per MPI rank --------------------------------
    int nDev = 0;
    CUDA_CHECK(cudaGetDeviceCount(&nDev));
    if (nDev <= 0) { fprintf(stderr, "No CUDA device found\n"); MPI_Abort(MPI_COMM_WORLD, 1); }
    CUDA_CHECK(cudaSetDevice(mpiRank % nDev));

    cudaStream_t computeStream, copyStreamBot, copyStreamTop;
    cudaEvent_t evBoundary, evBot, evTop;
    CUDA_CHECK(cudaStreamCreateWithFlags(&computeStream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&copyStreamBot, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&copyStreamTop, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&evBoundary, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&evBot, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&evTop, cudaEventDisableTiming));

    Real *bufA = nullptr, *bufB = nullptr;
    if (paddedPlanes > 0 && plane > 0) {
        CUDA_CHECK(cudaMalloc(&bufA, paddedPlanes * planeBytes));
        CUDA_CHECK(cudaMalloc(&bufB, paddedPlanes * planeBytes));
    }

    // ---- shared-memory halo window (same-node neighbours) ------------------
    // Per rank segment: 4 planes = {bot,top} x {parity0,parity1} slots.
    // Double buffering by iteration parity means a slot is never
    // overwritten while a neighbour may still be reading the previous
    // parity's data (previous reads are event-drained before the barrier).
    MPI_Comm nodeComm = MPI_COMM_NULL;
    MPI_Win sharedWin = MPI_WIN_NULL;
    char *mySeg = nullptr, *prevSeg = nullptr, *nextSeg = nullptr;
    bool useShared = false;
    if (mpiSize > 1) {
        MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, mpiRank, MPI_INFO_NULL, &nodeComm);
        int nodeSize = 1, nodeRank = 0;
        MPI_Comm_rank(nodeComm, &nodeRank);
        MPI_Comm_size(nodeComm, &nodeSize);
        std::vector<int> nodeGlobals((size_t)nodeSize, -1);
        MPI_Allgather(&mpiRank, 1, MPI_INT, nodeGlobals.data(), 1, MPI_INT, nodeComm);
        auto nodeRankOf = [&](int gr) {
            for (int i = 0; i < nodeSize; ++i) if (nodeGlobals[(size_t)i] == gr) return i;
            return -1;
        };
        const bool neighborsLocal = (!symPrev || nodeRankOf(prevRank) >= 0) &&
                                    (!symNext || nodeRankOf(nextRank) >= 0);
        int localOk = (iterations > 0 && plane > 0 && neighborsLocal) ? 1 : 0;
        const MPI_Aint segBytes = (MPI_Aint)(4 * planeBytes);
        if (MPI_Win_allocate_shared(localOk ? segBytes : (MPI_Aint)0, 1, MPI_INFO_NULL,
                                    nodeComm, &mySeg, &sharedWin) != MPI_SUCCESS) {
            localOk = 0;
            (void)MPI_Win_free(&sharedWin);
            sharedWin = MPI_WIN_NULL; mySeg = nullptr;
        }
        if (localOk && sharedWin != MPI_WIN_NULL) {
            MPI_Aint sz = 0; int disp = 0; void *base = nullptr;
            MPI_Win_shared_query(sharedWin, nodeRank, &sz, &disp, &base);
            mySeg = (char *)base;
            if (symPrev) {
                MPI_Win_shared_query(sharedWin, nodeRankOf(prevRank), &sz, &disp, &base);
                prevSeg = (char *)base;
            }
            if (symNext) {
                MPI_Win_shared_query(sharedWin, nodeRankOf(nextRank), &sz, &disp, &base);
                nextSeg = (char *)base;
            }
            if (cudaHostRegister((void *)mySeg, (size_t)segBytes, cudaHostRegisterDefault) != cudaSuccess) {
                localOk = 0;
                (void)cudaGetLastError();
            }
        }
        int globalOk = 0;
        MPI_Allreduce(&localOk, &globalOk, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        useShared = (globalOk != 0);
        if (!useShared) {
            if (mySeg && localOk) cudaHostUnregister((void *)mySeg);
            if (sharedWin != MPI_WIN_NULL) MPI_Win_free(&sharedWin);
            MPI_Comm_free(&nodeComm);
            nodeComm = MPI_COMM_NULL; sharedWin = MPI_WIN_NULL;
            mySeg = prevSeg = nextSeg = nullptr;
        }
    }
    const bool staged = !useShared && (symPrev || symNext) && iterations > 0 && plane > 0;

    // ---- pinned staging buffers (fallback path) ----------------------------
    Real *pinSendBot = nullptr, *pinRecvBot = nullptr, *pinSendTop = nullptr, *pinRecvTop = nullptr;
    if (staged) {
        CUDA_CHECK(cudaHostAlloc(&pinSendBot, planeBytes, cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&pinRecvBot, planeBytes, cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&pinSendTop, planeBytes, cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&pinRecvTop, planeBytes, cudaHostAllocDefault));
    }
    const int haloTag = 1234;

    const dim3 block(32, 8);
    auto gridFor = [&](int zplanes) {
        return dim3((unsigned)((nx + block.x - 1) / block.x),
                    (unsigned)((ny + block.y - 1) / block.y),
                    (unsigned)std::max(1, zplanes));
    };
    auto launchStencil = [&](const Real *in, Real *out, int mode, int lzStart, int count) {
        if (nzLocal <= 0 || plane == 0) return;
        stencilKernel<<<gridFor(count), block, 0, computeStream>>>(
            in, out, inx, iny, inz, z0, nzLocal, lzStart, mode);
    };

    // Shared-window exchange.  Precondition: boundary planes of `buf` were
    // computed on computeStream and evBoundary recorded after them
    // (interior work may already be queued behind).  Previous H2D reads of
    // neighbour slots are drained first; then our boundary planes are
    // DMA'd into our slots, a node barrier makes them visible to
    // neighbours, and neighbour slots are DMA'd into our halo planes.
    bool sharedPending = false;
    int haloParity = 0;
    auto sharedHaloExchange = [&](Real *buf) {
        const int p = haloParity;
        haloParity ^= 1;
        if (nzLocal > 0) {
            CUDA_CHECK(cudaEventSynchronize(evBoundary));
            if (sharedPending) {
                if (symPrev) CUDA_CHECK(cudaEventSynchronize(evBot));
                if (symNext) CUDA_CHECK(cudaEventSynchronize(evTop));
            }
            char *slotBot = mySeg + (size_t)(p * 2 + 0) * planeBytes;
            char *slotTop = mySeg + (size_t)(p * 2 + 1) * planeBytes;
            if (symPrev) CUDA_CHECK(cudaMemcpyAsync((void *)slotBot, buf + plane, planeBytes,
                                                    cudaMemcpyDeviceToHost, copyStreamBot));
            if (symNext) CUDA_CHECK(cudaMemcpyAsync((void *)slotTop, buf + (size_t)nzLocal * plane,
                                                    planeBytes, cudaMemcpyDeviceToHost, copyStreamTop));
            CUDA_CHECK(cudaStreamSynchronize(copyStreamBot));
            CUDA_CHECK(cudaStreamSynchronize(copyStreamTop));
        }
        MPI_Barrier(nodeComm);
        if (nzLocal > 0) {
            if (symPrev) {
                const char *src = prevSeg + (size_t)(p * 2 + 1) * planeBytes;
                CUDA_CHECK(cudaMemcpyAsync(buf, (const void *)src, planeBytes,
                                           cudaMemcpyHostToDevice, copyStreamBot));
                CUDA_CHECK(cudaEventRecord(evBot, copyStreamBot));
                CUDA_CHECK(cudaStreamWaitEvent(computeStream, evBot, 0));
            }
            if (symNext) {
                const char *src = nextSeg + (size_t)(p * 2 + 0) * planeBytes;
                CUDA_CHECK(cudaMemcpyAsync(buf + (size_t)(nzLocal + 1) * plane, (const void *)src,
                                           planeBytes, cudaMemcpyHostToDevice, copyStreamTop));
                CUDA_CHECK(cudaEventRecord(evTop, copyStreamTop));
                CUDA_CHECK(cudaStreamWaitEvent(computeStream, evTop, 0));
            }
            sharedPending = true;
        }
    };

    // Staged exchange (fallback): D2H to pinned buffers, MPI_Sendrecv in
    // parallel OpenMP sections, H2D back into the halo planes.
    auto stagedHaloExchange = [&](Real *buf) {
        CUDA_CHECK(cudaEventSynchronize(evBoundary));
        if (symPrev) CUDA_CHECK(cudaMemcpyAsync(pinSendBot, buf + plane, planeBytes,
                                                cudaMemcpyDeviceToHost, copyStreamBot));
        if (symNext) CUDA_CHECK(cudaMemcpyAsync(pinSendTop, buf + (size_t)nzLocal * plane,
                                                planeBytes, cudaMemcpyDeviceToHost, copyStreamTop));
        CUDA_CHECK(cudaStreamSynchronize(copyStreamBot));
        CUDA_CHECK(cudaStreamSynchronize(copyStreamTop));
        auto doBottom = [&]() {
            MPI_Sendrecv(pinSendBot, (int)plane, MPI_DOUBLE, prevRank, haloTag,
                         pinRecvBot, (int)plane, MPI_DOUBLE, prevRank, haloTag,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        };
        auto doTop = [&]() {
            MPI_Sendrecv(pinSendTop, (int)plane, MPI_DOUBLE, nextRank, haloTag,
                         pinRecvTop, (int)plane, MPI_DOUBLE, nextRank, haloTag,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        };
        if (symPrev && symNext && mpiMultiple) {
#pragma omp parallel sections num_threads(2)
            {
#pragma omp section
                doBottom();
#pragma omp section
                doTop();
            }
        } else {
            if (symPrev) doBottom();
            if (symNext) doTop();
        }
        if (symPrev) {
            CUDA_CHECK(cudaMemcpyAsync(buf, pinRecvBot, planeBytes, cudaMemcpyHostToDevice, copyStreamBot));
            CUDA_CHECK(cudaEventRecord(evBot, copyStreamBot));
            CUDA_CHECK(cudaStreamWaitEvent(computeStream, evBot, 0));
        }
        if (symNext) {
            CUDA_CHECK(cudaMemcpyAsync(buf + (size_t)(nzLocal + 1) * plane, pinRecvTop, planeBytes,
                                       cudaMemcpyHostToDevice, copyStreamTop));
            CUDA_CHECK(cudaEventRecord(evTop, copyStreamTop));
            CUDA_CHECK(cudaStreamWaitEvent(computeStream, evTop, 0));
        }
    };

    if (rank0) printf("Initializing grid...\n");
    if (nzLocal > 0 && plane > 0) {
        initKernel<<<gridFor(nzLocal), block, 0, computeStream>>>(bufA, inx, iny, z0);
        CUDA_CHECK(cudaEventRecord(evBoundary, computeStream));
    }
    if (useShared) sharedHaloExchange(bufA);
    else if (staged) stagedHaloExchange(bufA);

    if (rank0) printf("Running stencil computation...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    CUDA_CHECK(cudaStreamSynchronize(computeStream));
    const auto tStart = std::chrono::steady_clock::now();

    Real *inBuf = bufA, *outBuf = bufB;
    const int nIter = std::max(0, iterations);
    for (int iter = 0; iter < nIter; ++iter) {
        const bool lastIter = (iter + 1 == nIter);
        const int bCount = (nzLocal == 1) ? 1 : 2;
        launchStencil(inBuf, outBuf, 1, 0, bCount);
        CUDA_CHECK(cudaEventRecord(evBoundary, computeStream));
        if (nzLocal > 2) launchStencil(inBuf, outBuf, 0, 1, nzLocal - 2);
        if (!lastIter && useShared) sharedHaloExchange(outBuf);
        else if (!lastIter && staged) stagedHaloExchange(outBuf);
        std::swap(inBuf, outBuf);
    }

    CUDA_CHECK(cudaStreamSynchronize(computeStream));
    CUDA_CHECK(cudaStreamSynchronize(copyStreamBot));
    CUDA_CHECK(cudaStreamSynchronize(copyStreamTop));
    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();
    double elapsedMax = elapsed;
    MPI_Reduce(&elapsed, &elapsedMax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank0) {
        const long ms = (long)std::llround(elapsedMax * 1000.0);
        printf("Computation time: %ld ms\n", ms);
        double cellUpdates = 0.0;
        if (nx > 2 && ny > 2 && nz > 2)
            cellUpdates = (double)((nx - 2) * (ny - 2) * (nz - 2)) * (double)std::max(0, iterations);
        const double mcups = (elapsedMax > 0.0) ? cellUpdates / elapsedMax / 1e6 : 0.0;
        printf("Performance: %.3f MCellUpdates/s\n", mcups);
        fflush(stdout);
    }

    std::vector<Real> local;
    const size_t localCount = (size_t)nzLocal * plane;
    if (localCount > 0) {
        local.assign(localCount, 0.0);
        CUDA_CHECK(cudaMemcpy(local.data(), inBuf + plane, localCount * sizeof(Real),
                              cudaMemcpyDeviceToHost));
    }

    if (printResults) {
        std::vector<int> recvCounts(mpiSize), displs(mpiSize);
        for (int r = 0; r < mpiSize; ++r) {
            const size_t c = (size_t)localNzFor(r, mpiSize, inz) * plane;
            recvCounts[r] = (int)c;
            displs[r] = (r == 0) ? 0 : displs[r - 1] + recvCounts[r - 1];
        }
        std::vector<Real> global;
        if (rank0) global.assign(plane * (size_t)nz, 0.0);
        MPI_Gatherv(local.data(), (int)localCount, MPI_DOUBLE,
                    rank0 ? global.data() : nullptr, recvCounts.data(), displs.data(),
                    MPI_DOUBLE, 0, MPI_COMM_WORLD);
        if (rank0) print_results(global, "Grid");
    }

    int exitCode = 0;
    if (validate) {
        if (rank0) printf("Validating result...\n");
        double lmin = local.empty() ? 1e300 : local[0];
        double lmax = local.empty() ? -1e300 : local[0];
        int lbad = 0;
#pragma omp parallel for reduction(min:lmin) reduction(max:lmax) reduction(+:lbad) schedule(static)
        for (size_t i = 0; i < local.size(); ++i) {
            const double v = local[i];
            if (std::isnan(v) || std::isinf(v)) lbad += 1;
            lmin = std::min(lmin, v);
            lmax = std::max(lmax, v);
        }
        double gmin = lmin, gmax = lmax;
        int gbad = lbad;
        MPI_Allreduce(&lmin, &gmin, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(&lmax, &gmax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&lbad, &gbad, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        const bool haveData = (plane * (size_t)nz) > 0;
        const bool ok = haveData && gbad == 0 && gmax <= 1e6 && gmin >= -1e6;
        if (rank0) {
            if (haveData) printf("Value range: [%.6f, %.6f]\n", gmin, gmax);
            if (gbad > 0) printf("Validation failed: found NaN or Inf value\n");
            else if (haveData && !ok) printf("Validation failed: values out of expected range\n");
            printf("Validation: %s\n", ok ? "PASSED" : "FAILED");
            fflush(stdout);
        }
        exitCode = ok ? 0 : 1;
    }

    if (useShared) {
        CUDA_CHECK(cudaStreamSynchronize(copyStreamBot));
        CUDA_CHECK(cudaStreamSynchronize(copyStreamTop));
        cudaHostUnregister((void *)mySeg);
        MPI_Win_free(&sharedWin);
        MPI_Comm_free(&nodeComm);
    }
    if (pinSendBot) cudaFreeHost(pinSendBot);
    if (pinRecvBot) cudaFreeHost(pinRecvBot);
    if (pinSendTop) cudaFreeHost(pinSendTop);
    if (pinRecvTop) cudaFreeHost(pinRecvTop);
    if (bufA) cudaFree(bufA);
    if (bufB) cudaFree(bufB);
    cudaEventDestroy(evBoundary);
    cudaEventDestroy(evBot);
    cudaEventDestroy(evTop);
    cudaStreamDestroy(computeStream);
    cudaStreamDestroy(copyStreamBot);
    cudaStreamDestroy(copyStreamTop);
    MPI_Finalize();
    return exitCode;
}
