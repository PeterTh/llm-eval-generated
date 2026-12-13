// Hybrid MPI + OpenMP + CUDA 3D stencil benchmark.
//
// Decomposition / parallelism strategy:
//  * MPI: 1-D slab decomposition along Z (the slowest-varying index), so
//         each rank owns a set of whole XY planes and halo exchange is a
//         contiguous plane copy.  One rank per GPU is assumed on the
//         accelerator nodes (device = rank % device_count).
//  * CUDA: the 7-point stencil runs entirely on the GPU.  Each slab is
//         stored with one ghost plane on either side in Z.  The slab
//         interior (planes that do not touch a ghost plane) is launched
//         on the compute stream first, while the two halo planes are
//         exchanged (device -> pinned host -> MPI_Sendrecv -> device)
//         on a second stream, so communication overlaps computation.
//         The two slab-edge planes, which need the ghost data, are
//         launched on the compute stream after an event dependency.
//  * OpenMP: host-side work (grid initialisation) is parallelised with
//         OpenMP threads.
//
// Semantics are identical to the sequential code: grid[idx] = idx % 19,
// interior cells are the average of centre + 6 neighbours divided by 7
// (summed in the same order, IEEE division -- no fast-math), and all
// boundary cells are copied from the input grid.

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

#define CUDA_CHECK(expr)                                                            \
    do {                                                                            \
        cudaError_t err_ = (expr);                                                  \
        if (err_ != cudaSuccess) {                                                  \
            fprintf(stderr, "CUDA error %s at %s:%d (rank %d): %s\n", #expr,       \
                    __FILE__, __LINE__, mpiRank_, cudaGetErrorString(err_));        \
            MPI_Abort(MPI_COMM_WORLD, 1);                                           \
        }                                                                           \
    } while (0)

// Rank is needed by CUDA_CHECK before main's locals exist; set in main.
static int mpiRank_ = 0;

// ---------------------------------------------------------------------------
// CUDA kernels
// ---------------------------------------------------------------------------

// Interior planes only: local planes [zFirst, zLastExclusive) (0-based
// within the slab, excluding ghost planes).  These planes never read a
// ghost plane, so this kernel can run concurrently with halo exchange.
__global__ void stencilInteriorKernel(const Real* __restrict__ in,
                                      Real* __restrict__ out,
                                      const int nx, const int ny,
                                      const int zFirst) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= nx || y >= ny) return;

    const int localPlane = zFirst + (int)blockIdx.z;
    const size_t planeStride = (size_t)nx * (size_t)ny;
    // +1 skips the bottom ghost plane in the padded layout.
    const size_t idx = (size_t)(localPlane + 1) * planeStride +
                       (size_t)y * (size_t)nx + (size_t)x;

    // XY boundary cells are copied (sequential semantics); only cells
    // strictly inside the plane are averaged.
    if (x == 0 || x == nx - 1 || y == 0 || y == ny - 1) {
        out[idx] = in[idx];
        return;
    }
    const Real center = in[idx];
    const Real left   = in[idx - 1];
    const Real right  = in[idx + 1];
    const Real front  = in[idx - (size_t)nx];
    const Real back   = in[idx + (size_t)nx];
    const Real bottom = in[idx - planeStride];
    const Real top    = in[idx + planeStride];

    out[idx] = (center + left + right + front + back + bottom + top) / 7.0;
}

// One slab-edge plane (local plane 0 or lz-1).  For a global boundary
// plane (gz == 0 or gz == nz-1) every cell is copied; otherwise interior
// cells are averaged (this reads the freshly exchanged ghost plane) and
// XY-edge cells are copied -- exactly the sequential semantics.
__global__ void stencilEdgePlaneKernel(const Real* __restrict__ in,
                                       Real* __restrict__ out,
                                       const int nx, const int ny,
                                       const int localPlane,
                                       const int globalBoundary) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= nx || y >= ny) return;

    const size_t planeStride = (size_t)nx * (size_t)ny;
    const size_t idx = (size_t)(localPlane + 1) * planeStride +
                       (size_t)y * (size_t)nx + (size_t)x;

    if (globalBoundary || x == 0 || x == nx - 1 || y == 0 || y == ny - 1) {
        out[idx] = in[idx];
        return;
    }
    const Real center = in[idx];
    const Real left   = in[idx - 1];
    const Real right  = in[idx + 1];
    const Real front  = in[idx - (size_t)nx];
    const Real back   = in[idx + (size_t)nx];
    const Real bottom = in[idx - planeStride];
    const Real top    = in[idx + planeStride];
    out[idx] = (center + left + right + front + back + bottom + top) / 7.0;
}

static void launchInterior(const Real* in, Real* out, int nx, int ny,
                           int zFirst, int zLastExclusive, cudaStream_t stream) {
    // Even for nx < 3 or ny < 3 this kernel is needed: every cell is then
    // an XY boundary cell and must be copied (handled inside the kernel).
    if (zLastExclusive <= zFirst || nx <= 0 || ny <= 0) return;
    const int blockX = 32, blockY = 8;
    const dim3 block(blockX, blockY);
    // gridDim.z is limited to 65535; chunk long plane ranges.
    int z = zFirst;
    while (z < zLastExclusive) {
        const int chunk = std::min(zLastExclusive - z, 60000);
        const dim3 grid((nx + blockX - 1) / blockX, (ny + blockY - 1) / blockY,
                        (unsigned)chunk);
        stencilInteriorKernel<<<grid, block, 0, stream>>>(in, out, nx, ny, z);
        z += chunk;
    }
}

static void launchEdgePlane(const Real* in, Real* out, int nx, int ny,
                            int localPlane, int globalBoundary,
                            cudaStream_t stream) {
    if (nx <= 0 || ny <= 0) return;
    const int blockX = 32, blockY = 8;
    const dim3 block(blockX, blockY);
    const dim3 grid((nx + blockX - 1) / blockX, (ny + blockY - 1) / blockY, 1);
    stencilEdgePlaneKernel<<<grid, block, 0, stream>>>(
        in, out, nx, ny, localPlane, globalBoundary);
}

// ---------------------------------------------------------------------------
// Host helpers (OpenMP-parallel initialisation / validation)
// ---------------------------------------------------------------------------

// Initialise this rank's slab.  Values depend only on the global linear
// index, exactly as in the sequential code.
static void initializeSlab(Real* slab, const size_t gzStart, const size_t lz,
                           const size_t nx, const size_t ny) {
#pragma omp parallel for schedule(static)
    for (long z = 0; z < (long)lz; ++z) {
        const size_t gz = gzStart + (size_t)z;
        for (size_t y = 0; y < ny; ++y) {
            for (size_t x = 0; x < nx; ++x) {
                const size_t idx = (gz * ny + y) * nx + x;
                slab[(size_t)z * nx * ny + y * nx + x] = (Real)(idx % 19) * 1.0;
            }
        }
    }
}

static bool validateResult(const std::vector<Real>& grid) {
    // Identical checks (and messages) to the sequential version, but with
    // OpenMP-parallel reductions.  min/max reductions are exact, and any
    // NaN/Inf is reported; NaN handling matches the sequential scan order
    // in that the aggregated flag is checked first.
    const size_t n = grid.size();
    if (n == 0) return true;
    const Real* data = grid.data();

    bool bad = false;
    Real minVal = data[0];
    Real maxVal = data[0];
#pragma omp parallel for reduction(| : bad) reduction(min : minVal) \
    reduction(max : maxVal) schedule(static)
    for (long i = 0; i < (long)n; ++i) {
        const Real val = data[i];
        if (std::isnan(val) || std::isinf(val)) bad = true;
        minVal = std::min(minVal, val);
        maxVal = std::max(maxVal, val);
    }
    if (bad) {
        printf("Validation failed: found NaN or Inf value\n");
        return false;
    }
    printf("Value range: [%.6f, %.6f]\n", minVal, maxVal);
    if (maxVal > 1e6 || minVal < -1e6) {
        printf("Validation failed: values out of expected range\n");
        return false;
    }
    return true;
}

static void printUsage(const char* progName) {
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

// Slab extents for a given rank under the Z decomposition.  Ranks beyond
// nz (only possible when mpiSize > nz) own an empty slab.
static void slabRange(int rank, int activeRanks, int nz, int& start, int& len) {
    const int base = nz / activeRanks;
    const int rem = nz % activeRanks;
    if (rank >= activeRanks) {
        start = nz;
        len = 0;
        return;
    }
    len = base + (rank < rem ? 1 : 0);
    start = rank * base + std::min(rank, rem);
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int mpiSize = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &mpiRank_);
    MPI_Comm_size(MPI_COMM_WORLD, &mpiSize);
    // Hybrid thread placement: if the launcher did not set
    // OMP_NUM_THREADS, share the node cores evenly between ranks
    // instead of letting every rank spawn a full-machine thread team.
    if (std::getenv("OMP_NUM_THREADS") == nullptr) {
        const int threads = std::max(1, omp_get_num_procs() / std::max(1, mpiSize));
        omp_set_num_threads(threads);
    }
    const int rank = mpiRank_;
    const bool isRoot = (rank == 0);

    // Parse command line arguments (identical on every rank).
    size_t nx = 128;
    size_t ny = 0;
    size_t nz = 0;
    int iterations = 10;
    bool validate = false;
    bool printResults = false;
    int exitCode = -1;  // -1: continue running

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
            exitCode = 0;
            break;
        } else {
            if (isRoot) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            exitCode = 1;
            break;
        }
    }
    if (exitCode >= 0) {
        MPI_Finalize();
        return exitCode;
    }

    if (ny == 0) ny = nx;
    if (nz == 0) nz = nx;
    if (nx == 0 || ny == 0 || nz == 0 || iterations < 0) {
        if (isRoot) printf("Invalid grid size or iteration count\n");
        MPI_Finalize();
        return 1;
    }

    // --- MPI decomposition along Z -------------------------------------
    const int activeRanks = std::min(mpiSize, (int)nz);
    int gzStart = 0, lz = 0;
    slabRange(rank, activeRanks, (int)nz, gzStart, lz);
    const int gzEnd = gzStart + lz;  // exclusive
    const size_t planeSize = nx * ny;
    const int prevRank = (rank > 0 && rank < activeRanks) ? rank - 1 : MPI_PROC_NULL;
    const int nextRank = (rank >= 0 && rank + 1 < activeRanks) ? rank + 1 : MPI_PROC_NULL;

    if (isRoot) {
        printf("3D Stencil Benchmark\n");
        printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
        printf("Iterations: %d\n", iterations);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("MPI ranks: %d\n", mpiSize);
    }

    // --- CUDA setup: one device per rank (round-robin) -----------------
    int deviceCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    if (deviceCount == 0) {
        fprintf(stderr, "No CUDA devices available (rank %d)\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    const int deviceId = rank % deviceCount;
    CUDA_CHECK(cudaSetDevice(deviceId));

    cudaStream_t computeStream, exchangeStream;
    cudaEvent_t exchangeDone, computeDone;
    CUDA_CHECK(cudaStreamCreateWithFlags(&computeStream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&exchangeStream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&exchangeDone, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&computeDone, cudaEventDisableTiming));

    // Padded device buffers: [ghost][local planes...][ghost].
    const size_t paddedPlanes = (size_t)lz + 2;
    const size_t paddedElems = paddedPlanes * planeSize;
    Real* devIn = nullptr;
    Real* devOut = nullptr;
    CUDA_CHECK(cudaMalloc(&devIn, paddedElems * sizeof(Real)));
    CUDA_CHECK(cudaMalloc(&devOut, paddedElems * sizeof(Real)));

    // Pinned host staging for halo planes.
    Real *sendBottom = nullptr, *sendTop = nullptr;
    Real *recvBottom = nullptr, *recvTop = nullptr;
    CUDA_CHECK(cudaMallocHost(&sendBottom, planeSize * sizeof(Real)));
    CUDA_CHECK(cudaMallocHost(&sendTop, planeSize * sizeof(Real)));
    CUDA_CHECK(cudaMallocHost(&recvBottom, planeSize * sizeof(Real)));
    CUDA_CHECK(cudaMallocHost(&recvTop, planeSize * sizeof(Real)));

    // Host slab buffer (also reused for the final result).
    std::vector<Real> hostSlab(planeSize * (size_t)std::max(lz, 1));

    if (isRoot) printf("Initializing grid...\n");
    if (lz > 0) {
        initializeSlab(hostSlab.data(), (size_t)gzStart, (size_t)lz, nx, ny);
        // Copy into the padded buffer, past the bottom ghost plane.
        CUDA_CHECK(cudaMemcpyAsync(devIn + planeSize, hostSlab.data(),
                                   planeSize * (size_t)lz * sizeof(Real),
                                   cudaMemcpyHostToDevice, computeStream));
        CUDA_CHECK(cudaStreamSynchronize(computeStream));
    }

    if (isRoot) printf("Running stencil computation...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    const double tStart = MPI_Wtime();

    const bool hasGhostBottom = (gzStart > 0);
    const bool hasGhostTop = (gzEnd < (int)nz);
    const int planeCountInt = (int)planeSize;  // MPI count is int

    for (int iter = 0; iter < iterations; ++iter) {
        if (lz == 0) continue;  // idle rank (mpiSize > nz): nothing to do

        // 1) Interior planes on the compute stream (no ghost data needed).
        //    Local planes 1 .. lz-2 inclusive.
        if (lz >= 3) {
            launchInterior(devIn, devOut, (int)nx, (int)ny, 1, lz - 1,
                           computeStream);
        }

        // 2) Halo exchange on the exchange stream + host.  Depends on the
        //    previous iteration's compute-stream output being ready.
        if (iter > 0) CUDA_CHECK(cudaStreamWaitEvent(exchangeStream, computeDone, 0));
        CUDA_CHECK(cudaMemcpyAsync(sendBottom, devIn + planeSize,
                                   planeSize * sizeof(Real),
                                   cudaMemcpyDeviceToHost, exchangeStream));
        CUDA_CHECK(cudaMemcpyAsync(sendTop, devIn + planeSize * (size_t)(lz),
                                   planeSize * sizeof(Real),
                                   cudaMemcpyDeviceToHost, exchangeStream));
        CUDA_CHECK(cudaStreamSynchronize(exchangeStream));

        // Exchange both halos concurrently: our lowest plane goes to the
        // previous rank (its top ghost) and our highest plane to the next
        // rank, with the matching receives posted at the same time.
        // MPI_PROC_NULL at the global ends makes unmatched sides no-ops.
        // Tag 0 carries bottom planes, tag 1 carries top planes.
        MPI_Request reqs[4];
        MPI_Isend(sendBottom, planeCountInt, MPI_DOUBLE, prevRank, 0,
                  MPI_COMM_WORLD, &reqs[0]);
        MPI_Irecv(recvTop, planeCountInt, MPI_DOUBLE, nextRank, 0,
                  MPI_COMM_WORLD, &reqs[1]);
        MPI_Isend(sendTop, planeCountInt, MPI_DOUBLE, nextRank, 1,
                  MPI_COMM_WORLD, &reqs[2]);
        MPI_Irecv(recvBottom, planeCountInt, MPI_DOUBLE, prevRank, 1,
                  MPI_COMM_WORLD, &reqs[3]);
        MPI_Waitall(4, reqs, MPI_STATUSES_IGNORE);

        if (hasGhostBottom) {
            CUDA_CHECK(cudaMemcpyAsync(devIn, recvBottom,
                                       planeSize * sizeof(Real),
                                       cudaMemcpyHostToDevice, exchangeStream));
        }
        if (hasGhostTop) {
            CUDA_CHECK(cudaMemcpyAsync(devIn + planeSize * (size_t)(lz + 1),
                                       recvTop, planeSize * sizeof(Real),
                                       cudaMemcpyHostToDevice, exchangeStream));
        }
        CUDA_CHECK(cudaEventRecord(exchangeDone, exchangeStream));

        // 3) Slab-edge planes on the compute stream, after the ghosts land.
        CUDA_CHECK(cudaStreamWaitEvent(computeStream, exchangeDone, 0));
        // A single-plane slab (lz == 1) is both edge planes at once, so
        // it is a global boundary plane if it touches either global end.
        launchEdgePlane(devIn, devOut, (int)nx, (int)ny, 0,
                        (gzStart == 0 || (lz == 1 && gzEnd == (int)nz)) ? 1 : 0,
                        computeStream);
        if (lz > 1) {
            launchEdgePlane(devIn, devOut, (int)nx, (int)ny, lz - 1,
                            (gzEnd == (int)nz) ? 1 : 0, computeStream);
        }
        CUDA_CHECK(cudaEventRecord(computeDone, computeStream));

        // Swap double buffers: devOut becomes the next input.  Its ghost
        // slots are stale but are refilled by the exchange above and are
        // never read by the interior kernel.
        std::swap(devIn, devOut);
    }

    if (lz > 0 && iterations > 0) {
        CUDA_CHECK(cudaStreamSynchronize(computeStream));
        CUDA_CHECK(cudaStreamSynchronize(exchangeStream));
    }
    MPI_Barrier(MPI_COMM_WORLD);
    const double tEnd = MPI_Wtime();
    const double localElapsed = std::max(tEnd - tStart, 1e-12);
    double elapsed = 0.0;
    MPI_Reduce(&localElapsed, &elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (isRoot) {
        const long ms = (long)(elapsed * 1000.0);
        printf("Computation time: %ld ms\n", ms);
        const double cellUpdates =
            (double)((nx > 2 ? nx - 2 : 0) * (ny > 2 ? ny - 2 : 0) *
                     (nz > 2 ? nz - 2 : 0)) *
            (double)iterations;
        const double mcups = cellUpdates / elapsed / 1e6;
        printf("Performance: %.3f MCellUpdates/s\n", mcups);
    }

    // --- Gather the final grid on the root for -r / -v ------------------
    int resultCode = 0;
    if (printResults || validate) {
        if (lz > 0) {
            CUDA_CHECK(cudaMemcpy(hostSlab.data(), devIn + planeSize,
                                  planeSize * (size_t)lz * sizeof(Real),
                                  cudaMemcpyDeviceToHost));
        }
        std::vector<Real> fullGrid;
        int* recvCounts = nullptr;
        int* displs = nullptr;
        Real* recvBuf = nullptr;
        if (isRoot) {
            fullGrid.resize(nx * ny * nz);
            recvCounts = new int[mpiSize]();
            displs = new int[mpiSize]();
            size_t offset = 0;
            for (int r = 0; r < mpiSize; ++r) {
                int s = 0, len = 0;
                slabRange(r, activeRanks, (int)nz, s, len);
                recvCounts[r] = (int)((size_t)len * planeSize);
                displs[r] = (int)offset;
                offset += (size_t)len * planeSize;
            }
            recvBuf = fullGrid.data();
        }
        const int sendCount = (int)((size_t)lz * planeSize);
        const Real* sendPtr = (lz > 0) ? hostSlab.data() : hostSlab.data();
        // MPI_Gatherv with a null receive buffer on non-roots.
        const Real* gatherSend = (lz > 0) ? sendPtr : nullptr;
        MPI_Gatherv(gatherSend, sendCount, MPI_DOUBLE, recvBuf, recvCounts,
                    displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        if (isRoot) {
            // iterations == 0: final grid is the initial grid (in devIn).
            if (printResults) {
                print_results(fullGrid, "Grid");
            }
            if (validate) {
                printf("Validating result...\n");
                const bool valid = validateResult(fullGrid);
                if (valid) {
                    printf("Validation: PASSED\n");
                } else {
                    printf("Validation: FAILED\n");
                    resultCode = 1;
                }
            }
        }
        delete[] recvCounts;
        delete[] displs;
    }

    if (devIn) CUDA_CHECK(cudaFree(devIn));
    if (devOut) CUDA_CHECK(cudaFree(devOut));
    CUDA_CHECK(cudaFreeHost(sendBottom));
    CUDA_CHECK(cudaFreeHost(sendTop));
    CUDA_CHECK(cudaFreeHost(recvBottom));
    CUDA_CHECK(cudaFreeHost(recvTop));
    CUDA_CHECK(cudaStreamDestroy(computeStream));
    CUDA_CHECK(cudaStreamDestroy(exchangeStream));
    CUDA_CHECK(cudaEventDestroy(exchangeDone));
    CUDA_CHECK(cudaEventDestroy(computeDone));

    MPI_Finalize();
    return resultCode;
}
