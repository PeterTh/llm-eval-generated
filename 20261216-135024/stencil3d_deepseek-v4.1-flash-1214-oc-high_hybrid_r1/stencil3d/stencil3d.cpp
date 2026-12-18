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

static constexpr int BLOCK_X = 32;
static constexpr int BLOCK_Y = 16;
static constexpr int SHX = BLOCK_X + 2;
static constexpr int SHY = BLOCK_Y + 2;
static constexpr int SH_PLANE = SHX * SHY;
static constexpr int MAX_GRID_Z = 65535;

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,   \
                    cudaGetErrorString(err__));                                \
            MPI_Abort(MPI_COMM_WORLD, 1);                                      \
        }                                                                      \
    } while (0)

#define MPI_CHECK(call)                                                        \
    do {                                                                       \
        int err__ = (call);                                                    \
        if (err__ != MPI_SUCCESS) {                                            \
            char msg__[MPI_MAX_ERROR_STRING];                                  \
            int len__ = 0;                                                     \
            MPI_Error_string(err__, msg__, &len__);                            \
            fprintf(stderr, "MPI error at %s:%d: %s\n", __FILE__, __LINE__,    \
                    msg__);                                                    \
            MPI_Abort(MPI_COMM_WORLD, 1);                                      \
        }                                                                      \
    } while (0)

__global__ void stencilKernel(const Real* __restrict__ input,
                              Real* __restrict__ output,
                              const int nx, const int ny, const int nz,
                              const long long z0, const int nzLocal) {
    __shared__ Real tile[3][SHY][SHX];
    const size_t planeSize = static_cast<size_t>(nx) * static_cast<size_t>(ny);
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int nthreads = blockDim.x * blockDim.y;

    for (int lz = 1 + static_cast<int>(blockIdx.z); lz <= nzLocal; lz += static_cast<int>(gridDim.z)) {
        const int gz = static_cast<int>(z0) + lz - 1;
        const int gx = static_cast<int>(blockIdx.x) * BLOCK_X + static_cast<int>(threadIdx.x);
        const int gy = static_cast<int>(blockIdx.y) * BLOCK_Y + static_cast<int>(threadIdx.y);

        if (gz == 0 || gz == nz - 1) {
            if (gx < nx && gy < ny) {
                const size_t idx = static_cast<size_t>(lz) * planeSize +
                                   static_cast<size_t>(gy) * nx + gx;
                output[idx] = input[idx];
            }
            continue;
        }

        const int xbase = static_cast<int>(blockIdx.x) * BLOCK_X;
        const int ybase = static_cast<int>(blockIdx.y) * BLOCK_Y;
        for (int i = tid; i < 3 * SH_PLANE; i += nthreads) {
            const int p = i / SH_PLANE;
            const int rem = i - p * SH_PLANE;
            const int sy = rem / SHX;
            const int sx = rem - sy * SHX;
            int sxg = xbase + sx - 1;
            int syg = ybase + sy - 1;
            sxg = sxg < 0 ? 0 : (sxg >= nx ? nx - 1 : sxg);
            syg = syg < 0 ? 0 : (syg >= ny ? ny - 1 : syg);
            const int pz = lz - 1 + p;
            tile[p][sy][sx] = input[static_cast<size_t>(pz) * planeSize +
                                    static_cast<size_t>(syg) * nx + sxg];
        }
        __syncthreads();

        if (gx < nx && gy < ny) {
            const size_t outIdx = static_cast<size_t>(lz) * planeSize +
                                  static_cast<size_t>(gy) * nx + gx;
            if (gx == 0 || gx == nx - 1 || gy == 0 || gy == ny - 1) {
                output[outIdx] = input[outIdx];
            } else {
                const int sx = static_cast<int>(threadIdx.x) + 1;
                const int sy = static_cast<int>(threadIdx.y) + 1;
                const Real center = tile[1][sy][sx];
                const Real left = tile[1][sy][sx - 1];
                const Real right = tile[1][sy][sx + 1];
                const Real front = tile[1][sy - 1][sx];
                const Real back = tile[1][sy + 1][sx];
                const Real bottom = tile[0][sy][sx];
                const Real top = tile[2][sy][sx];
                output[outIdx] = (center + left + right + front + back + bottom + top) / 7.0;
            }
        }
        __syncthreads();
    }
}

bool validateResult(const std::vector<Real>& grid, [[maybe_unused]] const size_t nx, [[maybe_unused]] const size_t ny, [[maybe_unused]] const size_t nz) {
    // Simple sanity checks

    // 1. No NaN or Inf values
    bool badValue = false;
    #pragma omp parallel for reduction(||:badValue) schedule(static)
    for (long long i = 0; i < static_cast<long long>(grid.size()); ++i) {
        const Real val = grid[static_cast<size_t>(i)];
        if (std::isnan(val) || std::isinf(val)) {
            badValue = true;
        }
    }
    if (badValue) {
        printf("Validation failed: found NaN or Inf value\n");
        return false;
    }

    // 2. Values should be reasonable (bounded)
    Real minVal = grid[0];
    Real maxVal = grid[0];
    #pragma omp parallel for reduction(min:minVal) reduction(max:maxVal) schedule(static)
    for (long long i = 0; i < static_cast<long long>(grid.size()); ++i) {
        const Real val = grid[static_cast<size_t>(i)];
        if (val < minVal) minVal = val;
        if (val > maxVal) maxVal = val;
    }

    printf("Value range: [%.6f, %.6f]\n", minVal, maxVal);

    // After averaging, values should be somewhat bounded
    if (maxVal > 1e6 || minVal < -1e6) {
        printf("Validation failed: values out of expected range\n");
        return false;
    }

    // 3. Boundary values should not change significantly
    // (they are copied, so they should be close to initial values)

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

int main(int argc, char** argv) {
    MPI_CHECK(MPI_Init(&argc, &argv));
    omp_set_dynamic(0);

    int rank = 0;
    int nprocs = 1;
    MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &nprocs));
    int ompThreads = omp_get_num_procs() / (nprocs > 0 ? nprocs : 1);
    if (ompThreads < 1) ompThreads = 1;
    if (ompThreads > 64) ompThreads = 64;
    omp_set_num_threads(ompThreads);

    size_t nx = 128;
    size_t ny = 0;  // Will be set to nx if not specified
    size_t nz = 0;  // Will be set to nx if not specified
    int iterations = 10;
    bool validate = false;
    bool printResults = false;

    // Parse command line arguments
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

    if (ny == 0) ny = nx;
    if (nz == 0) nz = nx;

    if (rank == 0) {
        printf("3D Stencil Benchmark\n");
        printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
        printf("Iterations: %d\n", iterations);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // Select a local GPU for this MPI rank (one MPI rank per accelerator where possible)
    int deviceCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    if (deviceCount <= 0) {
        fprintf(stderr, "No CUDA device available on rank %d\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    MPI_Comm nodeComm = MPI_COMM_WORLD;
    int localRank = rank;
    int nodeSize = 1;
    if (nprocs > 1) {
        MPI_CHECK(MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &nodeComm));
        MPI_CHECK(MPI_Comm_rank(nodeComm, &localRank));
        MPI_CHECK(MPI_Comm_size(nodeComm, &nodeSize));
    }
    const int deviceId = localRank % deviceCount;
    CUDA_CHECK(cudaSetDevice(deviceId));

    // Domain decomposition along Z: contiguous slabs, with one halo plane on each side.
    const size_t baseZ = nz / static_cast<size_t>(nprocs);
    const size_t remZ = nz % static_cast<size_t>(nprocs);
    const size_t nzLocal = baseZ + (static_cast<size_t>(rank) < remZ ? 1 : 0);
    const size_t z0 = static_cast<size_t>(rank) * baseZ + std::min(static_cast<size_t>(rank), remZ);
    const size_t z1 = z0 + nzLocal;
    const size_t planeSize = nx * ny;
    const size_t gridSize = planeSize * nz;
    const size_t localPlanes = nzLocal + 2;
    const size_t localElems = localPlanes * planeSize;
    const size_t planeBytes = planeSize * sizeof(Real);

    Real* d_in = nullptr;
    Real* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, localElems * sizeof(Real)));
    CUDA_CHECK(cudaMalloc(&d_out, localElems * sizeof(Real)));

    // Initialize the owned portion of the grid directly into the input device buffer.
    if (rank == 0) printf("Initializing grid...\n");
    if (nzLocal > 0) {
        std::vector<Real> hostLocal(nzLocal * planeSize);
        #pragma omp parallel for collapse(2) schedule(static)
        for (long long lz = 0; lz < static_cast<long long>(nzLocal); ++lz) {
            for (long long y = 0; y < static_cast<long long>(ny); ++y) {
                const size_t gz = z0 + static_cast<size_t>(lz);
                const size_t rowLocal = (static_cast<size_t>(lz) * ny + static_cast<size_t>(y)) * nx;
                const size_t rowGlobal = (gz * ny + static_cast<size_t>(y)) * nx;
                for (size_t x = 0; x < nx; ++x) {
                    hostLocal[rowLocal + x] = static_cast<Real>((rowGlobal + x) % 19);
                }
            }
        }
        CUDA_CHECK(cudaMemcpy(d_in + planeSize, hostLocal.data(),
                              nzLocal * planeSize * sizeof(Real),
                              cudaMemcpyHostToDevice));
    }

    const int lowerRank = (nzLocal > 0 && z0 > 0) ? rank - 1 : MPI_PROC_NULL;
    const int upperRank = (nzLocal > 0 && z1 < nz) ? rank + 1 : MPI_PROC_NULL;

    // Map neighboring MPI ranks to ranks within this node for shared-memory halo exchange.
    int lowerLocal = -1;
    int upperLocal = -1;
    if (nodeSize > 1) {
        std::vector<int> nodeGlobalRanks(nodeSize);
        MPI_CHECK(MPI_Allgather(&rank, 1, MPI_INT, nodeGlobalRanks.data(), 1, MPI_INT, nodeComm));
        if (lowerRank != MPI_PROC_NULL) {
            for (int i = 0; i < nodeSize; ++i) {
                if (nodeGlobalRanks[i] == lowerRank) { lowerLocal = i; break; }
            }
        }
        if (upperRank != MPI_PROC_NULL) {
            for (int i = 0; i < nodeSize; ++i) {
                if (nodeGlobalRanks[i] == upperRank) { upperLocal = i; break; }
            }
        }
    }

    void* sharedBase = nullptr;
    MPI_Win sharedWin = MPI_WIN_NULL;
    Real* lowerNeighborBase = nullptr;
    Real* upperNeighborBase = nullptr;
    if (nprocs > 1 && nodeSize > 1) {
        const MPI_Aint segBytes = static_cast<MPI_Aint>(4 * planeSize * sizeof(Real));
        MPI_CHECK(MPI_Win_allocate_shared(segBytes, static_cast<int>(sizeof(Real)),
                                          MPI_INFO_NULL, nodeComm, &sharedBase, &sharedWin));
        MPI_CHECK(MPI_Win_lock_all(MPI_MODE_NOCHECK, sharedWin));
        if (lowerLocal >= 0) {
            void* ptr = nullptr;
            MPI_Aint sz = 0;
            int disp = 0;
            MPI_CHECK(MPI_Win_shared_query(sharedWin, lowerLocal, &sz, &disp, &ptr));
            lowerNeighborBase = static_cast<Real*>(ptr);
        }
        if (upperLocal >= 0) {
            void* ptr = nullptr;
            MPI_Aint sz = 0;
            int disp = 0;
            MPI_CHECK(MPI_Win_shared_query(sharedWin, upperLocal, &sz, &disp, &ptr));
            upperNeighborBase = static_cast<Real*>(ptr);
        }
    }

    // Register the shared-memory halo window with CUDA so the GPU can DMA directly to and from it.
    bool regOwn = false;
    bool regLower = false;
    bool regUpper = false;
    bool sharedDirect = false;
    if (sharedWin != MPI_WIN_NULL) {
        const size_t segBytes = 4 * planeSize * sizeof(Real);
        bool allOk = (cudaHostRegister(sharedBase, segBytes, cudaHostRegisterDefault) == cudaSuccess);
        if (allOk) regOwn = true;
        if (allOk && lowerLocal >= 0) {
            if (cudaHostRegister(lowerNeighborBase, segBytes, cudaHostRegisterDefault) == cudaSuccess) {
                regLower = true;
            } else {
                allOk = false;
            }
        }
        if (allOk && upperLocal >= 0) {
            if (cudaHostRegister(upperNeighborBase, segBytes, cudaHostRegisterDefault) == cudaSuccess) {
                regUpper = true;
            } else {
                allOk = false;
            }
        }
        if (allOk) {
            sharedDirect = true;
        } else {
            if (regLower) { (void)cudaHostUnregister(lowerNeighborBase); regLower = false; }
            if (regUpper) { (void)cudaHostUnregister(upperNeighborBase); regUpper = false; }
            if (regOwn) { (void)cudaHostUnregister(sharedBase); regOwn = false; }
            (void)cudaGetLastError();
        }
    }

    Real* sendLast = nullptr;
    Real* sendFirst = nullptr;
    Real* recvLower = nullptr;
    Real* recvUpper = nullptr;
    if (nprocs > 1) {
        CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&sendLast), planeBytes));
        CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&sendFirst), planeBytes));
        CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&recvLower), planeBytes));
        CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&recvUpper), planeBytes));
    }

    // Run stencil iterations
    if (rank == 0) printf("Running stencil computation...\n");
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
    auto start = std::chrono::high_resolution_clock::now();

    const dim3 block(BLOCK_X, BLOCK_Y, 1);
    dim3 grid;
    if (nzLocal > 0) {
        grid = dim3(static_cast<unsigned>((nx + BLOCK_X - 1) / BLOCK_X),
                    static_cast<unsigned>((ny + BLOCK_Y - 1) / BLOCK_Y),
                    static_cast<unsigned>(std::min<size_t>(nzLocal, MAX_GRID_Z)));
    }

    for (int iter = 0; iter < iterations; ++iter) {
        if (nprocs > 1) {
            const size_t slotBase = static_cast<size_t>(iter & 1) * 2 * planeSize;
            Real* ownBase = static_cast<Real*>(sharedBase);
            MPI_Request reqs[4];
            int nreq = 0;

            if (nzLocal > 0) {
                const int planeCount = static_cast<int>(planeSize);
                if (sharedDirect) {
                    if (upperRank != MPI_PROC_NULL) {
                        Real* dst = (upperLocal >= 0) ? ownBase + slotBase + planeSize : sendLast;
                        CUDA_CHECK(cudaMemcpyAsync(dst, d_in + nzLocal * planeSize,
                                                   planeBytes, cudaMemcpyDeviceToHost, 0));
                    }
                    if (lowerRank != MPI_PROC_NULL) {
                        Real* dst = (lowerLocal >= 0) ? ownBase + slotBase : sendFirst;
                        CUDA_CHECK(cudaMemcpyAsync(dst, d_in + planeSize,
                                                   planeBytes, cudaMemcpyDeviceToHost, 0));
                    }
                } else {
                    if (upperRank != MPI_PROC_NULL) {
                        CUDA_CHECK(cudaMemcpyAsync(sendLast, d_in + nzLocal * planeSize,
                                                   planeBytes, cudaMemcpyDeviceToHost, 0));
                    }
                    if (lowerRank != MPI_PROC_NULL) {
                        CUDA_CHECK(cudaMemcpyAsync(sendFirst, d_in + planeSize,
                                                   planeBytes, cudaMemcpyDeviceToHost, 0));
                    }
                }
                CUDA_CHECK(cudaDeviceSynchronize());

                if (!sharedDirect) {
                    if (lowerLocal >= 0) {
                        std::memcpy(ownBase + slotBase, sendFirst, planeBytes);
                    }
                    if (upperLocal >= 0) {
                        std::memcpy(ownBase + slotBase + planeSize, sendLast, planeBytes);
                    }
                }

                const bool crossLower = (lowerRank != MPI_PROC_NULL && lowerLocal < 0);
                const bool crossUpper = (upperRank != MPI_PROC_NULL && upperLocal < 0);
                if (crossLower) {
                    MPI_CHECK(MPI_Irecv(recvLower, planeCount, MPI_DOUBLE, lowerRank, 2,
                                        MPI_COMM_WORLD, &reqs[nreq++]));
                }
                if (crossUpper) {
                    MPI_CHECK(MPI_Irecv(recvUpper, planeCount, MPI_DOUBLE, upperRank, 1,
                                        MPI_COMM_WORLD, &reqs[nreq++]));
                }
                if (crossUpper) {
                    MPI_CHECK(MPI_Isend(sendLast, planeCount, MPI_DOUBLE, upperRank, 2,
                                        MPI_COMM_WORLD, &reqs[nreq++]));
                }
                if (crossLower) {
                    MPI_CHECK(MPI_Isend(sendFirst, planeCount, MPI_DOUBLE, lowerRank, 1,
                                        MPI_COMM_WORLD, &reqs[nreq++]));
                }
            }

            if (sharedWin != MPI_WIN_NULL) {
                MPI_CHECK(MPI_Win_sync(sharedWin));
                MPI_CHECK(MPI_Barrier(nodeComm));
                MPI_CHECK(MPI_Win_sync(sharedWin));
            }

            if (nzLocal > 0) {
                if (nreq > 0) {
                    MPI_CHECK(MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE));
                }
                if (sharedDirect) {
                    if (lowerRank != MPI_PROC_NULL) {
                        const Real* src = (lowerLocal >= 0)
                            ? lowerNeighborBase + slotBase + planeSize : recvLower;
                        CUDA_CHECK(cudaMemcpyAsync(d_in, src, planeBytes,
                                                   cudaMemcpyHostToDevice, 0));
                    }
                    if (upperRank != MPI_PROC_NULL) {
                        const Real* src = (upperLocal >= 0)
                            ? upperNeighborBase + slotBase : recvUpper;
                        CUDA_CHECK(cudaMemcpyAsync(d_in + (nzLocal + 1) * planeSize, src,
                                                   planeBytes, cudaMemcpyHostToDevice, 0));
                    }
                } else {
                    if (lowerRank != MPI_PROC_NULL && lowerLocal >= 0) {
                        std::memcpy(recvLower, lowerNeighborBase + slotBase + planeSize, planeBytes);
                    }
                    if (upperRank != MPI_PROC_NULL && upperLocal >= 0) {
                        std::memcpy(recvUpper, upperNeighborBase + slotBase, planeBytes);
                    }
                    if (lowerRank != MPI_PROC_NULL) {
                        CUDA_CHECK(cudaMemcpyAsync(d_in, recvLower, planeBytes,
                                                   cudaMemcpyHostToDevice, 0));
                    }
                    if (upperRank != MPI_PROC_NULL) {
                        CUDA_CHECK(cudaMemcpyAsync(d_in + (nzLocal + 1) * planeSize, recvUpper,
                                                   planeBytes, cudaMemcpyHostToDevice, 0));
                    }
                }
            }
        }

        if (nzLocal > 0) {
            stencilKernel<<<grid, block>>>(d_in, d_out,
                                           static_cast<int>(nx), static_cast<int>(ny),
                                           static_cast<int>(nz), static_cast<long long>(z0),
                                           static_cast<int>(nzLocal));
            CUDA_CHECK(cudaGetLastError());
        }
        std::swap(d_in, d_out);
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    long long localMs = static_cast<long long>(duration.count());
    long long maxMs = localMs;
    MPI_CHECK(MPI_Reduce(&localMs, &maxMs, 1, MPI_LONG_LONG, MPI_MAX, 0, MPI_COMM_WORLD));

    // Gather the owned slabs onto rank 0 in global Z order.
    std::vector<Real> localOwned(nzLocal * planeSize);
    if (nzLocal > 0) {
        CUDA_CHECK(cudaMemcpy(localOwned.data(), d_in + planeSize,
                              nzLocal * planeSize * sizeof(Real),
                              cudaMemcpyDeviceToHost));
    }

    std::vector<int> counts(nprocs, 0);
    std::vector<int> displs(nprocs, 0);
    size_t running = 0;
    for (int r = 0; r < nprocs; ++r) {
        const size_t rLocal = baseZ + (static_cast<size_t>(r) < remZ ? 1 : 0);
        counts[r] = static_cast<int>(rLocal * planeSize);
        displs[r] = static_cast<int>(running);
        running += rLocal * planeSize;
    }

    std::vector<Real> fullGrid;
    if (rank == 0) fullGrid.resize(gridSize);
    const int sendCount = static_cast<int>(nzLocal * planeSize);
    MPI_CHECK(MPI_Gatherv(localOwned.data(), sendCount, MPI_DOUBLE,
                          rank == 0 ? fullGrid.data() : nullptr,
                          counts.data(), displs.data(), MPI_DOUBLE,
                          0, MPI_COMM_WORLD));

    if (regLower) { (void)cudaHostUnregister(lowerNeighborBase); }
    if (regUpper) { (void)cudaHostUnregister(upperNeighborBase); }
    if (regOwn) { (void)cudaHostUnregister(sharedBase); }
    if (sharedWin != MPI_WIN_NULL) {
        MPI_CHECK(MPI_Win_unlock_all(sharedWin));
        MPI_CHECK(MPI_Win_free(&sharedWin));
    }
    if (nprocs > 1 && nodeComm != MPI_COMM_WORLD) {
        MPI_CHECK(MPI_Comm_free(&nodeComm));
    }

    int exitCode = 0;
    if (rank == 0) {
        printf("Computation time: %lld ms\n", maxMs);

        // Calculate performance metrics
        double cellUpdates = (double)((nx > 2 ? nx-2 : 0) * (ny > 2 ? ny-2 : 0) * (nz > 2 ? nz-2 : 0)) * iterations;
        double mcups = cellUpdates / (maxMs / 1000.0) / 1e6;
        printf("Performance: %.3f MCellUpdates/s\n", mcups);

        // Print results for external validation
        if (printResults) {
            print_results(fullGrid, "Grid");
        }

        // Validation
        if (validate) {
            printf("Validating result...\n");
            bool valid = validateResult(fullGrid, nx, ny, nz);

            if (valid) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
                exitCode = 1;
            }
        }
    }

    if (validate) {
        MPI_CHECK(MPI_Bcast(&exitCode, 1, MPI_INT, 0, MPI_COMM_WORLD));
    }

    if (sendLast) cudaFreeHost(sendLast);
    if (sendFirst) cudaFreeHost(sendFirst);
    if (recvLower) cudaFreeHost(recvLower);
    if (recvUpper) cudaFreeHost(recvUpper);
    cudaFree(d_in);
    cudaFree(d_out);
    MPI_Finalize();
    return exitCode;
}
