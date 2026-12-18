#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <mpi.h>
#include <cuda_runtime.h>
#include <omp.h>

#include "../common/results_output.hpp"

using Real = double;

// 3D index calculation
inline constexpr size_t idx3(const size_t x, const size_t y, const size_t z, const size_t nx, const size_t ny) noexcept {
    return z * (nx * ny) + y * nx + x;
}

__global__ void stencilKernel(const Real* __restrict__ input,
                              Real* __restrict__ output,
                              const int nx, const int ny,
                              const int lzStart, const int lzEnd) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x + 1;
    const int y = blockIdx.y * blockDim.y + threadIdx.y + 1;
    const int lz = blockIdx.z * blockDim.z + threadIdx.z + lzStart;

    if (x >= nx - 1 || y >= ny - 1 || lz >= lzEnd) return;

    const size_t plane = static_cast<size_t>(nx) * static_cast<size_t>(ny);
    const size_t idx = static_cast<size_t>(lz) * plane +
                       static_cast<size_t>(y) * static_cast<size_t>(nx) +
                       static_cast<size_t>(x);
    const size_t rowOff = static_cast<size_t>(nx);

    const Real center = input[idx];
    const Real left = input[idx - 1];
    const Real right = input[idx + 1];
    const Real front = input[idx - rowOff];
    const Real back = input[idx + rowOff];
    const Real bottom = input[idx - plane];
    const Real top = input[idx + plane];

    output[idx] = (center + left + right + front + back + bottom + top) / 7.0;
}

// Host initialization of a local z-slab (including ghost layers).
void initializeLocalGrid(std::vector<Real>& slab, const size_t nx, const size_t ny,
                         const size_t localDepth, const size_t z0, const size_t localNz) {
    const size_t plane = nx * ny;
    #pragma omp parallel for collapse(3) schedule(static)
    for (long long lz = 1; lz <= static_cast<long long>(localNz); ++lz) {
        for (long long y = 0; y < static_cast<long long>(ny); ++y) {
            for (long long x = 0; x < static_cast<long long>(nx); ++x) {
                const size_t gz = z0 + static_cast<size_t>(lz - 1);
                const size_t gidx = gz * plane + static_cast<size_t>(y) * nx + static_cast<size_t>(x);
                slab[static_cast<size_t>(lz) * plane + static_cast<size_t>(y) * nx + static_cast<size_t>(x)] =
                    (gidx % 19) * 1.0;
            }
        }
    }
    // Ghost planes are overwritten by halo exchange; zero them for determinism.
    #pragma omp parallel for schedule(static)
    for (long long i = 0; i < static_cast<long long>(plane); ++i) {
        slab[static_cast<size_t>(i)] = 0.0;
        if (localNz > 0) {
            slab[static_cast<size_t>(localNz + 1) * plane + static_cast<size_t>(i)] = 0.0;
        }
    }
    (void)localDepth;
}

bool validateResult(const std::vector<Real>& grid, [[maybe_unused]] const size_t nx, [[maybe_unused]] const size_t ny, [[maybe_unused]] const size_t nz) {
    for (const auto& val : grid) {
        if (std::isnan(val) || std::isinf(val)) {
            printf("Validation failed: found NaN or Inf value\n");
            return false;
        }
    }

    Real minVal = grid[0];
    Real maxVal = grid[0];
    for (const auto& val : grid) {
        minVal = std::min(minVal, val);
        maxVal = std::max(maxVal, val);
    }

    printf("Value range: [%.6f, %.6f]\n", minVal, maxVal);

    if (maxVal > 1e6 || minVal < -1e6) {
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

static inline void checkCuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(err));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, nranks = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);

    size_t nx = 128;
    size_t ny = 0;  // Will be set to nx if not specified
    size_t nz = 0;  // Will be set to nx if not specified
    int iterations = 10;
    bool validate = false;
    bool printResults = false;

    // All ranks parse the same command line arguments.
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

    // Select a GPU for this MPI rank.
    int deviceCount = 0;
    checkCuda(cudaGetDeviceCount(&deviceCount), "cudaGetDeviceCount");
    if (deviceCount <= 0) {
        fprintf(stderr, "No CUDA-capable device found\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    const int deviceId = rank % deviceCount;
    checkCuda(cudaSetDevice(deviceId), "cudaSetDevice");

    if (rank == 0) {
        printf("3D Stencil Benchmark\n");
        printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
        printf("Iterations: %d\n", iterations);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    const size_t gridSize = nx * ny * nz;
    const size_t plane = nx * ny;

    // 1D slab decomposition along Z across MPI ranks.
    const size_t baseZ = (nranks > 0) ? (nz / static_cast<size_t>(nranks)) : nz;
    const size_t remZ = (nranks > 0) ? (nz % static_cast<size_t>(nranks)) : 0;
    const size_t r = static_cast<size_t>(rank);
    const size_t localNz = baseZ + (r < remZ ? 1 : 0);
    const size_t z0 = r * baseZ + (r < remZ ? r : remZ);
    const size_t localDepth = localNz + 2;

    const size_t localElems = (localNz > 0) ? (localDepth * plane) : 1;

    // Host slab initialization (OpenMP-parallel inside).
    std::vector<Real> hostSlab(localElems, 0.0);
    if (rank == 0) printf("Initializing grid...\n");
    if (localNz > 0 && plane > 0) {
        initializeLocalGrid(hostSlab, nx, ny, localDepth, z0, localNz);
    }

    // Device buffers (double buffering).
    Real* dGridA = nullptr;
    Real* dGridB = nullptr;
    checkCuda(cudaMalloc(&dGridA, localElems * sizeof(Real)), "cudaMalloc A");
    checkCuda(cudaMalloc(&dGridB, localElems * sizeof(Real)), "cudaMalloc B");
    checkCuda(cudaMemcpy(dGridA, hostSlab.data(), localElems * sizeof(Real), cudaMemcpyHostToDevice), "memcpy A");
    checkCuda(cudaMemcpy(dGridB, hostSlab.data(), localElems * sizeof(Real), cudaMemcpyHostToDevice), "memcpy B");

    // Pinned staging buffers for halo exchange.
    Real* hSendLo = nullptr;
    Real* hSendHi = nullptr;
    Real* hRecvLo = nullptr;
    Real* hRecvHi = nullptr;
    const size_t stageElems = (plane > 0) ? plane : 1;
    checkCuda(cudaMallocHost(&hSendLo, stageElems * sizeof(Real)), "cudaMallocHost sendLo");
    checkCuda(cudaMallocHost(&hSendHi, stageElems * sizeof(Real)), "cudaMallocHost sendHi");
    checkCuda(cudaMallocHost(&hRecvLo, stageElems * sizeof(Real)), "cudaMallocHost recvLo");
    checkCuda(cudaMallocHost(&hRecvHi, stageElems * sizeof(Real)), "cudaMallocHost recvHi");

    Real* cur = dGridA;
    Real* nxt = dGridB;

    const bool hasLower = (localNz > 0 && z0 > 0);
    const bool hasUpper = (localNz > 0 && (z0 + localNz < nz));
    const int lowerRank = hasLower ? (rank - 1) : MPI_PROC_NULL;
    const int upperRank = hasUpper ? (rank + 1) : MPI_PROC_NULL;

    // Local plane range updated by the stencil (global interior z only).
    const long long lzStartLL = std::max<long long>(1, 2 - static_cast<long long>(z0));
    const long long lzEndLL = std::min<long long>(static_cast<long long>(localNz) + 1,
                                                  static_cast<long long>(nz) - static_cast<long long>(z0));
    const int lzStart = static_cast<int>(lzStartLL);
    const int lzEnd = static_cast<int>(lzEndLL);

    const bool computeInterior = (localNz > 0 && nx > 2 && ny > 2 && lzEnd > lzStart);

    // CUDA launch configuration.
    const dim3 block(16, 8, 4);
    dim3 grid(1, 1, 1);
    if (computeInterior) {
        grid.x = static_cast<unsigned>((static_cast<size_t>(nx - 2) + block.x - 1) / block.x);
        grid.y = static_cast<unsigned>((static_cast<size_t>(ny - 2) + block.y - 1) / block.y);
        grid.z = static_cast<unsigned>((static_cast<size_t>(lzEnd - lzStart) + block.z - 1) / block.z);
    }

    if (rank == 0) printf("Running stencil computation...\n");

    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    for (int iter = 0; iter < iterations; ++iter) {
        if (localNz > 0 && plane > 0) {
            // Pack bottom (lz=1) and top (lz=localNz) real planes of current input.
            checkCuda(cudaMemcpy(hSendLo, cur + plane, plane * sizeof(Real), cudaMemcpyDeviceToHost), "copy sendLo");
            checkCuda(cudaMemcpy(hSendHi, cur + localNz * plane, plane * sizeof(Real), cudaMemcpyDeviceToHost), "copy sendHi");

            // Exchange top real plane with upper neighbor; receive bottom ghost from lower.
            MPI_Sendrecv(hSendHi, static_cast<int>(plane), MPI_DOUBLE, upperRank, 0,
                         hRecvLo, static_cast<int>(plane), MPI_DOUBLE, lowerRank, 0,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            // Exchange bottom real plane with lower neighbor; receive top ghost from upper.
            MPI_Sendrecv(hSendLo, static_cast<int>(plane), MPI_DOUBLE, lowerRank, 1,
                         hRecvHi, static_cast<int>(plane), MPI_DOUBLE, upperRank, 1,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);

            if (hasLower) {
                checkCuda(cudaMemcpy(cur, hRecvLo, plane * sizeof(Real), cudaMemcpyHostToDevice), "copy ghostLo");
            }
            if (hasUpper) {
                checkCuda(cudaMemcpy(cur + (localNz + 1) * plane, hRecvHi, plane * sizeof(Real), cudaMemcpyHostToDevice), "copy ghostHi");
            }

            if (computeInterior) {
                stencilKernel<<<grid, block>>>(cur, nxt, static_cast<int>(nx), static_cast<int>(ny), lzStart, lzEnd);
                checkCuda(cudaGetLastError(), "stencilKernel");
            }
        }
        Real* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }

    checkCuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    auto end = std::chrono::high_resolution_clock::now();
    const double localMs = std::chrono::duration<double, std::milli>(end - start).count();
    double maxMs = 0.0;
    MPI_Allreduce(&localMs, &maxMs, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

    if (rank == 0) {
        long long durationMs = static_cast<long long>(maxMs);
        printf("Computation time: %lld ms\n", durationMs);
        double cellUpdates = (double)((nx-2) * (ny-2) * (nz-2)) * iterations;
        double seconds = maxMs / 1000.0;
        double mcups = (seconds > 0.0) ? (cellUpdates / seconds / 1e6) : 0.0;
        printf("Performance: %.3f MCellUpdates/s\n", mcups);
    }

    // Gather the real local planes to rank 0 for result printing / validation.
    std::vector<Real> localHost;
    if (localNz > 0 && plane > 0) {
        localHost.resize(localNz * plane);
        checkCuda(cudaMemcpy(localHost.data(), cur + plane, localNz * plane * sizeof(Real), cudaMemcpyDeviceToHost), "gather copy");
    }

    std::vector<Real> finalGrid;
    int* recvCounts = nullptr;
    int* displacements = nullptr;
    if (rank == 0) {
        finalGrid.resize(gridSize);
        recvCounts = new int[nranks];
        displacements = new int[nranks];
    }
    const int localCount = static_cast<int>(localNz * plane);

    // Compute per-rank counts/displacements on rank 0.
    if (rank == 0) {
        for (int p = 0; p < nranks; ++p) {
            const size_t rp = static_cast<size_t>(p);
            const size_t lnz = baseZ + (rp < remZ ? 1 : 0);
            const size_t lz0 = rp * baseZ + (rp < remZ ? rp : remZ);
            recvCounts[p] = static_cast<int>(lnz * plane);
            displacements[p] = static_cast<int>(lz0 * plane);
        }
    }

    MPI_Gatherv(localHost.empty() ? nullptr : localHost.data(), localCount, MPI_DOUBLE,
                rank == 0 ? finalGrid.data() : nullptr, recvCounts, displacements, MPI_DOUBLE,
                0, MPI_COMM_WORLD);

    int exitCode = 0;
    if (rank == 0) {
        if (printResults) {
            print_results(finalGrid, "Grid");
        }

        if (validate) {
            printf("Validating result...\n");
            bool valid = validateResult(finalGrid, nx, ny, nz);
            if (valid) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
            }
            exitCode = valid ? 0 : 1;
        }
        delete[] recvCounts;
        delete[] displacements;
    }

    cudaFreeHost(hSendLo);
    cudaFreeHost(hSendHi);
    cudaFreeHost(hRecvLo);
    cudaFreeHost(hRecvHi);
    cudaFree(dGridA);
    cudaFree(dGridB);
    MPI_Finalize();

    return exitCode;
}
