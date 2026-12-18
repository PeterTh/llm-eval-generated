#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>
#include <mpi.h>
#include <omp.h>

#include "../common/results_output.hpp"

using Real = double;

// 7-point stencil computation on a local slab stored with one ghost z-layer on each side.
__global__ void stencilKernel(const Real* __restrict__ input,
                              Real* __restrict__ output,
                              const int nx, const int ny, const int local_nz,
                              const long long z0, const long long nz) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int lz = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= nx || y >= ny || lz >= local_nz) return;

    const long long gz = z0 + lz;
    const size_t plane = static_cast<size_t>(nx) * static_cast<size_t>(ny);
    const size_t inIdx = static_cast<size_t>(lz + 1) * plane + static_cast<size_t>(y) * nx + x;
    const size_t outIdx = static_cast<size_t>(lz + 1) * plane + static_cast<size_t>(y) * nx + x;

    if (gz == 0 || gz == nz - 1 || x == 0 || x == nx - 1 || y == 0 || y == ny - 1) {
        output[outIdx] = input[inIdx];
    } else {
        const Real center = input[inIdx];
        const Real left = input[inIdx - 1];
        const Real right = input[inIdx + 1];
        const Real front = input[inIdx - static_cast<size_t>(nx)];
        const Real back = input[inIdx + static_cast<size_t>(nx)];
        const Real bottom = input[inIdx - plane];
        const Real top = input[inIdx + plane];
        output[outIdx] = (center + left + right + front + back + bottom + top) / 7.0;
    }
}

void initializeGridHost(std::vector<Real>& owned, const size_t nx, const size_t ny,
                        const size_t z0, const size_t local_nz) {
    const size_t plane = nx * ny;
    #pragma omp parallel for collapse(2) schedule(static)
    for (size_t lz = 0; lz < local_nz; ++lz) {
        for (size_t y = 0; y < ny; ++y) {
            for (size_t x = 0; x < nx; ++x) {
                const size_t idx = ((z0 + lz) * ny + y) * nx + x;
                owned[lz * plane + y * nx + x] = (idx % 19) * 1.0;
            }
        }
    }
}

void exchangeHalos(Real* d_grid, const size_t local_nz, const size_t plane,
                   const int rank, const int nprocs, MPI_Comm comm,
                   std::vector<Real>& sendFirst, std::vector<Real>& sendLast,
                   std::vector<Real>& recvBottom, std::vector<Real>& recvTop) {
    if (local_nz == 0) return;

    const int prev = (rank == 0) ? MPI_PROC_NULL : rank - 1;
    const int next = (rank == nprocs - 1) ? MPI_PROC_NULL : rank + 1;
    const int planeCount = static_cast<int>(plane);
    const size_t bytes = plane * sizeof(Real);

    if (prev != MPI_PROC_NULL) {
        cudaMemcpy(sendFirst.data(), d_grid + plane, bytes, cudaMemcpyDeviceToHost);
    }
    if (next != MPI_PROC_NULL) {
        cudaMemcpy(sendLast.data(), d_grid + static_cast<size_t>(local_nz) * plane, bytes, cudaMemcpyDeviceToHost);
    }

    MPI_Sendrecv(sendLast.data(), planeCount, MPI_DOUBLE, next, 2,
                 recvBottom.data(), planeCount, MPI_DOUBLE, prev, 2,
                 comm, MPI_STATUS_IGNORE);
    MPI_Sendrecv(sendFirst.data(), planeCount, MPI_DOUBLE, prev, 1,
                 recvTop.data(), planeCount, MPI_DOUBLE, next, 1,
                 comm, MPI_STATUS_IGNORE);

    if (prev != MPI_PROC_NULL) {
        cudaMemcpy(d_grid, recvBottom.data(), bytes, cudaMemcpyHostToDevice);
    }
    if (next != MPI_PROC_NULL) {
        cudaMemcpy(d_grid + static_cast<size_t>(local_nz + 1) * plane, recvTop.data(), bytes,
                   cudaMemcpyHostToDevice);
    }
}

bool validateResult(const std::vector<Real>& grid, [[maybe_unused]] const size_t nx,
                    [[maybe_unused]] const size_t ny, [[maybe_unused]] const size_t nz) {
    bool badValue = false;
    #pragma omp parallel for reduction(|:badValue) schedule(static)
    for (size_t i = 0; i < grid.size(); ++i) {
        if (std::isnan(grid[i]) || std::isinf(grid[i])) {
            badValue = true;
        }
    }
    if (badValue) {
        printf("Validation failed: found NaN or Inf value\n");
        return false;
    }

    Real minVal = grid[0];
    Real maxVal = grid[0];
    #pragma omp parallel for reduction(min:minVal) reduction(max:maxVal) schedule(static)
    for (size_t i = 0; i < grid.size(); ++i) {
        minVal = std::min(minVal, grid[i]);
        maxVal = std::max(maxVal, grid[i]);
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

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0;
    int nprocs = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    MPI_Comm shmComm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &shmComm);
    int localRank = 0;
    MPI_Comm_rank(shmComm, &localRank);

    int deviceCount = 0;
    cudaGetDeviceCount(&deviceCount);
    if (deviceCount <= 0) {
        if (rank == 0) printf("Error: no CUDA device available\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    const int deviceId = localRank % deviceCount;
    cudaSetDevice(deviceId);

    size_t nx = 128;
    size_t ny = 0;
    size_t nz = 0;
    int iterations = 10;
    bool validate = false;
    bool printResults = false;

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

    const size_t gridSize = nx * ny * nz;
    const size_t plane = nx * ny;

    // Decompose z dimension across MPI ranks.
    const size_t base = nz / static_cast<size_t>(nprocs);
    const size_t rem = nz % static_cast<size_t>(nprocs);
    const size_t z0 = static_cast<size_t>(rank) * base + std::min(static_cast<size_t>(rank), rem);
    const size_t local_nz = base + (static_cast<size_t>(rank) < rem ? 1 : 0);
    const size_t localSize = (local_nz + 2) * plane;

    Real* d_grid1 = nullptr;
    Real* d_grid2 = nullptr;
    if (local_nz > 0) {
        cudaMalloc(&d_grid1, localSize * sizeof(Real));
        cudaMalloc(&d_grid2, localSize * sizeof(Real));
        cudaMemset(d_grid1, 0, localSize * sizeof(Real));
        cudaMemset(d_grid2, 0, localSize * sizeof(Real));
    }

    std::vector<Real> owned(local_nz * plane);
    std::vector<Real> sendFirst(plane);
    std::vector<Real> sendLast(plane);
    std::vector<Real> recvBottom(plane);
    std::vector<Real> recvTop(plane);

    if (rank == 0) printf("Initializing grid...\n");
    if (local_nz > 0) {
        initializeGridHost(owned, nx, ny, z0, local_nz);
        cudaMemcpy(d_grid1 + plane, owned.data(), owned.size() * sizeof(Real), cudaMemcpyHostToDevice);
    }

    if (rank == 0) printf("Running stencil computation...\n");

    const dim3 block(16, 8, 4);
    const dim3 grid((static_cast<unsigned>(nx) + block.x - 1) / block.x,
                    (static_cast<unsigned>(ny) + block.y - 1) / block.y,
                    local_nz > 0 ? (static_cast<unsigned>(local_nz) + block.z - 1) / block.z : 1);

    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    Real* cur = d_grid1;
    Real* next = d_grid2;
    for (int iter = 0; iter < iterations; ++iter) {
        if (local_nz > 0) {
            exchangeHalos(cur, local_nz, plane, rank, nprocs, MPI_COMM_WORLD,
                          sendFirst, sendLast, recvBottom, recvTop);
            stencilKernel<<<grid, block>>>(cur, next, static_cast<int>(nx), static_cast<int>(ny),
                                           static_cast<int>(local_nz),
                                           static_cast<long long>(z0), static_cast<long long>(nz));
            std::swap(cur, next);
        }
    }
    if (local_nz > 0) cudaDeviceSynchronize();

    auto end = std::chrono::high_resolution_clock::now();
    long local_ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    long max_ms = 0;
    MPI_Reduce(&local_ms, &max_ms, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    auto duration = std::chrono::milliseconds(max_ms);

    if (rank == 0) {
        printf("Computation time: %ld ms\n", duration.count());
        double cellUpdates = (double)((nx - 2) * (ny - 2) * (nz - 2)) * iterations;
        double mcups = cellUpdates / (duration.count() / 1000.0) / 1e6;
        printf("Performance: %.3f MCellUpdates/s\n", mcups);
    }

    if (printResults || validate) {
        std::vector<Real> sendBuf(local_nz * plane);
        if (local_nz > 0) {
            cudaMemcpy(sendBuf.data(), cur + plane, sendBuf.size() * sizeof(Real), cudaMemcpyDeviceToHost);
        }

        std::vector<int> counts;
        std::vector<int> displs;
        std::vector<Real> fullGrid;
        if (rank == 0) {
            counts.resize(nprocs);
            displs.resize(nprocs);
            fullGrid.resize(gridSize);
        }
        for (int r = 0; r < nprocs; ++r) {
            const size_t rb = nz / static_cast<size_t>(nprocs);
            const size_t rr = nz % static_cast<size_t>(nprocs);
            const size_t rz0 = static_cast<size_t>(r) * rb + std::min(static_cast<size_t>(r), rr);
            const size_t rnz = rb + (static_cast<size_t>(r) < rr ? 1 : 0);
            const int cnt = static_cast<int>(rnz * plane);
            if (rank == 0) {
                counts[r] = cnt;
                displs[r] = static_cast<int>(rz0 * plane);
            }
        }
        MPI_Gatherv(sendBuf.data(), static_cast<int>(sendBuf.size()), MPI_DOUBLE,
                    rank == 0 ? fullGrid.data() : nullptr,
                    counts.data(), displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);

        if (rank == 0) {
            if (printResults) {
                print_results(fullGrid, "Grid");
            }
            if (validate) {
                printf("Validating result...\n");
                bool valid = validateResult(fullGrid, nx, ny, nz);
                if (valid) {
                    printf("Validation: PASSED\n");
                } else {
                    printf("Validation: FAILED\n");
                }
                cudaFree(d_grid1);
                cudaFree(d_grid2);
                MPI_Comm_free(&shmComm);
                MPI_Finalize();
                return valid ? 0 : 1;
            }
        }
    }

    if (local_nz > 0) {
        cudaFree(d_grid1);
        cudaFree(d_grid2);
    }
    MPI_Comm_free(&shmComm);
    MPI_Finalize();
    return 0;
}
