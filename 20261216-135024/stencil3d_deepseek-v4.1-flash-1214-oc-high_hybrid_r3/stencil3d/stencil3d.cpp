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

inline constexpr size_t idx3(const size_t x, const size_t y, const size_t z, const size_t nx, const size_t ny) noexcept {
    return z * (nx * ny) + y * nx + x;
}

__global__ void stencilKernel(const Real* __restrict__ input,
                              Real* __restrict__ output,
                              const int nx,
                              const int ny,
                              const int local_nz,
                              const long long z0,
                              const long long nz) {
    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= nx || y >= ny) return;

    const size_t ux = (size_t)x;
    const size_t uy = (size_t)y;
    const size_t unx = (size_t)nx;
    const size_t plane = unx * (size_t)ny;
    const size_t rem = uy * unx + ux;

    for (int lz = (int)blockIdx.z; lz < local_nz; lz += (int)gridDim.z) {
        const long long gz = z0 + (long long)lz;
        const size_t c = ((size_t)lz + 1) * plane + rem;
        if (x == 0 || x == nx - 1 || y == 0 || y == ny - 1 || gz == 0 || gz == nz - 1) {
            output[c] = input[c];
        } else {
            const Real center = input[c];
            const Real left = input[c - 1];
            const Real right = input[c + 1];
            const Real front = input[c - unx];
            const Real back = input[c + unx];
            const Real bottom = input[c - plane];
            const Real top = input[c + plane];
            output[c] = (center + left + right + front + back + bottom + top) / 7.0;
        }
    }
}

bool validateResult(const std::vector<Real>& grid, [[maybe_unused]] const size_t nx, [[maybe_unused]] const size_t ny, [[maybe_unused]] const size_t nz) {
    const size_t n = grid.size();
    int bad = 0;
#pragma omp parallel for schedule(static) reduction(|:bad)
    for (long long i = 0; i < (long long)n; ++i) {
        const Real val = grid[(size_t)i];
        if (std::isnan(val) || std::isinf(val)) {
            bad = 1;
        }
    }
    if (bad) {
        printf("Validation failed: found NaN or Inf value\n");
        return false;
    }

    Real minVal = grid[0];
    Real maxVal = grid[0];
#pragma omp parallel for schedule(static) reduction(min:minVal) reduction(max:maxVal)
    for (long long i = 0; i < (long long)n; ++i) {
        const Real val = grid[(size_t)i];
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

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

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

    int local_rank = 0;
    MPI_Comm localComm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &localComm);
    MPI_Comm_rank(localComm, &local_rank);
    MPI_Comm_free(&localComm);

    int deviceCount = 0;
    cudaGetDeviceCount(&deviceCount);
    if (deviceCount <= 0) {
        if (rank == 0) printf("Error: no CUDA device available\n");
        MPI_Finalize();
        return 1;
    }
    cudaSetDevice(local_rank % deviceCount);

    const size_t plane = nx * ny;
    const size_t totalGrid = plane * nz;
    const int activeRanks = (int)std::min<size_t>((size_t)size, nz);
    const bool active = rank < activeRanks;

    size_t local_nz = 0;
    size_t z0 = 0;
    if (active) {
        const size_t base = nz / (size_t)activeRanks;
        const size_t rem = nz % (size_t)activeRanks;
        local_nz = base + ((size_t)rank < rem ? 1 : 0);
        z0 = (size_t)rank * base + std::min<size_t>((size_t)rank, rem);
    }

    const int lowRank = (rank > 0 && rank < activeRanks) ? rank - 1 : MPI_PROC_NULL;
    const int highRank = (rank + 1 < activeRanks) ? rank + 1 : MPI_PROC_NULL;

    Real* d_buf[2] = {nullptr, nullptr};
    Real* sendFirst = nullptr;
    Real* sendLast = nullptr;
    Real* recvLow = nullptr;
    Real* recvHigh = nullptr;
    cudaStream_t stream = nullptr;
    const size_t planeBytes = plane * sizeof(Real);

    if (active) {
        const size_t slabElems = (local_nz + 2) * plane;
        std::vector<Real> hostInit(slabElems);

        if (rank == 0) printf("Initializing grid...\n");

#pragma omp parallel for schedule(static)
        for (long long t = 0; t < (long long)slabElems; ++t) {
            const size_t p = (size_t)t / plane;
            const size_t rem = (size_t)t - p * plane;
            const long long gz = (long long)z0 + (long long)p - 1;
            Real val = 0.0;
            if (gz >= 0 && gz < (long long)nz) {
                const size_t idx = (size_t)gz * plane + rem;
                val = (Real)(idx % 19) * 1.0;
            }
            hostInit[(size_t)t] = val;
        }

        cudaMalloc(&d_buf[0], slabElems * sizeof(Real));
        cudaMalloc(&d_buf[1], slabElems * sizeof(Real));
        cudaMemcpy(d_buf[0], hostInit.data(), slabElems * sizeof(Real), cudaMemcpyHostToDevice);

        cudaMallocHost(&sendFirst, planeBytes);
        cudaMallocHost(&sendLast, planeBytes);
        cudaMallocHost(&recvLow, planeBytes);
        cudaMallocHost(&recvHigh, planeBytes);
        cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0) printf("Running stencil computation...\n");
    const double startTime = MPI_Wtime();

    if (active) {
        const dim3 block(32, 8, 1);
        const dim3 grid((unsigned int)((nx + 31) / 32),
                        (unsigned int)((ny + 7) / 8),
                        (unsigned int)std::min<size_t>(local_nz, 65535));
        for (int iter = 0; iter < iterations; ++iter) {
            Real* in = d_buf[iter & 1];
            Real* out = d_buf[(iter + 1) & 1];

            stencilKernel<<<grid, block, 0, stream>>>(in, out, (int)nx, (int)ny, (int)local_nz,
                                                      (long long)z0, (long long)nz);

            if (iter + 1 < iterations) {
                cudaMemcpyAsync(sendFirst, out + plane, planeBytes, cudaMemcpyDeviceToHost, stream);
                cudaMemcpyAsync(sendLast, out + local_nz * plane, planeBytes, cudaMemcpyDeviceToHost, stream);
                cudaStreamSynchronize(stream);

                MPI_Sendrecv(sendLast, (int)plane, MPI_DOUBLE, highRank, 1,
                             recvLow, (int)plane, MPI_DOUBLE, lowRank, 1,
                             MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                MPI_Sendrecv(sendFirst, (int)plane, MPI_DOUBLE, lowRank, 0,
                             recvHigh, (int)plane, MPI_DOUBLE, highRank, 0,
                             MPI_COMM_WORLD, MPI_STATUS_IGNORE);

                if (lowRank != MPI_PROC_NULL) {
                    cudaMemcpyAsync(out, recvLow, planeBytes, cudaMemcpyHostToDevice, stream);
                }
                if (highRank != MPI_PROC_NULL) {
                    cudaMemcpyAsync(out + (local_nz + 1) * plane, recvHigh, planeBytes,
                                    cudaMemcpyHostToDevice, stream);
                }
            }
        }
    }

    if (active) cudaStreamSynchronize(stream);
    MPI_Barrier(MPI_COMM_WORLD);
    const double localDurationSec = MPI_Wtime() - startTime;
    double durationSec = 0.0;
    MPI_Reduce(&localDurationSec, &durationSec, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    const int finalBuf = iterations & 1;
    std::vector<Real> localFinal;
    if (active) {
        localFinal.resize(local_nz * plane);
        cudaMemcpyAsync(localFinal.data(), d_buf[finalBuf] + plane,
                        local_nz * plane * sizeof(Real), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
    }

    const int localCount = active ? (int)(local_nz * plane) : 0;
    std::vector<int> recvCounts((size_t)size, 0);
    std::vector<int> displs((size_t)size, 0);
    if (activeRanks > 0) {
        const size_t base = nz / (size_t)activeRanks;
        const size_t rem = nz % (size_t)activeRanks;
        for (int r = 0; r < activeRanks; ++r) {
            const size_t countZ = base + ((size_t)r < rem ? 1 : 0);
            const size_t dispZ = (size_t)r * base + std::min<size_t>((size_t)r, rem);
            recvCounts[(size_t)r] = (int)(countZ * plane);
            displs[(size_t)r] = (int)(dispZ * plane);
        }
    }

    std::vector<Real> finalGrid;
    if (rank == 0) finalGrid.resize(totalGrid);
    MPI_Gatherv(localFinal.data(), localCount, MPI_DOUBLE,
                rank == 0 ? finalGrid.data() : nullptr,
                recvCounts.data(), displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);

    int exitCode = 0;
    if (rank == 0) {
        const long durationMs = (long)(durationSec * 1000.0);
        printf("Computation time: %ld ms\n", durationMs);

        const double cellUpdates = (double)((nx - 2) * (ny - 2) * (nz - 2)) * iterations;
        const double mcups = durationSec > 0.0 ? cellUpdates / durationSec / 1e6 : 0.0;
        printf("Performance: %.3f MCellUpdates/s\n", mcups);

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
                exitCode = 1;
            }
        }
    }

    MPI_Bcast(&exitCode, 1, MPI_INT, 0, MPI_COMM_WORLD);

    if (active) {
        cudaFree(d_buf[0]);
        cudaFree(d_buf[1]);
        cudaFreeHost(sendFirst);
        cudaFreeHost(sendLast);
        cudaFreeHost(recvLow);
        cudaFreeHost(recvHigh);
        cudaStreamDestroy(stream);
    }

    MPI_Finalize();
    return exitCode;
}
