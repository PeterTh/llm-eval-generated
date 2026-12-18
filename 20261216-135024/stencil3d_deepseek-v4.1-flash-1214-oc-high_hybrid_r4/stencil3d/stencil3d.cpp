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

static void checkCuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(err));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

static void partitionZ(const int rank, const int size, const size_t nz,
                       size_t& z0, size_t& count) {
    if ((size_t)size >= nz) {
        if ((size_t)rank < nz) {
            z0 = (size_t)rank;
            count = 1;
        } else {
            z0 = nz;
            count = 0;
        }
        return;
    }
    const size_t base = nz / (size_t)size;
    const size_t rem = nz % (size_t)size;
    const size_t r = (size_t)rank;
    z0 = r * base + std::min(r, rem);
    count = base + (r < rem ? 1 : 0);
}

__global__ void stencilKernel(const Real* __restrict__ input,
                              Real* __restrict__ output,
                              const size_t nx,
                              const size_t ny,
                              const int start_plane,
                              const int plane_count,
                              const int z0,
                              const int nz) {
    const size_t x = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t y = (size_t)blockIdx.y * blockDim.y + threadIdx.y;
    const int lz = start_plane + (int)blockIdx.z;
    if (x >= nx || y >= ny || (int)blockIdx.z >= plane_count) {
        return;
    }

    const size_t planeSize = nx * ny;
    const size_t idx = (size_t)lz * planeSize + y * nx + x;
    const int gz = z0 + lz - 1;

    if (gz == 0 || gz == nz - 1 || x == 0 || x == nx - 1 || y == 0 || y == ny - 1) {
        output[idx] = input[idx];
        return;
    }

    const Real center = input[idx];
    const Real left = input[idx - 1];
    const Real right = input[idx + 1];
    const Real front = input[idx - nx];
    const Real back = input[idx + nx];
    const Real bottom = input[idx - planeSize];
    const Real top = input[idx + planeSize];
    output[idx] = (center + left + right + front + back + bottom + top) / 7.0;
}

void initializeGrid(std::vector<Real>& grid, const size_t nx, const size_t ny, const size_t nz) {
#pragma omp parallel for collapse(2) schedule(static)
    for (size_t z = 0; z < nz; ++z) {
        for (size_t y = 0; y < ny; ++y) {
            for (size_t x = 0; x < nx; ++x) {
                const size_t idx = idx3(x, y, z, nx, ny);
                grid[idx] = (idx % 19) * 1.0;
            }
        }
    }
}

// 7-point stencil computation (reference host implementation kept for completeness)
void stencilIteration(const std::vector<Real>& input,
                      std::vector<Real>& output,
                      const size_t nx, const size_t ny, const size_t nz) {
#pragma omp parallel for collapse(2) schedule(static)
    for (size_t z = 1; z < nz - 1; ++z) {
        for (size_t y = 1; y < ny - 1; ++y) {
            for (size_t x = 1; x < nx - 1; ++x) {
                const size_t idx = idx3(x, y, z, nx, ny);

                const Real center = input[idx];
                const Real left = input[idx3(x-1, y, z, nx, ny)];
                const Real right = input[idx3(x+1, y, z, nx, ny)];
                const Real front = input[idx3(x, y-1, z, nx, ny)];
                const Real back = input[idx3(x, y+1, z, nx, ny)];
                const Real bottom = input[idx3(x, y, z-1, nx, ny)];
                const Real top = input[idx3(x, y, z+1, nx, ny)];

                output[idx] = (center + left + right + front + back + bottom + top) / 7.0;
            }
        }
    }

#pragma omp parallel for collapse(2) schedule(static)
    for (size_t z = 0; z < nz; ++z) {
        for (size_t y = 0; y < ny; ++y) {
            for (size_t x = 0; x < nx; ++x) {
                if (x == 0 || x == nx-1 || y == 0 || y == ny-1 || z == 0 || z == nz-1) {
                    const size_t idx = idx3(x, y, z, nx, ny);
                    output[idx] = input[idx];
                }
            }
        }
    }
}

bool validateResult(const std::vector<Real>& grid, [[maybe_unused]] const size_t nx, [[maybe_unused]] const size_t ny, [[maybe_unused]] const size_t nz) {
    // Simple sanity checks
    int badValue = 0;
    Real minVal = grid[0];
    Real maxVal = grid[0];

    // 1. No NaN or Inf values; 2. Values should be reasonable (bounded)
#pragma omp parallel for schedule(static) reduction(| : badValue) reduction(min : minVal) reduction(max : maxVal)
    for (size_t i = 0; i < grid.size(); ++i) {
        const Real val = grid[i];
        if (std::isnan(val) || std::isinf(val)) {
            badValue = 1;
        }
        minVal = std::min(minVal, val);
        maxVal = std::max(maxVal, val);
    }

    if (badValue) {
        printf("Validation failed: found NaN or Inf value\n");
        return false;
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
    MPI_Init(&argc, &argv);

    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (getenv("OMP_NUM_THREADS") == nullptr) {
        const int threads = std::max(1, omp_get_max_threads() / size);
        omp_set_num_threads(threads);
    }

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

    // Select a GPU for this MPI rank
    int deviceCount = 0;
    checkCuda(cudaGetDeviceCount(&deviceCount), "cudaGetDeviceCount");
    if (deviceCount <= 0) {
        fprintf(stderr, "No CUDA device available\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    const int device = rank % deviceCount;
    checkCuda(cudaSetDevice(device), "cudaSetDevice");

    cudaStream_t stream = nullptr;
    checkCuda(cudaStreamCreate(&stream), "cudaStreamCreate");

    const size_t planeSize = nx * ny;
    const size_t gridSize = nx * ny * nz;

    size_t z0 = 0;
    size_t local_nz = 0;
    partitionZ(rank, size, nz, z0, local_nz);
    const size_t z1 = z0 + local_nz;

    Real* devA = nullptr;
    Real* devB = nullptr;
    Real* leftSend = nullptr;
    Real* leftRecv = nullptr;
    Real* rightSend = nullptr;
    Real* rightRecv = nullptr;

    const size_t planeBytes = planeSize * sizeof(Real);
    const size_t localPlaneCount = local_nz + 2;
    const size_t totalBytes = localPlaneCount * planeBytes;

    if (local_nz > 0) {
        // Allocate grids (double buffering, includes lower/upper halo planes)
        checkCuda(cudaMalloc(&devA, totalBytes), "cudaMalloc A");
        checkCuda(cudaMalloc(&devB, totalBytes), "cudaMalloc B");
        checkCuda(cudaHostAlloc((void**)&leftSend, planeBytes, cudaHostAllocDefault), "cudaHostAlloc leftSend");
        checkCuda(cudaHostAlloc((void**)&leftRecv, planeBytes, cudaHostAllocDefault), "cudaHostAlloc leftRecv");
        checkCuda(cudaHostAlloc((void**)&rightSend, planeBytes, cudaHostAllocDefault), "cudaHostAlloc rightSend");
        checkCuda(cudaHostAlloc((void**)&rightRecv, planeBytes, cudaHostAllocDefault), "cudaHostAlloc rightRecv");
    }

    // Initialize local slab using OpenMP on the host
    if (rank == 0) {
        printf("Initializing grid...\n");
    }

    if (local_nz > 0) {
        std::vector<Real> localInit(local_nz * planeSize);
#pragma omp parallel for collapse(2) schedule(static)
        for (size_t lz = 0; lz < local_nz; ++lz) {
            for (size_t y = 0; y < ny; ++y) {
                const size_t gz = z0 + lz;
                const size_t rowBase = idx3(0, y, gz, nx, ny);
                const size_t localBase = lz * planeSize + y * nx;
                for (size_t x = 0; x < nx; ++x) {
                    const size_t gidx = rowBase + x;
                    localInit[localBase + x] = (Real)(gidx % 19) * 1.0;
                }
            }
        }
        checkCuda(cudaMemcpyAsync(devA + planeSize, localInit.data(),
                                  local_nz * planeBytes, cudaMemcpyHostToDevice, stream),
                  "cudaMemcpy init");
        checkCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize init");
    }

    if (rank == 0) {
        printf("Running stencil computation...\n");
    }

    const int leftRank = (z0 > 0) ? rank - 1 : MPI_PROC_NULL;
    const int rightRank = (z1 < nz) ? rank + 1 : MPI_PROC_NULL;
    const bool needLeft = (leftRank != MPI_PROC_NULL);
    const bool needRight = (rightRank != MPI_PROC_NULL);

    const int planeCountInt = (int)planeSize;
    const dim3 blockDim(16, 16);
    const unsigned gridX = (unsigned)((nx + blockDim.x - 1) / blockDim.x);
    const unsigned gridY = (unsigned)((ny + blockDim.y - 1) / blockDim.y);
    const dim3 gridAll(gridX, gridY, (unsigned)local_nz);
    const dim3 gridInterior(gridX, gridY, local_nz > 2 ? (unsigned)(local_nz - 2) : 1u);
    const dim3 gridOne(gridX, gridY, 1);

    cudaEvent_t haloEvent = nullptr;
    checkCuda(cudaEventCreateWithFlags(&haloEvent, cudaEventDisableTiming), "cudaEventCreate");

    Real* devIn = devA;
    Real* devOut = devB;

    auto start = std::chrono::high_resolution_clock::now();

    for (int iter = 0; iter < iterations; ++iter) {
        if (local_nz > 0) {
            if (needLeft || needRight) {
                // Queue halo plane copies to the host.
                if (needLeft) {
                    checkCuda(cudaMemcpyAsync(leftSend, devIn + planeSize, planeBytes,
                                              cudaMemcpyDeviceToHost, stream),
                              "cudaMemcpy halo left send");
                }
                if (needRight) {
                    checkCuda(cudaMemcpyAsync(rightSend, devIn + local_nz * planeSize, planeBytes,
                                              cudaMemcpyDeviceToHost, stream),
                              "cudaMemcpy halo right send");
                }
                checkCuda(cudaEventRecord(haloEvent, stream), "cudaEventRecord halo");

                // Interior planes do not depend on halo values, so compute them
                // while the host waits for and performs halo communication.
                if (local_nz > 2) {
                    stencilKernel<<<gridInterior, blockDim, 0, stream>>>(
                        devIn, devOut, nx, ny, 2, (int)local_nz - 2, (int)z0, (int)nz);
                }

                checkCuda(cudaEventSynchronize(haloEvent), "cudaEventSynchronize halo");

                MPI_Request reqs[4];
                int nreq = 0;
                if (needLeft) {
                    MPI_Irecv(leftRecv, planeCountInt, MPI_DOUBLE, leftRank, 0, MPI_COMM_WORLD, &reqs[nreq++]);
                    MPI_Isend(leftSend, planeCountInt, MPI_DOUBLE, leftRank, 0, MPI_COMM_WORLD, &reqs[nreq++]);
                }
                if (needRight) {
                    MPI_Irecv(rightRecv, planeCountInt, MPI_DOUBLE, rightRank, 0, MPI_COMM_WORLD, &reqs[nreq++]);
                    MPI_Isend(rightSend, planeCountInt, MPI_DOUBLE, rightRank, 0, MPI_COMM_WORLD, &reqs[nreq++]);
                }
                if (nreq > 0) {
                    MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE);
                }

                if (needLeft) {
                    checkCuda(cudaMemcpyAsync(devIn, leftRecv, planeBytes,
                                              cudaMemcpyHostToDevice, stream),
                              "cudaMemcpy halo left recv");
                }
                if (needRight) {
                    checkCuda(cudaMemcpyAsync(devIn + (local_nz + 1) * planeSize, rightRecv, planeBytes,
                                              cudaMemcpyHostToDevice, stream),
                              "cudaMemcpy halo right recv");
                }

                // Compute boundary local planes after halo values have arrived.
                stencilKernel<<<gridOne, blockDim, 0, stream>>>(
                    devIn, devOut, nx, ny, 1, 1, (int)z0, (int)nz);
                if (local_nz > 1) {
                    stencilKernel<<<gridOne, blockDim, 0, stream>>>(
                        devIn, devOut, nx, ny, (int)local_nz, 1, (int)z0, (int)nz);
                }
            } else {
                stencilKernel<<<gridAll, blockDim, 0, stream>>>(
                    devIn, devOut, nx, ny, 1, (int)local_nz, (int)z0, (int)nz);
            }

            Real* tmp = devIn;
            devIn = devOut;
            devOut = tmp;
        }
    }

    if (local_nz > 0) {
        checkCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize final iteration");
    }
    auto end = std::chrono::high_resolution_clock::now();
    long long localMs = (long long)std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    long long durationMs = 0;
    MPI_Allreduce(&localMs, &durationMs, 1, MPI_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);

    // The final grid is the input buffer of the last completed iteration
    Real* devFinal = (iterations % 2 == 0) ? devA : devB;

    std::vector<Real> localState(local_nz * planeSize);
    if (local_nz > 0) {
        checkCuda(cudaMemcpyAsync(localState.data(), devFinal + planeSize,
                                  local_nz * planeBytes, cudaMemcpyDeviceToHost, stream),
                  "cudaMemcpy final");
        checkCuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize final");
    }

    std::vector<Real> fullGrid;
    std::vector<int> counts;
    std::vector<int> displs;
    if (rank == 0) {
        fullGrid.resize(gridSize);
        counts.resize(size);
        displs.resize(size);
        for (int r = 0; r < size; ++r) {
            size_t rz0 = 0, rcount = 0;
            partitionZ(r, size, nz, rz0, rcount);
            counts[r] = (int)(rcount * planeSize);
            displs[r] = (int)(rz0 * planeSize);
        }
    }
    MPI_Gatherv(local_nz > 0 ? localState.data() : nullptr,
                (int)(local_nz * planeSize), MPI_DOUBLE,
                rank == 0 ? fullGrid.data() : nullptr,
                rank == 0 ? counts.data() : nullptr,
                rank == 0 ? displs.data() : nullptr,
                MPI_DOUBLE, 0, MPI_COMM_WORLD);

    int validFlag = 1;

    if (rank == 0) {
        printf("Computation time: %ld ms\n", (long)durationMs);

        // Calculate performance metrics
        const double cellUpdates = (double)((nx-2) * (ny-2) * (nz-2)) * iterations;
        const double mcups = cellUpdates / (durationMs / 1000.0) / 1e6;
        printf("Performance: %.3f MCellUpdates/s\n", mcups);

        // Print results for external validation
        if (printResults) {
            print_results(fullGrid, "Grid");
        }

        // Validation
        if (validate) {
            printf("Validating result...\n");
            const bool valid = validateResult(fullGrid, nx, ny, nz);
            if (valid) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
                validFlag = 0;
            }
        }
    }

    MPI_Bcast(&validFlag, 1, MPI_INT, 0, MPI_COMM_WORLD);

    if (local_nz > 0) {
        cudaFree(devA);
        cudaFree(devB);
        cudaFreeHost(leftSend);
        cudaFreeHost(leftRecv);
        cudaFreeHost(rightSend);
        cudaFreeHost(rightRecv);
    }
    cudaEventDestroy(haloEvent);
    cudaStreamDestroy(stream);

    MPI_Finalize();
    return validFlag ? 0 : 1;
}
