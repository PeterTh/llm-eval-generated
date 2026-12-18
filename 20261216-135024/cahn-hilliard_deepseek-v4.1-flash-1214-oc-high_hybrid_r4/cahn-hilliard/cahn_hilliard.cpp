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

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,   \
                    cudaGetErrorString(err__));                                \
            MPI_Abort(MPI_COMM_WORLD, 1);                                      \
        }                                                                      \
    } while (0)

// Compute chemical potential on device.
// Array layout includes one ghost plane below and one above each local slab.
__global__ void computeChemicalPotentialKernel(
    const double* __restrict__ c, double* __restrict__ mu,
    const int nx, const int ny, const int local_nz,
    const double invDx2, const double invDy2, const double invDz2,
    const double gamma, const double e_AA, const double e_BB, const double e_AB) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (x >= nx || y >= ny || k >= local_nz) return;

    const size_t plane = static_cast<size_t>(nx) * static_cast<size_t>(ny);
    const size_t center = static_cast<size_t>(k + 1) * plane
                        + static_cast<size_t>(y) * static_cast<size_t>(nx)
                        + static_cast<size_t>(x);

    const int xp = (x < nx - 1) ? x + 1 : x;
    const int xn = (x > 0) ? x - 1 : x;
    const int yp = (y < ny - 1) ? y + 1 : y;
    const int yn = (y > 0) ? y - 1 : y;

    const size_t row = static_cast<size_t>(k + 1) * plane + static_cast<size_t>(y) * nx;
    const size_t zp_row = static_cast<size_t>(k) * plane + static_cast<size_t>(y) * nx;
    const size_t zn_row = static_cast<size_t>(k + 2) * plane + static_cast<size_t>(y) * nx;

    const double cv = c[center];

    const double cxx = (c[row + xp] + c[row + xn] - 2.0 * cv) * invDx2;
    const double cyy = (c[static_cast<size_t>(k + 1) * plane + static_cast<size_t>(yp) * nx + x] +
                        c[static_cast<size_t>(k + 1) * plane + static_cast<size_t>(yn) * nx + x] -
                        2.0 * cv) * invDy2;
    const double czz = (c[zn_row + x] + c[zp_row + x] - 2.0 * cv) * invDz2;

    mu[center] = 4.5 * ((cv + 1.0) * e_AA + (cv - 1.0) * e_BB - 2.0 * cv * e_AB)
               + 3.0 * cv + cv * cv * cv
               - gamma * (cxx + cyy + czz);
}

// Cahn-Hilliard update on device.
__global__ void cahnHilliardUpdateKernel(
    double* __restrict__ cnew, const double* __restrict__ cold,
    const double* __restrict__ mu,
    const int nx, const int ny, const int local_nz,
    const double D, const double dt,
    const double invDx2, const double invDy2, const double invDz2) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (x >= nx || y >= ny || k >= local_nz) return;

    const size_t plane = static_cast<size_t>(nx) * static_cast<size_t>(ny);
    const size_t center = static_cast<size_t>(k + 1) * plane
                        + static_cast<size_t>(y) * static_cast<size_t>(nx)
                        + static_cast<size_t>(x);

    const int xp = (x < nx - 1) ? x + 1 : x;
    const int xn = (x > 0) ? x - 1 : x;
    const int yp = (y < ny - 1) ? y + 1 : y;
    const int yn = (y > 0) ? y - 1 : y;

    const size_t row = static_cast<size_t>(k + 1) * plane + static_cast<size_t>(y) * nx;
    const size_t zp_row = static_cast<size_t>(k) * plane + static_cast<size_t>(y) * nx;
    const size_t zn_row = static_cast<size_t>(k + 2) * plane + static_cast<size_t>(y) * nx;

    const double mv = mu[center];

    const double mxx = (mu[row + xp] + mu[row + xn] - 2.0 * mv) * invDx2;
    const double myy = (mu[static_cast<size_t>(k + 1) * plane + static_cast<size_t>(yp) * nx + x] +
                        mu[static_cast<size_t>(k + 1) * plane + static_cast<size_t>(yn) * nx + x] -
                        2.0 * mv) * invDy2;
    const double mzz = (mu[zn_row + x] + mu[zp_row + x] - 2.0 * mv) * invDz2;

    cnew[center] = cold[center] + dt * D * (mxx + myy + mzz);
}

// Exchange z-halo planes between neighboring MPI ranks. Clamped boundaries at
// global z=0 and z=nz-1 are realized by copying the adjacent interior plane.
static void exchangeHalos(double* d_arr, double* h_stage, size_t plane,
                          size_t z0, size_t z1, size_t nz,
                          int rank, MPI_Comm comm) {
    const int local_nz = static_cast<int>(z1 - z0);
    if (local_nz <= 0) return;

    double* sendBot = h_stage;
    double* recvBot = h_stage + plane;
    double* sendTop = h_stage + 2 * plane;
    double* recvTop = h_stage + 3 * plane;

    const size_t plane_bytes = plane * sizeof(double);
    const int mpi_count = static_cast<int>(plane);
    const bool needBottom = (z0 > 0);
    const bool needTop = (z1 < nz);
    const size_t last_plane = static_cast<size_t>(local_nz) * plane;
    const size_t ghost_top = static_cast<size_t>(local_nz + 1) * plane;

    if (needBottom) {
        CUDA_CHECK(cudaMemcpyAsync(sendBot, d_arr + plane, plane_bytes,
                                   cudaMemcpyDeviceToHost, 0));
    }
    if (needTop) {
        CUDA_CHECK(cudaMemcpyAsync(sendTop, d_arr + last_plane, plane_bytes,
                                   cudaMemcpyDeviceToHost, 0));
    }
    if (needBottom || needTop) {
        CUDA_CHECK(cudaStreamSynchronize(0));
    }

    MPI_Request reqs[4];
    int nreq = 0;
    if (needBottom) {
        MPI_Irecv(recvBot, mpi_count, MPI_DOUBLE, rank - 1, 1, comm, &reqs[nreq++]);
        MPI_Isend(sendBot, mpi_count, MPI_DOUBLE, rank - 1, 0, comm, &reqs[nreq++]);
    }
    if (needTop) {
        MPI_Irecv(recvTop, mpi_count, MPI_DOUBLE, rank + 1, 0, comm, &reqs[nreq++]);
        MPI_Isend(sendTop, mpi_count, MPI_DOUBLE, rank + 1, 1, comm, &reqs[nreq++]);
    }
    if (nreq > 0) MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE);

    if (needBottom) {
        CUDA_CHECK(cudaMemcpyAsync(d_arr, recvBot, plane_bytes,
                                   cudaMemcpyHostToDevice, 0));
    } else {
        CUDA_CHECK(cudaMemcpyAsync(d_arr, d_arr + plane, plane_bytes,
                                   cudaMemcpyDeviceToDevice, 0));
    }
    if (needTop) {
        CUDA_CHECK(cudaMemcpyAsync(d_arr + ghost_top, recvTop, plane_bytes,
                                   cudaMemcpyHostToDevice, 0));
    } else {
        CUDA_CHECK(cudaMemcpyAsync(d_arr + ghost_top, d_arr + last_plane, plane_bytes,
                                   cudaMemcpyDeviceToDevice, 0));
    }
}

bool validateResult(const std::vector<double>& c, [[maybe_unused]] const size_t nx,
                    [[maybe_unused]] const size_t ny, [[maybe_unused]] const size_t nz) {
    const long long n = static_cast<long long>(c.size());
    int foundBad = 0;
#pragma omp parallel for schedule(static) reduction(| : foundBad)
    for (long long i = 0; i < n; ++i) {
        const double val = c[static_cast<size_t>(i)];
        if (std::isnan(val) || std::isinf(val)) foundBad = 1;
    }
    if (foundBad) {
        printf("Validation failed: found NaN or Inf value\n");
        return false;
    }

    double minVal = c[0];
    double maxVal = c[0];
#pragma omp parallel
    {
        double localMin = c[0];
        double localMax = c[0];
#pragma omp for schedule(static) nowait
        for (long long i = 0; i < n; ++i) {
            const double val = c[static_cast<size_t>(i)];
            localMin = std::min(localMin, val);
            localMax = std::max(localMax, val);
        }
#pragma omp critical
        {
            minVal = std::min(minVal, localMin);
            maxVal = std::max(maxVal, localMax);
        }
    }

    printf("Concentration range: [%.6f, %.6f]\n", minVal, maxVal);

    if (maxVal > 10.0 || minVal < -10.0) {
        printf("Validation failed: values out of expected range\n");
        return false;
    }

    return true;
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
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    int rank = 0;
    int nranks = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);

    // Partition OpenMP threads among ranks sharing this node.
    int nodeRanks = 1;
    {
        MPI_Comm shmComm = MPI_COMM_NULL;
        int shmSize = 1;
        if (MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0,
                                MPI_INFO_NULL, &shmComm) == MPI_SUCCESS) {
            MPI_Comm_size(shmComm, &shmSize);
            nodeRanks = std::max(1, shmSize);
            MPI_Comm_free(&shmComm);
        }
    }
    const int maxThreads = omp_get_max_threads();
    omp_set_num_threads(std::max(1, maxThreads / nodeRanks));

    size_t nx = 64;
    size_t ny = 0;
    size_t nz = 0;
    int iterations = 20;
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
        printf("Cahn-Hilliard Phase Separation Benchmark\n");
        printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
        printf("Time steps: %d\n", iterations);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    const double dx = 1.0;
    const double dy = 1.0;
    const double dz = 1.0;
    const double dt = 0.01;
    const double e_AA = -(2.0 / 9.0);
    const double e_BB = -(2.0 / 9.0);
    const double e_AB = (2.0 / 9.0);
    const double gamma = 0.5;
    const double D = 1.0;
    const double invDx2 = 1.0 / (dx * dx);
    const double invDy2 = 1.0 / (dy * dy);
    const double invDz2 = 1.0 / (dz * dz);

    const size_t gridSize = nx * ny * nz;
    const size_t plane = nx * ny;

    // Partition along z: active ranks are 0 .. chunks-1 (contiguous).
    const int chunks = static_cast<int>(std::min(static_cast<size_t>(nranks), nz));
    size_t z0 = nz;
    size_t z1 = nz;
    if (rank < chunks) {
        z0 = static_cast<size_t>(rank) * nz / static_cast<size_t>(chunks);
        z1 = static_cast<size_t>(rank + 1) * nz / static_cast<size_t>(chunks);
    }
    const int local_nz = static_cast<int>(z1 - z0);
    const size_t localCount = plane * static_cast<size_t>(local_nz);
    const size_t devCount = plane * static_cast<size_t>(local_nz + 2);

    double* d_cold = nullptr;
    double* d_cnew = nullptr;
    double* d_mu = nullptr;
    double* h_stage = nullptr;

    if (local_nz > 0) {
        int deviceCount = 0;
        CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
        CUDA_CHECK(cudaSetDevice(rank % deviceCount));
        CUDA_CHECK(cudaMalloc(&d_cold, devCount * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_cnew, devCount * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_mu, devCount * sizeof(double)));
        CUDA_CHECK(cudaMallocHost(&h_stage, 4 * plane * sizeof(double)));
    }

    if (rank == 0) printf("Initializing concentration field...\n");

    if (local_nz > 0) {
        {
            std::vector<double> hostInit(localCount);
            const size_t vol = gridSize;
#pragma omp parallel for collapse(2) schedule(static)
            for (size_t k = 0; k < static_cast<size_t>(local_nz); ++k) {
                for (size_t y = 0; y < ny; ++y) {
                    for (size_t x = 0; x < nx; ++x) {
                        const size_t idx = k * plane + y * nx + x;
                        const size_t linear_id = (z0 + k) * plane + y * nx + x;
                        const double pseudo =
                            static_cast<double>((((linear_id + 1) * static_cast<size_t>(1299709)) % vol))
                            / static_cast<double>(vol);
                        hostInit[idx] = -1.0 + 2.0 * pseudo;
                    }
                }
            }
            CUDA_CHECK(cudaMemcpy(d_cold + plane, hostInit.data(),
                                  localCount * sizeof(double), cudaMemcpyHostToDevice));
        }
    }

    if (rank == 0) printf("Running Cahn-Hilliard simulation...\n");

    MPI_Barrier(MPI_COMM_WORLD);
    const double t0 = MPI_Wtime();

    const dim3 block(32, 4, 2);
    for (int t = 0; t < iterations; ++t) {
        if (local_nz > 0) {
            exchangeHalos(d_cold, h_stage, plane, z0, z1, nz, rank, MPI_COMM_WORLD);

            const dim3 gridMu((static_cast<unsigned>(nx) + block.x - 1) / block.x,
                              (static_cast<unsigned>(ny) + block.y - 1) / block.y,
                              (static_cast<unsigned>(local_nz) + block.z - 1) / block.z);
            computeChemicalPotentialKernel<<<gridMu, block>>>(
                d_cold, d_mu, static_cast<int>(nx), static_cast<int>(ny), local_nz,
                invDx2, invDy2, invDz2, gamma, e_AA, e_BB, e_AB);
            CUDA_CHECK(cudaGetLastError());

            exchangeHalos(d_mu, h_stage, plane, z0, z1, nz, rank, MPI_COMM_WORLD);

            cahnHilliardUpdateKernel<<<gridMu, block>>>(
                d_cnew, d_cold, d_mu, static_cast<int>(nx), static_cast<int>(ny), local_nz,
                D, dt, invDx2, invDy2, invDz2);
            CUDA_CHECK(cudaGetLastError());

            std::swap(d_cold, d_cnew);
        }
    }

    if (local_nz > 0) CUDA_CHECK(cudaDeviceSynchronize());
    MPI_Barrier(MPI_COMM_WORLD);
    const double t1 = MPI_Wtime();
    const double localDuration = (t1 - t0) * 1000.0;
    double maxDuration = 0.0;
    MPI_Reduce(&localDuration, &maxDuration, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    const long duration = static_cast<long>(maxDuration);

    if (rank == 0) {
        printf("Computation time: %ld ms\n", duration);
        const double cellUpdates = static_cast<double>(gridSize) * iterations;
        const double mcups = cellUpdates / (duration / 1000.0) / 1e6;
        printf("Performance: %.3f MCellUpdates/s\n", mcups);
    }

    // Gather the final interior concentration field on rank 0.
    std::vector<double> localOut(localCount);
    if (local_nz > 0) {
        CUDA_CHECK(cudaMemcpy(localOut.data(), d_cold + plane,
                              localCount * sizeof(double), cudaMemcpyDeviceToHost));
    }

    std::vector<int> counts(nranks, 0);
    std::vector<int> displs(nranks, 0);
    for (int r = 0; r < nranks; ++r) {
        size_t rz0 = nz;
        size_t rz1 = nz;
        if (r < chunks) {
            rz0 = static_cast<size_t>(r) * nz / static_cast<size_t>(chunks);
            rz1 = static_cast<size_t>(r + 1) * nz / static_cast<size_t>(chunks);
        }
        counts[r] = static_cast<int>((rz1 - rz0) * plane);
        displs[r] = static_cast<int>(rz0 * plane);
    }

    std::vector<double> full;
    if (rank == 0) full.resize(gridSize);
    MPI_Gatherv(localOut.empty() ? nullptr : localOut.data(),
                static_cast<int>(localCount), MPI_DOUBLE,
                (rank == 0) ? full.data() : nullptr,
                counts.data(), displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);

    int returnCode = 0;
    if (rank == 0) {
        if (printResults) {
            print_results(full, "Concentration");
        }
        if (validate) {
            printf("Validating result...\n");
            const bool valid = validateResult(full, nx, ny, nz);
            if (valid) {
                printf("Validation: PASSED\n");
                returnCode = 0;
            } else {
                printf("Validation: FAILED\n");
                returnCode = 1;
            }
        }
    }

    if (validate) {
        MPI_Bcast(&returnCode, 1, MPI_INT, 0, MPI_COMM_WORLD);
    }

    if (local_nz > 0) {
        cudaFree(d_cold);
        cudaFree(d_cnew);
        cudaFree(d_mu);
        cudaFreeHost(h_stage);
    }

    MPI_Finalize();
    return returnCode;
}
