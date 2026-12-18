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

#define CUDA_CHECK(call)                                                                 \
    do {                                                                                 \
        cudaError_t err__ = (call);                                                      \
        if (err__ != cudaSuccess) {                                                      \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,             \
                    cudaGetErrorString(err__));                                          \
            MPI_Abort(MPI_COMM_WORLD, 1);                                                \
        }                                                                                \
    } while (0)

// Grid layout in device memory: padded in z with one ghost layer on each side.
// Real plane z_local (0..nzl-1) is stored at padded plane z_local + 1.
// Within each plane, elements are stored at y * nx + x.

__global__ void computeChemicalPotentialKernel(
    const double* __restrict__ c, double* __restrict__ mu,
    const int nx, const int ny, const int nxy, const int nzl,
    const double dx, const double dy, const double dz,
    const double gamma, const double e_AA, const double e_BB, const double e_AB) {
    const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= nx || y >= ny) return;

    const int xm = (x > 0) ? x - 1 : 0;
    const int xp = (x < nx - 1) ? x + 1 : x;
    const int ym = (y > 0) ? y - 1 : 0;
    const int yp = (y < ny - 1) ? y + 1 : y;

    const size_t nxy_s = static_cast<size_t>(nxy);
    const size_t row_off = static_cast<size_t>(y) * static_cast<size_t>(nx);
    const size_t rowm_off = static_cast<size_t>(ym) * static_cast<size_t>(nx);
    const size_t rowp_off = static_cast<size_t>(yp) * static_cast<size_t>(nx);
    const size_t col_off = static_cast<size_t>(x);

    for (int zl = static_cast<int>(blockIdx.z); zl < nzl; zl += static_cast<int>(gridDim.z)) {
        const size_t plane = static_cast<size_t>(zl + 1) * nxy_s;
        const size_t idx = plane + row_off + col_off;

        const double cv = c[idx];
        const double cxx = (c[plane + row_off + static_cast<size_t>(xp)] +
                            c[plane + row_off + static_cast<size_t>(xm)] -
                            2.0 * cv) / (dx * dx);
        const double cyy = (c[plane + rowp_off + col_off] +
                            c[plane + rowm_off + col_off] -
                            2.0 * cv) / (dy * dy);
        const double czz = (c[idx - nxy_s] + c[idx + nxy_s] -
                            2.0 * cv) / (dz * dz);
        const double lap = cxx + cyy + czz;

        mu[idx] = 4.5 * ((cv + 1.0) * e_AA + (cv - 1.0) * e_BB - 2.0 * cv * e_AB)
                + 3.0 * cv + cv * cv * cv
                - gamma * lap;
    }
}

__global__ void cahnHilliardUpdateKernel(
    double* __restrict__ cnew, const double* __restrict__ cold,
    const double* __restrict__ mu,
    const int nx, const int ny, const int nxy, const int nzl,
    const double D, const double dt, const double dx, const double dy, const double dz) {
    const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= nx || y >= ny) return;

    const int xm = (x > 0) ? x - 1 : 0;
    const int xp = (x < nx - 1) ? x + 1 : x;
    const int ym = (y > 0) ? y - 1 : 0;
    const int yp = (y < ny - 1) ? y + 1 : y;

    const size_t nxy_s = static_cast<size_t>(nxy);
    const size_t row_off = static_cast<size_t>(y) * static_cast<size_t>(nx);
    const size_t rowm_off = static_cast<size_t>(ym) * static_cast<size_t>(nx);
    const size_t rowp_off = static_cast<size_t>(yp) * static_cast<size_t>(nx);
    const size_t col_off = static_cast<size_t>(x);

    for (int zl = static_cast<int>(blockIdx.z); zl < nzl; zl += static_cast<int>(gridDim.z)) {
        const size_t idx = static_cast<size_t>(zl + 1) * nxy_s + row_off + col_off;
        const double muv = mu[idx];
        const double mxx = (mu[idx - col_off + static_cast<size_t>(xp)] +
                            mu[idx - col_off + static_cast<size_t>(xm)] -
                            2.0 * muv) / (dx * dx);
        const double myy = (mu[idx - row_off + rowp_off] +
                            mu[idx - row_off + rowm_off] -
                            2.0 * muv) / (dy * dy);
        const double mzz = (mu[idx - nxy_s] + mu[idx + nxy_s] -
                            2.0 * muv) / (dz * dz);

        cnew[idx] = cold[idx] + dt * D * (mxx + myy + mzz);
    }
}

// Initialize the local padded concentration field.
void initializeConcentration(std::vector<double>& c,
                             const size_t nx, const size_t ny, const size_t nz,
                             const size_t z0, const size_t nzl) {
    const size_t nxy = nx * ny;
    const size_t vol = nxy * nz;
    const size_t nlocal = nzl * nxy;

#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < nlocal; ++i) {
        const size_t zl = i / nxy;
        const size_t rem = i - zl * nxy;
        const size_t z = z0 + zl;
        const size_t linear_id = z * nxy + rem;
        const double pseudo = ((((linear_id + 1) * 1299709) % vol) / static_cast<double>(vol));
        c[(zl + 1) * nxy + rem] = -1.0 + 2.0 * pseudo;
    }
}

// Exchange z-direction ghost layers between MPI ranks.
// Halo layers are clamped to the local boundary on process-domain boundaries.
void exchangeHalos(double* d_arr, const size_t nzl, const size_t nxy,
                   const int rank, const int activeProcs, MPI_Comm comm,
                   std::vector<double>& sendLo, std::vector<double>& sendHi,
                   std::vector<double>& recvLo, std::vector<double>& recvHi) {
    const int lower = (rank > 0) ? rank - 1 : MPI_PROC_NULL;
    const int upper = (rank + 1 < activeProcs) ? rank + 1 : MPI_PROC_NULL;

    if (lower != MPI_PROC_NULL) {
        CUDA_CHECK(cudaMemcpy(sendLo.data(), d_arr + nxy, nxy * sizeof(double),
                              cudaMemcpyDeviceToHost));
    }
    if (upper != MPI_PROC_NULL) {
        CUDA_CHECK(cudaMemcpy(sendHi.data(), d_arr + nzl * nxy, nxy * sizeof(double),
                              cudaMemcpyDeviceToHost));
    }

    MPI_Sendrecv(sendLo.data(), static_cast<int>(nxy), MPI_DOUBLE, lower, 0,
                 recvHi.data(), static_cast<int>(nxy), MPI_DOUBLE, upper, 0,
                 comm, MPI_STATUS_IGNORE);
    MPI_Sendrecv(sendHi.data(), static_cast<int>(nxy), MPI_DOUBLE, upper, 1,
                 recvLo.data(), static_cast<int>(nxy), MPI_DOUBLE, lower, 1,
                 comm, MPI_STATUS_IGNORE);

    if (lower == MPI_PROC_NULL) {
        CUDA_CHECK(cudaMemcpy(d_arr, d_arr + nxy, nxy * sizeof(double),
                              cudaMemcpyDeviceToDevice));
    } else {
        CUDA_CHECK(cudaMemcpy(d_arr, recvLo.data(), nxy * sizeof(double),
                              cudaMemcpyHostToDevice));
    }

    if (upper == MPI_PROC_NULL) {
        CUDA_CHECK(cudaMemcpy(d_arr + (nzl + 1) * nxy, d_arr + nzl * nxy,
                              nxy * sizeof(double), cudaMemcpyDeviceToDevice));
    } else {
        CUDA_CHECK(cudaMemcpy(d_arr + (nzl + 1) * nxy, recvHi.data(),
                              nxy * sizeof(double), cudaMemcpyHostToDevice));
    }
}

bool validateResult(const std::vector<double>& c, [[maybe_unused]] const size_t nx,
                    [[maybe_unused]] const size_t ny, [[maybe_unused]] const size_t nz) {
    const size_t n = c.size();
    const double init = n > 0 ? c[0] : 0.0;
    double minVal = init;
    double maxVal = init;
    int bad = 0;

#pragma omp parallel for schedule(static) reduction(min:minVal) reduction(max:maxVal) reduction(|:bad)
    for (size_t i = 0; i < n; ++i) {
        const double val = c[i];
        if (std::isnan(val) || std::isinf(val)) {
            bad = 1;
        }
        minVal = std::min(minVal, val);
        maxVal = std::max(maxVal, val);
    }

    if (bad) {
        printf("Validation failed: found NaN or Inf value\n");
        return false;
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
    MPI_Init(&argc, &argv);

    int rank = 0;
    int nprocs = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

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

    // Physical parameters
    const double dx = 1.0;
    const double dy = 1.0;
    const double dz = 1.0;
    const double dt = 0.01;
    const double e_AA = -(2.0 / 9.0);
    const double e_BB = -(2.0 / 9.0);
    const double e_AB = (2.0 / 9.0);
    const double gamma = 0.5;
    const double D = 1.0;

    const size_t gridSize = nx * ny * nz;
    const size_t nxy = nx * ny;

    // Choose one accelerator per MPI rank (local rank within a shared-memory node).
    int localRank = rank;
    MPI_Comm shmComm = MPI_COMM_NULL;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &shmComm);
    if (shmComm != MPI_COMM_NULL) {
        MPI_Comm_rank(shmComm, &localRank);
    }
    int deviceCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    if (deviceCount <= 0) {
        if (rank == 0) fprintf(stderr, "No CUDA-capable device found\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    CUDA_CHECK(cudaSetDevice(localRank % deviceCount));

    // Domain decomposition along z across MPI ranks.
    const int activeProcs = (nz < static_cast<size_t>(nprocs))
                                ? static_cast<int>(nz)
                                : nprocs;
    size_t z0 = 0;
    size_t nzl = 0;
    if (rank < activeProcs) {
        const size_t base = nz / static_cast<size_t>(activeProcs);
        const size_t rem = nz % static_cast<size_t>(activeProcs);
        const size_t r = static_cast<size_t>(rank);
        z0 = r * base + (r < rem ? r : rem);
        nzl = base + (r < rem ? 1 : 0);
    }

    const size_t paddedSize = (nzl + 2) * nxy;

    // Device arrays (padded in z with ghost layers).
    double* d_cold = nullptr;
    double* d_cnew = nullptr;
    double* d_mu = nullptr;
    if (nzl > 0) {
        CUDA_CHECK(cudaMalloc(&d_cold, paddedSize * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_cnew, paddedSize * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_mu, paddedSize * sizeof(double)));
    }

    if (rank == 0) printf("Initializing concentration field...\n");
    if (nzl > 0) {
        std::vector<double> h_cold(paddedSize, 0.0);
        initializeConcentration(h_cold, nx, ny, nz, z0, nzl);
        CUDA_CHECK(cudaMemcpy(d_cold, h_cold.data(), paddedSize * sizeof(double),
                              cudaMemcpyHostToDevice));
    }

    std::vector<double> sendLo(nzl > 0 ? nxy : 0);
    std::vector<double> sendHi(nzl > 0 ? nxy : 0);
    std::vector<double> recvLo(nzl > 0 ? nxy : 0);
    std::vector<double> recvHi(nzl > 0 ? nxy : 0);

    const unsigned int maxGridZ = 65535u;
    const dim3 block(32, 8, 1);
    const dim3 grid(static_cast<unsigned int>((nx + block.x - 1) / block.x),
                    static_cast<unsigned int>((ny + block.y - 1) / block.y),
                    static_cast<unsigned int>(std::min<size_t>(nzl > 0 ? nzl : 1, maxGridZ)));

    if (rank == 0) printf("Running Cahn-Hilliard simulation...\n");

    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    for (int t = 0; t < iterations; ++t) {
        if (nzl > 0) {
            exchangeHalos(d_cold, nzl, nxy, rank, activeProcs, MPI_COMM_WORLD,
                          sendLo, sendHi, recvLo, recvHi);

            computeChemicalPotentialKernel<<<grid, block>>>(
                d_cold, d_mu,
                static_cast<int>(nx), static_cast<int>(ny),
                static_cast<int>(nxy), static_cast<int>(nzl),
                dx, dy, dz, gamma, e_AA, e_BB, e_AB);
            CUDA_CHECK(cudaGetLastError());

            exchangeHalos(d_mu, nzl, nxy, rank, activeProcs, MPI_COMM_WORLD,
                          sendLo, sendHi, recvLo, recvHi);

            cahnHilliardUpdateKernel<<<grid, block>>>(
                d_cnew, d_cold, d_mu,
                static_cast<int>(nx), static_cast<int>(ny),
                static_cast<int>(nxy), static_cast<int>(nzl),
                D, dt, dx, dy, dz);
            CUDA_CHECK(cudaGetLastError());

            std::swap(d_cold, d_cnew);
        }
    }

    if (nzl > 0) {
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();
    long localMilliseconds = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    long maxMilliseconds = 0;
    MPI_Reduce(&localMilliseconds, &maxMilliseconds, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    auto duration = std::chrono::milliseconds(maxMilliseconds);

    std::vector<double> localResult(nzl * nxy);
    if (nzl > 0) {
        CUDA_CHECK(cudaMemcpy(localResult.data(), d_cold + nxy,
                              nzl * nxy * sizeof(double), cudaMemcpyDeviceToHost));
    }

    std::vector<int> recvCounts(nprocs, 0);
    std::vector<int> displs(nprocs, 0);
    int offset = 0;
    for (int r = 0; r < activeProcs; ++r) {
        const size_t base = nz / static_cast<size_t>(activeProcs);
        const size_t rem = nz % static_cast<size_t>(activeProcs);
        const size_t count = (base + (static_cast<size_t>(r) < rem ? 1 : 0)) * nxy;
        recvCounts[r] = static_cast<int>(count);
        displs[r] = offset;
        offset += recvCounts[r];
    }

    std::vector<double> globalResult(rank == 0 ? gridSize : 0);
    MPI_Gatherv(localResult.data(), static_cast<int>(localResult.size()), MPI_DOUBLE,
                rank == 0 ? globalResult.data() : nullptr, recvCounts.data(), displs.data(),
                MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (nzl > 0) {
        CUDA_CHECK(cudaFree(d_cold));
        CUDA_CHECK(cudaFree(d_cnew));
        CUDA_CHECK(cudaFree(d_mu));
    }

    int exitCode = 0;
    if (rank == 0) {
        printf("Computation time: %ld ms\n", duration.count());

        double cellUpdates = static_cast<double>(gridSize) * iterations;
        double mcups = cellUpdates / (duration.count() / 1000.0) / 1e6;
        printf("Performance: %.3f MCellUpdates/s\n", mcups);

        if (printResults) {
            print_results(globalResult, "Concentration");
        }

        if (validate) {
            printf("Validating result...\n");
            bool valid = validateResult(globalResult, nx, ny, nz);
            if (valid) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
                exitCode = 1;
            }
        }
    }

    int globalExit = 0;
    MPI_Allreduce(&exitCode, &globalExit, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);

    if (shmComm != MPI_COMM_NULL) MPI_Comm_free(&shmComm);
    MPI_Finalize();
    return globalExit;
}
