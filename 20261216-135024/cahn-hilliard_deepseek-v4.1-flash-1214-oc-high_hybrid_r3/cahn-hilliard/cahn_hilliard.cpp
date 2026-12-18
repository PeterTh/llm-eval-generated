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

// 3D index calculation
inline constexpr size_t idx3(const size_t x, const size_t y, const size_t z, const size_t nx, const size_t ny) noexcept {
    return z * (nx * ny) + y * nx + x;
}

__global__ void chemicalPotentialKernel(const double* __restrict__ c,
                                        double* __restrict__ mu,
                                        const int nx, const int ny,
                                        const int nzLocal,
                                        const double invdx2, const double invdy2, const double invdz2,
                                        const double gamma,
                                        const double e_AA, const double e_BB, const double e_AB) {
    const int plane = nx * ny;
    const int zl = blockIdx.y;
    if (zl >= nzLocal) return;
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= plane) return;

    const int y = t / nx;
    const int x = t - y * nx;

    const int xp = (x < nx - 1) ? x + 1 : x;
    const int xn = (x > 0) ? x - 1 : 0;
    const int yp = (y < ny - 1) ? y + 1 : y;
    const int yn = (y > 0) ? y - 1 : 0;

    const long long zp = static_cast<long long>(zl + 1) * plane;
    const long long center = zp + t;
    const double cv = c[center];

    const long long row = static_cast<long long>(y) * nx + zp;
    const double cxx = (c[row + xp] + c[row + xn] - 2.0 * cv) * invdx2;
    const double cyy = (c[static_cast<long long>(yp) * nx + zp + x] +
                        c[static_cast<long long>(yn) * nx + zp + x] - 2.0 * cv) * invdy2;
    const double czz = (c[static_cast<long long>(zl + 2) * plane + t] +
                        c[static_cast<long long>(zl) * plane + t] - 2.0 * cv) * invdz2;

    const double lap = cxx + cyy + czz;
    mu[center] = 4.5 * ((cv + 1.0) * e_AA + (cv - 1.0) * e_BB - 2.0 * cv * e_AB)
                 + 3.0 * cv + cv * cv * cv
                 - gamma * lap;
}

__global__ void cahnHilliardUpdateKernel(double* __restrict__ cnew,
                                         const double* __restrict__ cold,
                                         const double* __restrict__ mu,
                                         const int nx, const int ny,
                                         const int nzLocal,
                                         const double coeff,
                                         const double invdx2, const double invdy2, const double invdz2) {
    const int plane = nx * ny;
    const int zl = blockIdx.y;
    if (zl >= nzLocal) return;
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= plane) return;

    const int y = t / nx;
    const int x = t - y * nx;

    const int xp = (x < nx - 1) ? x + 1 : x;
    const int xn = (x > 0) ? x - 1 : 0;
    const int yp = (y < ny - 1) ? y + 1 : y;
    const int yn = (y > 0) ? y - 1 : 0;

    const long long zp = static_cast<long long>(zl + 1) * plane;
    const long long center = zp + t;
    const double mv = mu[center];

    const long long row = static_cast<long long>(y) * nx + zp;
    const double mxx = (mu[row + xp] + mu[row + xn] - 2.0 * mv) * invdx2;
    const double myy = (mu[static_cast<long long>(yp) * nx + zp + x] +
                        mu[static_cast<long long>(yn) * nx + zp + x] - 2.0 * mv) * invdy2;
    const double mzz = (mu[static_cast<long long>(zl + 2) * plane + t] +
                        mu[static_cast<long long>(zl) * plane + t] - 2.0 * mv) * invdz2;

    cnew[center] = cold[center] + coeff * (mxx + myy + mzz);
}

static void checkCuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(err));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

struct HaloBuffers {
    double* pinned = nullptr; // [sendLow][sendHigh][recvLow][recvHigh]
    size_t plane = 0;
    double* sendLow() const { return pinned; }
    double* sendHigh() const { return pinned + plane; }
    double* recvLow() const { return pinned + 2 * plane; }
    double* recvHigh() const { return pinned + 3 * plane; }
};

static void exchangeHalo(double* dev, const size_t nx, const size_t ny, const size_t nzLocal,
                         const int rank, const size_t nz,
                         const size_t z0, const size_t z1,
                         HaloBuffers& hb, MPI_Comm comm) {
    if (nzLocal == 0) return;
    const size_t plane = nx * ny;
    const size_t planeBytes = plane * sizeof(double);

    // Copy local boundary planes into pinned staging buffers
    checkCuda(cudaMemcpy(hb.sendLow(), dev + plane, planeBytes, cudaMemcpyDeviceToHost), "halo sendLow D2H");
    checkCuda(cudaMemcpy(hb.sendHigh(), dev + nzLocal * plane, planeBytes, cudaMemcpyDeviceToHost), "halo sendHigh D2H");
    checkCuda(cudaDeviceSynchronize(), "halo sync");

    const bool hasLower = (z0 > 0);
    const bool hasUpper = (z1 < nz);

    if (hasLower) {
        const int lowerRank = rank - 1;
        MPI_Sendrecv(hb.sendLow(), static_cast<int>(plane), MPI_DOUBLE, lowerRank, 0,
                     hb.recvLow(), static_cast<int>(plane), MPI_DOUBLE, lowerRank, 0,
                     comm, MPI_STATUS_IGNORE);
    }
    if (hasUpper) {
        const int upperRank = rank + 1;
        MPI_Sendrecv(hb.sendHigh(), static_cast<int>(plane), MPI_DOUBLE, upperRank, 0,
                     hb.recvHigh(), static_cast<int>(plane), MPI_DOUBLE, upperRank, 0,
                     comm, MPI_STATUS_IGNORE);
    }

    if (hasLower) {
        checkCuda(cudaMemcpy(dev, hb.recvLow(), planeBytes, cudaMemcpyHostToDevice), "halo lower H2D");
    } else {
        // Clamped boundary: lower ghost plane equals first interior plane
        checkCuda(cudaMemcpy(dev, dev + plane, planeBytes, cudaMemcpyDeviceToDevice), "halo lower clamp");
    }
    if (hasUpper) {
        checkCuda(cudaMemcpy(dev + (nzLocal + 1) * plane, hb.recvHigh(), planeBytes, cudaMemcpyHostToDevice), "halo upper H2D");
    } else {
        // Clamped boundary: upper ghost plane equals last interior plane
        checkCuda(cudaMemcpy(dev + (nzLocal + 1) * plane, dev + nzLocal * plane, planeBytes, cudaMemcpyDeviceToDevice), "halo upper clamp");
    }
}

// Initialize concentration field
static void initializeConcentration(std::vector<double>& c, const size_t plane, const size_t z0,
                                    const size_t vol) {
    const size_t n = c.size();
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        const size_t linear_id = z0 * plane + i;
        const double pseudo = ((((linear_id + 1) * 1299709) % vol) / static_cast<double>(vol));
        c[i] = -1.0 + 2.0 * pseudo;
    }
}

static bool validateResult(const std::vector<double>& c) {
    int bad = 0;
    #pragma omp parallel for schedule(static) reduction(|:bad)
    for (size_t i = 0; i < c.size(); ++i) {
        if (std::isnan(c[i]) || std::isinf(c[i])) bad = 1;
    }
    if (bad) {
        printf("Validation failed: found NaN or Inf value\n");
        return false;
    }

    double minVal = c.empty() ? 0.0 : c[0];
    double maxVal = c.empty() ? 0.0 : c[0];
    #pragma omp parallel for schedule(static) reduction(min:minVal) reduction(max:maxVal)
    for (size_t i = 0; i < c.size(); ++i) {
        minVal = std::min(minVal, c[i]);
        maxVal = std::max(maxVal, c[i]);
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
    int rank = 0, commSize = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &commSize);

    // Select a GPU per rank within each shared-memory domain
    int deviceCount = 0;
    checkCuda(cudaGetDeviceCount(&deviceCount), "cudaGetDeviceCount");
    MPI_Comm sharedComm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &sharedComm);
    int localRank = 0;
    MPI_Comm_rank(sharedComm, &localRank);
    MPI_Comm_free(&sharedComm);
    int device = (deviceCount > 0) ? (localRank % deviceCount) : 0;
    checkCuda(cudaSetDevice(device), "cudaSetDevice");

    size_t nx = 64;
    size_t ny = 0;
    size_t nz = 0;
    int iterations = 20;
    bool validate = false;
    bool printResults = false;
    int earlyExit = 0;

    if (rank == 0) {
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
                printUsage(argv[0]);
                earlyExit = 1;
            } else {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
                earlyExit = 2;
            }
        }
        if (ny == 0) ny = nx;
        if (nz == 0) nz = nx;
    }

    unsigned long long params[5] = {
        static_cast<unsigned long long>(nx),
        static_cast<unsigned long long>(ny),
        static_cast<unsigned long long>(nz),
        static_cast<unsigned long long>(iterations),
        static_cast<unsigned long long>((validate ? 1ULL : 0ULL) | (printResults ? 2ULL : 0ULL))
    };
    MPI_Bcast(params, 5, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
    MPI_Bcast(&earlyExit, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (earlyExit) {
        MPI_Finalize();
        return earlyExit == 2 ? 1 : 0;
    }
    nx = static_cast<size_t>(params[0]);
    ny = static_cast<size_t>(params[1]);
    nz = static_cast<size_t>(params[2]);
    iterations = static_cast<int>(params[3]);
    validate = (params[4] & 1ULL) != 0;
    printResults = (params[4] & 2ULL) != 0;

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

    const double invdx2 = 1.0 / (dx * dx);
    const double invdy2 = 1.0 / (dy * dy);
    const double invdz2 = 1.0 / (dz * dz);
    const double coeff = dt * D;

    const size_t plane = nx * ny;
    const size_t gridSize = plane * nz;

    // Z-slab domain decomposition
    const size_t baseZ = nz / static_cast<size_t>(commSize);
    const size_t remZ = nz % static_cast<size_t>(commSize);
    const size_t localNz = baseZ + (static_cast<size_t>(rank) < remZ ? 1 : 0);
    const size_t z0 = static_cast<size_t>(rank) * baseZ + std::min(static_cast<size_t>(rank), remZ);
    const size_t z1 = z0 + localNz;

    const size_t paddedSize = (localNz + 2) * plane;
    const size_t localSize = localNz * plane;

    double* d_cold = nullptr;
    double* d_cnew = nullptr;
    double* d_mu = nullptr;
    if (localNz > 0) {
        checkCuda(cudaMalloc(&d_cold, paddedSize * sizeof(double)), "cudaMalloc cold");
        checkCuda(cudaMalloc(&d_cnew, paddedSize * sizeof(double)), "cudaMalloc cnew");
        checkCuda(cudaMalloc(&d_mu, paddedSize * sizeof(double)), "cudaMalloc mu");
    }

    HaloBuffers hb;
    hb.plane = plane;
    if (localNz > 0) {
        checkCuda(cudaHostAlloc(&hb.pinned, 4 * plane * sizeof(double), cudaHostAllocDefault), "cudaHostAlloc");
    }

    // Initialize concentration field on host (OpenMP), then upload
    if (rank == 0) {
        printf("Initializing concentration field...\n");
    }
    std::vector<double> h_local(localSize);
    initializeConcentration(h_local, plane, z0, gridSize);
    if (localNz > 0) {
        checkCuda(cudaMemcpy(d_cold + plane, h_local.data(), localSize * sizeof(double), cudaMemcpyHostToDevice), "init upload");
    }

    const dim3 block(256);
    const dim3 grid((static_cast<unsigned int>(plane) + block.x - 1) / block.x,
                    static_cast<unsigned int>(localNz));
    cudaStream_t stream = nullptr;

    if (rank == 0) {
        printf("Running Cahn-Hilliard simulation...\n");
    }
    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    for (int t = 0; t < iterations; ++t) {
        if (localNz > 0) {
            exchangeHalo(d_cold, nx, ny, localNz, rank, nz, z0, z1, hb, MPI_COMM_WORLD);
            chemicalPotentialKernel<<<grid, block, 0, stream>>>(
                d_cold, d_mu, static_cast<int>(nx), static_cast<int>(ny), static_cast<int>(localNz),
                invdx2, invdy2, invdz2, gamma, e_AA, e_BB, e_AB);
            checkCuda(cudaGetLastError(), "chemicalPotentialKernel");
            exchangeHalo(d_mu, nx, ny, localNz, rank, nz, z0, z1, hb, MPI_COMM_WORLD);
            cahnHilliardUpdateKernel<<<grid, block, 0, stream>>>(
                d_cnew, d_cold, d_mu, static_cast<int>(nx), static_cast<int>(ny), static_cast<int>(localNz),
                coeff, invdx2, invdy2, invdz2);
            checkCuda(cudaGetLastError(), "cahnHilliardUpdateKernel");
            std::swap(d_cold, d_cnew);
        }
    }
    if (localNz > 0) {
        checkCuda(cudaDeviceSynchronize(), "final sync");
    }
    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    long local_ms = duration.count();
    long global_ms = 0;
    MPI_Reduce(&local_ms, &global_ms, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("Computation time: %ld ms\n", global_ms);

        const double cellUpdates = static_cast<double>(gridSize) * iterations;
        const double mcups = cellUpdates / (global_ms / 1000.0) / 1e6;
        printf("Performance: %.3f MCellUpdates/s\n", mcups);
    }

    // Collect final field on rank 0 when needed for output/validation
    bool needGlobal = printResults || validate;
    std::vector<double> globalField;
    int valid = 1;
    if (needGlobal) {
        std::vector<double> localHost(localSize);
        if (localNz > 0) {
            checkCuda(cudaMemcpy(localHost.data(), d_cold + plane, localSize * sizeof(double), cudaMemcpyDeviceToHost), "collect D2H");
        }
        std::vector<int> counts(commSize), displs(commSize);
        for (int r = 0; r < commSize; ++r) {
            const size_t nzr = baseZ + (static_cast<size_t>(r) < remZ ? 1 : 0);
            const size_t z0r = static_cast<size_t>(r) * baseZ + std::min(static_cast<size_t>(r), remZ);
            counts[r] = static_cast<int>(nzr * plane);
            displs[r] = static_cast<int>(z0r * plane);
        }
        if (rank == 0) {
            globalField.resize(gridSize);
        }
        MPI_Gatherv(localHost.data(), static_cast<int>(localSize), MPI_DOUBLE,
                    rank == 0 ? globalField.data() : nullptr,
                    counts.data(), displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
    }

    if (printResults && rank == 0) {
        print_results(globalField, "Concentration");
    }

    if (validate) {
        if (rank == 0) {
            printf("Validating result...\n");
            valid = validateResult(globalField) ? 1 : 0;
        }
        MPI_Bcast(&valid, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (rank == 0) {
            printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
        }
    }

    if (localNz > 0) {
        if (hb.pinned) checkCuda(cudaFreeHost(hb.pinned), "cudaFreeHost");
        if (d_cold) checkCuda(cudaFree(d_cold), "cudaFree cold");
        if (d_cnew) checkCuda(cudaFree(d_cnew), "cudaFree cnew");
        if (d_mu) checkCuda(cudaFree(d_mu), "cudaFree mu");
    }

    MPI_Finalize();
    return (validate && !valid) ? 1 : 0;
}
