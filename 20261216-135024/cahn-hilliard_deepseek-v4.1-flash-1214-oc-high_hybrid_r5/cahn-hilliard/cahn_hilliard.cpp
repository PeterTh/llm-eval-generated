#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <mpi.h>
#include <cuda_runtime.h>

#include "../common/results_output.hpp"

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err_ = (call);                                              \
        if (err_ != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,    \
                    cudaGetErrorString(err_));                                  \
            MPI_Abort(MPI_COMM_WORLD, 1);                                       \
        }                                                                       \
    } while (0)

// 3D index calculation
inline constexpr size_t idx3(const size_t x, const size_t y, const size_t z, const size_t nx, const size_t ny) noexcept {
    return z * (nx * ny) + y * nx + x;
}

// -----------------------------------------------------------------------------
// CUDA kernels: 3D 7-point stencil with shared-memory XY tiling and a sliding
// z-window.  Each block processes a contiguous chunk of z planes.
// -----------------------------------------------------------------------------
namespace {

constexpr int TILE_X = 32;
constexpr int TILE_Y = 8;
constexpr int TILE_Z = 8;
constexpr int SH_W = TILE_X + 2;
constexpr int SH_H = TILE_Y + 2;
constexpr int SH_PLANE = SH_W * SH_H;
constexpr int BLOCK_THREADS = TILE_X * TILE_Y;

__device__ __forceinline__ int clamp_int(const int v, const int lo, const int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

__device__ __forceinline__ void loadPlane(double* __restrict__ dst,
                                          const double* __restrict__ src,
                                          const size_t plane_offset,
                                          const int x0, const int y0,
                                          const int nx, const int ny) {
    const int tid = threadIdx.y * TILE_X + threadIdx.x;
    for (int i = tid; i < SH_PLANE; i += BLOCK_THREADS) {
        const int sy = i / SH_W;
        const int sx = i - sy * SH_W;
        const int gx = clamp_int(x0 + sx - 1, 0, nx - 1);
        const int gy = clamp_int(y0 + sy - 1, 0, ny - 1);
        dst[i] = __ldg(src + plane_offset + static_cast<size_t>(gy) * nx + gx);
    }
}

__global__ __launch_bounds__(BLOCK_THREADS, 4)
void computeMuKernel(const double* __restrict__ c, double* __restrict__ mu,
                     const int nx, const int ny, const int nzloc, const int zchunk,
                     const size_t plane, const double dx, const double dy, const double dz,
                     const double gamma, const double e_AA, const double e_BB, const double e_AB) {
    __shared__ double smem[3][SH_H][SH_W];

    const int x0 = blockIdx.x * TILE_X;
    const int y0 = blockIdx.y * TILE_Y;
    const int zbegin = 1 + blockIdx.z * zchunk;
    const int zend = min(1 + nzloc, zbegin + zchunk);
    if (zbegin >= zend) return;

    const double dx2 = dx * dx;
    const double dy2 = dy * dy;
    const double dz2 = dz * dz;

    loadPlane(&smem[0][0][0], c, static_cast<size_t>(zbegin - 1) * plane, x0, y0, nx, ny);
    loadPlane(&smem[1][0][0], c, static_cast<size_t>(zbegin) * plane, x0, y0, nx, ny);

    for (int z = zbegin; z < zend; ++z) {
        const int bprev = (z - zbegin) % 3;
        const int bcur = (z - zbegin + 1) % 3;
        const int bnext = (z - zbegin + 2) % 3;

        loadPlane(&smem[bnext][0][0], c, static_cast<size_t>(z + 1) * plane, x0, y0, nx, ny);
        __syncthreads();

        const int gx = x0 + threadIdx.x;
        const int gy = y0 + threadIdx.y;
        if (gx < nx && gy < ny) {
            const int sx = threadIdx.x + 1;
            const int sy = threadIdx.y + 1;
            const double c0 = smem[bcur][sy][sx];
            const double cxp = smem[bcur][sy][sx + 1];
            const double cxn = smem[bcur][sy][sx - 1];
            const double cyp = smem[bcur][sy + 1][sx];
            const double cyn = smem[bcur][sy - 1][sx];
            const double czp = smem[bnext][sy][sx];
            const double czn = smem[bprev][sy][sx];

            const double cxx = (cxp + cxn - 2.0 * c0) / dx2;
            const double cyy = (cyp + cyn - 2.0 * c0) / dy2;
            const double czz = (czp + czn - 2.0 * c0) / dz2;
            const double lap = cxx + cyy + czz;

            const double cv = c0;
            const size_t idx = static_cast<size_t>(z) * plane + static_cast<size_t>(gy) * nx + gx;
            mu[idx] = 4.5 * ((cv + 1.0) * e_AA + (cv - 1.0) * e_BB - 2.0 * cv * e_AB)
                    + 3.0 * cv + cv * cv * cv
                    - gamma * lap;
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(BLOCK_THREADS, 4)
void updateKernel(const double* __restrict__ cold, double* __restrict__ cnew,
                  const double* __restrict__ mu,
                  const int nx, const int ny, const int nzloc, const int zchunk,
                  const size_t plane, const double D, const double dt,
                  const double dx, const double dy, const double dz) {
    __shared__ double smem[3][SH_H][SH_W];

    const int x0 = blockIdx.x * TILE_X;
    const int y0 = blockIdx.y * TILE_Y;
    const int zbegin = 1 + blockIdx.z * zchunk;
    const int zend = min(1 + nzloc, zbegin + zchunk);
    if (zbegin >= zend) return;

    const double dx2 = dx * dx;
    const double dy2 = dy * dy;
    const double dz2 = dz * dz;

    loadPlane(&smem[0][0][0], mu, static_cast<size_t>(zbegin - 1) * plane, x0, y0, nx, ny);
    loadPlane(&smem[1][0][0], mu, static_cast<size_t>(zbegin) * plane, x0, y0, nx, ny);

    for (int z = zbegin; z < zend; ++z) {
        const int bprev = (z - zbegin) % 3;
        const int bcur = (z - zbegin + 1) % 3;
        const int bnext = (z - zbegin + 2) % 3;

        loadPlane(&smem[bnext][0][0], mu, static_cast<size_t>(z + 1) * plane, x0, y0, nx, ny);
        __syncthreads();

        const int gx = x0 + threadIdx.x;
        const int gy = y0 + threadIdx.y;
        if (gx < nx && gy < ny) {
            const int sx = threadIdx.x + 1;
            const int sy = threadIdx.y + 1;
            const double m0 = smem[bcur][sy][sx];
            const double mxp = smem[bcur][sy][sx + 1];
            const double mxn = smem[bcur][sy][sx - 1];
            const double myp = smem[bcur][sy + 1][sx];
            const double myn = smem[bcur][sy - 1][sx];
            const double mzp = smem[bnext][sy][sx];
            const double mzn = smem[bprev][sy][sx];

            const double cxx = (mxp + mxn - 2.0 * m0) / dx2;
            const double cyy = (myp + myn - 2.0 * m0) / dy2;
            const double czz = (mzp + mzn - 2.0 * m0) / dz2;
            const double lap = cxx + cyy + czz;

            const size_t idx = static_cast<size_t>(z) * plane + static_cast<size_t>(gy) * nx + gx;
            cnew[idx] = cold[idx] + dt * D * lap;
        }
        __syncthreads();
    }
}

} // namespace

// -----------------------------------------------------------------------------
// GPU halo exchange along z for a slab with two halo planes
// -----------------------------------------------------------------------------
static void exchangeHaloGPU(double* d_arr, int rank, int world_size,
                            size_t zstart, size_t nzloc, size_t nz_total,
                            size_t plane, double* hostSend, double* hostRecv,
                            const char* tag_name) {
    (void)world_size;
    if (nzloc == 0) return;

    const bool hasLower = (zstart > 0);
    const bool hasUpper = (zstart + nzloc < nz_total);
    const int rankLo = rank - 1;
    const int rankHi = rank + 1;
    const int count = static_cast<int>(plane);
    cudaStream_t stream = 0;

    if (hasLower) {
        CUDA_CHECK(cudaMemcpyAsync(hostSend, d_arr + plane, plane * sizeof(double),
                                   cudaMemcpyDeviceToHost, stream));
    }
    if (hasUpper) {
        CUDA_CHECK(cudaMemcpyAsync(hostSend + plane, d_arr + nzloc * plane, plane * sizeof(double),
                                   cudaMemcpyDeviceToHost, stream));
    }
    if (!hasLower) {
        CUDA_CHECK(cudaMemcpyAsync(d_arr, d_arr + plane, plane * sizeof(double),
                                   cudaMemcpyDeviceToDevice, stream));
    }
    if (!hasUpper) {
        CUDA_CHECK(cudaMemcpyAsync(d_arr + (nzloc + 1) * plane, d_arr + nzloc * plane,
                                   plane * sizeof(double), cudaMemcpyDeviceToDevice, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    MPI_Request reqs[4];
    int nreq = 0;
    // receive from lower neighbor (rank-1) tag 20 into lower halo (offset 0)
    if (hasLower) {
        MPI_Irecv(hostRecv, count, MPI_DOUBLE, rankLo, 20, MPI_COMM_WORLD, &reqs[nreq++]);
    }
    // receive from upper neighbor (rank+1) tag 10 into upper halo (offset plane)
    if (hasUpper) {
        MPI_Irecv(hostRecv + plane, count, MPI_DOUBLE, rankHi, 10, MPI_COMM_WORLD, &reqs[nreq++]);
    }
    // send our lower interior edge plane to rank-1 tag 10
    if (hasLower) {
        MPI_Isend(hostSend, count, MPI_DOUBLE, rankLo, 10, MPI_COMM_WORLD, &reqs[nreq++]);
    }
    // send our upper interior edge plane to rank+1 tag 20
    if (hasUpper) {
        MPI_Isend(hostSend + plane, count, MPI_DOUBLE, rankHi, 20, MPI_COMM_WORLD, &reqs[nreq++]);
    }
    if (nreq > 0) {
        MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE);
    }

    (void)tag_name;
    if (hasLower) {
        CUDA_CHECK(cudaMemcpyAsync(d_arr, hostRecv, plane * sizeof(double),
                                   cudaMemcpyHostToDevice, stream));
    }
    if (hasUpper) {
        CUDA_CHECK(cudaMemcpyAsync(d_arr + (nzloc + 1) * plane, hostRecv + plane,
                                   plane * sizeof(double), cudaMemcpyHostToDevice, stream));
    }
}

// Initialize concentration field (host, OpenMP) into local padded slab layout
static void initializeConcentrationHost(std::vector<double>& host,
                                        size_t zstart, size_t nzloc,
                                        size_t nx, size_t ny, size_t nz) {
    const size_t plane = nx * ny;
    const size_t vol = plane * nz;
    const size_t localCount = nzloc * plane;

#pragma omp parallel for collapse(3) schedule(static)
    for (size_t lz = 0; lz < nzloc; ++lz) {
        for (size_t y = 0; y < ny; ++y) {
            for (size_t x = 0; x < nx; ++x) {
                const size_t gz = zstart + lz;
                const size_t linear_id = gz * plane + y * nx + x;
                const double pseudo = ((((linear_id + 1) * 1299709) % vol) / static_cast<double>(vol));
                host[(lz + 1) * plane + y * nx + x] = -1.0 + 2.0 * pseudo;
            }
        }
    }
    (void)localCount;
}

bool validateResult(const std::vector<double>& c, [[maybe_unused]] const size_t nx, [[maybe_unused]] const size_t ny, [[maybe_unused]] const size_t nz) {
    // Check for NaN or Inf, and compute bounds in parallel
    int bad = 0;
    double minVal = c.empty() ? 0.0 : c[0];
    double maxVal = c.empty() ? 0.0 : c[0];

#pragma omp parallel for reduction(|:bad) reduction(min:minVal) reduction(max:maxVal) schedule(static)
    for (size_t i = 0; i < c.size(); ++i) {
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
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    int rank = 0;
    int world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    size_t nx = 64;
    size_t ny = 0;
    size_t nz = 0;
    int iterations = 20;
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

    // Select GPU: one GPU per local rank when available
    int local_rank = 0;
    MPI_Comm shared_comm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &shared_comm);
    MPI_Comm_rank(shared_comm, &local_rank);
    MPI_Comm_free(&shared_comm);

    int deviceCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    if (deviceCount <= 0) {
        if (rank == 0) fprintf(stderr, "No CUDA device available\n");
        MPI_Finalize();
        return 1;
    }
    const int deviceId = local_rank % deviceCount;
    CUDA_CHECK(cudaSetDevice(deviceId));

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

    const size_t plane = nx * ny;
    const size_t gridSize = plane * nz;

    // Domain decomposition along z
    const size_t base = nz / static_cast<size_t>(world_size);
    const size_t rem = nz % static_cast<size_t>(world_size);
    const size_t urank = static_cast<size_t>(rank);
    const size_t zstart = urank * base + (urank < rem ? urank : rem);
    const size_t nzloc = base + (urank < rem ? 1 : 0);

    const size_t extN = (nzloc > 0) ? (nzloc + 2) : 0;
    const size_t localElems = extN * plane;

    double* d_cold = nullptr;
    double* d_cnew = nullptr;
    double* d_mu = nullptr;
    if (localElems > 0) {
        CUDA_CHECK(cudaMalloc(&d_cold, localElems * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_cnew, localElems * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_mu, localElems * sizeof(double)));
    }

    double* hostSend = nullptr;
    double* hostRecv = nullptr;
    if (nzloc > 0) {
        CUDA_CHECK(cudaMallocHost(&hostSend, 2 * plane * sizeof(double)));
        CUDA_CHECK(cudaMallocHost(&hostRecv, 2 * plane * sizeof(double)));
    }

    // Initialize concentration field
    if (rank == 0) printf("Initializing concentration field...\n");
    if (nzloc > 0) {
        std::vector<double> host_init(localElems, 0.0);
        initializeConcentrationHost(host_init, zstart, nzloc, nx, ny, nz);
        CUDA_CHECK(cudaMemcpy(d_cold, host_init.data(), localElems * sizeof(double),
                              cudaMemcpyHostToDevice));
    }

    // Run simulation
    if (rank == 0) printf("Running Cahn-Hilliard simulation...\n");

    const int gxblocks = static_cast<int>((nx + TILE_X - 1) / TILE_X);
    const int gyblocks = static_cast<int>((ny + TILE_Y - 1) / TILE_Y);
    const int zchunk = TILE_Z;
    const int gzblocks = (nzloc > 0)
        ? static_cast<int>((nzloc + static_cast<size_t>(zchunk) - 1) / static_cast<size_t>(zchunk))
        : 0;
    const dim3 block(TILE_X, TILE_Y, 1);
    const dim3 grid(gxblocks, gyblocks, gzblocks > 0 ? gzblocks : 1);

    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    for (int t = 0; t < iterations; ++t) {
        if (nzloc > 0) {
            // Exchange cold halos before computing chemical potential
            exchangeHaloGPU(d_cold, rank, world_size, zstart, nzloc, nz, plane,
                            hostSend, hostRecv, "cold");

            computeMuKernel<<<grid, block>>>(d_cold, d_mu,
                                             static_cast<int>(nx), static_cast<int>(ny),
                                             static_cast<int>(nzloc), zchunk, plane,
                                             dx, dy, dz, gamma, e_AA, e_BB, e_AB);
            CUDA_CHECK(cudaGetLastError());

            // Exchange mu halos before computing Laplacian(mu)
            exchangeHaloGPU(d_mu, rank, world_size, zstart, nzloc, nz, plane,
                            hostSend, hostRecv, "mu");

            updateKernel<<<grid, block>>>(d_cold, d_cnew, d_mu,
                                          static_cast<int>(nx), static_cast<int>(ny),
                                          static_cast<int>(nzloc), zchunk, plane,
                                          D, dt, dx, dy, dz);
            CUDA_CHECK(cudaGetLastError());

            std::swap(d_cold, d_cnew);
        }
    }

    if (nzloc > 0) {
        CUDA_CHECK(cudaStreamSynchronize(0));
    }
    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();
    long long localDurationMs = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    long long maxDurationMs = 0;
    MPI_Reduce(&localDurationMs, &maxDurationMs, 1, MPI_LONG_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("Computation time: %lld ms\n", maxDurationMs);
        double cellUpdates = static_cast<double>(gridSize) * iterations;
        double mcups = cellUpdates / (static_cast<double>(maxDurationMs) / 1000.0) / 1e6;
        printf("Performance: %.3f MCellUpdates/s\n", mcups);
    }

    // Gather results if needed
    std::vector<double> globalCold;
    std::vector<int> counts, displs;
    if (printResults || validate) {
        std::vector<double> localHost;
        if (nzloc > 0) {
            const size_t localCount = nzloc * plane;
            localHost.resize(localCount);
            CUDA_CHECK(cudaMemcpy(localHost.data(), d_cold + plane,
                                  localCount * sizeof(double), cudaMemcpyDeviceToHost));
        }
        if (rank == 0) {
            counts.resize(world_size);
            displs.resize(world_size);
            for (int r = 0; r < world_size; ++r) {
                const size_t ur = static_cast<size_t>(r);
                const size_t rs = ur * base + (ur < rem ? ur : rem);
                const size_t rc = base + (ur < rem ? 1 : 0);
                counts[r] = static_cast<int>(rc * plane);
                displs[r] = static_cast<int>(rs * plane);
            }
            globalCold.resize(gridSize);
        }
        const int localCountInt = static_cast<int>(nzloc * plane);
        MPI_Gatherv(localHost.empty() ? nullptr : localHost.data(), localCountInt, MPI_DOUBLE,
                    rank == 0 ? globalCold.data() : nullptr,
                    rank == 0 ? counts.data() : nullptr,
                    rank == 0 ? displs.data() : nullptr,
                    MPI_DOUBLE, 0, MPI_COMM_WORLD);
    }

    // Print results for external validation
    if (printResults && rank == 0) {
        print_results(globalCold, "Concentration");
    }

    // Validation
    if (validate) {
        if (rank == 0) printf("Validating result...\n");
        bool valid = true;
        if (rank == 0) {
            valid = validateResult(globalCold, nx, ny, nz);
        }
        int validInt = valid ? 1 : 0;
        MPI_Bcast(&validInt, 1, MPI_INT, 0, MPI_COMM_WORLD);
        valid = (validInt != 0);
        if (rank == 0) {
            if (valid) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
            }
        }
        if (localElems > 0) {
            CUDA_CHECK(cudaFree(d_cold));
            CUDA_CHECK(cudaFree(d_cnew));
            CUDA_CHECK(cudaFree(d_mu));
        }
        if (hostSend) CUDA_CHECK(cudaFreeHost(hostSend));
        if (hostRecv) CUDA_CHECK(cudaFreeHost(hostRecv));
        MPI_Finalize();
        return valid ? 0 : 1;
    }

    if (localElems > 0) {
        CUDA_CHECK(cudaFree(d_cold));
        CUDA_CHECK(cudaFree(d_cnew));
        CUDA_CHECK(cudaFree(d_mu));
    }
    if (hostSend) CUDA_CHECK(cudaFreeHost(hostSend));
    if (hostRecv) CUDA_CHECK(cudaFreeHost(hostRecv));
    MPI_Finalize();
    return 0;
}
