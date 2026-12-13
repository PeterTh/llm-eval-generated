#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "../common/results_output.hpp"

#define CUDA_CHECK(expr)                                                       \
    do {                                                                       \
        cudaError_t err = (expr);                                              \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,   \
                    cudaGetErrorString(err));                                  \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

// ---------------------------------------------------------------------------
// Fused Cahn-Hilliard step with shared-memory tiling.
//
// One kernel launch per time step:
//   phase 1: load c tile + 2-cell halo into shared memory, compute the
//            chemical potential mu for the tile + 1-cell halo in shared mem.
//   phase 2: clamp mu halo cells that lie outside the domain to the nearest
//            in-domain mu value (replicates the clamped BC of the original
//            computeLaplacian when applied to mu).
//   phase 3: cnew = cold + dt*D*Laplacian(mu) using shared mu.
// mu never touches global memory, halving the DRAM traffic of the two-pass
// formulation.  All arithmetic is double precision and mirrors the original
// expressions (per-dimension Laplacian, same polynomial for mu).
// ---------------------------------------------------------------------------

constexpr int BX = 16;
constexpr int BY = 8;
constexpr int BZ = 4;
constexpr int THREADS = BX * BY * BZ;          // 512
constexpr int SX = BX + 4;                     // c tile + halo of 2
constexpr int SY = BY + 4;
constexpr int SZ = BZ + 4;
constexpr int SMX = BX + 2;                    // mu tile + halo of 1
constexpr int SMY = BY + 2;
constexpr int SMZ = BZ + 2;
constexpr int C_ELEMS = SX * SY * SZ;
constexpr int MU_ELEMS = SMX * SMY * SMZ;

__global__ void __launch_bounds__(THREADS)
fusedStepKernel(const double* __restrict__ cold, double* __restrict__ cnew,
                int nx, int ny, int nz,
                double invdx2, double invdy2, double invdz2,
                double gamma, double e_AA, double e_BB, double e_AB,
                double dtD) {
    __shared__ double shC[C_ELEMS];
    __shared__ double shMu[MU_ELEMS];

    const int ox = blockIdx.x * BX;
    const int oy = blockIdx.y * BY;
    const int oz = blockIdx.z * BZ;
    const int tid = threadIdx.x + threadIdx.y * BX + threadIdx.z * BX * BY;

    // Phase 1: load c tile extended by a 2-cell halo (clamped at the global
    // boundary, which gives the correct clamped-Laplacian neighbour values
    // for in-domain cells).
    for (int i = tid; i < C_ELEMS; i += THREADS) {
        const int ex = i % SX;
        const int rem = i / SX;
        const int ey = rem % SY;
        const int ez = rem / SY;
        int cx = ox + ex - 2;
        int cy = oy + ey - 2;
        int cz = oz + ez - 2;
        cx = min(max(cx, 0), nx - 1);
        cy = min(max(cy, 0), ny - 1);
        cz = min(max(cz, 0), nz - 1);
        shC[i] = cold[((size_t)cz * ny + cy) * nx + cx];
    }
    __syncthreads();

    // Phase 2: compute mu for tile + 1-cell halo (in-domain positions only;
    // out-of-domain positions are filled by clamping in phase 3).
    constexpr int PC = SX * SY;   // c plane stride
    constexpr int PM = SMX * SMY; // mu plane stride
    for (int i = tid; i < MU_ELEMS; i += THREADS) {
        const int mx = i % SMX;
        const int rem = i / SMX;
        const int my = rem % SMY;
        const int mz = rem / SMY;
        const int gx = ox + mx - 1;
        const int gy = oy + my - 1;
        const int gz = oz + mz - 1;
        if (gx < 0 || gx >= nx || gy < 0 || gy >= ny || gz < 0 || gz >= nz)
            continue;
        const int ci = (mx + 1) + (my + 1) * SX + (mz + 1) * PC;
        const double cv = shC[ci];
        const double cxx = (shC[ci + 1] + shC[ci - 1] - 2.0 * cv) * invdx2;
        const double cyy = (shC[ci + SX] + shC[ci - SX] - 2.0 * cv) * invdy2;
        const double czz = (shC[ci + PC] + shC[ci - PC] - 2.0 * cv) * invdz2;
        const double lap = cxx + cyy + czz;
        shMu[i] = 4.5 * ((cv + 1.0) * e_AA + (cv - 1.0) * e_BB - 2.0 * cv * e_AB)
                  + 3.0 * cv + cv * cv * cv - gamma * lap;
    }
    __syncthreads();

    // Phase 3: fill out-of-domain mu halo cells by clamping to the nearest
    // in-domain mu value.  Sources are always in-domain cells, which are
    // never written in this phase, so there is no read/write hazard.
    for (int i = tid; i < MU_ELEMS; i += THREADS) {
        const int mx = i % SMX;
        const int rem = i / SMX;
        const int my = rem % SMY;
        const int mz = rem / SMY;
        int gx = ox + mx - 1;
        int gy = oy + my - 1;
        int gz = oz + mz - 1;
        const int cgx = min(max(gx, 0), nx - 1);
        const int cgy = min(max(gy, 0), ny - 1);
        const int cgz = min(max(gz, 0), nz - 1);
        if (cgx != gx || cgy != gy || cgz != gz) {
            const int sx = cgx - ox + 1;
            const int sy = cgy - oy + 1;
            const int sz = cgz - oz + 1;
            shMu[i] = shMu[sx + sy * SMX + sz * PM];
        }
    }
    __syncthreads();

    // Phase 4: update concentration for this thread's interior cell.
    const int gx = ox + (int)threadIdx.x;
    const int gy = oy + (int)threadIdx.y;
    const int gz = oz + (int)threadIdx.z;
    if (gx >= nx || gy >= ny || gz >= nz) return;

    const int mi = (threadIdx.x + 1) + (threadIdx.y + 1) * SMX + (threadIdx.z + 1) * PM;
    const double muv = shMu[mi];
    const double mxx = (shMu[mi + 1] + shMu[mi - 1] - 2.0 * muv) * invdx2;
    const double myy = (shMu[mi + SMX] + shMu[mi - SMX] - 2.0 * muv) * invdy2;
    const double mzz = (shMu[mi + PM] + shMu[mi - PM] - 2.0 * muv) * invdz2;
    const double lapMu = mxx + myy + mzz;

    const int ci = (threadIdx.x + 2) + (threadIdx.y + 2) * SX + (threadIdx.z + 2) * PC;
    const size_t idx = ((size_t)gz * ny + gy) * nx + gx;
    cnew[idx] = shC[ci] + dtD * lapMu;
}

// Initialize concentration field on the device (same pseudo-random formula
// as the original host code, with uint64_t wraparound arithmetic).
__global__ void initKernel(double* __restrict__ c, size_t vol) {
    const size_t id = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = id; i < vol; i += stride) {
        const uint64_t v = (uint64_t)(i + 1) * 1299709ULL;
        const double pseudo = (double)(v % (uint64_t)vol) / (double)vol;
        c[i] = -1.0 + 2.0 * pseudo;
    }
}

bool validateResult(const std::vector<double>& c, [[maybe_unused]] const size_t nx, [[maybe_unused]] const size_t ny, [[maybe_unused]] const size_t nz) {
    for (const auto& val : c) {
        if (std::isnan(val) || std::isinf(val)) {
            printf("Validation failed: found NaN or Inf value\n");
            return false;
        }
    }
    double minVal = c[0];
    double maxVal = c[0];
    for (const auto& val : c) {
        minVal = std::min(minVal, val);
        maxVal = std::max(maxVal, val);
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
            printUsage(argv[0]);
            return 0;
        } else {
            printf("Unknown option: %s\n", argv[i]);
            printUsage(argv[0]);
            return 1;
        }
    }

    if (ny == 0) ny = nx;
    if (nz == 0) nz = nx;

    printf("Cahn-Hilliard Phase Separation Benchmark\n");
    printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
    printf("Time steps: %d\n", iterations);
    printf("Validation: %s\n", validate ? "enabled" : "disabled");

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
    const size_t bytes = gridSize * sizeof(double);

    CUDA_CHECK(cudaSetDevice(0));

    double* dA = nullptr;
    double* dB = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, bytes));
    CUDA_CHECK(cudaMalloc(&dB, bytes));

    printf("Initializing concentration field...\n");
    {
        const int initBlock = 256;
        const size_t initGrid = (gridSize + initBlock - 1) / initBlock;
        initKernel<<<(unsigned)initGrid, initBlock>>>(dA, gridSize);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    const dim3 block(BX, BY, BZ);
    const dim3 grid((unsigned)((nx + BX - 1) / BX),
                    (unsigned)((ny + BY - 1) / BY),
                    (unsigned)((nz + BZ - 1) / BZ));
    const double invdx2 = 1.0 / (dx * dx);
    const double invdy2 = 1.0 / (dy * dy);
    const double invdz2 = 1.0 / (dz * dz);
    const double dtD = dt * D;
    const int inx = (int)nx, iny = (int)ny, inz = (int)nz;

    printf("Running Cahn-Hilliard simulation...\n");
    auto start = std::chrono::high_resolution_clock::now();

    for (int t = 0; t < iterations; ++t) {
        fusedStepKernel<<<grid, block>>>(dA, dB, inx, iny, inz,
                                         invdx2, invdy2, invdz2,
                                         gamma, e_AA, e_BB, e_AB, dtD);
        std::swap(dA, dB);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    printf("Computation time: %ld ms\n", duration.count());

    double cellUpdates = (double)gridSize * iterations;
    double secs = duration.count() / 1000.0;
    double mcups = (secs > 0.0) ? cellUpdates / secs / 1e6 : 0.0;
    printf("Performance: %.3f MCellUpdates/s\n", mcups);

    std::vector<double> cold(gridSize);
    CUDA_CHECK(cudaMemcpy(cold.data(), dA, bytes, cudaMemcpyDeviceToHost));

    if (printResults) {
        print_results(cold, "Concentration");
    }

    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));

    if (validate) {
        printf("Validating result...\n");
        bool valid = validateResult(cold, nx, ny, nz);
        if (valid) {
            printf("Validation: PASSED\n");
            return 0;
        } else {
            printf("Validation: FAILED\n");
            return 1;
        }
    }

    return 0;
}
