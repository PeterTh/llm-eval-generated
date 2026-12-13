#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "../common/results_output.hpp"

// ---------------------------------------------------------------------------
// CUDA Cahn-Hilliard solver.
//
// Each time step consists of two 7-point stencils:
//   mu   = f(c) - gamma * Lap(c)          (chemical potential)
//   cnew = cold + dt*D * Lap(mu)          (diffusion update)
// with clamped (replicated-edge) boundary conditions, exactly as in the
// sequential version: every neighbour index is clamped to the domain.
//
// Both stencils run as separate CUDA kernels over the whole 3D grid
// (one thread per cell, 512 threads/block).  Neighbour reuse along x and
// between rows/planes is served by the L1/L2 caches: threads in a warp
// touch consecutive addresses, and the y/z neighbours are the same cache
// lines already fetched for adjacent threads, so DRAM traffic is close
// to the compulsory minimum (one read + one write per array per kernel).
// Row pointers are precomputed per thread so each neighbour load is a
// small immediate offset from a row base.  All arithmetic is in double
// precision, preserving the semantics of the original code; the
// benchmark fixes dx == dy == dz == 1, so the Laplacian is evaluated as
// (sum of the six neighbours - 6*centre) / dx^2 on whichever array the
// stencil is applied to.  Buffers stay resident on the device for the
// whole run (no per-step transfers), and the two concentration buffers
// are swapped by exchanging device pointers.
// ---------------------------------------------------------------------------

// Benchmark constants (fixed literals in the original code).  Keeping
// them as compile-time constants lets the kernels fold multiplications
// by 1.0, drop the exactly-zero constant term, and avoid occupying
// registers with runtime parameters.
namespace {
constexpr double kDx = 1.0;
constexpr double kDy = 1.0;
constexpr double kDz = 1.0;
constexpr double kDt = 0.01;
constexpr double kEAA = -(2.0 / 9.0);
constexpr double kEBB = -(2.0 / 9.0);
constexpr double kEAB = (2.0 / 9.0);
constexpr double kGamma = 0.5;
constexpr double kD = 1.0;
// Pre-combined coefficients of the cubic chemical-potential term:
//   4.5*((cv+1)*e_AA + (cv-1)*e_BB - 2*cv*e_AB) + 3*cv + cv^3
//     = cv^3 + kPolyA*cv + kPolyB
constexpr double kPolyA = 4.5 * (kEAA + kEBB - 2.0 * kEAB) + 3.0;
constexpr double kPolyB = 4.5 * (kEAA - kEBB);
static_assert(kPolyA == -1.0 && kPolyB == 0.0, "unexpected polynomial coefficients");
static_assert(kDx == kDy && kDy == kDz, "benchmark uses unit-equal spacing");
}  // namespace

#define CUDA_CHECK(expr)                                                       \
    do {                                                                       \
        cudaError_t err_ = (expr);                                             \
        if (err_ != cudaSuccess) {                                             \
            std::printf("CUDA error: %s at %s:%d\n", cudaGetErrorString(err_), \
                        __FILE__, __LINE__);                                   \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

__device__ __forceinline__ double laplacian6(const double* __restrict__ crow,
                                             const double* __restrict__ wym,
                                             const double* __restrict__ wyp,
                                             const double* __restrict__ wzm,
                                             const double* __restrict__ wzp,
                                             int x, int xm, int xp, double cv) {
    const double s = (crow[xm] + crow[xp] + wym[x] + wyp[x] + wzm[x] + wzp[x]);
    return (s - 6.0 * cv) * (1.0 / (kDx * kDx));
}

// Row pointers for the centre row and its four in-plane neighbours; the
// remaining neighbour pair comes from the z rows.  Clamped indices
// replicate edge values along each axis.
struct RowPtrs {
    const double* crow;
    const double* wym;
    const double* wyp;
    const double* wzm;
    const double* wzp;
};

__device__ __forceinline__ RowPtrs makeRows(const double* __restrict__ a,
                                            int y, int z, int nx, int ny, int nz) {
    const int ym = (y > 0) ? y - 1 : y;
    const int yp = (y < ny - 1) ? y + 1 : y;
    const int zm = (z > 0) ? z - 1 : z;
    const int zp = (z < nz - 1) ? z + 1 : z;
    const size_t plane = (size_t)nx * ny;
    RowPtrs r;
    r.crow = a + (size_t)z * plane + (size_t)y * nx;
    r.wym = a + (size_t)z * plane + (size_t)ym * nx;
    r.wyp = a + (size_t)z * plane + (size_t)yp * nx;
    r.wzm = a + (size_t)zm * plane + (size_t)y * nx;
    r.wzp = a + (size_t)zp * plane + (size_t)y * nx;
    return r;
}

// mu = cv^3 + kPolyA*cv + kPolyB - kGamma*Lap(c), where the polynomial
// coefficients pre-combine the original expression
//   4.5*((cv+1)*e_AA + (cv-1)*e_BB - 2*cv*e_AB) + 3*cv + cv^3
// (see the constants at the top of the file).
__global__ void __launch_bounds__(512)
    chemicalPotentialKernel(const double* __restrict__ c, double* __restrict__ mu,
                            int nx, int ny, int nz) {
    const int x = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    const int y = (int)blockIdx.y * (int)blockDim.y + (int)threadIdx.y;
    const int z = (int)blockIdx.z * (int)blockDim.z + (int)threadIdx.z;
    if (x >= nx || y >= ny || z >= nz) return;
    const RowPtrs r = makeRows(c, y, z, nx, ny, nz);
    const double cv = r.crow[x];
    const int xm = (x > 0) ? x - 1 : x;
    const int xp = (x < nx - 1) ? x + 1 : x;
    const double lap = laplacian6(r.crow, r.wym, r.wyp, r.wzm, r.wzp, x, xm, xp, cv);
    mu[z * (size_t)(nx * ny) + (size_t)y * nx + x] = cv * cv * cv + kPolyA * cv + kPolyB - kGamma * lap;
}

__global__ void __launch_bounds__(512)
    updateKernel(const double* __restrict__ cold, const double* __restrict__ mu,
                 double* __restrict__ cnew, int nx, int ny, int nz) {
    const int x = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    const int y = (int)blockIdx.y * (int)blockDim.y + (int)threadIdx.y;
    const int z = (int)blockIdx.z * (int)blockDim.z + (int)threadIdx.z;
    if (x >= nx || y >= ny || z >= nz) return;
    const RowPtrs r = makeRows(mu, y, z, nx, ny, nz);
    const double muv = r.crow[x];
    const int xm = (x > 0) ? x - 1 : x;
    const int xp = (x < nx - 1) ? x + 1 : x;
    const double lapMu = laplacian6(r.crow, r.wym, r.wyp, r.wzm, r.wzp, x, xm, xp, muv);
    const size_t idx = z * (size_t)(nx * ny) + (size_t)y * nx + x;
    cnew[idx] = cold[idx] + (kDt * kD) * lapMu;
}

// Initial concentration field: exactly the sequential generator,
//   c = -1 + 2 * ((((id+1) * 1299709) % vol) / vol)
__global__ void initKernel(double* __restrict__ c, size_t vol) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x; id < vol; id += stride) {
        const unsigned long long pseudo =
            (unsigned long long)(((id + 1) * (size_t)1299709) % vol);
        c[id] = -1.0 + 2.0 * ((double)pseudo / (double)vol);
    }
}

bool validateResult(const std::vector<double>& c, [[maybe_unused]] const size_t nx,
                    [[maybe_unused]] const size_t ny, [[maybe_unused]] const size_t nz) {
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

    // Physical parameters (unchanged from the sequential code); see the
    // compile-time constants above.
    [[maybe_unused]] const double dx = kDx;
    [[maybe_unused]] const double dy = kDy;
    [[maybe_unused]] const double dz = kDz;
    [[maybe_unused]] const double dt = kDt;
    [[maybe_unused]] const double e_AA = kEAA;
    [[maybe_unused]] const double e_BB = kEBB;
    [[maybe_unused]] const double e_AB = kEAB;
    [[maybe_unused]] const double gamma = kGamma;
    [[maybe_unused]] const double D = kD;

    const size_t gridSize = nx * ny * nz;

    // ---- Device setup / allocation (unconditional CUDA execution) ----
    CUDA_CHECK(cudaSetDevice(0));
    double* dCold = nullptr;
    double* dCnew = nullptr;
    double* dMu = nullptr;
    CUDA_CHECK(cudaMalloc(&dCold, gridSize * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dCnew, gridSize * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dMu, gridSize * sizeof(double)));

    printf("Initializing concentration field...\n");
    {
        const unsigned int initThreads = 256;
        size_t initBlocks = (gridSize + initThreads - 1) / initThreads;
        if (initBlocks > 65535) initBlocks = 65535;
        initKernel<<<(unsigned int)initBlocks, initThreads>>>(dCold, gridSize);
        CUDA_CHECK(cudaGetLastError());
    }

    const dim3 blockDim(256, 2, 1);
    const dim3 gridDim((unsigned int)((nx + blockDim.x - 1) / blockDim.x),
                       (unsigned int)((ny + blockDim.y - 1) / blockDim.y),
                       (unsigned int)nz);

    printf("Running Cahn-Hilliard simulation...\n");
    cudaEvent_t startEv, endEv;
    CUDA_CHECK(cudaEventCreate(&startEv));
    CUDA_CHECK(cudaEventCreate(&endEv));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(startEv));

    double* cur = dCold;
    double* nxt = dCnew;
    for (int t = 0; t < iterations; ++t) {
        chemicalPotentialKernel<<<gridDim, blockDim>>>(
            cur, dMu, (int)nx, (int)ny, (int)nz);
        updateKernel<<<gridDim, blockDim>>>(
            cur, dMu, nxt, (int)nx, (int)ny, (int)nz);
        std::swap(cur, nxt);
    }
    CUDA_CHECK(cudaEventRecord(endEv));
    CUDA_CHECK(cudaEventSynchronize(endEv));
    CUDA_CHECK(cudaGetLastError());

    float elapsedMs = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsedMs, startEv, endEv));
    CUDA_CHECK(cudaEventDestroy(startEv));
    CUDA_CHECK(cudaEventDestroy(endEv));

    // Keep the original integer-millisecond report (rounded up so small
    // runs do not report 0 ms); performance uses the measured time.
    const long long msPrint = (long long)std::ceil((double)elapsedMs);
    printf("Computation time: %lld ms\n", msPrint);
    const double cellUpdates = (double)gridSize * iterations;
    const double mcups = (elapsedMs > 0.0f)
                             ? cellUpdates / ((double)elapsedMs / 1000.0) / 1e6
                             : 0.0;
    printf("Performance: %.3f MCellUpdates/s\n", mcups);

    // ---- Bring the result back only when it must be reported/checked ----
    std::vector<double> cold;
    if (printResults || validate) {
        cold.assign(gridSize, 0.0);
        CUDA_CHECK(cudaMemcpy(cold.data(), cur, gridSize * sizeof(double),
                              cudaMemcpyDeviceToHost));
    }
    CUDA_CHECK(cudaFree(dCold));
    CUDA_CHECK(cudaFree(dCnew));
    CUDA_CHECK(cudaFree(dMu));

    if (printResults) {
        print_results(cold, "Concentration");
    }

    if (validate) {
        printf("Validating result...\n");
        const bool valid = validateResult(cold, nx, ny, nz);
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
