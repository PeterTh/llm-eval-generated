// Cahn-Hilliard phase-separation benchmark, CUDA-accelerated.
//
// This translation unit is compiled as CUDA (see CMakeLists.txt:
// LANGUAGE CUDA on this source file), so no extra source file is needed.
// All three device fields (old/new concentration and chemical potential)
// live on the GPU for the whole time-stepping loop; data is copied back
// to the host only when results are printed or validated.  Each step is
// two embarrassingly parallel 3D stencil kernels:
//
//   mu   = f(c) - gamma * Laplacian(c)          (chemical potential)
//   cnew = cold + dt*D * Laplacian(mu)          (concentration update)
//
// with the same clamped (zero-gradient) boundary conditions and the
// same arithmetic as the original serial code.  Grid spacings here are
// all 1.0, so the equal-spacing Laplacian is evaluated in the cheaper
// algebraically equivalent form (sum of 6 neighbours - 6*c) / h^2; a
// general-spacing path keeping the original grouping is retained for
// completeness.  Double precision is preserved throughout.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "../common/results_output.hpp"

namespace {

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err_ = (call);                                              \
        if (err_ != cudaSuccess) {                                              \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__,         \
                         __LINE__, cudaGetErrorString(err_));                  \
            return 1;                                                           \
        }                                                                       \
    } while (0)

// ---------------------------------------------------------------------------
// Device helpers
// ---------------------------------------------------------------------------

// Laplacian with clamped boundaries.  Neighbour offsets collapse to 0 at
// a domain face, exactly as the clamped index arithmetic in the original.
template <bool EqualSpacing>
__device__ __forceinline__ double laplacian(
    const double* __restrict__ f, const int idx, const int x, const int y,
    const int z, const int nx, const int ny, const int nz,
    const double invDx2, const double invDy2, const double invDz2) {
    const int xoP = (x < nx - 1) ? 1 : 0;
    const int xoN = (x > 0) ? 1 : 0;
    const int yoP = (y < ny - 1) ? nx : 0;
    const int yoN = (y > 0) ? nx : 0;
    const int plane = nx * ny;
    const int zoP = (z < nz - 1) ? plane : 0;
    const int zoN = (z > 0) ? plane : 0;

    const double c = f[idx];
    const double xp = f[idx + xoP];
    const double xn = f[idx - xoN];
    const double yp = f[idx + yoP];
    const double yn = f[idx - yoN];
    const double zp = f[idx + zoP];
    const double zn = f[idx - zoN];

    if constexpr (EqualSpacing) {
        // (xp+xn-2c)+(yp+yn-2c)+(zp+zn-2c) == sum6 - 6c  (same value,
        // fewer operations; invDx2 == invDy2 == invDz2 == 1/h^2).
        return (xp + xn + yp + yn + zp + zn - 6.0 * c) * invDx2;
    } else {
        const double cxx = (xp + xn - 2.0 * c) * invDx2;
        const double cyy = (yp + yn - 2.0 * c) * invDy2;
        const double czz = (zp + zn - 2.0 * c) * invDz2;
        return cxx + cyy + czz;
    }
}

// ---------------------------------------------------------------------------
// Kernels: one thread per grid cell, x mapped to the fastest thread axis
// so consecutive threads coalesce perfectly.
// ---------------------------------------------------------------------------

template <bool EqualSpacing>
__global__ void __launch_bounds__(512)
    computeChemicalPotentialKernel(const double* __restrict__ c,
                                   double* __restrict__ mu,
                                   const int nx, const int ny, const int nz,
                                   const double invDx2, const double invDy2,
                                   const double invDz2, const double gamma,
                                   const double polyA, const double polyB) {
    const int x = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int y = static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y;
    const int z = static_cast<int>(blockIdx.z) * blockDim.z + threadIdx.z;
    if (x >= nx || y >= ny || z >= nz) return;

    const int idx = z * (nx * ny) + y * nx + x;
    const double cv = c[idx];
    const double lap = laplacian<EqualSpacing>(c, idx, x, y, z, nx, ny, nz,
                                                invDx2, invDy2, invDz2);
    // Original: 4.5*((cv+1)*eAA + (cv-1)*eBB - 2*cv*eAB) + 3*cv + cv^3
    // expanded once (host side) to cv^3 + polyA*cv + polyB, with
    // polyA = 4.5*(eAA+eBB-2*eAB)+3 and polyB = 4.5*(eAA-eBB)
    // (i.e. cv^3 - cv for this benchmark's coefficients).
    mu[idx] = cv * cv * cv + polyA * cv + polyB - gamma * lap;
}

template <bool EqualSpacing>
__global__ void __launch_bounds__(512)
    cahnHilliardUpdateKernel(double* __restrict__ cnew,
                             const double* __restrict__ cold,
                             const double* __restrict__ mu,
                             const int nx, const int ny, const int nz,
                             const double dtD, const double invDx2,
                             const double invDy2, const double invDz2) {
    const int x = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int y = static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y;
    const int z = static_cast<int>(blockIdx.z) * blockDim.z + threadIdx.z;
    if (x >= nx || y >= ny || z >= nz) return;

    const int idx = z * (nx * ny) + y * nx + x;
    cnew[idx] = cold[idx] +
                dtD * laplacian<EqualSpacing>(mu, idx, x, y, z, nx, ny, nz,
                                              invDx2, invDy2, invDz2);
}

__global__ void __launch_bounds__(512)
    initializeConcentrationKernel(double* __restrict__ c, const int nx,
                                  const int ny, const int nz,
                                  const unsigned long long vol) {
    const int x = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int y = static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y;
    const int z = static_cast<int>(blockIdx.z) * blockDim.z + threadIdx.z;
    if (x >= nx || y >= ny || z >= nz) return;

    const unsigned long long linearId =
        static_cast<unsigned long long>(z) * (nx * ny) +
        static_cast<unsigned long long>(y) * nx + x;
    const double pseudo =
        static_cast<double>(((linearId + 1ULL) * 1299709ULL) % vol) /
        static_cast<double>(vol);
    c[z * (nx * ny) + y * nx + x] = -1.0 + 2.0 * pseudo;
}

dim3 blockDim3() { return dim3(32, 8, 2); }  // 512 threads, x-fastest

dim3 gridDim3(const int nx, const int ny, const int nz) {
    const dim3 b = blockDim3();
    return dim3((nx + static_cast<int>(b.x) - 1) / b.x,
                (ny + static_cast<int>(b.y) - 1) / b.y,
                (nz + static_cast<int>(b.z) - 1) / b.z);
}

bool validateResult(const std::vector<double>& c,
                    [[maybe_unused]] const size_t nx,
                    [[maybe_unused]] const size_t ny,
                    [[maybe_unused]] const size_t nz) {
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

}  // namespace

int main(int argc, char** argv) {
    size_t nx = 64;
    size_t ny = 0;
    size_t nz = 0;
    int iterations = 20;
    bool validate = false;
    bool printResults = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-x") == 0 && i + 1 < argc) {
            nx = static_cast<size_t>(atoi(argv[++i]));
        } else if (strcmp(argv[i], "-y") == 0 && i + 1 < argc) {
            ny = static_cast<size_t>(atoi(argv[++i]));
        } else if (strcmp(argv[i], "-z") == 0 && i + 1 < argc) {
            nz = static_cast<size_t>(atoi(argv[++i]));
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

    // Physical parameters (unchanged from the original code).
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
    const int inx = static_cast<int>(nx);
    const int iny = static_cast<int>(ny);
    const int inz = static_cast<int>(nz);
    const double invDx2 = 1.0 / (dx * dx);
    const double invDy2 = 1.0 / (dy * dy);
    const double invDz2 = 1.0 / (dz * dz);
    const double dtD = dt * D;
    // Expanded cubic coefficients (see kernel comment), computed once.
    const double polyA = 4.5 * (e_AA + e_BB - 2.0 * e_AB) + 3.0;
    const double polyB = 4.5 * (e_AA - e_BB);
    const bool equalSpacing = (dx == dy) && (dy == dz);

    // Device buffers, allocated once and reused for every step.
    double* dCold = nullptr;
    double* dNew = nullptr;
    double* dMu = nullptr;
    const size_t bytes = gridSize * sizeof(double);
    CUDA_CHECK(cudaMalloc(&dCold, bytes));
    CUDA_CHECK(cudaMalloc(&dNew, bytes));
    CUDA_CHECK(cudaMalloc(&dMu, bytes));

    const dim3 block = blockDim3();
    const dim3 grid = gridDim3(inx, iny, inz);

    printf("Initializing concentration field...\n");
    initializeConcentrationKernel<<<grid, block>>>(
        dCold, inx, iny, inz, static_cast<unsigned long long>(gridSize));
    CUDA_CHECK(cudaGetLastError());
    // Synchronizing here also absorbs one-time CUDA module/context load
    // outside the timed region.
    CUDA_CHECK(cudaDeviceSynchronize());

    printf("Running Cahn-Hilliard simulation...\n");
    cudaEvent_t startEv = nullptr;
    cudaEvent_t stopEv = nullptr;
    CUDA_CHECK(cudaEventCreate(&startEv));
    CUDA_CHECK(cudaEventCreate(&stopEv));
    CUDA_CHECK(cudaEventRecord(startEv));

    for (int t = 0; t < iterations; ++t) {
        if (equalSpacing) {
            computeChemicalPotentialKernel<true><<<grid, block>>>(
                dCold, dMu, inx, iny, inz, invDx2, invDy2, invDz2, gamma,
                polyA, polyB);
            cahnHilliardUpdateKernel<true><<<grid, block>>>(
                dNew, dCold, dMu, inx, iny, inz, dtD, invDx2, invDy2, invDz2);
        } else {
            computeChemicalPotentialKernel<false><<<grid, block>>>(
                dCold, dMu, inx, iny, inz, invDx2, invDy2, invDz2, gamma,
                polyA, polyB);
            cahnHilliardUpdateKernel<false><<<grid, block>>>(
                dNew, dCold, dMu, inx, iny, inz, dtD, invDx2, invDy2, invDz2);
        }
        std::swap(dCold, dNew);
    }

    CUDA_CHECK(cudaEventRecord(stopEv));
    CUDA_CHECK(cudaEventSynchronize(stopEv));
    float elapsedMs = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsedMs, startEv, stopEv));
    CUDA_CHECK(cudaGetLastError());

    const double seconds = elapsedMs / 1000.0;
    printf("Computation time: %.3f ms\n", static_cast<double>(elapsedMs));
    const double cellUpdates = static_cast<double>(gridSize) * iterations;
    const double mcups =
        (seconds > 0.0) ? cellUpdates / seconds / 1e6 : 0.0;
    printf("Performance: %.3f MCellUpdates/s\n", mcups);

    // Copy the final field back only if it is actually consumed.
    std::vector<double> cold;
    if (printResults || validate) {
        cold.resize(gridSize);
        CUDA_CHECK(cudaMemcpy(cold.data(), dCold, bytes, cudaMemcpyDeviceToHost));
        if (printResults) {
            print_results(cold, "Concentration");
        }
    }

    CUDA_CHECK(cudaEventDestroy(startEv));
    CUDA_CHECK(cudaEventDestroy(stopEv));
    CUDA_CHECK(cudaFree(dCold));
    CUDA_CHECK(cudaFree(dNew));
    CUDA_CHECK(cudaFree(dMu));

    if (validate) {
        printf("Validating result...\n");
        const bool valid = validateResult(cold, nx, ny, nz);
        if (valid) {
            printf("Validation: PASSED\n");
            return 0;
        }
        printf("Validation: FAILED\n");
        return 1;
    }

    return 0;
}
