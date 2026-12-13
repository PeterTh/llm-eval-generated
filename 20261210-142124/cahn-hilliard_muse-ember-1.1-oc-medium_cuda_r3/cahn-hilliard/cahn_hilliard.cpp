#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "../common/results_output.hpp"

namespace {

void checkCuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(err));
        std::exit(1);
    }
}

// Kernel thread configuration: warp covers 32 contiguous x elements.
constexpr int kBlockX = 32;
constexpr int kBlockY = 8;
constexpr int kBlockZ = 2;

__global__ void __launch_bounds__(kBlockX * kBlockY * kBlockZ)
initializeKernel(double* __restrict__ c, const std::uint64_t vol) {
    const std::uint64_t idx = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::uint64_t stride = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
    for (std::uint64_t i = idx; i < vol; i += stride) {
        const double pseudo =
            static_cast<double>(((i + 1) * 1299709ULL) % vol) / static_cast<double>(vol);
        c[i] = -1.0 + 2.0 * pseudo;
    }
}

// 7-point Laplacian with clamped (replicated-edge) boundary conditions.
// Neighbor offsets encode the clamping, exactly as in the serial code:
// at a boundary the "outside" neighbour is the cell itself.
// Algebraically: sum_dims (neighbour pair)/h^2 - 2*cv*sum_dims(1/h^2).
__device__ __forceinline__ double laplacianClamped(const double* __restrict__ c,
                                                    const std::size_t idx,
                                                    const int dxp, const int dxn,
                                                    const int dyp, const int dyn,
                                                    const int dzp, const int dzn,
                                                    const double invDx2,
                                                    const double invDy2,
                                                    const double invDz2,
                                                    const double centreCoeff) {
    const double cv = __ldg(c + idx);
    const double sx = __ldg(c + idx + dxp) + __ldg(c + idx + dxn);
    const double sy = __ldg(c + idx + dyp) + __ldg(c + idx + dyn);
    const double sz = __ldg(c + idx + dzp) + __ldg(c + idx + dzn);
    return fma(sx, invDx2, fma(sy, invDy2, fma(sz, invDz2, -(cv * centreCoeff))));
}

__global__ void __launch_bounds__(kBlockX * kBlockY * kBlockZ)
chemicalPotentialKernel(const double* __restrict__ c, double* __restrict__ mu,
                        const int nx, const int ny, const int nz,
                        const double invDx2, const double invDy2, const double invDz2,
                        const double centreCoeff, const double gamma,
                        const double polyCoeff, const double polyConst) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;
    if (x >= nx || y >= ny || z >= nz) return;

    const std::size_t idx = (static_cast<std::size_t>(z) * ny + y) * nx + x;
    const int dxp = (x < nx - 1) ? 1 : 0;
    const int dxn = (x > 0) ? -1 : 0;
    const int dyp = (y < ny - 1) ? nx : 0;
    const int dyn = (y > 0) ? -nx : 0;
    const int dzp = (z < nz - 1) ? nx * ny : 0;
    const int dzn = (z > 0) ? -(nx * ny) : 0;

    const double cv = __ldg(c + idx);
    const double lap = laplacianClamped(c, idx, dxp, dxn, dyp, dyn, dzp, dzn,
                                        invDx2, invDy2, invDz2, centreCoeff);
    // Polynomial part expanded once on the host:
    //   4.5*((cv+1)eAA+(cv-1)eBB-2cv*eAB)+3cv+cv^3
    //     = polyCoeff*cv + polyConst + cv^3
    const double poly = fma(cv * cv, cv, fma(polyCoeff, cv, polyConst));
    mu[idx] = fma(-gamma, lap, poly);
}

__global__ void __launch_bounds__(kBlockX * kBlockY * kBlockZ)
updateKernel(double* __restrict__ cnew, const double* __restrict__ cold,
             const double* __restrict__ mu, const int nx, const int ny, const int nz,
             const double coeffDtD, const double invDx2, const double invDy2,
             const double invDz2, const double centreCoeff) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;
    if (x >= nx || y >= ny || z >= nz) return;

    const std::size_t idx = (static_cast<std::size_t>(z) * ny + y) * nx + x;
    const int dxp = (x < nx - 1) ? 1 : 0;
    const int dxn = (x > 0) ? -1 : 0;
    const int dyp = (y < ny - 1) ? nx : 0;
    const int dyn = (y > 0) ? -nx : 0;
    const int dzp = (z < nz - 1) ? nx * ny : 0;
    const int dzn = (z > 0) ? -(nx * ny) : 0;

    const double lap = laplacianClamped(mu, idx, dxp, dxn, dyp, dyn, dzp, dzn,
                                        invDx2, invDy2, invDz2, centreCoeff);
    cnew[idx] = fma(coeffDtD, lap, __ldg(cold + idx));
}

bool validateResult(const std::vector<double>& c) {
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

    const std::size_t gridSize = nx * ny * nz;
    if (gridSize == 0 || nx > 0x7fffffffULL || ny > 0x7fffffffULL || nz > 0x7fffffffULL) {
        printf("Invalid grid size\n");
        return 1;
    }
    if (iterations < 0) iterations = 0;

    // Allocate device buffers (all computation stays on the GPU).
    double* dCold = nullptr;
    double* dNew = nullptr;
    double* dMu = nullptr;
    checkCuda(cudaMalloc(&dCold, gridSize * sizeof(double)), "cudaMalloc cold");
    checkCuda(cudaMalloc(&dNew, gridSize * sizeof(double)), "cudaMalloc new");
    checkCuda(cudaMalloc(&dMu, gridSize * sizeof(double)), "cudaMalloc mu");

    printf("Initializing concentration field...\n");
    {
        const unsigned int initThreads = 256;
        std::uint64_t blocks = (gridSize + initThreads - 1) / initThreads;
        if (blocks > 65535ULL * 16ULL) blocks = 65535ULL * 16ULL;  // grid-stride loop handles the rest
        initializeKernel<<<(unsigned int)blocks, initThreads>>>(
            dCold, static_cast<std::uint64_t>(gridSize));
        checkCuda(cudaGetLastError(), "initializeKernel launch");
    }
    // Complete initialization (and load the modules) before the timed region.
    checkCuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize after init");

    const dim3 block(kBlockX, kBlockY, kBlockZ);
    const dim3 grid(static_cast<unsigned int>((nx + block.x - 1) / block.x),
                    static_cast<unsigned int>((ny + block.y - 1) / block.y),
                    static_cast<unsigned int>((nz + block.z - 1) / block.z));
    const int inx = static_cast<int>(nx);
    const int iny = static_cast<int>(ny);
    const int inz = static_cast<int>(nz);
    const double invDx2 = 1.0 / (dx * dx);
    const double invDy2 = 1.0 / (dy * dy);
    const double invDz2 = 1.0 / (dz * dz);
    const double centreCoeff = 2.0 * (invDx2 + invDy2 + invDz2);
    // Expanded polynomial coefficients (see chemicalPotentialKernel).
    const double polyCoeff = 4.5 * (e_AA + e_BB - 2.0 * e_AB) + 3.0;
    const double polyConst = 4.5 * (e_AA - e_BB);
    const double coeffDtD = dt * D;

    printf("Running Cahn-Hilliard simulation...\n");
    cudaEvent_t startEvent, endEvent;
    checkCuda(cudaEventCreate(&startEvent), "cudaEventCreate start");
    checkCuda(cudaEventCreate(&endEvent), "cudaEventCreate end");
    checkCuda(cudaEventRecord(startEvent), "cudaEventRecord start event");

    for (int t = 0; t < iterations; ++t) {
        chemicalPotentialKernel<<<grid, block>>>(
            dCold, dMu, inx, iny, inz, invDx2, invDy2, invDz2, centreCoeff, gamma,
            polyCoeff, polyConst);
        updateKernel<<<grid, block>>>(dNew, dCold, dMu, inx, iny, inz, coeffDtD,
                                       invDx2, invDy2, invDz2, centreCoeff);
        std::swap(dCold, dNew);
    }

    checkCuda(cudaEventRecord(endEvent), "cudaEventRecord end event");
    checkCuda(cudaEventSynchronize(endEvent), "cudaEventSynchronize end");
    float elapsedMs = 0.0f;
    checkCuda(cudaEventElapsedTime(&elapsedMs, startEvent, endEvent), "cudaEventElapsedTime");
    checkCuda(cudaGetLastError(), "kernel launch");

    printf("Computation time: %ld ms\n", static_cast<long>(elapsedMs + 0.5f));

    const double cellUpdates = static_cast<double>(gridSize) * iterations;
    const double seconds = elapsedMs / 1000.0;
    const double mcups = (seconds > 0.0) ? cellUpdates / seconds / 1e6 : 0.0;
    printf("Performance: %.3f MCellUpdates/s\n", mcups);

    bool valid = true;
    if (printResults || validate) {
        std::vector<double> cold(gridSize);
        checkCuda(cudaMemcpy(cold.data(), dCold, gridSize * sizeof(double),
                             cudaMemcpyDeviceToHost),
                  "cudaMemcpy result");
        if (printResults) {
            print_results(cold, "Concentration");
        }
        if (validate) {
            printf("Validating result...\n");
            valid = validateResult(cold);
        }
    }

    cudaEventDestroy(startEvent);
    cudaEventDestroy(endEvent);
    cudaFree(dCold);
    cudaFree(dNew);
    cudaFree(dMu);

    if (validate) {
        if (valid) {
            printf("Validation: PASSED\n");
            return 0;
        }
        printf("Validation: FAILED\n");
        return 1;
    }
    return 0;
}
