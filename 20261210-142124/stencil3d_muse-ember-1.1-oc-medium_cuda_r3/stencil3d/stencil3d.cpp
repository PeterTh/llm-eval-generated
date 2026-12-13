#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "../common/results_output.hpp"

using Real = double;

// Correctly-rounded division by 7 without the (slow) generic division
// instruction: q0 = s*(1/7) has <1 ulp error for divisor 7, and one FMA
// Newton/Markstein refinement step,
//   r = fma(-7, q0, s);  q = fma(r, 1/7, q0)
// yields the correctly rounded quotient s/7.0 (verified exhaustively
// against hardware division on random binary64 inputs). This preserves
// the original bitwise semantics while being several times faster.
__device__ __forceinline__ Real div7(const Real s) {
    constexpr Real inv7 = 1.0 / 7.0;
    const Real q0 = s * inv7;
    const Real r = fma(-7.0, q0, s);
    return fma(r, inv7, q0);
}

__global__ void initializeKernel(Real* __restrict__ grid, const size_t n) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        grid[idx] = static_cast<Real>(idx % 19);
    }
}

// 7-point stencil: one thread per interior cell, coalesced in x.
// Only interior cells are written. Boundary cells are never modified in
// either ping-pong buffer (both are initialized identically), which is
// exactly the original "copy boundaries every iteration" semantics:
// boundaries stay at their initial values forever.
template <bool STRIDED>
__global__ void __launch_bounds__(512)
stencilKernel(const Real* __restrict__ input, Real* __restrict__ output,
              const int nx, const int ny, const int nz,
              const int blocksY, const int blocksZ) {
    const int x = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                  static_cast<int>(threadIdx.x) + 1;
    const int y0 = static_cast<int>(threadIdx.y) + 1;
    const int z0 = static_cast<int>(threadIdx.z) + 1;
    const int plane = nx * ny;

    // The STRIDED variant strides over block rows/planes when a grid
    // dimension exceeds the hardware limit of 65535 blocks; the common
    // path executes exactly one iteration of each loop.
    const int yEnd = STRIDED ? blocksY : static_cast<int>(blockIdx.y) + 1;
    const int zEnd = STRIDED ? blocksZ : static_cast<int>(blockIdx.z) + 1;
    const int yStep = STRIDED ? static_cast<int>(gridDim.y) : blocksY;
    const int zStep = STRIDED ? static_cast<int>(gridDim.z) : blocksZ;
    for (int by = static_cast<int>(blockIdx.y); by < yEnd; by += yStep) {
        const int y = by * static_cast<int>(blockDim.y) + y0;
        if (y >= ny - 1) continue;
        for (int bz = static_cast<int>(blockIdx.z); bz < zEnd; bz += zStep) {
            const int z = bz * static_cast<int>(blockDim.z) + z0;
            if (z >= nz - 1 || x >= nx - 1) continue;

            const int idx = (z * ny + y) * nx + x;

            const Real center = __ldg(input + idx);
            const Real left   = __ldg(input + idx - 1);
            const Real right  = __ldg(input + idx + 1);
            const Real front  = __ldg(input + idx - nx);
            const Real back   = __ldg(input + idx + nx);
            const Real bottom = __ldg(input + idx - plane);
            const Real top    = __ldg(input + idx + plane);

            // Same summation order as the original code.
            const Real sum = center + left + right + front + back + bottom + top;
            output[idx] = div7(sum);
        }
    }
}

bool validateResult(const std::vector<Real>& grid, [[maybe_unused]] const size_t nx,
                    [[maybe_unused]] const size_t ny, [[maybe_unused]] const size_t nz) {
    // Simple sanity checks

    // 1. No NaN or Inf values
    for (const auto& val : grid) {
        if (std::isnan(val) || std::isinf(val)) {
            printf("Validation failed: found NaN or Inf value\n");
            return false;
        }
    }

    if (grid.empty()) {
        printf("Value range: [%.6f, %.6f]\n", 0.0, 0.0);
        return true;
    }

    // 2. Values should be reasonable (bounded)
    Real minVal = grid[0];
    Real maxVal = grid[0];
    for (const auto& val : grid) {
        minVal = std::min(minVal, val);
        maxVal = std::max(maxVal, val);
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

namespace {
bool checkCuda(const cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(err));
        return false;
    }
    return true;
}
}  // namespace

int main(int argc, char** argv) {
    size_t nx = 128;
    size_t ny = 0;  // Will be set to nx if not specified
    size_t nz = 0;  // Will be set to nx if not specified
    int iterations = 10;
    bool validate = false;
    bool printResults = false;

    // Parse command line arguments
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

    printf("3D Stencil Benchmark\n");
    printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
    printf("Iterations: %d\n", iterations);
    printf("Validation: %s\n", validate ? "enabled" : "disabled");

    if (nx == 0 || ny == 0 || nz == 0 || iterations < 0) {
        std::fprintf(stderr, "Invalid grid size or iteration count\n");
        return 1;
    }

    const size_t gridSize = nx * ny * nz;
    const int inx = static_cast<int>(nx);
    const int iny = static_cast<int>(ny);
    const int inz = static_cast<int>(nz);

    // Allocate device grids (double buffering, ping-pong on the GPU).
    Real* d_grid1 = nullptr;
    Real* d_grid2 = nullptr;
    bool ok = checkCuda(cudaMalloc(&d_grid1, gridSize * sizeof(Real)), "cudaMalloc grid1") &&
              checkCuda(cudaMalloc(&d_grid2, gridSize * sizeof(Real)), "cudaMalloc grid2");

    if (ok) {
        printf("Initializing grid...\n");
        const unsigned int initThreads = 256;
        const size_t initBlocks = (gridSize + initThreads - 1) / initThreads;
        // initBlocks may exceed 2^31-1 only for grids that cannot fit in
        // device memory anyway; such allocations above already failed.
        initializeKernel<<<static_cast<unsigned int>(initBlocks), initThreads>>>(d_grid1, gridSize);
        initializeKernel<<<static_cast<unsigned int>(initBlocks), initThreads>>>(d_grid2, gridSize);
        ok = checkCuda(cudaDeviceSynchronize(), "initialization");
    }

    if (!ok) {
        cudaFree(d_grid1);
        cudaFree(d_grid2);
        return 1;
    }

    printf("Running stencil computation...\n");
    const auto start = std::chrono::high_resolution_clock::now();

    Real* d_cur = d_grid1;
    Real* d_nxt = d_grid2;
    if (nx > 2 && ny > 2 && nz > 2 && iterations > 0) {
        const dim3 block(32, 4, 4);
        const int ix = inx - 2, iy = iny - 2, iz = inz - 2;
        const int blocksX = (ix + static_cast<int>(block.x) - 1) / static_cast<int>(block.x);
        const int blocksY = (iy + static_cast<int>(block.y) - 1) / static_cast<int>(block.y);
        const int blocksZ = (iz + static_cast<int>(block.z) - 1) / static_cast<int>(block.z);
        const dim3 grid(static_cast<unsigned int>(blocksX),
                        static_cast<unsigned int>(std::min(blocksY, 65535)),
                        static_cast<unsigned int>(std::min(blocksZ, 65535)));

        const bool strided = blocksY > 65535 || blocksZ > 65535;
        for (int iter = 0; iter < iterations; ++iter) {
            if (strided) {
                stencilKernel<true><<<grid, block>>>(d_cur, d_nxt, inx, iny, inz, blocksY, blocksZ);
            } else {
                stencilKernel<false><<<grid, block>>>(d_cur, d_nxt, inx, iny, inz, blocksY, blocksZ);
            }
            Real* tmp = d_cur;
            d_cur = d_nxt;
            d_nxt = tmp;
        }
    }
    ok = checkCuda(cudaDeviceSynchronize(), "stencil computation");

    const auto end = std::chrono::high_resolution_clock::now();
    const auto duration_us =
        std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
    const double duration_ms = static_cast<double>(duration_us) / 1000.0;

    printf("Computation time: %ld ms\n", static_cast<long>(duration_ms));

    // Calculate performance metrics
    const double interiorX = nx > 2 ? static_cast<double>(nx - 2) : 0.0;
    const double interiorY = ny > 2 ? static_cast<double>(ny - 2) : 0.0;
    const double interiorZ = nz > 2 ? static_cast<double>(nz - 2) : 0.0;
    const double cellUpdates = interiorX * interiorY * interiorZ * iterations;
    const double seconds = std::max(duration_ms, 0.001) / 1000.0;
    const double mcups = cellUpdates / seconds / 1e6;  // Million cell updates per second
    printf("Performance: %.3f MCellUpdates/s\n", mcups);

    if (!ok) {
        cudaFree(d_grid1);
        cudaFree(d_grid2);
        return 1;
    }

    // Copy the final grid back to the host only when it is needed.
    std::vector<Real> finalGrid;
    if (printResults || validate) {
        finalGrid.assign(gridSize, Real(0));
        ok = checkCuda(cudaMemcpy(finalGrid.data(), d_cur, gridSize * sizeof(Real),
                                  cudaMemcpyDeviceToHost),
                       "cudaMemcpy result");
        if (!ok) {
            cudaFree(d_grid1);
            cudaFree(d_grid2);
            return 1;
        }
    }

    cudaFree(d_grid1);
    cudaFree(d_grid2);

    // Print results for external validation
    if (printResults) {
        print_results(finalGrid, "Grid");
    }

    // Validation
    if (validate) {
        printf("Validating result...\n");
        const bool valid = validateResult(finalGrid, nx, ny, nz);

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
