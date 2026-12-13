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

#define CUDA_CHECK(x) do { \
    cudaError_t err_ = (x); \
    if (err_ != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err_)); \
        exit(1); \
    } \
} while (0)

// ---------------------------------------------------------------------------
// Device kernels
// ---------------------------------------------------------------------------

__global__ void initKernel(Real* __restrict__ grid, const size_t n) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t idx = blockIdx.x * (size_t)blockDim.x + threadIdx.x; idx < n; idx += stride) {
        grid[idx] = (Real)(idx % 19) * 1.0;
    }
}

// One thread per grid cell; the 32-thread x-dimension keeps accesses
// coalesced, and neighbour values are served from L1/L2 via __ldg.
// Arithmetic (operand order and division by 7.0) is preserved exactly.
constexpr int BX = 32;
constexpr int BY = 8;
constexpr int BZ = 2;

__global__ void __launch_bounds__(512)
stencilKernel(const Real* __restrict__ input,
              Real* __restrict__ output,
              const int nx, const int ny, const int nz) {
    const int gx = blockIdx.x * blockDim.x + threadIdx.x;
    const int gy = blockIdx.y * blockDim.y + threadIdx.y;
    const int gz = blockIdx.z * blockDim.z + threadIdx.z;
    if (gx >= nx || gy >= ny || gz >= nz) return;
    const size_t plane = (size_t)nx * (size_t)ny;
    const size_t idx = (size_t)gz * plane + (size_t)gy * (size_t)nx + (size_t)gx;
    if (gx == 0 || gx == nx - 1 || gy == 0 || gy == ny - 1 || gz == 0 || gz == nz - 1) {
        output[idx] = __ldg(input + idx);
        return;
    }
    const Real center = __ldg(input + idx);
    const Real left   = __ldg(input + idx - 1);
    const Real right  = __ldg(input + idx + 1);
    const Real front  = __ldg(input + idx - nx);
    const Real back   = __ldg(input + idx + nx);
    const Real bottom = __ldg(input + idx - plane);
    const Real top    = __ldg(input + idx + plane);
    output[idx] = (center + left + right + front + back + bottom + top) / 7.0;
}

// ---------------------------------------------------------------------------
// Host side (validation / CLI kept semantically identical to the original)
// ---------------------------------------------------------------------------

bool validateResult(const std::vector<Real>& grid, [[maybe_unused]] const size_t nx, [[maybe_unused]] const size_t ny, [[maybe_unused]] const size_t nz) {
    for (const auto& val : grid) {
        if (std::isnan(val) || std::isinf(val)) {
            printf("Validation failed: found NaN or Inf value\n");
            return false;
        }
    }

    Real minVal = grid[0];
    Real maxVal = grid[0];
    for (const auto& val : grid) {
        minVal = std::min(minVal, val);
        maxVal = std::max(maxVal, val);
    }

    printf("Value range: [%.6f, %.6f]\n", minVal, maxVal);

    if (maxVal > 1e6 || minVal < -1e6) {
        printf("Validation failed: values out of expected range\n");
        return false;
    }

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
    size_t nx = 128;
    size_t ny = 0;
    size_t nz = 0;
    int iterations = 10;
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

    printf("3D Stencil Benchmark\n");
    printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
    printf("Iterations: %d\n", iterations);
    printf("Validation: %s\n", validate ? "enabled" : "disabled");

    const size_t gridSize = nx * ny * nz;

    CUDA_CHECK(cudaSetDevice(0));

    Real* dGrid1 = nullptr;
    Real* dGrid2 = nullptr;
    if (gridSize > 0) {
        CUDA_CHECK(cudaMalloc(&dGrid1, gridSize * sizeof(Real)));
        CUDA_CHECK(cudaMalloc(&dGrid2, gridSize * sizeof(Real)));

        printf("Initializing grid...\n");
        const size_t initThreads = 256;
        const size_t initBlocks = (gridSize + initThreads - 1) / initThreads;
        if (initBlocks > 0)
            initKernel<<<(unsigned)std::min<size_t>(initBlocks, 65535), (unsigned)initThreads>>>(
                dGrid1, gridSize);
        // initKernel uses a grid-stride loop; the (capped) block count is
        // sufficient for correctness for any grid size.
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    printf("Running stencil computation...\n");

    Real* inGrid = dGrid1;
    Real* outGrid = dGrid2;

    const dim3 block(BX, BY, BZ);
    const dim3 grid((unsigned)((nx + BX - 1) / BX),
                    (unsigned)((ny + BY - 1) / BY),
                    (unsigned)((nz + BZ - 1) / BZ));

    auto start = std::chrono::high_resolution_clock::now();

    for (int iter = 0; iter < iterations; ++iter) {
        if (gridSize > 0) {
            stencilKernel<<<grid, block>>>(inGrid, outGrid,
                                           (int)nx, (int)ny, (int)nz);
        }
        std::swap(inGrid, outGrid);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    auto end = std::chrono::high_resolution_clock::now();
    auto durationUs = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
    auto durationMs = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();

    printf("Computation time: %ld ms\n", (long)durationMs);

    double cellUpdates = (double)((nx > 2 ? nx - 2 : 0) * (ny > 2 ? ny - 2 : 0) * (nz > 2 ? nz - 2 : 0)) * iterations;
    double secs = durationUs > 0 ? durationUs / 1e6 : 0.0;
    double mcups = secs > 0.0 ? cellUpdates / secs / 1e6 : 0.0;
    printf("Performance: %.3f MCellUpdates/s\n", mcups);

    bool valid = true;
    if (printResults || validate) {
        std::vector<Real> finalGrid(gridSize);
        if (gridSize > 0) {
            CUDA_CHECK(cudaMemcpy(finalGrid.data(), inGrid,
                                  gridSize * sizeof(Real), cudaMemcpyDeviceToHost));
        }
        if (printResults) {
            print_results(finalGrid, "Grid");
        }
        if (validate) {
            printf("Validating result...\n");
            valid = gridSize > 0 ? validateResult(finalGrid, nx, ny, nz) : true;
        }
    }

    if (dGrid1) cudaFree(dGrid1);
    if (dGrid2) cudaFree(dGrid2);

    if (validate) {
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
