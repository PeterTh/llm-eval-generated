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

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err = (call);                                               \
        if (err != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,   \
                    cudaGetErrorString(err));                                   \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

static constexpr int TILE_X = 32;
static constexpr int TILE_Y = 8;

__global__ void initializeGridKernel(Real* grid, const size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) {
        grid[i] = (Real)(i % 19);
    }
}

// 7-point stencil over the full grid, using shared-memory tiles for the
// interior points and copying boundary values unchanged.
__global__ void stencilKernel(const Real* __restrict__ input,
                              Real* __restrict__ output,
                              const int nx, const int ny, const int nz) {
    const int z = blockIdx.z;
    const int x0 = blockIdx.x * TILE_X;
    const int y0 = blockIdx.y * TILE_Y;

    // Entire boundary z-planes are pure copies: no shared memory needed.
    if (z == 0 || z == nz - 1) {
        const int gx = x0 + threadIdx.x;
        const int gy = y0 + threadIdx.y;
        if (gx < nx && gy < ny) {
            const size_t p = ((size_t)z * ny + gy) * nx + gx;
            output[p] = input[p];
        }
        return;
    }

    __shared__ Real tile[3][TILE_Y + 2][TILE_X + 2];

    constexpr int SX = TILE_X + 2;
    constexpr int SY = TILE_Y + 2;
    constexpr int TOTAL = SX * SY;
    const int tid = threadIdx.y * TILE_X + threadIdx.x;
    const size_t plane = (size_t)nx * ny;

    for (int k = tid; k < TOTAL; k += TILE_X * TILE_Y) {
        const int sx = k % SX;
        const int sy = k / SX;
        int gx = x0 - 1 + sx;
        int gy = y0 - 1 + sy;
        if (gx < 0) gx = 0;
        if (gx >= nx) gx = nx - 1;
        if (gy < 0) gy = 0;
        if (gy >= ny) gy = ny - 1;
        const size_t p = ((size_t)z * ny + gy) * nx + gx;
        tile[0][sy][sx] = input[p - plane];
        tile[1][sy][sx] = input[p];
        tile[2][sy][sx] = input[p + plane];
    }
    __syncthreads();

    const int gx = x0 + threadIdx.x;
    const int gy = y0 + threadIdx.y;
    if (gx >= nx || gy >= ny) return;

    const size_t p = ((size_t)z * ny + gy) * nx + gx;
    if (gx == 0 || gx == nx - 1 || gy == 0 || gy == ny - 1) {
        output[p] = input[p];
        return;
    }

    const int sx = threadIdx.x + 1;
    const int sy = threadIdx.y + 1;
    const Real center = tile[1][sy][sx];
    const Real left = tile[1][sy][sx - 1];
    const Real right = tile[1][sy][sx + 1];
    const Real front = tile[1][sy - 1][sx];
    const Real back = tile[1][sy + 1][sx];
    const Real bottom = tile[0][sy][sx];
    const Real top = tile[2][sy][sx];

    output[p] = (center + left + right + front + back + bottom + top) / 7.0;
}

bool validateResult(const std::vector<Real>& grid, [[maybe_unused]] const size_t nx, [[maybe_unused]] const size_t ny, [[maybe_unused]] const size_t nz) {
    // Simple sanity checks

    // 1. No NaN or Inf values
    for (const auto& val : grid) {
        if (std::isnan(val) || std::isinf(val)) {
            printf("Validation failed: found NaN or Inf value\n");
            return false;
        }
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

    // Allocate grids (double buffering) on the device
    Real* d_grid1 = nullptr;
    Real* d_grid2 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_grid1, gridSize * sizeof(Real)));
    CUDA_CHECK(cudaMalloc(&d_grid2, gridSize * sizeof(Real)));

    // Initialize
    printf("Initializing grid...\n");
    {
        const int threads = 256;
        const size_t blocks = (gridSize + threads - 1) / threads;
        initializeGridKernel<<<(unsigned int)blocks, threads>>>(d_grid1, gridSize);
        CUDA_CHECK(cudaGetLastError());
    }

    const dim3 block(TILE_X, TILE_Y);
    const dim3 grid((unsigned int)((nx + TILE_X - 1) / TILE_X),
                    (unsigned int)((ny + TILE_Y - 1) / TILE_Y),
                    (unsigned int)nz);

    // Run stencil iterations
    printf("Running stencil computation...\n");
    auto start = std::chrono::high_resolution_clock::now();

    for (int iter = 0; iter < iterations; ++iter) {
        if (iter % 2 == 0) {
            stencilKernel<<<grid, block>>>(d_grid1, d_grid2, (int)nx, (int)ny, (int)nz);
        } else {
            stencilKernel<<<grid, block>>>(d_grid2, d_grid1, (int)nx, (int)ny, (int)nz);
        }
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    printf("Computation time: %ld ms\n", duration.count());

    // Calculate performance metrics
    double cellUpdates = (double)((nx - 2) * (ny - 2) * (nz - 2)) * iterations;
    double mcups = cellUpdates / (duration.count() / 1000.0) / 1e6;  // Million cell updates per second
    printf("Performance: %.3f MCellUpdates/s\n", mcups);

    // Copy final result back to host
    std::vector<Real> finalGrid(gridSize);
    const Real* finalDeviceGrid = (iterations % 2 == 0) ? d_grid1 : d_grid2;
    CUDA_CHECK(cudaMemcpy(finalGrid.data(), finalDeviceGrid, gridSize * sizeof(Real),
                          cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(d_grid1));
    CUDA_CHECK(cudaFree(d_grid2));

    // Print results for external validation
    if (printResults) {
        print_results(finalGrid, "Grid");
    }

    // Validation
    if (validate) {
        printf("Validating result...\n");
        bool valid = validateResult(finalGrid, nx, ny, nz);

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
