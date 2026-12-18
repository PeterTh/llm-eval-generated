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

constexpr int TILE_X = 32;
constexpr int TILE_Y = 8;
constexpr int SH_X = TILE_X + 2;
constexpr int SH_Y = TILE_Y + 2;

// 3D index calculation
inline constexpr size_t idx3(const size_t x, const size_t y, const size_t z, const size_t nx, const size_t ny) noexcept {
    return z * (nx * ny) + y * nx + x;
}

__global__ void stencilKernel(const Real* __restrict__ input,
                              Real* __restrict__ output,
                              const int nx, const int ny, const int nz) {
    __shared__ Real tile[3][SH_Y][SH_X];

    const int bx = blockIdx.x * TILE_X;
    const int by = blockIdx.y * TILE_Y;
    const int bz = blockIdx.z;

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * TILE_X + tx;
    constexpr int nthreads = TILE_X * TILE_Y;

    constexpr int total = 3 * SH_Y * SH_X;
    for (int t = tid; t < total; t += nthreads) {
        const int lx = t % SH_X;
        const int rem = t / SH_X;
        const int ly = rem % SH_Y;
        const int p = rem / SH_Y;
        const int gx = bx + lx;
        const int gy = by + ly;
        const int gz = bz + p;
        if (gx < nx && gy < ny) {
            tile[p][ly][lx] = input[((size_t)gz * ny + gy) * nx + gx];
        }
    }
    __syncthreads();

    const int gx = bx + tx + 1;
    const int gy = by + ty + 1;
    const int gz = bz + 1;
    if (gx < nx - 1 && gy < ny - 1) {
        const Real sum = tile[1][ty + 1][tx + 1] + tile[1][ty + 1][tx] +
                         tile[1][ty + 1][tx + 2] + tile[1][ty][tx + 1] +
                         tile[1][ty + 2][tx + 1] + tile[0][ty + 1][tx + 1] +
                         tile[2][ty + 1][tx + 1];
        output[((size_t)gz * ny + gy) * nx + gx] = sum / 7.0;
    }
    (void)nz;
}

void initializeGrid(std::vector<Real>& grid, const size_t nx, const size_t ny, const size_t nz) {
    for (size_t z = 0; z < nz; ++z) {
        for (size_t y = 0; y < ny; ++y) {
            for (size_t x = 0; x < nx; ++x) {
                const size_t idx = idx3(x, y, z, nx, ny);
                grid[idx] = (idx % 19) * 1.0;
            }
        }
    }
}

// 7-point stencil computation
void stencilIteration(const std::vector<Real>& input,
                      std::vector<Real>& output,
                      const size_t nx, const size_t ny, const size_t nz) {
    Real* d_in = nullptr;
    Real* d_out = nullptr;
    const size_t gridSize = nx * ny * nz;
    cudaMalloc(&d_in, gridSize * sizeof(Real));
    cudaMalloc(&d_out, gridSize * sizeof(Real));
    cudaMemcpy(d_in, input.data(), gridSize * sizeof(Real), cudaMemcpyHostToDevice);
    cudaMemcpy(d_out, input.data(), gridSize * sizeof(Real), cudaMemcpyHostToDevice);

    if (nx > 2 && ny > 2 && nz > 2) {
        const dim3 block(TILE_X, TILE_Y);
        const dim3 grid((unsigned)((nx - 2 + TILE_X - 1) / TILE_X),
                        (unsigned)((ny - 2 + TILE_Y - 1) / TILE_Y),
                        (unsigned)(nz - 2));
        stencilKernel<<<grid, block>>>(d_in, d_out, (int)nx, (int)ny, (int)nz);
    }
    cudaDeviceSynchronize();
    cudaMemcpy(output.data(), d_out, gridSize * sizeof(Real), cudaMemcpyDeviceToHost);
    cudaFree(d_in);
    cudaFree(d_out);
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

    size_t gridSize = nx * ny * nz;

    // Allocate grids (double buffering)
    std::vector<Real> grid1(gridSize);
    std::vector<Real> grid2(gridSize);

    // Initialize
    printf("Initializing grid...\n");
    initializeGrid(grid1, nx, ny, nz);
    // Boundary values are never modified, so initialize both buffers identically.
    grid2 = grid1;

    Real* d_grid1 = nullptr;
    Real* d_grid2 = nullptr;
    cudaMalloc(&d_grid1, gridSize * sizeof(Real));
    cudaMalloc(&d_grid2, gridSize * sizeof(Real));
    cudaMemcpy(d_grid1, grid1.data(), gridSize * sizeof(Real), cudaMemcpyHostToDevice);
    cudaMemcpy(d_grid2, grid1.data(), gridSize * sizeof(Real), cudaMemcpyHostToDevice);

    // Run stencil iterations
    printf("Running stencil computation...\n");
    auto start = std::chrono::high_resolution_clock::now();

    const bool hasInterior = (nx > 2 && ny > 2 && nz > 2);
    dim3 block(TILE_X, TILE_Y);
    dim3 grid(hasInterior ? (unsigned)((nx - 2 + TILE_X - 1) / TILE_X) : 1u,
              hasInterior ? (unsigned)((ny - 2 + TILE_Y - 1) / TILE_Y) : 1u,
              hasInterior ? (unsigned)(nz - 2) : 1u);

    for (int iter = 0; iter < iterations; ++iter) {
        Real* src = (iter % 2 == 0) ? d_grid1 : d_grid2;
        Real* dst = (iter % 2 == 0) ? d_grid2 : d_grid1;
        if (hasInterior) {
            stencilKernel<<<grid, block>>>(src, dst, (int)nx, (int)ny, (int)nz);
        }
    }
    cudaDeviceSynchronize();

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    printf("Computation time: %ld ms\n", duration.count());

    // Calculate performance metrics
    double cellUpdates = (double)((nx-2) * (ny-2) * (nz-2)) * iterations;
    double mcups = cellUpdates / (duration.count() / 1000.0) / 1e6;  // Million cell updates per second
    printf("Performance: %.3f MCellUpdates/s\n", mcups);

    // Print results for external validation
    std::vector<Real> finalGrid(gridSize);
    cudaMemcpy(finalGrid.data(), (iterations % 2 == 0) ? d_grid1 : d_grid2,
               gridSize * sizeof(Real), cudaMemcpyDeviceToHost);

    cudaFree(d_grid1);
    cudaFree(d_grid2);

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
