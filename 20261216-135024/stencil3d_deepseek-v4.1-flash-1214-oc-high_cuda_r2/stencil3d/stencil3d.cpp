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
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,    \
                    cudaGetErrorString(err));                                   \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

// 3D index calculation
inline constexpr size_t idx3(const size_t x, const size_t y, const size_t z, const size_t nx, const size_t ny) noexcept {
    return z * (nx * ny) + y * nx + x;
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

// Tile dimensions for shared-memory stencil kernel
constexpr int BX = 8;
constexpr int BY = 8;
constexpr int BZ = 8;

// 7-point stencil computation on interior points, using shared memory tiles
__global__ void stencilKernel(const Real* __restrict__ input,
                              Real* __restrict__ output,
                              const int nx, const int ny, const int nz) {
    constexpr int SX = BX + 2;
    constexpr int SY = BY + 2;
    constexpr int SZ = BZ + 2;
    __shared__ Real s[SZ * SY * SX];

    const int baseX = static_cast<int>(blockIdx.x) * BX;
    const int baseY = static_cast<int>(blockIdx.y) * BY;
    const int baseZ = static_cast<int>(blockIdx.z) * BZ;

    const int tid = static_cast<int>(threadIdx.x) +
                    static_cast<int>(threadIdx.y) * BX +
                    static_cast<int>(threadIdx.z) * (BX * BY);
    const int nthreads = BX * BY * BZ;

    // Cooperatively load the tile plus its one-cell halo
    for (int i = tid; i < SX * SY * SZ; i += nthreads) {
        const int lx = i % SX;
        const int ly = (i / SX) % SY;
        const int lz = i / (SX * SY);

        const int gx = baseX + lx - 1;
        const int gy = baseY + ly - 1;
        const int gz = baseZ + lz - 1;

        Real val = 0.0;
        if (gx >= 0 && gx < nx && gy >= 0 && gy < ny && gz >= 0 && gz < nz) {
            val = input[static_cast<size_t>(gz) * ny * nx +
                        static_cast<size_t>(gy) * nx + gx];
        }
        s[(lz * SY + ly) * SX + lx] = val;
    }

    __syncthreads();

    const int x = baseX + static_cast<int>(threadIdx.x);
    const int y = baseY + static_cast<int>(threadIdx.y);
    const int z = baseZ + static_cast<int>(threadIdx.z);

    // Interior points (0 < coordinate < dimension-1)
    if (x >= 1 && x < nx - 1 && y >= 1 && y < ny - 1 && z >= 1 && z < nz - 1) {
        const int lx = static_cast<int>(threadIdx.x) + 1;
        const int ly = static_cast<int>(threadIdx.y) + 1;
        const int lz = static_cast<int>(threadIdx.z) + 1;

        const Real center = s[(lz * SY + ly) * SX + lx];
        const Real left   = s[(lz * SY + ly) * SX + (lx - 1)];
        const Real right  = s[(lz * SY + ly) * SX + (lx + 1)];
        const Real front  = s[(lz * SY + (ly - 1)) * SX + lx];
        const Real back   = s[(lz * SY + (ly + 1)) * SX + lx];
        const Real bottom = s[((lz - 1) * SY + ly) * SX + lx];
        const Real top    = s[((lz + 1) * SY + ly) * SX + lx];

        const size_t idx = static_cast<size_t>(z) * ny * nx +
                           static_cast<size_t>(y) * nx + x;
        output[idx] = (center + left + right + front + back + bottom + top) * (1.0 / 7.0);
    }
}

// Copy boundary values from input to output
__global__ void boundaryKernel(const Real* __restrict__ input,
                               Real* __restrict__ output,
                               const int nx, const int ny, const int nz) {
    const size_t total = static_cast<size_t>(nx) * ny * nz;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total; i += stride) {
        const int x = static_cast<int>(i % nx);
        const int y = static_cast<int>((i / nx) % ny);
        const int z = static_cast<int>(i / (static_cast<size_t>(nx) * ny));
        if (x == 0 || x == nx - 1 || y == 0 || y == ny - 1 ||
            z == 0 || z == nz - 1) {
            output[i] = input[i];
        }
    }
}

void stencilIteration(const Real* d_input, Real* d_output,
                      const size_t nx, const size_t ny, const size_t nz) {
    if (nx < 3 || ny < 3 || nz < 3) {
        const size_t total = nx * ny * nz;
        if (total > 0) {
            CUDA_CHECK(cudaMemcpy(d_output, d_input, total * sizeof(Real),
                                  cudaMemcpyDeviceToDevice));
        }
        return;
    }

    const int inx = static_cast<int>(nx);
    const int iny = static_cast<int>(ny);
    const int inz = static_cast<int>(nz);

    const dim3 block(BX, BY, BZ);
    const dim3 grid((inx + BX - 1) / BX,
                    (iny + BY - 1) / BY,
                    (inz + BZ - 1) / BZ);
    stencilKernel<<<grid, block>>>(d_input, d_output, inx, iny, inz);

    const size_t total = nx * ny * nz;
    const int threads = 256;
    int blocks = static_cast<int>((total + threads - 1) / threads);
    if (blocks > 65535) blocks = 65535;
    boundaryKernel<<<blocks, threads>>>(d_input, d_output, inx, iny, inz);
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
    const size_t bytes = gridSize * sizeof(Real);

    // Allocate grids (double buffering)
    std::vector<Real> grid1(gridSize);
    std::vector<Real> grid2(gridSize);

    // Initialize
    printf("Initializing grid...\n");
    initializeGrid(grid1, nx, ny, nz);

    // Allocate device grids
    Real* d_grid1 = nullptr;
    Real* d_grid2 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_grid1, bytes));
    CUDA_CHECK(cudaMalloc(&d_grid2, bytes));
    CUDA_CHECK(cudaMemcpy(d_grid1, grid1.data(), bytes, cudaMemcpyHostToDevice));

    // Run stencil iterations
    printf("Running stencil computation...\n");
    auto start = std::chrono::high_resolution_clock::now();

    for (int iter = 0; iter < iterations; ++iter) {
        if (iter % 2 == 0) {
            stencilIteration(d_grid1, d_grid2, nx, ny, nz);
        } else {
            stencilIteration(d_grid2, d_grid1, nx, ny, nz);
        }
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    printf("Computation time: %ld ms\n", duration.count());

    // Calculate performance metrics
    double cellUpdates = (double)((nx-2) * (ny-2) * (nz-2)) * iterations;
    double mcups = cellUpdates / (duration.count() / 1000.0) / 1e6;  // Million cell updates per second
    printf("Performance: %.3f MCellUpdates/s\n", mcups);

    // Select final device grid based on iteration parity
    Real* d_final = (iterations % 2 == 0) ? d_grid1 : d_grid2;
    std::vector<Real>& finalGrid = (iterations % 2 == 0) ? grid1 : grid2;
    CUDA_CHECK(cudaMemcpy(finalGrid.data(), d_final, bytes, cudaMemcpyDeviceToHost));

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
            CUDA_CHECK(cudaFree(d_grid1));
            CUDA_CHECK(cudaFree(d_grid2));
            return 0;
        } else {
            printf("Validation: FAILED\n");
            CUDA_CHECK(cudaFree(d_grid1));
            CUDA_CHECK(cudaFree(d_grid2));
            return 1;
        }
    }

    CUDA_CHECK(cudaFree(d_grid1));
    CUDA_CHECK(cudaFree(d_grid2));
    return 0;
}
