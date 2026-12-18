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

namespace {
constexpr int BX = 16;
constexpr int BY = 8;
constexpr int BZ = 4;
constexpr int SX = BX + 2;
constexpr int SY = BY + 2;
constexpr int SZ = BZ + 2;
constexpr int TILE_SIZE = SX * SY * SZ;

__global__ void stencilKernel(const Real* __restrict__ input,
                              Real* __restrict__ output,
                              const int nx, const int ny, const int nz) {
    __shared__ Real tile[SZ][SY][SX];

    const int tid = threadIdx.x + threadIdx.y * BX + threadIdx.z * BX * BY;
    constexpr int nthreads = BX * BY * BZ;
    const int baseX = blockIdx.x * BX;
    const int baseY = blockIdx.y * BY;
    const int baseZ = blockIdx.z * BZ;
    const size_t slice = static_cast<size_t>(nx) * static_cast<size_t>(ny);

    for (int i = tid; i < TILE_SIZE; i += nthreads) {
        const int lx = i % SX;
        const int rem = i / SX;
        const int ly = rem % SY;
        const int lz = rem / SY;

        const int gx = baseX + lx;
        const int gy = baseY + ly;
        const int gz = baseZ + lz;

        Real v = 0.0;
        if (gx < nx && gy < ny && gz < nz) {
            v = input[static_cast<size_t>(gz) * slice + static_cast<size_t>(gy) * nx + gx];
        }
        tile[lz][ly][lx] = v;
    }
    __syncthreads();

    const int x = baseX + threadIdx.x + 1;
    const int y = baseY + threadIdx.y + 1;
    const int z = baseZ + threadIdx.z + 1;

    if (x < nx - 1 && y < ny - 1 && z < nz - 1) {
        const int lx = threadIdx.x + 1;
        const int ly = threadIdx.y + 1;
        const int lz = threadIdx.z + 1;

        const Real center = tile[lz][ly][lx];
        const Real left = tile[lz][ly][lx - 1];
        const Real right = tile[lz][ly][lx + 1];
        const Real front = tile[lz][ly - 1][lx];
        const Real back = tile[lz][ly + 1][lx];
        const Real bottom = tile[lz - 1][ly][lx];
        const Real top = tile[lz + 1][ly][lx];

        const size_t idx = static_cast<size_t>(z) * slice + static_cast<size_t>(y) * nx + x;
        output[idx] = (center + left + right + front + back + bottom + top) / 7.0;
    }
}

void stencilIterationDevice(const Real* input, Real* output,
                            const size_t nx, const size_t ny, const size_t nz) {
    if (nx <= 2 || ny <= 2 || nz <= 2) return;

    const int ix = static_cast<int>(nx - 2);
    const int iy = static_cast<int>(ny - 2);
    const int iz = static_cast<int>(nz - 2);

    const dim3 block(BX, BY, BZ);
    const dim3 grid((ix + BX - 1) / BX,
                    (iy + BY - 1) / BY,
                    (iz + BZ - 1) / BZ);

    stencilKernel<<<grid, block>>>(input, output,
                                   static_cast<int>(nx),
                                   static_cast<int>(ny),
                                   static_cast<int>(nz));
}

void cudaCheck(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(err));
        std::exit(1);
    }
}
} // namespace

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
    
    // Initialize on the host
    std::vector<Real> grid1(gridSize);
    printf("Initializing grid...\n");
    initializeGrid(grid1, nx, ny, nz);

    // Allocate device grids (double buffering) and upload initial state
    Real* d_grid1 = nullptr;
    Real* d_grid2 = nullptr;
    const size_t bytes = gridSize * sizeof(Real);
    cudaCheck(cudaMalloc(&d_grid1, bytes), "cudaMalloc");
    cudaCheck(cudaMalloc(&d_grid2, bytes), "cudaMalloc");
    cudaCheck(cudaMemcpy(d_grid1, grid1.data(), bytes, cudaMemcpyHostToDevice), "cudaMemcpy H2D");
    cudaCheck(cudaMemcpy(d_grid2, grid1.data(), bytes, cudaMemcpyHostToDevice), "cudaMemcpy H2D");
    
    // Warm up the GPU kernel before timing
    if (iterations > 0) {
        stencilIterationDevice(d_grid2, d_grid1, nx, ny, nz);
        cudaCheck(cudaDeviceSynchronize(), "warmup synchronize");
        cudaCheck(cudaMemcpy(d_grid1, grid1.data(), bytes, cudaMemcpyHostToDevice), "cudaMemcpy H2D warmup restore");
    }

    // Run stencil iterations
    printf("Running stencil computation...\n");
    auto start = std::chrono::high_resolution_clock::now();
    
    Real* in = d_grid1;
    Real* out = d_grid2;
    for (int iter = 0; iter < iterations; ++iter) {
        stencilIterationDevice(in, out, nx, ny, nz);
        std::swap(in, out);
    }
    cudaCheck(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    
    printf("Computation time: %ld ms\n", duration.count());
    
    // Calculate performance metrics
    double cellUpdates = (double)((nx-2) * (ny-2) * (nz-2)) * iterations;
    double mcups = cellUpdates / (duration.count() / 1000.0) / 1e6;  // Million cell updates per second
    printf("Performance: %.3f MCellUpdates/s\n", mcups);
    
    // Copy final results back to host
    std::vector<Real> finalHost(gridSize);
    const Real* finalDevice = (iterations % 2 == 0) ? d_grid1 : d_grid2;
    cudaCheck(cudaMemcpy(finalHost.data(), finalDevice, bytes, cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
    
    // Print results for external validation
    const std::vector<Real>& finalGrid = finalHost;
    if (printResults) {
        print_results(finalGrid, "Grid");
    }
    
    // Validation
    if (validate) {
        printf("Validating result...\n");
        bool valid = validateResult(finalGrid, nx, ny, nz);
        
        if (valid) {
            printf("Validation: PASSED\n");
            cudaFree(d_grid1);
            cudaFree(d_grid2);
            return 0;
        } else {
            printf("Validation: FAILED\n");
            cudaFree(d_grid1);
            cudaFree(d_grid2);
            return 1;
        }
    }
    
    cudaFree(d_grid1);
    cudaFree(d_grid2);
    return 0;
}
