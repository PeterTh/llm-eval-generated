#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../common/results_output.hpp"

using Real = double;

void checkCuda(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

__global__ void initializeGrid(Real* first, Real* second, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        // Both buffers retain these values on all six faces for every step.
        first[i] = second[i] = static_cast<Real>(i % 19);
    }
}

constexpr unsigned tileDepth = 8;

unsigned interiorTiles(size_t extent, unsigned width) {
    return extent > 2 ? (extent - 2 + width - 1) / width : 0;
}

__global__ void stencilIteration(const Real* __restrict__ input, Real* __restrict__ output,
                                 unsigned nx, unsigned ny, unsigned nz,
                                 unsigned tilesX, unsigned tilesY) {
    // Flatten the tile grid to avoid the CUDA grid.y and grid.z size limits.
    const unsigned row = blockIdx.x / tilesX;
    const unsigned x = (blockIdx.x % tilesX) * blockDim.x + threadIdx.x + 1;
    const unsigned y = (row % tilesY) * blockDim.y + threadIdx.y + 1;
    const unsigned z = (row / tilesY) * tileDepth + 1;
    if (x >= nx - 1 || y >= ny - 1) return;

    // Warps read contiguous x coordinates. Slide a three-plane window through
    // z so each new plane needs only one new axial load per thread.
    const size_t plane = size_t(nx) * ny;
    size_t i = z * plane + size_t(y) * nx + x;
    Real bottom = input[i - plane];
    Real center = input[i];
    #pragma unroll
    for (unsigned k = 0; k < tileDepth; ++k) {
        if (z + k >= nz - 1) break;
        const Real top = input[i + plane];
        output[i] = (center + input[i - 1] + input[i + 1] + input[i - nx]
                     + input[i + nx] + bottom + top) / 7.0;
        bottom = center;
        center = top;
        i += plane;
    }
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
    
    if (!nx || !ny || !nz || nx > SIZE_MAX / ny / nz / sizeof(Real)) {
        fprintf(stderr, "Invalid grid size\n");
        return 1;
    }
    const size_t gridSize = nx * ny * nz;
    const size_t bytes = gridSize * sizeof(Real);
    Real *input, *output;
    checkCuda(cudaMalloc(&input, bytes));
    checkCuda(cudaMalloc(&output, bytes));

    printf("Initializing grid...\n");
    initializeGrid<<<(gridSize + 255) / 256, 256>>>(input, output, gridSize);
    checkCuda(cudaGetLastError());
    checkCuda(cudaDeviceSynchronize());

    const dim3 block(32, 8);
    const bool hasInterior = nx > 2 && ny > 2 && nz > 2;
    const unsigned tilesX = interiorTiles(nx, block.x);
    const unsigned tilesY = interiorTiles(ny, block.y);
    const unsigned tilesZ = interiorTiles(nz, tileDepth);

    printf("Running stencil computation...\n");
    const auto start = std::chrono::steady_clock::now();
    if (hasInterior) {
        for (int iter = 0; iter < iterations; ++iter) {
            stencilIteration<<<tilesX * tilesY * tilesZ, block>>>(
                input, output, nx, ny, nz, tilesX, tilesY);
            std::swap(input, output);
        }
        checkCuda(cudaGetLastError());
        checkCuda(cudaDeviceSynchronize());
    }
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    printf("Computation time: %.3f ms\n", elapsed.count() * 1000.0);
    const double cellUpdates = hasInterior ? double(nx-2) * (ny-2) * (nz-2) * iterations : 0;
    const double mcups = elapsed.count() > 0 ? cellUpdates / elapsed.count() / 1e6 : 0;
    printf("Performance: %.3f MCellUpdates/s\n", mcups);

    std::vector<Real> finalGrid;
    if (printResults || validate) {
        finalGrid.resize(gridSize);
        // A negative odd count originally selected the untouched zero buffer.
        if (iterations >= 0 || iterations % 2 == 0) {
            checkCuda(cudaMemcpy(finalGrid.data(), input, bytes, cudaMemcpyDeviceToHost));
        }
    }
    checkCuda(cudaFree(output));
    checkCuda(cudaFree(input));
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
