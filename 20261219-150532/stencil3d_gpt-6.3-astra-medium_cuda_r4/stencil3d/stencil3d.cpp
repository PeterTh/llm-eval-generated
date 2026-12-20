#include <algorithm>
#include <cuda_runtime.h>
#include <limits>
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
        // Both buffers retain these boundary values throughout the solve.
        first[i] = second[i] = static_cast<Real>(i % 19);
    }
}

constexpr unsigned planes = 4;

// Each warp accesses consecutive x values. Slide a three-value register
// window along z so each step needs only one new axial load.
__global__ void stencilIteration(const Real* __restrict__ input,
                                 Real* __restrict__ output,
                                 unsigned nx, unsigned ny, unsigned nz) {
    const unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x == 0 || x >= nx - 1) return;

    const size_t stride = size_t(nx) * ny;
    for (unsigned y = blockIdx.y * blockDim.y + threadIdx.y + 1;
         y < ny - 1; y += gridDim.y * blockDim.y) {
        for (unsigned z = blockIdx.z * planes + 1; z < nz - 1; z += gridDim.z * planes) {
            size_t i = z * stride + size_t(y) * nx + x;
            Real bottom = input[i - stride];
            Real center = input[i];
            const unsigned steps = min(planes, nz - 1 - z);
            #pragma unroll
            for (unsigned k = 0; k < steps; ++k, i += stride) {
                const Real top = input[i + stride];
                output[i] = (center + input[i - 1] + input[i + 1]
                             + input[i - nx] + input[i + nx] + bottom + top) / 7.0;
                bottom = center;
                center = top;
            }
        }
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
    
    const size_t maxCells = std::numeric_limits<size_t>::max() / sizeof(Real);
    if (!nx || nx > maxCells / ny || nx * ny > maxCells / nz) {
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

    printf("Running stencil computation...\n");
    cudaEvent_t start, end;
    checkCuda(cudaEventCreate(&start));
    checkCuda(cudaEventCreate(&end));
    checkCuda(cudaEventRecord(start));
    double cellUpdates = 0;
    if (nx > 2 && ny > 2 && nz > 2 && iterations > 0) {
        const dim3 block(32, 8);
        const dim3 grid((nx + block.x - 2) / block.x,
                        std::min<size_t>(65535, (ny - 2 + block.y - 1) / block.y),
                        std::min<size_t>(65535, (nz - 2 + planes - 1) / planes));
        // Stream ordering supplies the inter-iteration dependency.
        for (int iter = 0; iter < iterations; ++iter) {
            stencilIteration<<<grid, block>>>(input, output, nx, ny, nz);
            std::swap(input, output);
        }
        checkCuda(cudaGetLastError());
        cellUpdates = double(nx - 2) * (ny - 2) * (nz - 2) * iterations;
    }
    checkCuda(cudaEventRecord(end));
    checkCuda(cudaEventSynchronize(end));
    float milliseconds;
    checkCuda(cudaEventElapsedTime(&milliseconds, start, end));
    checkCuda(cudaEventDestroy(start));
    checkCuda(cudaEventDestroy(end));
    printf("Computation time: %.3f ms\n", milliseconds);
    const double mcups = milliseconds > 0 ? cellUpdates / (milliseconds * 1000.0) : 0;
    printf("Performance: %.3f MCellUpdates/s\n", mcups);

    std::vector<Real> finalGrid;
    if (printResults || validate) {
        finalGrid.resize(gridSize);
        checkCuda(cudaMemcpy(finalGrid.data(), input, bytes, cudaMemcpyDeviceToHost));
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
