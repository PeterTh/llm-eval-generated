#include <algorithm>
#include <cuda_runtime.h>
#include <cstdint>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../common/results_output.hpp"

using Real = double;

void checkCuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

#define CUDA_CHECK(call) checkCuda((call), #call)

__global__ void initializeGrid(Real* first, Real* second, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        // Both buffers retain their initial boundary values for all iterations.
        first[i] = second[i] = static_cast<Real>(i % 19);
    }
}

constexpr unsigned planesPerThread = 4;

__global__ void stencilIteration(const Real* __restrict__ input,
                                 Real* __restrict__ output,
                                 unsigned nx, unsigned ny, unsigned nz) {
    // Each warp accesses consecutive x coordinates. Keep the z neighbors in
    // registers as the warp advances through a short stack of planes.
    const unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x == 0 || x >= nx - 1) return;
    const size_t plane = size_t(nx) * ny;
    for (unsigned y = blockIdx.y * blockDim.y + threadIdx.y + 1;
         y < ny - 1; y += gridDim.y * blockDim.y) {
        for (unsigned z = blockIdx.z * planesPerThread + 1;
             z < nz - 1; z += gridDim.z * planesPerThread) {
            size_t i = z * plane + size_t(y) * nx + x;
            Real bottom = input[i - plane];
            Real center = input[i];
            const unsigned steps = min(planesPerThread, nz - 1 - z);
            #pragma unroll
            for (unsigned k = 0; k < planesPerThread; ++k) {
                if (k >= steps) break;
                const Real top = input[i + plane];
                const Real sum = center + input[i - 1] + input[i + 1]
                               + input[i - nx] + input[i + nx] + bottom + top;
                // Correct the reciprocal product with its exact residual.
                // For these bounded sums, sum/7 is at least 1/14 ulp
                // from a rounding midpoint, so the correction rounds exactly.
                constexpr Real reciprocal = 1.0 / 7.0;
                const Real q = sum * reciprocal;
                const Real residual = __fma_rn(-7.0, q, sum);
                output[i] = __fma_rn(residual, reciprocal, q);
                bottom = center;
                center = top;
                i += plane;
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
    
    if (!nx || nx > INT_MAX || ny > INT_MAX || nz > INT_MAX ||
        nx > SIZE_MAX / sizeof(Real) / ny / nz) {
        fprintf(stderr, "Invalid grid dimensions\n");
        return 1;
    }
    const size_t gridSize = nx * ny * nz;
    const size_t bytes = gridSize * sizeof(Real);
    Real *input, *output;
    CUDA_CHECK(cudaMalloc(&input, bytes));
    CUDA_CHECK(cudaMalloc(&output, bytes));

    printf("Initializing grid...\n");
    initializeGrid<<<(gridSize + 255) / 256, 256>>>(input, output, gridSize);
    CUDA_CHECK(cudaGetLastError());

    printf("Running stencil computation...\n");
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    const bool hasInterior = nx > 2 && ny > 2 && nz > 2;
    CUDA_CHECK(cudaEventRecord(start));
    if (hasInterior) {
        const dim3 block(32, 8);
        const dim3 grid((nx - 1 + block.x - 1) / block.x,
                        std::min<size_t>(65535, (ny - 2 + block.y - 1) / block.y),
                        std::min<size_t>(65535, (nz - 2 + planesPerThread - 1) / planesPerThread));
        for (int iter = 0; iter < iterations; ++iter) {
            stencilIteration<<<grid, block>>>(input, output, nx, ny, nz);
            std::swap(input, output);
        }
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float milliseconds;
    CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    printf("Computation time: %.3f ms\n", milliseconds);
    const double cellUpdates = hasInterior && iterations > 0
        ? double(nx - 2) * (ny - 2) * (nz - 2) * iterations : 0.0;
    const double mcups = milliseconds > 0 ? cellUpdates / (milliseconds * 1000.0) : 0.0;
    printf("Performance: %.3f MCellUpdates/s\n", mcups);

    CUDA_CHECK(cudaFree(output));
    std::vector<Real> finalGrid;
    if (printResults || validate) {
        finalGrid.resize(gridSize);
        CUDA_CHECK(cudaMemcpy(finalGrid.data(), input, bytes, cudaMemcpyDeviceToHost));
    }
    CUDA_CHECK(cudaFree(input));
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
