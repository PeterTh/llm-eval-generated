#include <algorithm>
#include <chrono>
#include <cuda_runtime.h>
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

// Both buffers start with identical faces. Only interior cells are ever overwritten.
__global__ void initializeGrid(Real* first, Real* second, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        const Real value = i % 19;
        first[i] = value;
        second[i] = value;
    }
}

// For these bounded, normal sums, correct the reciprocal product with its
// residual. The remaining error is O(epsilon^2), while an exact quotient
// by seven is at least 1/14 ulp from a rounding midpoint.
__device__ inline Real divideBySeven(Real sum) {
    constexpr Real reciprocal = 1.0 / 7.0;
    const Real q = sum * reciprocal;
    const Real residual = __fma_rn(-7.0, q, sum);
    return __fma_rn(residual, reciprocal, q);
}

constexpr unsigned planes = 8;

// Each warp accesses consecutive x coordinates. Slide a three-value window
// along z so adjacent outputs reuse their vertical neighbors in registers.
__global__ void stencilIteration(const Real* __restrict__ input, Real* __restrict__ output,
                                 size_t nx, size_t ny, size_t nz) {
    const size_t x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x == 0 || x >= nx - 1) return;
    const size_t pitch = nx * ny;
    for (size_t y = 1 + blockIdx.y * blockDim.y + threadIdx.y;
         y < ny - 1; y += gridDim.y * blockDim.y) {
        for (size_t z = 1 + blockIdx.z * planes; z < nz - 1; z += gridDim.z * planes) {
            size_t i = z * pitch + y * nx + x;
            Real bottom = input[i - pitch];
            Real center = input[i];
            #pragma unroll
            for (unsigned k = 0; k < planes; ++k) {
                if (z + k >= nz - 1) break;
                const Real top = input[i + pitch];
                const Real sum = center + input[i - 1] + input[i + 1] +
                                 input[i - nx] + input[i + nx] + bottom + top;
                output[i] = divideBySeven(sum);
                bottom = center;
                center = top;
                i += pitch;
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
    
    if (!nx || nx > SIZE_MAX / ny || nx * ny > SIZE_MAX / sizeof(Real) / nz) {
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

    printf("Running stencil computation...\n");
    const bool hasInterior = nx > 2 && ny > 2 && nz > 2;
    const auto start = std::chrono::steady_clock::now();
    if (hasInterior) {
        const dim3 threads(32, 8);
        const dim3 blocks((nx + threads.x - 1) / threads.x,
                          std::min<size_t>(65535, (ny - 3) / threads.y + 1),
                          std::min<size_t>(65535, (nz - 3) / planes + 1));
        for (int iter = 0; iter < iterations; ++iter) {
            stencilIteration<<<blocks, threads>>>(input, output, nx, ny, nz);
            std::swap(input, output);
        }
        checkCuda(cudaGetLastError());
        checkCuda(cudaDeviceSynchronize());
    }
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    printf("Computation time: %.3f ms\n", elapsed.count() * 1000.0);

    const double cellUpdates = hasInterior ? double(nx - 2) * (ny - 2) * (nz - 2) * std::max(iterations, 0) : 0;
    const double mcups = elapsed.count() > 0 ? cellUpdates / elapsed.count() / 1e6 : 0;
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
