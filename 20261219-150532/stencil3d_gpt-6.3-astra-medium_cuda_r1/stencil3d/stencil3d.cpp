#include <algorithm>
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

__global__ void initializeGrid(Real* first, Real* second, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        // Both buffers retain the same fixed boundary throughout the run.
        first[i] = second[i] = Real(i % 19);
    }
}

constexpr unsigned planes = 4;

__global__ void stencilIteration(const Real* __restrict__ input, Real* __restrict__ output,
                                 size_t nx, size_t ny, size_t nz) {
    // Each warp accesses consecutive x coordinates. Slide a three-point
    // window along z so adjacent updates reuse two values in registers.
    const size_t x = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (x == 0 || x >= nx - 1) return;
    const size_t slice = nx * ny;
    for (size_t y = 1 + blockIdx.y * blockDim.y + threadIdx.y;
         y < ny - 1; y += gridDim.y * blockDim.y) {
        for (size_t z = 1 + blockIdx.z * planes; z < nz - 1; z += gridDim.z * planes) {
            size_t i = z * slice + y * nx + x;
            Real bottom = input[i - slice];
            Real center = input[i];
            #pragma unroll
            for (unsigned k = 0; k < planes; ++k, i += slice) {
                if (z + k >= nz - 1) break;
                const Real top = input[i + slice];
                const Real sum = center + input[i - 1] + input[i + 1]
                               + input[i - nx] + input[i + nx] + bottom + top;
                // Correct the reciprocal product with its exact residual.
                // For division by 7 the exact quotient is at least 1/14 ulp
                // from a rounding midpoint, well beyond the correction error.
                constexpr Real reciprocal = 1.0 / 7.0;
                const Real q = sum * reciprocal;
                const Real residual = __fma_rn(-7.0, q, sum);
                output[i] = __fma_rn(residual, reciprocal, q);
                bottom = center;
                center = top;
            }
        }
    }
}

// Reduce the grid to a small set of ranges for host-side validation.
constexpr unsigned threads = 256;
struct Range {
    Real low, high;
};

__global__ void findRanges(const Real* grid, size_t count, Range* ranges) {
    __shared__ Range block[threads];
    const unsigned t = threadIdx.x;
    Range local{INFINITY, -INFINITY};
    for (size_t i = blockIdx.x * threads + t; i < count; i += gridDim.x * threads) {
        const Real value = grid[i];
        if (!isfinite(value)) {
            local = {-INFINITY, INFINITY};
            break;
        }
        local.low = fmin(local.low, value);
        local.high = fmax(local.high, value);
    }
    block[t] = local;
    for (unsigned stride = threads / 2; stride; stride /= 2) {
        __syncthreads();
        if (t < stride) {
            block[t].low = fmin(block[t].low, block[t + stride].low);
            block[t].high = fmax(block[t].high, block[t + stride].high);
        }
    }
    if (t == 0) ranges[blockIdx.x] = block[0];
}

bool validateResult(const Real* grid, size_t count) {
    const unsigned blocks = std::min<size_t>(1024, (count + threads - 1) / threads);
    std::vector<Range> ranges(blocks);
    Range* deviceRanges;
    checkCuda(cudaMalloc(&deviceRanges, blocks * sizeof(Range)));
    findRanges<<<blocks, threads>>>(grid, count, deviceRanges);
    checkCuda(cudaGetLastError());
    checkCuda(cudaMemcpy(ranges.data(), deviceRanges, blocks * sizeof(Range), cudaMemcpyDeviceToHost));
    checkCuda(cudaFree(deviceRanges));

    Real minVal = ranges[0].low;
    Real maxVal = ranges[0].high;
    for (const Range& range : ranges) {
        minVal = std::min(minVal, range.low);
        maxVal = std::max(maxVal, range.high);
    }
    if (!std::isfinite(minVal) || !std::isfinite(maxVal)) {
        printf("Validation failed: found NaN or Inf value\n");
        return false;
    }
    printf("Value range: [%.6f, %.6f]\n", minVal, maxVal);
    
    // After averaging, values should be somewhat bounded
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
    
    if (!nx || nx > SIZE_MAX / ny / nz / sizeof(Real)) {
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

    const bool hasInterior = nx > 2 && ny > 2 && nz > 2;
    const dim3 block(32, 8);
    const dim3 grid((nx + block.x - 1) / block.x,
                    std::min<size_t>((ny + block.y - 3) / block.y, 65535),
                    std::min<size_t>((nz + planes - 3) / planes, 65535));
    cudaEvent_t start, stop;
    checkCuda(cudaEventCreate(&start));
    checkCuda(cudaEventCreate(&stop));
    printf("Running stencil computation...\n");
    checkCuda(cudaEventRecord(start));
    if (hasInterior) {
        for (int iter = 0; iter < iterations; ++iter) {
            stencilIteration<<<grid, block>>>(input, output, nx, ny, nz);
            checkCuda(cudaGetLastError());
            std::swap(input, output);
        }
    }
    checkCuda(cudaEventRecord(stop));
    checkCuda(cudaEventSynchronize(stop));
    float ms;
    checkCuda(cudaEventElapsedTime(&ms, start, stop));
    checkCuda(cudaEventDestroy(start));
    checkCuda(cudaEventDestroy(stop));

    printf("Computation time: %.3f ms\n", ms);
    const double cellUpdates = hasInterior ? double(nx-2) * (ny-2) * (nz-2) * iterations : 0;
    printf("Performance: %.3f MCellUpdates/s\n", ms > 0 ? cellUpdates / (ms * 1000.0) : 0);

    checkCuda(cudaFree(output));
    if (printResults) {
        std::vector<Real> finalGrid(gridSize);
        checkCuda(cudaMemcpy(finalGrid.data(), input, bytes, cudaMemcpyDeviceToHost));
        print_results(finalGrid, "Grid");
    }

    bool valid = true;
    if (validate) {
        printf("Validating result...\n");
        valid = validateResult(input, gridSize);
        printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
    }
    checkCuda(cudaFree(input));
    return valid ? 0 : 1;
}
