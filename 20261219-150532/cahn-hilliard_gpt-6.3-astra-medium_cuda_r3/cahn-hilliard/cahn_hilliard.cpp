#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../common/results_output.hpp"

#include <cuda_runtime.h>

static void checkCuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

#define CUDA_CHECK(call) checkCuda((call), #call)

__global__ void initializeConcentration(double* c, size_t volume) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < volume) {
        const double pseudo = ((i + 1) * 1299709 % volume) / static_cast<double>(volume);
        c[i] = -1.0 + 2.0 * pseudo;
    }
}

__device__ inline double potential(double c, double laplacian) {
    constexpr double eAA = -2.0 / 9.0, eBB = -2.0 / 9.0, eAB = 2.0 / 9.0;
    constexpr double gamma = 0.5;
    // Keep the multiply-add grouping of the optimized double-precision expression.
    double energy = fma(c + 1.0, eAA, (c - 1.0) * eBB);
    energy = fma(-2.0 * c, eAB, energy);
    const double bulk = fma(c * c, c, fma(4.5, energy, 3.0 * c));
    return fma(-gamma, laplacian, bulk);
}

// Consecutive threads cover consecutive cells in an xy plane. Stream a short
// column through registers to reuse the two overlapping z neighbors.
template<bool computePotential, int depth>
__global__ void stencil(const double* __restrict__ src, double* __restrict__ dst,
                        unsigned nx, size_t plane, unsigned nz) {
    const size_t xy = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (xy >= plane) return;

    const unsigned x = xy <= UINT_MAX ? unsigned(xy) % nx : xy % nx;
    const unsigned left = x != 0;
    const unsigned right = x + 1 < nx;
    const unsigned down = xy >= nx ? nx : 0;
    const unsigned up = xy + nx < plane ? nx : 0;

    for (unsigned z = blockIdx.y * depth; z < nz; z += gridDim.y * depth) {
        size_t i = xy + z * plane;
        double center = src[i];
        double prev = z ? src[i - plane] : center;
        #pragma unroll
        for (int k = 0; k < depth; ++k, i += plane) {
            if (z + k >= nz) break;
            const double next = z + k + 1 < nz ? src[i + plane] : center;
            // All three grid spacings are one. Clamp each missing neighbor
            // independently, including when a dimension has length one.
            const double xx = src[i + right] + src[i - left] - 2.0 * center;
            const double yy = src[i + up] + src[i - down] - 2.0 * center;
            const double zz = next + prev - 2.0 * center;
            const double lap = xx + yy + zz;
            if constexpr (computePotential) {
                dst[i] = potential(center, lap);
            } else {
                constexpr double dt = 0.01, D = 1.0;
                dst[i] = fma(dt * D, lap, dst[i]);
            }
            prev = center;
            center = next;
        }
    }
}

bool validateResult(const std::vector<double>& c, [[maybe_unused]] const size_t nx, [[maybe_unused]] const size_t ny, [[maybe_unused]] const size_t nz) {
    // Check for NaN or Inf
    for (const auto& val : c) {
        if (std::isnan(val) || std::isinf(val)) {
            printf("Validation failed: found NaN or Inf value\n");
            return false;
        }
    }
    
    // Check if values are in reasonable range for concentration field
    // After Cahn-Hilliard evolution, values should typically remain bounded
    double minVal = c[0];
    double maxVal = c[0];
    for (const auto& val : c) {
        minVal = std::min(minVal, val);
        maxVal = std::max(maxVal, val);
    }
    
    printf("Concentration range: [%.6f, %.6f]\n", minVal, maxVal);
    
    // Values should generally stay within reasonable bounds
    if (maxVal > 10.0 || minVal < -10.0) {
        printf("Validation failed: values out of expected range\n");
        return false;
    }
    
    return true;
}

void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -x <num>     Grid size in X dimension (default: 64)\n");
    printf("  -y <num>     Grid size in Y dimension (default: same as X)\n");
    printf("  -z <num>     Grid size in Z dimension (default: same as X)\n");
    printf("  -i <num>     Number of time steps (default: 20)\n");
    printf("  -v           Enable validation\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

int main(int argc, char** argv) {
    size_t nx = 64;
    size_t ny = 0;
    size_t nz = 0;
    int iterations = 20;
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
    
    printf("Cahn-Hilliard Phase Separation Benchmark\n");
    printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
    printf("Time steps: %d\n", iterations);
    printf("Validation: %s\n", validate ? "enabled" : "disabled");
    
    if (!nx || nx > SIZE_MAX / ny || nx * ny > SIZE_MAX / sizeof(double) / nz) {
        fprintf(stderr, "Invalid grid dimensions\n");
        return 1;
    }
    const size_t plane = nx * ny;
    const size_t gridSize = plane * nz;
    const size_t bytes = gridSize * sizeof(double);
    double *c, *mu;
    CUDA_CHECK(cudaMalloc(&c, bytes));
    CUDA_CHECK(cudaMalloc(&mu, bytes));

    printf("Initializing concentration field...\n");
    initializeConcentration<<<(gridSize + 255) / 256, 256>>>(c, gridSize);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    constexpr unsigned threads = 256, depth = 2;
    const dim3 blocks((plane + threads - 1) / threads,
                      std::min<size_t>((nz + depth - 1) / depth, 65535));
    printf("Running Cahn-Hilliard simulation...\n");
    auto start = std::chrono::steady_clock::now();
    for (int t = 0; t < iterations; ++t) {
        // Stream ordering completes mu before the pointwise update of c.
        stencil<true, depth><<<blocks, threads>>>(c, mu, nx, plane, nz);
        stencil<false, depth><<<blocks, threads>>>(mu, c, nx, plane, nz);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    printf("Computation time: %.3f ms\n", elapsed.count() * 1000.0);
    const double cellUpdates = static_cast<double>(gridSize) * iterations;
    printf("Performance: %.3f MCellUpdates/s\n", cellUpdates / elapsed.count() / 1e6);

    CUDA_CHECK(cudaFree(mu));
    std::vector<double> cold;
    if (printResults || validate) {
        cold.resize(gridSize);
        CUDA_CHECK(cudaMemcpy(cold.data(), c, bytes, cudaMemcpyDeviceToHost));
    }
    CUDA_CHECK(cudaFree(c));

    // Print results for external validation
    if (printResults) {
        print_results(cold, "Concentration");
    }
    
    // Validation
    if (validate) {
        printf("Validating result...\n");
        bool valid = validateResult(cold, nx, ny, nz);
        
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
