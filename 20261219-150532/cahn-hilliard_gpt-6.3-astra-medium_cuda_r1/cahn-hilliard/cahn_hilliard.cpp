#include <algorithm>
#include <chrono>
#include <cmath>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "../common/results_output.hpp"

void checkCuda(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

__global__ void initializeConcentration(double* c, size_t volume) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < volume) {
        const double pseudo = ((i + 1) * 1299709 % volume) / static_cast<double>(volume);
        c[i] = -1.0 + 2.0 * pseudo;
    }
}

__device__ double chemicalPotential(double c, double laplacian) {
    constexpr double eAA = -2.0 / 9.0, eBB = -2.0 / 9.0, eAB = 2.0 / 9.0;
    constexpr double gamma = 0.5;
    // Keep the fused operations and rounding order of the optimized CPU expression.
    double energy = fma(c + 1.0, eAA, (c - 1.0) * eBB);
    energy = fma(-2.0 * c, eAB, energy);
    const double bulk = fma(c * c, c, fma(4.5, energy, 3.0 * c));
    return fma(-gamma, laplacian, bulk);
}

constexpr unsigned planes = 2;

// Each thread slides a three-value window through adjacent z planes.
// Both passes use the same clamped, unit-spacing Laplacian.
template<bool potential, typename Index>
__global__ void stencil(const double* __restrict__ input, double* __restrict__ output,
                        unsigned nx, unsigned ny, unsigned nz) {
    const unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= nx) return;
    const Index plane = Index(nx) * ny;
    const unsigned left = x > 0;
    const unsigned right = x + 1 < nx;
    for (unsigned y = blockIdx.y * blockDim.y + threadIdx.y; y < ny;
         y += gridDim.y * blockDim.y) {
        const unsigned down = y > 0 ? nx : 0;
        const unsigned up = y + 1 < ny ? nx : 0;
        for (unsigned z = blockIdx.z * planes; z < nz; z += gridDim.z * planes) {
            Index i = z * plane + Index(y) * nx + x;
            double prev = input[z ? i - plane : i];
            double center = input[i];
            #pragma unroll
            for (unsigned k = 0; k < planes; ++k) {
                if (z + k >= nz) break;
                const double next = z + k + 1 < nz ? input[i + plane] : center;
                const double xx = input[i + right] + input[i - left] - 2.0 * center;
                const double yy = input[i + up] + input[i - down] - 2.0 * center;
                const double zz = next + prev - 2.0 * center;
                const double lap = xx + yy + zz;
                if constexpr (potential) {
                    output[i] = chemicalPotential(center, lap);
                } else {
                    // Only this thread reads and writes this concentration cell.
                    constexpr double dt = 0.01, D = 1.0;
                    output[i] = fma(dt * D, lap, output[i]);
                }
                prev = center;
                center = next;
                i += plane;
            }
        }
    }
}

template<typename Index>
void simulate(double* c, double* mu, unsigned nx, unsigned ny, unsigned nz,
              dim3 grid, dim3 block, int iterations) {
    for (int t = 0; t < iterations; ++t) {
        // Stream ordering makes the complete potential field visible to the update.
        stencil<true, Index><<<grid, block>>>(c, mu, nx, ny, nz);
        stencil<false, Index><<<grid, block>>>(mu, c, nx, ny, nz);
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
    
    if (!nx || nx > INT_MAX || ny > INT_MAX || nz > INT_MAX ||
        nx * ny > SIZE_MAX / sizeof(double) / nz) {
        fprintf(stderr, "Invalid grid dimensions\n");
        return 1;
    }
    const size_t gridSize = nx * ny * nz;
    const size_t bytes = gridSize * sizeof(double);
    double *c, *mu;
    checkCuda(cudaMalloc(&c, bytes));
    checkCuda(cudaMalloc(&mu, bytes));

    printf("Initializing concentration field...\n");
    initializeConcentration<<<(gridSize + 255) / 256, 256>>>(c, gridSize);
    checkCuda(cudaGetLastError());
    checkCuda(cudaDeviceSynchronize());

    const dim3 block = nx < 16 ? dim3(8, 16) : dim3(32, 4);
    const dim3 grid((nx + block.x - 1) / block.x,
                    std::min<size_t>(65535, (ny + block.y - 1) / block.y),
                    std::min<size_t>(65535, (nz + planes - 1) / planes));
    printf("Running Cahn-Hilliard simulation...\n");
    const auto start = std::chrono::steady_clock::now();
    // Use compact indices whenever every cell offset fits in 32 bits.
    if (gridSize <= UINT_MAX) {
        simulate<unsigned>(c, mu, nx, ny, nz, grid, block, iterations);
    } else {
        simulate<size_t>(c, mu, nx, ny, nz, grid, block, iterations);
    }
    checkCuda(cudaGetLastError());
    checkCuda(cudaDeviceSynchronize());
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    printf("Computation time: %.3f ms\n", elapsed.count() * 1000.0);
    const double mcups = double(gridSize) * iterations / elapsed.count() / 1e6;
    printf("Performance: %.3f MCellUpdates/s\n", mcups);

    std::vector<double> cold;
    if (printResults || validate) {
        cold.resize(gridSize);
        checkCuda(cudaMemcpy(cold.data(), c, bytes, cudaMemcpyDeviceToHost));
    }
    checkCuda(cudaFree(mu));
    checkCuda(cudaFree(c));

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
