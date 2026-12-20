#include <algorithm>
#include <chrono>
#include <cuda_runtime.h>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../common/results_output.hpp"

static void checkCuda(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

__global__ void initializeConcentration(double* c, size_t volume) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < volume) {
        const double pseudo = ((i + 1) * 1299709 % volume) / double(volume);
        c[i] = -1.0 + 2.0 * pseudo;
    }
}

__device__ inline double chemicalPotential(double c, double laplacian) {
    constexpr double e_AA = -2.0 / 9.0, e_BB = -2.0 / 9.0, e_AB = 2.0 / 9.0;
    constexpr double gamma = 0.5;
    // Keep the original grouping and fused multiply-add rounding.
    double energy = fma(c + 1.0, e_AA, (c - 1.0) * e_BB);
    energy = fma(-2.0 * c, e_AB, energy);
    const double local = fma(c * c, c, fma(4.5, energy, 3.0 * c));
    return fma(-gamma, laplacian, local);
}

// Each warp accesses a contiguous row segment. Grid-stride loops cover
// dimensions beyond CUDA's y and z launch limits.
template<bool potential, class Index>
__global__ void stencil(const double* __restrict__ src, double* __restrict__ dst,
                        unsigned nx, unsigned ny, unsigned nz) {
    const unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= nx) return;
    const Index plane = Index(nx) * ny;
    for (unsigned y = blockIdx.y * blockDim.y + threadIdx.y; y < ny;
         y += blockDim.y * gridDim.y) {
        for (unsigned z = blockIdx.z; z < nz; z += gridDim.z) {
            const Index i = z * plane + Index(y) * nx + x;
            const double center = src[i];
            // Unit spacing, with missing neighbors clamped to the center.
            const double xx = src[i + (x + 1 < nx)] + src[i - (x > 0)] - 2.0 * center;
            const double yy = src[i + (y + 1 < ny ? nx : 0)] +
                              src[i - (y ? nx : 0)] - 2.0 * center;
            const double zz = src[i + (z + 1 < nz ? plane : 0)] +
                              src[i - (z ? plane : 0)] - 2.0 * center;
            const double laplacian = xx + yy + zz;
            if constexpr (potential) {
                dst[i] = chemicalPotential(center, laplacian);
            } else {
                constexpr double dt = 0.01, D = 1.0;
                dst[i] = fma(dt * D, laplacian, dst[i]);
            }
        }
    }
}

template<class Index>
void simulate(double* c, double* mu, unsigned nx, unsigned ny, unsigned nz, int iterations) {
    const dim3 block(32, 4);
    const dim3 grid((nx + block.x - 1) / block.x,
                    std::min((ny + block.y - 1) / block.y, 65535u),
                    std::min(nz, 65535u));
    for (int t = 0; t < iterations; ++t) {
        stencil<true, Index><<<grid, block>>>(c, mu, nx, ny, nz);
        // Stream ordering completes mu before any thread updates its own c.
        stencil<false, Index><<<grid, block>>>(mu, c, nx, ny, nz);
    }
    checkCuda(cudaGetLastError());
    checkCuda(cudaDeviceSynchronize());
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

    printf("Running Cahn-Hilliard simulation...\n");
    auto start = std::chrono::steady_clock::now();
    // Use cheaper 32-bit offsets whenever the entire field fits.
    if (gridSize <= UINT_MAX) {
        simulate<unsigned>(c, mu, nx, ny, nz, iterations);
    } else {
        simulate<size_t>(c, mu, nx, ny, nz, iterations);
    }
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
