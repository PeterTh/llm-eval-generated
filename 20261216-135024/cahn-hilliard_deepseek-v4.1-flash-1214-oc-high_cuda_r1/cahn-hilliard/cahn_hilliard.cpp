#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <vector>

#include "../common/results_output.hpp"

// 3D index calculation
inline constexpr size_t idx3(const size_t x, const size_t y, const size_t z, const size_t nx, const size_t ny) noexcept {
    return z * (nx * ny) + y * nx + x;
}

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err = (call);                                               \
        if (err != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,    \
                    cudaGetErrorString(err));                                   \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

constexpr int BLOCK_X = 16;
constexpr int BLOCK_Y = 8;
constexpr int BLOCK_Z = 8;
constexpr int TILE_X = BLOCK_X + 2;
constexpr int TILE_Y = BLOCK_Y + 2;
constexpr int TILE_Z = BLOCK_Z + 2;

__global__ void initializeConcentrationKernel(double* __restrict__ c, const size_t vol) {
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t linear_id = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         linear_id < vol; linear_id += stride) {
        const double pseudo = ((((linear_id + 1) * 1299709ULL) % vol) / static_cast<double>(vol));
        c[linear_id] = -1.0 + 2.0 * pseudo;
    }
}

__global__ __launch_bounds__(BLOCK_X * BLOCK_Y * BLOCK_Z)
void computeChemicalPotentialKernel(const double* __restrict__ c, double* __restrict__ mu,
                                    const size_t nx, const size_t ny, const size_t nz,
                                    const double dx, const double dy, const double dz,
                                    const double gamma, const double e_AA, const double e_BB,
                                    const double e_AB) {
    __shared__ double tile[TILE_Z][TILE_Y][TILE_X];

    const int bx = static_cast<int>(blockIdx.x) * BLOCK_X;
    const int by = static_cast<int>(blockIdx.y) * BLOCK_Y;
    const int bz = static_cast<int>(blockIdx.z) * BLOCK_Z;

    const int tid = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
    const int nthreads = blockDim.x * blockDim.y * blockDim.z;
    constexpr int tileSize = TILE_Z * TILE_Y * TILE_X;

    for (int i = tid; i < tileSize; i += nthreads) {
        const int lx = i % TILE_X;
        const int rem = i / TILE_X;
        const int ly = rem % TILE_Y;
        const int lz = rem / TILE_Y;

        long long gx = static_cast<long long>(bx) + lx - 1;
        long long gy = static_cast<long long>(by) + ly - 1;
        long long gz = static_cast<long long>(bz) + lz - 1;
        const long long maxX = static_cast<long long>(nx) - 1;
        const long long maxY = static_cast<long long>(ny) - 1;
        const long long maxZ = static_cast<long long>(nz) - 1;
        gx = gx < 0 ? 0 : (gx > maxX ? maxX : gx);
        gy = gy < 0 ? 0 : (gy > maxY ? maxY : gy);
        gz = gz < 0 ? 0 : (gz > maxZ ? maxZ : gz);

        tile[lz][ly][lx] = c[static_cast<size_t>(gz) * (nx * ny) +
                               static_cast<size_t>(gy) * nx + static_cast<size_t>(gx)];
    }
    __syncthreads();

    const long long x = static_cast<long long>(bx) + threadIdx.x;
    const long long y = static_cast<long long>(by) + threadIdx.y;
    const long long z = static_cast<long long>(bz) + threadIdx.z;
    if (x >= static_cast<long long>(nx) || y >= static_cast<long long>(ny) ||
        z >= static_cast<long long>(nz)) {
        return;
    }

    const int sx = threadIdx.x + 1;
    const int sy = threadIdx.y + 1;
    const int sz = threadIdx.z + 1;

    const double cv = tile[sz][sy][sx];
    const double cxx = (tile[sz][sy][sx + 1] + tile[sz][sy][sx - 1] - 2.0 * cv) / (dx * dx);
    const double cyy = (tile[sz][sy + 1][sx] + tile[sz][sy - 1][sx] - 2.0 * cv) / (dy * dy);
    const double czz = (tile[sz + 1][sy][sx] + tile[sz - 1][sy][sx] - 2.0 * cv) / (dz * dz);
    const double lap = cxx + cyy + czz;

    const size_t idx = static_cast<size_t>(z) * (nx * ny) + static_cast<size_t>(y) * nx +
                       static_cast<size_t>(x);
    mu[idx] = 4.5 * ((cv + 1.0) * e_AA + (cv - 1.0) * e_BB - 2.0 * cv * e_AB)
              + 3.0 * cv + cv * cv * cv
              - gamma * lap;
}

__global__ __launch_bounds__(BLOCK_X * BLOCK_Y * BLOCK_Z)
void cahnHilliardUpdateKernel(double* __restrict__ cnew, const double* __restrict__ cold,
                              const double* __restrict__ mu,
                              const size_t nx, const size_t ny, const size_t nz,
                              const double D, const double dt,
                              const double dx, const double dy, const double dz) {
    __shared__ double tile[TILE_Z][TILE_Y][TILE_X];

    const int bx = static_cast<int>(blockIdx.x) * BLOCK_X;
    const int by = static_cast<int>(blockIdx.y) * BLOCK_Y;
    const int bz = static_cast<int>(blockIdx.z) * BLOCK_Z;

    const int tid = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
    const int nthreads = blockDim.x * blockDim.y * blockDim.z;
    constexpr int tileSize = TILE_Z * TILE_Y * TILE_X;

    for (int i = tid; i < tileSize; i += nthreads) {
        const int lx = i % TILE_X;
        const int rem = i / TILE_X;
        const int ly = rem % TILE_Y;
        const int lz = rem / TILE_Y;

        long long gx = static_cast<long long>(bx) + lx - 1;
        long long gy = static_cast<long long>(by) + ly - 1;
        long long gz = static_cast<long long>(bz) + lz - 1;
        const long long maxX = static_cast<long long>(nx) - 1;
        const long long maxY = static_cast<long long>(ny) - 1;
        const long long maxZ = static_cast<long long>(nz) - 1;
        gx = gx < 0 ? 0 : (gx > maxX ? maxX : gx);
        gy = gy < 0 ? 0 : (gy > maxY ? maxY : gy);
        gz = gz < 0 ? 0 : (gz > maxZ ? maxZ : gz);

        tile[lz][ly][lx] = mu[static_cast<size_t>(gz) * (nx * ny) +
                               static_cast<size_t>(gy) * nx + static_cast<size_t>(gx)];
    }
    __syncthreads();

    const long long x = static_cast<long long>(bx) + threadIdx.x;
    const long long y = static_cast<long long>(by) + threadIdx.y;
    const long long z = static_cast<long long>(bz) + threadIdx.z;
    if (x >= static_cast<long long>(nx) || y >= static_cast<long long>(ny) ||
        z >= static_cast<long long>(nz)) {
        return;
    }

    const int sx = threadIdx.x + 1;
    const int sy = threadIdx.y + 1;
    const int sz = threadIdx.z + 1;

    const double mv = tile[sz][sy][sx];
    const double mxx = (tile[sz][sy][sx + 1] + tile[sz][sy][sx - 1] - 2.0 * mv) / (dx * dx);
    const double myy = (tile[sz][sy + 1][sx] + tile[sz][sy - 1][sx] - 2.0 * mv) / (dy * dy);
    const double mzz = (tile[sz + 1][sy][sx] + tile[sz - 1][sy][sx] - 2.0 * mv) / (dz * dz);
    const double lap = mxx + myy + mzz;

    const size_t idx = static_cast<size_t>(z) * (nx * ny) + static_cast<size_t>(y) * nx +
                       static_cast<size_t>(x);
    cnew[idx] = cold[idx] + dt * D * lap;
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
    
    // Physical parameters
    const double dx = 1.0;
    const double dy = 1.0;
    const double dz = 1.0;
    const double dt = 0.01;
    const double e_AA = -(2.0 / 9.0);
    const double e_BB = -(2.0 / 9.0);
    const double e_AB = (2.0 / 9.0);
    const double gamma = 0.5;
    const double D = 1.0;
    
    size_t gridSize = nx * ny * nz;
    
    // Allocate device arrays
    double* d_cold = nullptr;
    double* d_cnew = nullptr;
    double* d_mu = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_cold), gridSize * sizeof(double)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_cnew), gridSize * sizeof(double)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_mu), gridSize * sizeof(double)));
    
    // Initialize concentration field
    printf("Initializing concentration field...\n");
    {
        const unsigned int threads = 256;
        const unsigned int blocks = static_cast<unsigned int>((gridSize + threads - 1) / threads);
        initializeConcentrationKernel<<<blocks, threads>>>(d_cold, gridSize);
        CUDA_CHECK(cudaGetLastError());
    }
    
    // Run simulation
    printf("Running Cahn-Hilliard simulation...\n");
    CUDA_CHECK(cudaDeviceSynchronize());
    auto start = std::chrono::high_resolution_clock::now();
    
    const dim3 block(BLOCK_X, BLOCK_Y, BLOCK_Z);
    const dim3 grid(static_cast<unsigned int>((nx + BLOCK_X - 1) / BLOCK_X),
                    static_cast<unsigned int>((ny + BLOCK_Y - 1) / BLOCK_Y),
                    static_cast<unsigned int>((nz + BLOCK_Z - 1) / BLOCK_Z));
    
    for (int t = 0; t < iterations; ++t) {
        // Compute chemical potential
        computeChemicalPotentialKernel<<<grid, block>>>(
            d_cold, d_mu, nx, ny, nz, dx, dy, dz, gamma, e_AA, e_BB, e_AB);
        
        // Update concentration
        cahnHilliardUpdateKernel<<<grid, block>>>(
            d_cnew, d_cold, d_mu, nx, ny, nz, D, dt, dx, dy, dz);
        
        // Swap buffers
        std::swap(d_cold, d_cnew);
    }
    
    CUDA_CHECK(cudaDeviceSynchronize());
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    
    printf("Computation time: %ld ms\n", duration.count());
    
    // Calculate performance
    double cellUpdates = (double)gridSize * iterations;
    double mcups = cellUpdates / (duration.count() / 1000.0) / 1e6;
    printf("Performance: %.3f MCellUpdates/s\n", mcups);
    
    std::vector<double> cold;
    if (printResults || validate) {
        cold.resize(gridSize);
        CUDA_CHECK(cudaMemcpy(cold.data(), d_cold, gridSize * sizeof(double),
                              cudaMemcpyDeviceToHost));
    }
    
    // Print results for external validation
    if (printResults) {
        print_results(cold, "Concentration");
    }
    
    // Validation
    bool valid = true;
    if (validate) {
        printf("Validating result...\n");
        valid = validateResult(cold, nx, ny, nz);
    }
    
    CUDA_CHECK(cudaFree(d_cold));
    CUDA_CHECK(cudaFree(d_cnew));
    CUDA_CHECK(cudaFree(d_mu));
    
    if (validate) {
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
