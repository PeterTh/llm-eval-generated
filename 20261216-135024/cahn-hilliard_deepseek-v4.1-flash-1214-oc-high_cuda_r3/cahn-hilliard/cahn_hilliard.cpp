#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "../common/results_output.hpp"

#define CUDA_CHECK(call)                                                                 \
    do {                                                                                 \
        cudaError_t err = (call);                                                        \
        if (err != cudaSuccess) {                                                        \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,             \
                    cudaGetErrorString(err));                                            \
            exit(1);                                                                     \
        }                                                                                \
    } while (0)

// 3D index calculation
__host__ __device__ inline constexpr size_t idx3(const size_t x, const size_t y, const size_t z, const size_t nx, const size_t ny) noexcept {
    return z * (nx * ny) + y * nx + x;
}

// Tile configuration for shared-memory kernels
constexpr int kBlockX = 16;
constexpr int kBlockY = 8;
constexpr int kBlockZ = 4;
constexpr int kTileX = kBlockX + 2;
constexpr int kTileY = kBlockY + 2;
constexpr int kTileZ = kBlockZ + 2;

// Compute Laplacian from the seven stencil values (device)
template <bool UnitSpacing>
__device__ __forceinline__ double laplacianFromValues(const double c0,
                                                      const double cxp, const double cxn,
                                                      const double cyp, const double cyn,
                                                      const double czp, const double czn,
                                                      const double dx2, const double dy2,
                                                      const double dz2) {
    // Match the host compiler's contraction pattern exactly:
    // ((neighbor + neighbor) - 2 * center) / h^2
    const double sx = __fma_rn(-2.0, c0, __dadd_rn(cxp, cxn));
    const double sy = __fma_rn(-2.0, c0, __dadd_rn(cyp, cyn));
    const double sz = __fma_rn(-2.0, c0, __dadd_rn(czp, czn));

    const double cxx = UnitSpacing ? sx : __ddiv_rn(sx, dx2);
    const double cyy = UnitSpacing ? sy : __ddiv_rn(sy, dy2);
    const double czz = UnitSpacing ? sz : __ddiv_rn(sz, dz2);

    return __dadd_rn(__dadd_rn(cxx, cyy), czz);
}

// Compute chemical potential (device kernel)
template <bool UnitSpacing>
__global__ void computeChemicalPotentialKernel(const double* __restrict__ c,
                                               double* __restrict__ mu,
                                               const size_t nx, const size_t ny, const size_t nz,
                                               const double dx2, const double dy2, const double dz2,
                                               const double gamma, const double e_AA,
                                               const double e_BB, const double e_AB) {
    __shared__ double tile[kTileZ][kTileY][kTileX];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tz = threadIdx.z;
    const int tid = (tz * kBlockY + ty) * kBlockX + tx;

    const size_t base_x = static_cast<size_t>(blockIdx.x) * kBlockX;
    const size_t base_y = static_cast<size_t>(blockIdx.y) * kBlockY;
    const size_t base_z = static_cast<size_t>(blockIdx.z) * kBlockZ;

    // Cooperative load of the halo tile with clamped boundary indexing
    constexpr int loadCount = kTileX * kTileY * kTileZ;
    constexpr int threadsPerBlock = kBlockX * kBlockY * kBlockZ;
    for (int i = tid; i < loadCount; i += threadsPerBlock) {
        const int ix = i % kTileX;
        const int iy = (i / kTileX) % kTileY;
        const int iz = i / (kTileX * kTileY);

        long long gx = static_cast<long long>(base_x) + ix - 1;
        long long gy = static_cast<long long>(base_y) + iy - 1;
        long long gz = static_cast<long long>(base_z) + iz - 1;
        gx = gx < 0 ? 0 : (gx >= static_cast<long long>(nx) ? static_cast<long long>(nx) - 1 : gx);
        gy = gy < 0 ? 0 : (gy >= static_cast<long long>(ny) ? static_cast<long long>(ny) - 1 : gy);
        gz = gz < 0 ? 0 : (gz >= static_cast<long long>(nz) ? static_cast<long long>(nz) - 1 : gz);

        tile[iz][iy][ix] = c[idx3(static_cast<size_t>(gx), static_cast<size_t>(gy), static_cast<size_t>(gz), nx, ny)];
    }
    __syncthreads();

    const size_t x = base_x + tx;
    const size_t y = base_y + ty;
    const size_t z = base_z + tz;
    if (x >= nx || y >= ny || z >= nz) return;

    const size_t idx = idx3(x, y, z, nx, ny);
    const double cv = tile[tz + 1][ty + 1][tx + 1];

    const double t1 = __dsub_rn(cv, 1.0);
    const double t2 = __dadd_rn(cv, 1.0);
    const double cv2 = __dmul_rn(cv, cv);
    const double two_cv = __dadd_rn(cv, cv);
    const double limb = __dmul_rn(t1, e_BB);
    double p = __fma_rn(t2, e_AA, limb);
    const double three_cv = __dmul_rn(cv, 3.0);
    p = __fma_rn(-two_cv, e_AB, p);
    p = __fma_rn(p, 4.5, three_cv);
    const double mu_chem = __fma_rn(cv2, cv, p);

    const double lap = laplacianFromValues<UnitSpacing>(
        cv,
        tile[tz + 1][ty + 1][tx + 2], tile[tz + 1][ty + 1][tx],
        tile[tz + 1][ty + 2][tx + 1], tile[tz + 1][ty][tx + 1],
        tile[tz + 2][ty + 1][tx + 1], tile[tz][ty + 1][tx + 1],
        dx2, dy2, dz2);

    mu[idx] = __fma_rn(-lap, gamma, mu_chem);
}

// Cahn-Hilliard update step (device kernel)
template <bool UnitSpacing>
__global__ void cahnHilliardUpdateKernel(double* __restrict__ cnew,
                                         const double* __restrict__ cold,
                                         const double* __restrict__ mu,
                                         const size_t nx, const size_t ny, const size_t nz,
                                         const double D, const double dt,
                                         const double dx2, const double dy2, const double dz2) {
    __shared__ double tile[kTileZ][kTileY][kTileX];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tz = threadIdx.z;
    const int tid = (tz * kBlockY + ty) * kBlockX + tx;

    const size_t base_x = static_cast<size_t>(blockIdx.x) * kBlockX;
    const size_t base_y = static_cast<size_t>(blockIdx.y) * kBlockY;
    const size_t base_z = static_cast<size_t>(blockIdx.z) * kBlockZ;

    // Cooperative load of the halo tile with clamped boundary indexing
    constexpr int loadCount = kTileX * kTileY * kTileZ;
    constexpr int threadsPerBlock = kBlockX * kBlockY * kBlockZ;
    for (int i = tid; i < loadCount; i += threadsPerBlock) {
        const int ix = i % kTileX;
        const int iy = (i / kTileX) % kTileY;
        const int iz = i / (kTileX * kTileY);

        long long gx = static_cast<long long>(base_x) + ix - 1;
        long long gy = static_cast<long long>(base_y) + iy - 1;
        long long gz = static_cast<long long>(base_z) + iz - 1;
        gx = gx < 0 ? 0 : (gx >= static_cast<long long>(nx) ? static_cast<long long>(nx) - 1 : gx);
        gy = gy < 0 ? 0 : (gy >= static_cast<long long>(ny) ? static_cast<long long>(ny) - 1 : gy);
        gz = gz < 0 ? 0 : (gz >= static_cast<long long>(nz) ? static_cast<long long>(nz) - 1 : gz);

        tile[iz][iy][ix] = mu[idx3(static_cast<size_t>(gx), static_cast<size_t>(gy), static_cast<size_t>(gz), nx, ny)];
    }
    __syncthreads();

    const size_t x = base_x + tx;
    const size_t y = base_y + ty;
    const size_t z = base_z + tz;
    if (x >= nx || y >= ny || z >= nz) return;

    const size_t idx = idx3(x, y, z, nx, ny);
    const double m0 = tile[tz + 1][ty + 1][tx + 1];
    const double lap = laplacianFromValues<UnitSpacing>(
        m0,
        tile[tz + 1][ty + 1][tx + 2], tile[tz + 1][ty + 1][tx],
        tile[tz + 1][ty + 2][tx + 1], tile[tz + 1][ty][tx + 1],
        tile[tz + 2][ty + 1][tx + 1], tile[tz][ty + 1][tx + 1],
        dx2, dy2, dz2);

    const double dtD = __dmul_rn(D, dt);
    cnew[idx] = __fma_rn(lap, dtD, cold[idx]);
}

// Initialize concentration field (device kernel)
__global__ void initializeConcentrationKernel(double* __restrict__ c,
                                              const size_t nx, const size_t ny, const size_t nz) {
    const size_t x = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t y = blockIdx.y * blockDim.y + threadIdx.y;
    const size_t z = blockIdx.z * blockDim.z + threadIdx.z;
    if (x >= nx || y >= ny || z >= nz) return;

    const size_t vol = nx * ny * nz;
    const size_t idx = idx3(x, y, z, nx, ny);
    const size_t linear_id = z * (nx * ny) + y * nx + x;
    const double pseudo = ((((linear_id + 1) * 1299709) % vol) / static_cast<double>(vol));
    c[idx] = -1.0 + 2.0 * pseudo;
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
    const double dx2 = dx * dx;
    const double dy2 = dy * dy;
    const double dz2 = dz * dz;

    size_t gridSize = nx * ny * nz;
    const size_t bytes = gridSize * sizeof(double);

    // Allocate device arrays
    double* cold_d = nullptr;
    double* cnew_d = nullptr;
    double* mu_d = nullptr;
    CUDA_CHECK(cudaMalloc(&cold_d, bytes));
    CUDA_CHECK(cudaMalloc(&cnew_d, bytes));
    CUDA_CHECK(cudaMalloc(&mu_d, bytes));

    // Kernel launch configuration
    const dim3 block(kBlockX, kBlockY, kBlockZ);
    const dim3 grid((nx + block.x - 1) / block.x,
                    (ny + block.y - 1) / block.y,
                    (nz + block.z - 1) / block.z);

    // Initialize concentration field
    printf("Initializing concentration field...\n");
    initializeConcentrationKernel<<<grid, block>>>(cold_d, nx, ny, nz);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    double* cold = cold_d;
    double* cnew = cnew_d;

    // Run simulation
    printf("Running Cahn-Hilliard simulation...\n");
    auto start = std::chrono::high_resolution_clock::now();

    const bool unitSpacing = (dx2 == 1.0) && (dy2 == 1.0) && (dz2 == 1.0);
    for (int t = 0; t < iterations; ++t) {
        // Compute chemical potential
        if (unitSpacing) {
            computeChemicalPotentialKernel<true><<<grid, block>>>(cold, mu_d, nx, ny, nz,
                                                                  dx2, dy2, dz2, gamma, e_AA, e_BB, e_AB);
        } else {
            computeChemicalPotentialKernel<false><<<grid, block>>>(cold, mu_d, nx, ny, nz,
                                                                   dx2, dy2, dz2, gamma, e_AA, e_BB, e_AB);
        }
        CUDA_CHECK(cudaGetLastError());

        // Update concentration
        if (unitSpacing) {
            cahnHilliardUpdateKernel<true><<<grid, block>>>(cnew, cold, mu_d, nx, ny, nz,
                                                            D, dt, dx2, dy2, dz2);
        } else {
            cahnHilliardUpdateKernel<false><<<grid, block>>>(cnew, cold, mu_d, nx, ny, nz,
                                                             D, dt, dx2, dy2, dz2);
        }
        CUDA_CHECK(cudaGetLastError());

        // Swap buffers
        std::swap(cold, cnew);
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    printf("Computation time: %ld ms\n", duration.count());

    // Copy final concentration field back to host
    std::vector<double> c_host(gridSize);
    CUDA_CHECK(cudaMemcpy(c_host.data(), cold, bytes, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(cold_d));
    CUDA_CHECK(cudaFree(cnew_d));
    CUDA_CHECK(cudaFree(mu_d));

    // Calculate performance
    double cellUpdates = (double)gridSize * iterations;
    double mcups = cellUpdates / (duration.count() / 1000.0) / 1e6;
    printf("Performance: %.3f MCellUpdates/s\n", mcups);

    // Print results for external validation
    if (printResults) {
        print_results(c_host, "Concentration");
    }

    // Validation
    if (validate) {
        printf("Validating result...\n");
        bool valid = validateResult(c_host, nx, ny, nz);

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
