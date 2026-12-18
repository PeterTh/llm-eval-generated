#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "../common/results_output.hpp"

namespace {

constexpr int BX = 8;
constexpr int BY = 8;
constexpr int BZ = 8;
constexpr int NTHREADS = BX * BY * BZ;

// Shared-memory halo tile for the concentration field (radius 2).
constexpr int CHX = BX + 4;
constexpr int CHY = BY + 4;
constexpr int CHZ = BZ + 4;
constexpr int C_TOTAL = CHX * CHY * CHZ;

// Shared-memory tile for the chemical potential (radius 1).
constexpr int MHX = BX + 2;
constexpr int MHY = BY + 2;
constexpr int MHZ = BZ + 2;
constexpr int M_TOTAL = MHX * MHY * MHZ;

inline void checkCuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(err));
        exit(1);
    }
}

__device__ __forceinline__ size_t clampCoord(const long long v, const size_t n) {
    if (v < 0) return 0;
    if (static_cast<size_t>(v) >= n) return n - 1;
    return static_cast<size_t>(v);
}

// Fused Cahn-Hilliard step: computes chemical potential on the block tile
// (including a one-cell halo) directly from the loaded concentration tile,
// then updates the concentration without materializing mu in global memory.
__global__ __launch_bounds__(NTHREADS)
void cahnHilliardStep(const double* __restrict__ cold,
                      double* __restrict__ cnew,
                      const size_t nx, const size_t ny, const size_t nz,
                      const double invDx2, const double invDy2, const double invDz2,
                      const double gamma, const double e_AA, const double e_BB, const double e_AB,
                      const double D, const double dt) {
    __shared__ double sc[CHZ][CHY][CHX];
    __shared__ double smu[MHZ][MHY][MHX];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tz = threadIdx.z;
    const int tid = tx + BX * (ty + BY * tz);

    const long long bx0 = static_cast<long long>(blockIdx.x) * BX;
    const long long by0 = static_cast<long long>(blockIdx.y) * BY;
    const long long bz0 = static_cast<long long>(blockIdx.z) * BZ;
    const size_t strideY = nx;
    const size_t strideZ = nx * ny;

    // Load concentration tile with clamped boundary conditions.
    for (int i = tid; i < C_TOTAL; i += NTHREADS) {
        const int lx = i % CHX;
        const int ly = (i / CHX) % CHY;
        const int lz = i / (CHX * CHY);
        const size_t gx = clampCoord(bx0 + lx - 2, nx);
        const size_t gy = clampCoord(by0 + ly - 2, ny);
        const size_t gz = clampCoord(bz0 + lz - 2, nz);
        sc[lz][ly][lx] = cold[gz * strideZ + gy * strideY + gx];
    }
    __syncthreads();

    // Compute chemical potential for the tile plus halo.
    for (int i = tid; i < M_TOTAL; i += NTHREADS) {
        const int mx = i % MHX;
        const int my = (i / MHX) % MHY;
        const int mz = i / (MHX * MHY);

        const size_t gx = clampCoord(bx0 + mx - 1, nx);
        const size_t gy = clampCoord(by0 + my - 1, ny);
        const size_t gz = clampCoord(bz0 + mz - 1, nz);
        const int clx = static_cast<int>(static_cast<long long>(gx) - bx0) + 2;
        const int cly = static_cast<int>(static_cast<long long>(gy) - by0) + 2;
        const int clz = static_cast<int>(static_cast<long long>(gz) - bz0) + 2;

        const double cv = sc[clz][cly][clx];
        const double cxx = (sc[clz][cly][clx + 1] + sc[clz][cly][clx - 1] - 2.0 * cv) * invDx2;
        const double cyy = (sc[clz][cly + 1][clx] + sc[clz][cly - 1][clx] - 2.0 * cv) * invDy2;
        const double czz = (sc[clz + 1][cly][clx] + sc[clz - 1][cly][clx] - 2.0 * cv) * invDz2;

        smu[mz][my][mx] = 4.5 * ((cv + 1.0) * e_AA + (cv - 1.0) * e_BB - 2.0 * cv * e_AB)
                        + 3.0 * cv + cv * cv * cv
                        - gamma * (cxx + cyy + czz);
    }
    __syncthreads();

    const size_t x = static_cast<size_t>(bx0 + tx);
    const size_t y = static_cast<size_t>(by0 + ty);
    const size_t z = static_cast<size_t>(bz0 + tz);
    if (x < nx && y < ny && z < nz) {
        const int mx = tx + 1;
        const int my = ty + 1;
        const int mz = tz + 1;
        const double m0 = smu[mz][my][mx];
        const double mxx = (smu[mz][my][mx + 1] + smu[mz][my][mx - 1] - 2.0 * m0) * invDx2;
        const double myy = (smu[mz][my + 1][mx] + smu[mz][my - 1][mx] - 2.0 * m0) * invDy2;
        const double mzz = (smu[mz + 1][my][mx] + smu[mz - 1][my][mx] - 2.0 * m0) * invDz2;

        const double cv = sc[tz + 2][ty + 2][tx + 2];
        cnew[z * strideZ + y * strideY + x] = cv + dt * D * (mxx + myy + mzz);
    }
}

} // namespace

// Initialize concentration field
void initializeConcentration(std::vector<double>& c, const size_t nx, const size_t ny, const size_t nz) {
    const size_t vol = nx * ny * nz;

    for (size_t z = 0; z < nz; ++z) {
        for (size_t y = 0; y < ny; ++y) {
            for (size_t x = 0; x < nx; ++x) {
                const size_t idx = z * (nx * ny) + y * nx + x;
                // Generate pseudo-random value in [-1, 1]
                const size_t linear_id = z * (nx * ny) + y * nx + x;
                const double pseudo = ((((linear_id + 1) * 1299709) % vol) / static_cast<double>(vol));
                c[idx] = -1.0 + 2.0 * pseudo;
            }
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

    // Allocate host arrays
    std::vector<double> cold(gridSize);
    std::vector<double> cnew(gridSize);

    // Initialize concentration field
    printf("Initializing concentration field...\n");
    initializeConcentration(cold, nx, ny, nz);

    double* d_cold = nullptr;
    double* d_cnew = nullptr;

    if (gridSize > 0) {
        checkCuda(cudaMalloc(&d_cold, gridSize * sizeof(double)), "cudaMalloc cold");
        checkCuda(cudaMalloc(&d_cnew, gridSize * sizeof(double)), "cudaMalloc cnew");
        checkCuda(cudaMemcpy(d_cold, cold.data(), gridSize * sizeof(double), cudaMemcpyHostToDevice),
                  "cudaMemcpy host to device");
    }

    // Run simulation
    printf("Running Cahn-Hilliard simulation...\n");
    auto start = std::chrono::high_resolution_clock::now();

    if (gridSize > 0) {
        const double invDx2 = 1.0 / (dx * dx);
        const double invDy2 = 1.0 / (dy * dy);
        const double invDz2 = 1.0 / (dz * dz);
        const dim3 block(BX, BY, BZ);
        const dim3 grid(static_cast<unsigned int>((nx + BX - 1) / BX),
                        static_cast<unsigned int>((ny + BY - 1) / BY),
                        static_cast<unsigned int>((nz + BZ - 1) / BZ));

        double* cur = d_cold;
        double* nxt = d_cnew;
        for (int t = 0; t < iterations; ++t) {
            cahnHilliardStep<<<grid, block>>>(cur, nxt, nx, ny, nz,
                                               invDx2, invDy2, invDz2,
                                               gamma, e_AA, e_BB, e_AB, D, dt);
            std::swap(cur, nxt);
        }
        checkCuda(cudaGetLastError(), "kernel launch");
        checkCuda(cudaDeviceSynchronize(), "kernel synchronize");
        // cur points to the latest concentration field
        d_cold = cur;
        d_cnew = nxt;
    }

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    if (gridSize > 0) {
        checkCuda(cudaMemcpy(cold.data(), d_cold, gridSize * sizeof(double), cudaMemcpyDeviceToHost),
                  "cudaMemcpy device to host");
        cudaFree(d_cold);
        cudaFree(d_cnew);
    }

    printf("Computation time: %ld ms\n", duration.count());

    // Calculate performance
    double cellUpdates = (double)gridSize * iterations;
    double mcups = cellUpdates / (duration.count() / 1000.0) / 1e6;
    printf("Performance: %.3f MCellUpdates/s\n", mcups);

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
