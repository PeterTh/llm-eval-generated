#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "../common/results_output.hpp"

using Real = double;

#define CUDA_CHECK(expr)                                                       \
    do {                                                                       \
        cudaError_t err_ = (expr);                                             \
        if (err_ != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #expr, __FILE__,   \
                    __LINE__, cudaGetErrorString(err_));                       \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

// ---------------------------------------------------------------------------
// Device kernels
// ---------------------------------------------------------------------------

__global__ void initKernel(Real* __restrict__ grid, const size_t total) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < total; i += stride) {
        grid[i] = (Real)(i % 19) * 1.0;
    }
}

// Tile sizes
constexpr int BX = 16;
constexpr int BY = 8;
constexpr int BZ = 4;
constexpr int SX = BX + 2;       // +1 halo on each side
constexpr int SY = BY + 2;
constexpr int SZ = BZ + 2;
constexpr int SX_PAD = SX + 1;   // pad x row to reduce shared bank conflicts

__device__ __forceinline__ size_t idx3d(const size_t x, const size_t y,
                                        const size_t z, const size_t nx,
                                        const size_t ny) {
    return (z * ny + y) * nx + x;
}

__device__ __forceinline__ size_t clampCoord(long long v, size_t n) {
    if (v < 0) return 0;
    if ((size_t)v >= n) return n - 1;
    return (size_t)v;
}

__global__ void __launch_bounds__(BX * BY * BZ)
    stencilKernel(const Real* __restrict__ in, Real* __restrict__ out,
                  const size_t nx, const size_t ny, const size_t nz) {
    __shared__ double tile[SZ][SY][SX_PAD];

    const int xi = (int)threadIdx.x;
    const int yi = (int)threadIdx.y;
    const int zi = (int)threadIdx.z;
    const long long gx = (long long)blockIdx.x * BX + xi;
    const long long gy = (long long)blockIdx.y * BY + yi;
    const long long gz = (long long)blockIdx.z * BZ + zi;

    const size_t cx = clampCoord(gx, nx);
    const size_t cy = clampCoord(gy, ny);
    const size_t cz = clampCoord(gz, nz);

    // Main tile
    tile[zi + 1][yi + 1][xi + 1] = in[idx3d(cx, cy, cz, nx, ny)];

    // Halo faces (only face neighbours are needed for a 7-point stencil).
    // Edge threads load the extra plane; coordinates are clamped so that
    // tiles hanging over the domain boundary read a harmless dummy value
    // (those shared cells are never used by a valid interior point).
    if (xi == 0) {
        tile[zi + 1][yi + 1][0] =
            in[idx3d(clampCoord(gx - 1, nx), cy, cz, nx, ny)];
    } else if (xi == BX - 1) {
        tile[zi + 1][yi + 1][SX - 1] =
            in[idx3d(clampCoord(gx + 1, nx), cy, cz, nx, ny)];
    }
    if (yi == 0) {
        tile[zi + 1][0][xi + 1] =
            in[idx3d(cx, clampCoord(gy - 1, ny), cz, nx, ny)];
    } else if (yi == BY - 1) {
        tile[zi + 1][SY - 1][xi + 1] =
            in[idx3d(cx, clampCoord(gy + 1, ny), cz, nx, ny)];
    }
    if (zi == 0) {
        tile[0][yi + 1][xi + 1] =
            in[idx3d(cx, cy, clampCoord(gz - 1, nz), nx, ny)];
    } else if (zi == BZ - 1) {
        tile[SZ - 1][yi + 1][xi + 1] =
            in[idx3d(cx, cy, clampCoord(gz + 1, nz), nx, ny)];
    }
    __syncthreads();

    if (gx >= (long long)nx || gy >= (long long)ny || gz >= (long long)nz)
        return;

    const double center = tile[zi + 1][yi + 1][xi + 1];
    const bool interior = gx > 0 && gy > 0 && gz > 0 &&
                          gx < (long long)nx - 1 && gy < (long long)ny - 1 &&
                          gz < (long long)nz - 1;
    double result;
    if (interior) {
        const double left   = tile[zi + 1][yi + 1][xi];
        const double right  = tile[zi + 1][yi + 1][xi + 2];
        const double front  = tile[zi + 1][yi][xi + 1];
        const double back   = tile[zi + 1][yi + 2][xi + 1];
        const double bottom = tile[zi][yi + 1][xi + 1];
        const double top    = tile[zi + 2][yi + 1][xi + 1];
        // Same summation order as sequential code; division by 7 via
        // correctly-rounded reciprocal+FMA correction (bitwise == sum/7.0).
        const double sum = center + left + right + front + back + bottom + top;
        double q = sum * (1.0 / 7.0);
        q = fma(fma(-7.0, q, sum), (1.0 / 7.0), q);
        result = q;
    } else {
        result = center;  // boundary copy
    }
    out[idx3d((size_t)gx, (size_t)gy, (size_t)gz, nx, ny)] = result;
}

// ---------------------------------------------------------------------------
// Host helpers (validation / usage unchanged in semantics)
// ---------------------------------------------------------------------------

bool validateResult(const std::vector<Real>& grid, [[maybe_unused]] const size_t nx,
                    [[maybe_unused]] const size_t ny, [[maybe_unused]] const size_t nz) {
    for (const auto& val : grid) {
        if (std::isnan(val) || std::isinf(val)) {
            printf("Validation failed: found NaN or Inf value\n");
            return false;
        }
    }
    Real minVal = grid[0];
    Real maxVal = grid[0];
    for (const auto& val : grid) {
        minVal = std::min(minVal, val);
        maxVal = std::max(maxVal, val);
    }
    printf("Value range: [%.6f, %.6f]\n", minVal, maxVal);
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
    size_t ny = 0;
    size_t nz = 0;
    int iterations = 10;
    bool validate = false;
    bool printResults = false;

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
    if (nx == 0 || ny == 0 || nz == 0) {
        printf("Grid dimensions must be positive\n");
        return 1;
    }

    printf("3D Stencil Benchmark\n");
    printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
    printf("Iterations: %d\n", iterations);
    printf("Validation: %s\n", validate ? "enabled" : "disabled");

    const size_t gridSize = nx * ny * nz;
    const size_t bytes = gridSize * sizeof(Real);

    // Allocate two device buffers (double buffering, data stays on GPU).
    Real* d1 = nullptr;
    Real* d2 = nullptr;
    CUDA_CHECK(cudaMalloc(&d1, bytes));
    CUDA_CHECK(cudaMalloc(&d2, bytes));

    printf("Initializing grid...\n");
    {
        unsigned blocks = (unsigned)std::min<size_t>(
            (gridSize + 255) / 256, 8192);
        if (blocks == 0) blocks = 1;
        initKernel<<<blocks, 256>>>(d1, gridSize);
        CUDA_CHECK(cudaGetLastError());
    }

    const dim3 block(BX, BY, BZ);
    const dim3 grid((unsigned)((nx + BX - 1) / BX),
                    (unsigned)((ny + BY - 1) / BY),
                    (unsigned)((nz + BZ - 1) / BZ));

    printf("Running stencil computation...\n");
    Real* cur = d1;
    Real* nxt = d2;
    auto start = std::chrono::high_resolution_clock::now();

    for (int iter = 0; iter < iterations; ++iter) {
        stencilKernel<<<grid, block>>>(cur, nxt, nx, ny, nz);
        Real* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    auto end = std::chrono::high_resolution_clock::now();
    auto durationUs =
        std::chrono::duration_cast<std::chrono::microseconds>(end - start);

    printf("Computation time: %.3f ms\n", durationUs.count() / 1000.0);

    const long long ix = nx > 2 ? (long long)(nx - 2) : 0;
    const long long iy = ny > 2 ? (long long)(ny - 2) : 0;
    const long long iz = nz > 2 ? (long long)(nz - 2) : 0;
    const double cellUpdates = (double)(ix * iy * iz) *
                               (iterations > 0 ? iterations : 0);
    const double secs = durationUs.count() / 1e6;
    const double mcups = secs > 0.0 ? cellUpdates / secs / 1e6 : 0.0;
    printf("Performance: %.3f MCellUpdates/s\n", mcups);

    // Copy final grid back only when it is observable (-r / -v), matching
    // the original's finalGrid selection including the odd-negative case.
    const bool oddNegative = (iterations < 0) && (iterations % 2 != 0);
    if (printResults || validate) {
        std::vector<Real> finalGrid(gridSize, 0.0);
        if (!oddNegative) {
            CUDA_CHECK(cudaMemcpy(finalGrid.data(), cur, bytes,
                                  cudaMemcpyDeviceToHost));
        }
        if (printResults) {
            print_results(finalGrid, "Grid");
        }
        if (validate) {
            printf("Validating result...\n");
            bool valid = validateResult(finalGrid, nx, ny, nz);
            if (valid) {
                printf("Validation: PASSED\n");
                cudaFree(d1);
                cudaFree(d2);
                return 0;
            } else {
                printf("Validation: FAILED\n");
                cudaFree(d1);
                cudaFree(d2);
                return 1;
            }
        }
    }

    cudaFree(d1);
    cudaFree(d2);
    return 0;
}
