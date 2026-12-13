#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "../common/results_output.hpp"

using Real = double;

#define CUDA_CHECK(expr)                                                          \
    do {                                                                          \
        cudaError_t err_ = (expr);                                                \
        if (err_ != cudaSuccess) {                                                \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #expr, __FILE__, \
                         __LINE__, cudaGetErrorString(err_));                     \
            std::exit(1);                                                         \
        }                                                                         \
    } while (0)

// Number of consecutive x-cells computed by one thread (register blocking
// along the contiguous dimension: neighbour values are reused from registers).
constexpr int kVecX = 4;
constexpr int kBlockX = 32;
constexpr int kBlockY = 4;
constexpr int kBlockZ = 2;  // 32*4*2 = 256 threads per block

__global__ void initializeKernel(Real* __restrict__ grid, const unsigned long long n) {
    const unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         idx < n; idx += stride) {
        grid[idx] = static_cast<Real>(idx % 19ull) * 1.0;
    }
}

// Correctly rounded division by 7 (bit-identical to s/7.0) via one
// FMA-based Markstein correction step: much cheaper than a full FP64
// division sequence, which would otherwise bottleneck this memory-bound
// kernel on the GPU.
__device__ __forceinline__ double div7(const double s) {
    constexpr double kInv7 = 1.0 / 7.0;
    const double q = s * kInv7;
    const double r = fma(-7.0, q, s);
    return fma(r, kInv7, q);
}

// 7-point averaging stencil. Interior cells:
//   (center + left + right + front + back + bottom + top) / 7.0
// Boundary cells are copied from the input, exactly as in the serial code.
// The summation order and the division by 7.0 match the original code so
// results are bit-identical (no --use_fast_math is used).
__global__ void __launch_bounds__(kBlockX * kBlockY * kBlockZ)
stencilKernel(const Real* __restrict__ in, Real* __restrict__ out,
              const int nx, const int ny, const int nz, const int plane) {
    const int x0 = (static_cast<int>(blockIdx.x) * kBlockX + threadIdx.x) * kVecX;
    const int y = static_cast<int>(blockIdx.y) * kBlockY + threadIdx.y;
    const int z = static_cast<int>(blockIdx.z) * kBlockZ + threadIdx.z;
    if (y >= ny || z >= nz) return;

    const long long base =
        (long long)z * plane + (long long)y * nx + x0;

    const bool yInterior = (y > 0 && y < ny - 1);
    const bool zInterior = (z > 0 && z < nz - 1);

    // Fast path: the whole vector of cells is interior (neighbours in x are
    // loaded once into registers and reused for adjacent outputs).
    if (yInterior && zInterior && x0 > 0 && x0 + kVecX < nx) {
        Real c[kVecX + 2];
#pragma unroll
        for (int k = 0; k < kVecX + 2; ++k) c[k] = __ldg(in + base - 1 + k);

        Real front[kVecX], back[kVecX], bottom[kVecX], top[kVecX];
#pragma unroll
        for (int k = 0; k < kVecX; ++k) {
            const long long idx = base + k;
            front[k] = __ldg(in + idx - nx);
            back[k] = __ldg(in + idx + nx);
            bottom[k] = __ldg(in + idx - plane);
            top[k] = __ldg(in + idx + plane);
        }
#pragma unroll
        for (int k = 0; k < kVecX; ++k) {
            const Real center = c[k + 1];
            const Real left = c[k];
            const Real right = c[k + 2];
            out[base + k] =
                div7(center + left + right + front[k] + back[k] + bottom[k] + top[k]);
        }
        return;
    }

    // General path (block edges / global boundaries): per-cell checks.
#pragma unroll
    for (int k = 0; k < kVecX; ++k) {
        const int x = x0 + k;
        if (x >= nx) continue;
        const long long idx = base + k;
        if (yInterior && zInterior && x > 0 && x < nx - 1) {
            const Real center = __ldg(in + idx);
            const Real left = __ldg(in + idx - 1);
            const Real right = __ldg(in + idx + 1);
            const Real front = __ldg(in + idx - nx);
            const Real back = __ldg(in + idx + nx);
            const Real bottom = __ldg(in + idx - plane);
            const Real top = __ldg(in + idx + plane);
            out[idx] = div7(center + left + right + front + back + bottom + top);
        } else {
            out[idx] = __ldg(in + idx);  // boundary copy
        }
    }
}

bool validateResult(const std::vector<Real>& grid, [[maybe_unused]] const size_t nx,
                    [[maybe_unused]] const size_t ny, [[maybe_unused]] const size_t nz) {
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
            nx = static_cast<size_t>(std::atoi(argv[++i]));
        } else if (strcmp(argv[i], "-y") == 0 && i + 1 < argc) {
            ny = static_cast<size_t>(std::atoi(argv[++i]));
        } else if (strcmp(argv[i], "-z") == 0 && i + 1 < argc) {
            nz = static_cast<size_t>(std::atoi(argv[++i]));
        } else if (strcmp(argv[i], "-i") == 0 && i + 1 < argc) {
            iterations = std::atoi(argv[++i]);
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

    if (nx == 0 || ny == 0 || nz == 0) {
        printf("Computation time: 0.000 ms\n");
        printf("Performance: 0.000 MCellUpdates/s\n");
        return 0;
    }
    const size_t kMaxInt = static_cast<size_t>(std::numeric_limits<int>::max());
    if (nx > kMaxInt || ny > kMaxInt || nz > kMaxInt ||
        nx * ny > static_cast<size_t>(std::numeric_limits<int>::max())) {
        std::fprintf(stderr, "Grid dimensions too large\n");
        return 1;
    }

    const size_t gridSize = nx * ny * nz;
    const int inx = static_cast<int>(nx);
    const int iny = static_cast<int>(ny);
    const int inz = static_cast<int>(nz);
    const int plane = inx * iny;

    // ---- CUDA setup: pick the device with the most memory -------------------
    int deviceCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    if (deviceCount == 0) {
        std::fprintf(stderr, "No CUDA device found\n");
        return 1;
    }
    int bestDevice = 0;
    size_t bestMem = 0;
    for (int d = 0; d < deviceCount; ++d) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, d) == cudaSuccess &&
            prop.totalGlobalMem > bestMem) {
            bestMem = prop.totalGlobalMem;
            bestDevice = d;
        }
    }
    CUDA_CHECK(cudaSetDevice(bestDevice));

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    // Double buffers, kept resident on the device for all iterations.
    Real* bufA = nullptr;
    Real* bufB = nullptr;
    const size_t bytes = gridSize * sizeof(Real);
    CUDA_CHECK(cudaMalloc(&bufA, bytes));
    CUDA_CHECK(cudaMalloc(&bufB, bytes));

    // Initialize the grid on the device (idx % 19, as in the serial code).
    printf("Initializing grid...\n");
    {
        const unsigned int initBlocks =
            static_cast<unsigned int>(std::min<size_t>((gridSize + 255) / 256, 65535));
        initializeKernel<<<initBlocks, 256, 0, stream>>>(
            bufA, static_cast<unsigned long long>(gridSize));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    const dim3 block(kBlockX, kBlockY, kBlockZ);
    const dim3 grid(
        static_cast<unsigned int>(((nx + kVecX - 1) / kVecX + kBlockX - 1) / kBlockX),
        static_cast<unsigned int>((ny + kBlockY - 1) / kBlockY),
        static_cast<unsigned int>((nz + kBlockZ - 1) / kBlockZ));

    auto launchIteration = [&](const Real* in, Real* out) {
        stencilKernel<<<grid, block, 0, stream>>>(in, out, inx, iny, inz, plane);
    };

    // Capture the whole launch sequence into a CUDA graph when worthwhile
    // (falls back to plain launches on any failure). Capture/instantiation
    // happens before timing, like allocation and initialization; the graph
    // launch itself and all kernel execution are timed.
    cudaGraphExec_t graphExec = nullptr;
    bool useGraph = false;
    Real* cur = bufA;  // buffer holding the current iterate
    if (iterations >= 2) {
        cudaError_t capErr = cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
        if (capErr == cudaSuccess) {
            Real* c = bufA;
            Real* n = bufB;
            for (int iter = 0; iter < iterations; ++iter) {
                launchIteration(c, n);
                std::swap(c, n);
            }
            cudaGraph_t graph = nullptr;
            if (cudaStreamEndCapture(stream, &graph) == cudaSuccess && graph != nullptr) {
                if (cudaGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0) ==
                    cudaSuccess) {
                    useGraph = true;
                    cur = c;
                }
                cudaGraphDestroy(graph);
            }
        }
    }
    if (!useGraph && iterations > 0) {
        // Plain launches are issued inside the timed region below; reset cur.
       cur = bufA;
    }

    printf("Running stencil computation...\n");
    auto start = std::chrono::high_resolution_clock::now();

    if (useGraph) {
        CUDA_CHECK(cudaGraphLaunch(graphExec, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    } else {
        Real* c = bufA;
        Real* n = bufB;
        for (int iter = 0; iter < iterations; ++iter) {
            launchIteration(c, n);
            std::swap(c, n);
        }
        cur = c;
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    auto end = std::chrono::high_resolution_clock::now();
    auto durationUs =
        std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
    const double durationMs = static_cast<double>(durationUs) / 1000.0;

    printf("Computation time: %.3f ms\n", durationMs);

    // Calculate performance metrics
    double cellUpdates = 0.0;
    if (nx > 2 && ny > 2 && nz > 2 && iterations > 0) {
        cellUpdates =
            static_cast<double>((nx - 2) * (ny - 2) * (nz - 2)) * iterations;
    }
    double mcups = (durationUs > 0) ? cellUpdates / (durationUs / 1e6) / 1e6 : 0.0;
    printf("Performance: %.3f MCellUpdates/s\n", mcups);

    // Copy the final grid back only when it is needed for output/validation
    // (after timing, so the timing matches the serial code's semantics).
    std::vector<Real> finalGrid;
    if (printResults || validate) {
        finalGrid.resize(gridSize);
        CUDA_CHECK(cudaMemcpy(finalGrid.data(), cur, bytes, cudaMemcpyDeviceToHost));
        if (printResults) {
            print_results(finalGrid, "Grid");
        }
        if (validate) {
            printf("Validating result...\n");
            bool valid = validateResult(finalGrid, nx, ny, nz);
            if (valid) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
            }
            cudaGraphExecDestroy(graphExec);
            cudaFree(bufA);
            cudaFree(bufB);
            cudaStreamDestroy(stream);
            return valid ? 0 : 1;
        }
    }

    if (graphExec != nullptr) cudaGraphExecDestroy(graphExec);
    cudaFree(bufA);
    cudaFree(bufB);
    cudaStreamDestroy(stream);
    return 0;
}
