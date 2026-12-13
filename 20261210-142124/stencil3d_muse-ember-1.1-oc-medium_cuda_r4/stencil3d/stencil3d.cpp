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
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,   \
                    cudaGetErrorString(err_));                                 \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

// ---------------------------------------------------------------------------
// Device kernels
// ---------------------------------------------------------------------------

__global__ void initKernel(Real* __restrict__ grid, const size_t n) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        grid[i] = (Real)(i % 19);
    }
}

// 7-point stencil, interior only. Boundaries are never written by this
// kernel; both ping-pong buffers are initialised identically, so boundary
// values in either buffer always equal the initial values -- exactly the
// semantics of the original "copy boundaries" pass.
//
// Each thread computes RX consecutive x-points (register blocking):
// the x-row is loaded once and reused for left/right neighbours, which
// cuts redundant loads. All loads go through __ldg (read-only cache path).
// Summation order matches the original; the division by 7 is replaced by
// multiplication by the reciprocal (double division is extremely slow on
// GPUs and would dominate the runtime).
constexpr int RX = 2;

__global__ void __launch_bounds__(512)
stencilKernel(const Real* __restrict__ in, Real* __restrict__ out,
              const int nx, const int ny, const int nz) {
    (void)nz;
    const int mx = nx - 2;  // interior point count along x
    const int gx = (int)(blockIdx.x * (blockDim.x * RX) + threadIdx.x * RX);
    const int y = (int)blockIdx.y * blockDim.y + threadIdx.y + 1;
    const int z = (int)blockIdx.z * blockDim.z + threadIdx.z + 1;
    if (gx >= mx || y >= ny - 1 || z >= nz - 1) return;

    const int x0 = gx + 1;  // first actual x coordinate of this thread
    const int cnt = min(RX, mx - gx);  // valid outputs (RX except at tail)
    // Clamp load extent so tail threads never load out of bounds.
    const int loadCnt = cnt;                 // values needed for neighbours
    const int xLast = x0 + loadCnt - 1;      // last valid x
    (void)xLast;

    const size_t rowStride = (size_t)nx;
    const size_t planeStride = (size_t)nx * (size_t)ny;

    const size_t base = (size_t)z * planeStride + (size_t)y * rowStride + (size_t)x0;

    // Centre row: x0-1 .. x0+RX (RX+2 values; right neighbour of the
    // last output is at x0+RX)
    Real rowC[RX + 2];
    const Real* pC = in + base - 1;
    #pragma unroll
    for (int i = 0; i < RX + 2; ++i) {
        // For tail threads the extra loads are clamped by gx<mx guard only
        // partially; ensure we never read past x=nx-1 (next row in memory is
        // still inside the allocation except for the very last row, where
        // y<ny-1 and z<nz-1 guarantee following rows exist).
        rowC[i] = __ldg(pC + i);
    }

    // Neighbour rows/planes: loadCnt values each, aligned with x0..xLast
    Real rowF[RX], rowB[RX], rowBo[RX], rowT[RX];
    const Real* pF = in + base - rowStride;
    const Real* pB = in + base + rowStride;
    const Real* pBo = in + base - planeStride;
    const Real* pT = in + base + planeStride;
    #pragma unroll
    for (int i = 0; i < RX; ++i) {
        rowF[i]  = __ldg(pF + i);
        rowB[i]  = __ldg(pB + i);
        rowBo[i] = __ldg(pBo + i);
        rowT[i]  = __ldg(pT + i);
    }

    constexpr Real inv7 = (Real)(1.0 / 7.0);
    Real* pOut = out + base;
    #pragma unroll
    for (int i = 0; i < RX; ++i) {
        if (i < cnt) {
            const Real center = rowC[i + 1];
            const Real left   = rowC[i];
            const Real right  = rowC[i + 2];
            const Real front  = rowF[i];
            const Real back   = rowB[i];
            const Real bottom = rowBo[i];
            const Real top    = rowT[i];
            pOut[i] = (center + left + right + front + back + bottom + top) * inv7;
        }
    }
}

// ---------------------------------------------------------------------------
// Host helpers (validation / usage unchanged in spirit)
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
    printf("Value range: %.6f, %.6f\n", minVal, maxVal);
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
    if (iterations < 0) iterations = 0;

    printf("3D Stencil Benchmark\n");
    printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
    printf("Iterations: %d\n", iterations);
    printf("Validation: %s\n", validate ? "enabled" : "disabled");

    const size_t gridSize = nx * ny * nz;
    const bool hasInterior = (nx > 2 && ny > 2 && nz > 2);

    // --- CUDA setup -------------------------------------------------------
    // Restrict driver device enumeration to the single device we use
    // (respects an externally set CUDA_VISIBLE_DEVICES); this noticeably
    // reduces CUDA context-initialisation time on multi-GPU nodes.
    if (getenv("CUDA_VISIBLE_DEVICES") == nullptr) {
        setenv("CUDA_VISIBLE_DEVICES", "0", 1);
    }
    CUDA_CHECK(cudaSetDevice(0));

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    Real* d1 = nullptr;
    Real* d2 = nullptr;
    if (gridSize > 0) {
        CUDA_CHECK(cudaMalloc(&d1, gridSize * sizeof(Real)));
        CUDA_CHECK(cudaMalloc(&d2, gridSize * sizeof(Real)));

        // Initialise both buffers identically: grid[i] = (i % 19) * 1.0.
        // Boundaries in both buffers then permanently hold initial values.
        const int initThreads = 256;
        size_t initBlocks = (gridSize + initThreads - 1) / initThreads;
        if (initBlocks > 65535) initBlocks = 65535;
        initKernel<<<(unsigned)initBlocks, initThreads, 0, stream>>>(d1, gridSize);
        initKernel<<<(unsigned)initBlocks, initThreads, 0, stream>>>(d2, gridSize);
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // --- Timed stencil loop (ping-pong on device) -------------------------
    dim3 block(32, 8, 2);

    // Warm-up: load module / ramp clocks on a small scratch grid so the
    // first timed launch is not penalised. Scratch is separate storage.
    if (hasInterior && iterations > 0 && gridSize > 0) {
        const size_t wn = 64;
        Real *ws = nullptr, *wd = nullptr;
        if (cudaMalloc(&ws, wn * wn * wn * sizeof(Real)) == cudaSuccess &&
            cudaMalloc(&wd, wn * wn * wn * sizeof(Real)) == cudaSuccess) {
            dim3 wb((unsigned)((wn - 2 + (block.x * RX) - 1) / (block.x * RX)),
                    (unsigned)((wn - 2 + block.y - 1) / block.y),
                    (unsigned)((wn - 2 + block.z - 1) / block.z));
            for (int k = 0; k < 5; ++k) {
                stencilKernel<<<wb, block, 0, stream>>>(
                    (k % 2 == 0) ? ws : wd, (k % 2 == 0) ? wd : ws,
                    (int)wn, (int)wn, (int)wn);
            }
            cudaStreamSynchronize(stream);
            cudaFree(ws);
            cudaFree(wd);
        }
    }
    dim3 gridDim(1, 1, 1);
    if (hasInterior) {
        gridDim.x = (unsigned)((nx - 2 + (block.x * RX) - 1) / (block.x * RX));
        gridDim.y = (unsigned)((ny - 2 + block.y - 1) / block.y);
        gridDim.z = (unsigned)((nz - 2 + block.z - 1) / block.z);
    }

    auto launchIter = [&](Real* src, Real* dst) {
        stencilKernel<<<gridDim, block, 0, stream>>>(src, dst, (int)nx, (int)ny, (int)nz);
    };

    printf("Running stencil computation...\n");

    cudaEvent_t evStart, evStop;
    CUDA_CHECK(cudaEventCreate(&evStart));
    CUDA_CHECK(cudaEventCreate(&evStop));

    Real* src = d1;
    Real* dst = d2;

    // Capture the whole iteration sequence into a CUDA graph when there is
    // more than one iteration: one graph launch replaces N kernel launches
    // (significant for small/medium grids where launch overhead matters).
    // Falls back to direct launches if capture is unavailable.
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graphExec = nullptr;
    bool useGraph = false;
    if (hasInterior && iterations > 1) {
        cudaError_t capErr = cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
        if (capErr == cudaSuccess) {
            Real* s = src;
            Real* d = dst;
            for (int it = 0; it < iterations; ++it) {
                launchIter(s, d);
                Real* tmp = s; s = d; d = tmp;
            }
            if (cudaStreamEndCapture(stream, &graph) == cudaSuccess &&
                cudaGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0) == cudaSuccess) {
                useGraph = true;
            }
            if (graph) cudaGraphDestroy(graph);
            graph = nullptr;
            if (!useGraph && graphExec) {
                cudaGraphExecDestroy(graphExec);
                graphExec = nullptr;
            }
        } else {
            (void)cudaGetLastError();
        }
    }

    CUDA_CHECK(cudaEventRecord(evStart, stream));
    auto hostStart = std::chrono::high_resolution_clock::now();
    if (hasInterior && iterations > 0) {
        if (useGraph) {
            CUDA_CHECK(cudaGraphLaunch(graphExec, stream));
            // After the graph, final buffer is determined by parity.
            src = (iterations % 2 == 0) ? d1 : d2;
            dst = (iterations % 2 == 0) ? d2 : d1;
        } else {
            for (int it = 0; it < iterations; ++it) {
                launchIter(src, dst);
                Real* tmp = src; src = dst; dst = tmp;
            }
        }
    }
    CUDA_CHECK(cudaEventRecord(evStop, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    auto hostEnd = std::chrono::high_resolution_clock::now();

    float gpuMs = 0.0f;
    if (cudaEventElapsedTime(&gpuMs, evStart, evStop) != cudaSuccess || gpuMs <= 0.0f) {
        gpuMs = (float)std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(
                    hostEnd - hostStart).count();
    }
    long elapsedMs = (long)(gpuMs + 0.5f);
    // Avoid reporting 0 ms (and dividing by zero below) for tiny runs while
    // keeping the printed precision/semantics of the original.
    double elapsedSec = gpuMs / 1000.0;
    if (elapsedSec <= 0.0) elapsedSec = 1e-9;

    printf("Computation time: %ld ms\n", elapsedMs);

    double cellUpdates = 0.0;
    if (hasInterior) {
        cellUpdates = (double)(nx - 2) * (double)(ny - 2) * (double)(nz - 2) * (double)iterations;
    }
    double mcups = cellUpdates / elapsedSec / 1e6;
    printf("Performance: %.3f MCellUpdates/s\n", mcups);

    // Final grid: 'src' points at the buffer holding the last iteration's
    // output (or d1 when iterations==0 / no interior).
    Real* finalDev = hasInterior ? src : d1;
    if (iterations == 0) finalDev = d1;

    // Copy back only when needed for printing/validation.
    std::vector<Real> finalGrid;
    if ((printResults || validate) && gridSize > 0) {
        finalGrid.assign(gridSize, 0.0);
        CUDA_CHECK(cudaMemcpyAsync(finalGrid.data(), finalDev, gridSize * sizeof(Real),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    if (printResults) {
        if (gridSize > 0) print_results(finalGrid, "Grid");
    }

    int ret = 0;
    if (validate) {
        printf("Validating result...\n");
        bool valid = gridSize > 0 ? validateResult(finalGrid, nx, ny, nz) : true;
        if (valid) {
            printf("Validation: PASSED\n");
            ret = 0;
        } else {
            printf("Validation: FAILED\n");
            ret = 1;
        }
    }

    if (graphExec) cudaGraphExecDestroy(graphExec);
    cudaEventDestroy(evStart);
    cudaEventDestroy(evStop);
    cudaStreamDestroy(stream);
    if (d1) cudaFree(d1);
    if (d2) cudaFree(d2);
    return ret;
}
