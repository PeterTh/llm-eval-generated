#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "../common/results_output.hpp"

// ---------------------------------------------------------------------------
// CUDA Cahn-Hilliard solver.
//
// Each time step is two 7-point stencil passes over the 3D grid:
//   mu   = f(c) - gamma * Lap(c)          (chemical potential)
//   cnew = cold + dt*D * Lap(mu)          (update)
// with dx=dy=dz=1, D=1, dt=0.01, gamma=0.5 and
// e_AA=e_BB=-2/9, e_AB=2/9 (the values fixed in main(), as in the original).
// For those constants the interaction term simplifies exactly (in real
// arithmetic) to
//   4.5*((c+1)e_AA + (c-1)e_BB - 2c e_AB) + 3c + c^3  ==  c^3 - c,
// so mu = c^3 - c - 0.5*Lap(c).  All arithmetic stays in double precision.
// Boundary neighbours are clamped to the edge cell, exactly as the original
// computeLaplacian() did (xp=x at x=nx-1, xn=x at x=0, etc.).
//
// The whole time-step loop is captured in a CUDA Graph once and replayed,
// so per-step launch overhead (significant for small grids) is paid once.
// Buffers ping-pong on the device; there are no host transfers inside the
// timed loop.
// ---------------------------------------------------------------------------

#define CUDA_CHECK(expr)                                                       \
    do {                                                                       \
        const cudaError_t err_ = (expr);                                       \
        if (err_ != cudaSuccess) {                                             \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__,        \
                         __LINE__, cudaGetErrorString(err_));                  \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

// One thread per cell.  Threads are mapped so threadIdx.x runs along the
// contiguous (x) dimension: accesses coalesce into full 128-byte lines and
// the y/z neighbours (offset by nx / nx*ny) are served from L1/L2.
__global__ void __launch_bounds__(512)
initKernel(double *__restrict__ c, const unsigned long long vol,
           const unsigned long long total) {
    const unsigned long long idx =
        (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long stride =
        (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long i = idx; i < total; i += stride) {
        const unsigned long long pseudo_num = ((i + 1) * 1299709ULL) % vol;
        const double pseudo = (double)pseudo_num / (double)vol;
        c[i] = -1.0 + 2.0 * pseudo;
    }
}

// Sum of the six face neighbours with clamped boundaries
// (a clamped neighbour duplicates the centre value, as in the original).
// Lap(a) = sumNeighbours(a) - 6*center  for dx=dy=dz=1.
__device__ __forceinline__ double sumNeighbours(const double *__restrict__ a,
                                                const long long base,
                                                const long long dxp,
                                                const long long dxn,
                                                const long long dyp,
                                                const long long dyn,
                                                const long long dzp,
                                                const long long dzn) {
    return __ldg(a + base + dxp) + __ldg(a + base + dxn) +
           __ldg(a + base + dyp) + __ldg(a + base + dyn) +
           __ldg(a + base + dzp) + __ldg(a + base + dzn);
}

__global__ void __launch_bounds__(512)
computeMuKernel(const double *__restrict__ c, double *__restrict__ mu,
                const int nx, const int ny, const int nz) {
    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    const int z = (int)(blockIdx.z * blockDim.z + threadIdx.z);
    if (x >= nx || y >= ny || z >= nz) return;

    const long long plane = (long long)nx * ny;
    const long long base = (long long)z * plane + (long long)y * nx + x;
    const double cv = __ldg(c + base);

    const double sum = sumNeighbours(
        c, base,
        (x + 1 < nx) ? 1 : 0, (x > 0) ? -1 : 0,
        (y + 1 < ny) ? nx : 0, (y > 0) ? -nx : 0,
        (z + 1 < nz) ? plane : 0, (z > 0) ? -plane : 0);

    // mu = c^3 - c - gamma*Lap(c), gamma = 0.5, Lap(c) = sum - 6c, i.e.
    // mu = c^3 + 2c - 0.5*sum.
    mu[base] = cv * cv * cv + 2.0 * cv - 0.5 * sum;
}

__global__ void __launch_bounds__(512)
updateKernel(const double *__restrict__ cold, const double *__restrict__ mu,
             double *__restrict__ cnew, const int nx, const int ny,
             const int nz, const double coeff /* dt*D = 0.01 */) {
    const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    const int z = (int)(blockIdx.z * blockDim.z + threadIdx.z);
    if (x >= nx || y >= ny || z >= nz) return;

    const long long plane = (long long)nx * ny;
    const long long base = (long long)z * plane + (long long)y * nx + x;
    const double muv = __ldg(mu + base);

    const double lap = sumNeighbours(
                           mu, base,
                           (x + 1 < nx) ? 1 : 0, (x > 0) ? -1 : 0,
                           (y + 1 < ny) ? nx : 0, (y > 0) ? -nx : 0,
                           (z + 1 < nz) ? plane : 0, (z > 0) ? -plane : 0) -
                       6.0 * muv;

    cnew[base] = __ldg(cold + base) + coeff * lap;
}

bool validateResult(const std::vector<double> &c,
                    [[maybe_unused]] const size_t nx,
                    [[maybe_unused]] const size_t ny,
                    [[maybe_unused]] const size_t nz) {
    for (const auto &val : c) {
        if (std::isnan(val) || std::isinf(val)) {
            printf("Validation failed: found NaN or Inf value\n");
            return false;
        }
    }
    double minVal = c[0];
    double maxVal = c[0];
    for (const auto &val : c) {
        minVal = std::min(minVal, val);
        maxVal = std::max(maxVal, val);
    }
    printf("Concentration range: [%.6f, %.6f]\n", minVal, maxVal);
    if (maxVal > 10.0 || minVal < -10.0) {
        printf("Validation failed: values out of expected range\n");
        return false;
    }
    return true;
}

void printUsage(const char *progName) {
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

int main(int argc, char **argv) {
    size_t nx = 64;
    size_t ny = 0;
    size_t nz = 0;
    int iterations = 20;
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

    printf("Cahn-Hilliard Phase Separation Benchmark\n");
    printf("Grid size: %zu x %zu x %zu\n", nx, ny, nz);
    printf("Time steps: %d\n", iterations);
    printf("Validation: %s\n", validate ? "enabled" : "disabled");

    // Physical parameters (fixed by the original program).
    const double coeff = 0.01;  // dt * D, dt=0.01, D=1.0

    const size_t gridSize = nx * ny * nz;

    CUDA_CHECK(cudaSetDevice(0));

    double *dCold = nullptr;
    double *dNew = nullptr;
    double *dMu = nullptr;
    const size_t bytes = gridSize * sizeof(double);
    CUDA_CHECK(cudaMalloc(&dCold, bytes));
    CUDA_CHECK(cudaMalloc(&dNew, bytes));
    CUDA_CHECK(cudaMalloc(&dMu, bytes));

    // Launch geometry: 32 x 8 x 2 = 512 threads per block.
    const dim3 block(32, 8, 2);
    const dim3 grid((unsigned)((nx + block.x - 1) / block.x),
                    (unsigned)((ny + block.y - 1) / block.y),
                    (unsigned)((nz + block.z - 1) / block.z));
    const int inx = (int)nx, iny = (int)ny, inz = (int)nz;

    printf("Initializing concentration field...\n");
    {
        const unsigned long long total = gridSize;
        unsigned long long blocks = (total + 255) / 256;
        if (blocks > 65535ULL * 1024ULL) blocks = 65535ULL * 1024ULL;
        initKernel<<<(unsigned)blocks, 256>>>(dCold, total, total);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    auto launchSteps = [&](double *cur, double *next) {
        for (int t = 0; t < iterations; ++t) {
            computeMuKernel<<<grid, block>>>(cur, dMu, inx, iny, inz);
            updateKernel<<<grid, block>>>(cur, dMu, next, inx, iny, inz, coeff);
            std::swap(cur, next);
        }
        return cur;  // buffer holding the final field
    };

    printf("Running Cahn-Hilliard simulation...\n");

    // Capture the whole loop in a CUDA Graph (if possible) to remove
    // per-launch overhead; fall back to direct launches on capture failure.
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graphExec = nullptr;
    double *dFinal = nullptr;
    const bool useGraph =
        (iterations > 0) &&
        (cudaStreamBeginCapture(cudaStreamLegacy, cudaStreamCaptureModeGlobal) ==
         cudaSuccess);
    if (useGraph) {
        dFinal = launchSteps(dCold, dNew);
        if (cudaStreamEndCapture(cudaStreamLegacy, &graph) != cudaSuccess ||
            cudaGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0) !=
                cudaSuccess) {
            if (graph) cudaGraphDestroy(graph);
            if (graphExec) cudaGraphExecDestroy(graphExec);
            graph = nullptr;
            graphExec = nullptr;
            (void)cudaGetLastError();  // clear capture error state
            dFinal = nullptr;
        } else {
            cudaGraphDestroy(graph);
            graph = nullptr;
        }
    }

    auto start = std::chrono::high_resolution_clock::now();
    if (graphExec) {
        CUDA_CHECK(cudaGraphLaunch(graphExec, cudaStreamLegacy));
    } else if (iterations > 0) {
        dFinal = launchSteps(dCold, dNew);
    }
    if (iterations == 0) dFinal = dCold;
    if (dFinal == nullptr) dFinal = dCold;
    CUDA_CHECK(cudaDeviceSynchronize());
    auto end = std::chrono::high_resolution_clock::now();
    const double elapsed_s =
        std::chrono::duration_cast<std::chrono::duration<double>>(end - start)
            .count();
    const long long duration_ms = (long long)(elapsed_s * 1000.0);

    printf("Computation time: %lld ms\n", duration_ms);

    double cellUpdates = (double)gridSize * iterations;
    double mcups = (elapsed_s > 0.0) ? cellUpdates / elapsed_s / 1e6 : 0.0;
    printf("Performance: %.3f MCellUpdates/s\n", mcups);

    // Copy the final field back to the host (same buffer the original
    // program validated / printed).
    std::vector<double> cold(gridSize);
    CUDA_CHECK(cudaMemcpy(cold.data(), dFinal, bytes, cudaMemcpyDeviceToHost));

    if (graphExec) cudaGraphExecDestroy(graphExec);
    cudaFree(dCold);
    cudaFree(dNew);
    cudaFree(dMu);

    if (printResults) {
        print_results(cold, "Concentration");
    }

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
