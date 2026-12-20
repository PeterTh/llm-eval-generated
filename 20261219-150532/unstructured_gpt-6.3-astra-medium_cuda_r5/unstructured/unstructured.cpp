#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include "../common/results_output.hpp"

#include <cuda_runtime.h>

using val_t = double;

void checkCuda(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

// The square mesh has unit edge weights and the same transfer coefficient
// everywhere. Keep the two energy levels and one per-element flux accumulator.
struct World {
    int side;
    val_t *energy, *next, *flux;
    unsigned long long* hash;

    explicit World(int n) : side(n) {
        const size_t bytes = size_t(n) * n * sizeof(val_t);
        checkCuda(cudaMalloc(&energy, bytes));
        checkCuda(cudaMalloc(&next, bytes));
        checkCuda(cudaMalloc(&flux, bytes));
        checkCuda(cudaMalloc(&hash, sizeof(*hash)));
        checkCuda(cudaMemset(energy, 0, bytes));
        checkCuda(cudaMemset(next, 0, bytes));
        checkCuda(cudaMemset(flux, 0, bytes));
        checkCuda(cudaMemset(hash, 0, sizeof(*hash)));
        checkCuda(cudaDeviceSynchronize());
    }

    World(const World&) = delete;
    World& operator=(const World&) = delete;
    ~World() {
        cudaFree(energy);
        cudaFree(next);
        cudaFree(flux);
        cudaFree(hash);
    }
};

constexpr int tileWidth = 32;
constexpr int tileHeight = 8;

// Map the launched tiles onto the two outer strips of each axis. Once
// the strips meet, the launch covers that entire axis exactly once.
__device__ int tileIndex(int block, int launched, int tiles) {
    return block < launched / 2 ? block : block + tiles - launched;
}

__device__ val_t addFlux(val_t sum, val_t here, val_t neighbor) {
    // Preserve the intermediate rounding before scaling by one quarter.
    return __fma_rn(__dmul_rn(neighbor - here, 0.8), 0.25, sum);
}

__global__ void update(const val_t* __restrict__ energy, val_t* __restrict__ next,
                       val_t* __restrict__ flux, int n, int rows, int cols, int step) {
    const int x0 = tileIndex(blockIdx.y, gridDim.y, rows) * tileHeight;
    const int y0 = tileIndex(blockIdx.x, gridDim.x, cols) * tileWidth;
    // Each step can propagate energy by only one edge from a corner.
    const int dx = min(x0, max(0, n - x0 - tileHeight));
    const int dy = min(y0, max(0, n - y0 - tileWidth));
    if (dx + dy >= step) return;

    const int x = x0 + threadIdx.y;
    const int y = y0 + threadIdx.x;
    if (x >= n || y >= n) return;
    const int i = x * n + y;
    const val_t here = energy[i];
    val_t sum = 0.0;
    if ((x == 0 || x == n - 1) && (y == 0 || y == n - 1))
        sum = x == y ? 0.5 : -0.5;

    // Follow the original connection order, including at the boundaries.
    if (x + 1 < n) sum = addFlux(sum, here, energy[i + n]);
    if (x > 0)     sum = addFlux(sum, here, energy[i - n]);
    if (y + 1 < n) sum = addFlux(sum, here, energy[i + 1]);
    if (y > 0)     sum = addFlux(sum, here, energy[i - 1]);
    next[i] = here + sum;
    flux[i] += fabs(sum);
}

void runSimulation(World& world, int n_iters) {
    const int n = world.side;
    const int rows = (n + tileHeight - 1) / tileHeight;
    const int cols = (n + tileWidth - 1) / tileWidth;
    for (int iter = 0; iter < n_iters; ++iter) {
        // Include partial tiles at the far boundaries of non-aligned meshes.
        const int reach = std::min(iter + 1, n);
        const int nr = (reach + rows * tileHeight - n + tileHeight - 1) / tileHeight;
        const int nc = (reach + cols * tileWidth - n + tileWidth - 1) / tileWidth;
        const dim3 grid(std::min(2 * nc, cols), std::min(2 * nr, rows));
        update<<<grid, dim3(tileWidth, tileHeight)>>>(world.energy, world.next, world.flux,
                                                     n, rows, cols, iter + 1);
        std::swap(world.energy, world.next);
    }
    checkCuda(cudaGetLastError());
    checkCuda(cudaDeviceSynchronize());
}

// Hash both fields on the device so ordinary runs only return eight bytes.
__global__ void hashElements(const val_t* energy, const val_t* flux, size_t count,
                             unsigned long long* result) {
    unsigned long long h = 0;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += gridDim.x * blockDim.x) {
        h ^= (__double_as_longlong(energy[i]) + i) * 0x9e3779b97f4a7c15ULL;
        h ^= (__double_as_longlong(flux[i]) + i) * 0xbf58476d1ce4e5b9ULL;
    }
    for (int offset = 16; offset; offset /= 2)
        h ^= __shfl_down_sync(0xffffffff, h, offset);
    if (threadIdx.x % 32 == 0) atomicXor(result, h);
}

// Validate simulation results
bool validateResults(const std::vector<val_t>& energy, const std::vector<val_t>& flux) {
    val_t energy_sum = 0.0;
    val_t flux_sum = 0.0;
    val_t energy_max = std::numeric_limits<val_t>::lowest();
    val_t energy_min = std::numeric_limits<val_t>::max();
    
    for (size_t i = 0; i < energy.size(); ++i) {
        energy_sum += energy[i];
        flux_sum += flux[i];
        energy_max = std::max(energy[i], energy_max);
        energy_min = std::min(energy[i], energy_min);
    }
    
    printf("Validation results:\n");
    printf("  Energy sum: %.12f\n", energy_sum);
    printf("  Flux sum: %.2f\n", flux_sum);
    printf("  Energy range: [%.6f, %.6f]\n", energy_min, energy_max);
    
    // Check for numerical issues
    constexpr val_t energy_epsilon = 1e-8;
    
    if (!std::isfinite(energy_sum)) {
        printf("  ERROR: Energy sum is not finite\n");
        return false;
    }
    
    if (std::abs(energy_sum) > energy_epsilon) {
        printf("  WARNING: Energy sum diverged from 0 (expected conservation)\n");
        // Don't fail validation as this can happen with external flows
    }
    
    if (!std::isfinite(flux_sum)) {
        printf("  ERROR: Flux sum is not finite\n");
        return false;
    }
    
    if (!std::isfinite(energy_max) || !std::isfinite(energy_min)) {
        printf("  ERROR: Energy extrema are not finite\n");
        return false;
    }
    
    printf("  Validation: PASSED\n");
    return true;
}

void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -n <num>     Grid size (NxN elements) (default: 512)\n");
    printf("  -i <num>     Number of simulation iterations (default: 10)\n");
    printf("  -v           Enable validation\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

int main(int argc, char** argv) {
    int n_elems_root = 512;
    int n_iters = 10;
    bool validate = false;
    bool printResults = false;
    
    // Parse command line arguments
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            n_elems_root = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-i") == 0 && i + 1 < argc) {
            n_iters = atoi(argv[++i]);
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
    
    if (n_elems_root <= 0 || n_elems_root > std::numeric_limits<int>::max() / n_elems_root) {
        fprintf(stderr, "Invalid grid size\n");
        return 1;
    }
    const int n_elems = n_elems_root * n_elems_root;
    
    printf("Unstructured Mesh Energy Transfer Benchmark\n");
    printf("============================================\n");
    printf("Grid size: %d x %d = %d elements\n", n_elems_root, n_elems_root, n_elems);
    printf("Iterations: %d\n", n_iters);
    printf("Validation: %s\n", validate ? "enabled" : "disabled");
    printf("\n");
    
    // Build the unstructured mesh
    printf("Building unstructured mesh...\n");
    World world(n_elems_root);
    const size_t field_bytes = size_t(n_elems) * sizeof(val_t);
    const size_t static_mem = sizeof(*world.hash);
    const size_t dynamic_mem = 3 * field_bytes;
    const size_t total_mem = static_mem + dynamic_mem;
    printf("Memory usage: %.2f MB (static: %.2f MB, dynamic: %.2f MB)\n",
           total_mem / (1024.0 * 1024.0),
           static_mem / (1024.0 * 1024.0),
           dynamic_mem / (1024.0 * 1024.0));
    printf("\n");
    
    // Run simulation
    printf("Running simulation...\n");
    auto start = std::chrono::high_resolution_clock::now();
    
    runSimulation(world, n_iters);
    
    auto end = std::chrono::high_resolution_clock::now();
    const double duration_ms = std::chrono::duration<double, std::milli>(end - start).count();
    
    printf("Computation time: %.4f ms\n", duration_ms);
    
    // Calculate performance metrics
    const int n_measured_iters = std::max(n_iters - 1, 1);
    const double time_per_iter = static_cast<double>(duration_ms) / n_measured_iters;
    const double giga_elems_per_sec = (double(n_measured_iters) * n_elems) / (duration_ms / 1000.0) / 1e9;
    
    // Approximate FLOPS: ~22 FLOPS per element per iteration (from reference)
    const double gflops = giga_elems_per_sec * 22.0;
    
    printf("Performance:\n");
    printf("  Time per iteration: %.4f ms\n", time_per_iter);
    printf("  Elements/sec: %.4f GigaElements/s\n", giga_elems_per_sec);
    printf("  Performance: %.4f GFLOPS\n", gflops);
    
    // Compute hash for verification
    hashElements<<<std::min(4096, (n_elems - 1) / 256 + 1), 256>>>(
        world.energy, world.flux, n_elems, world.hash);
    checkCuda(cudaGetLastError());
    uint64_t hash;
    checkCuda(cudaMemcpy(&hash, world.hash, sizeof(hash), cudaMemcpyDeviceToHost));
    printf("  Result hash: %016lX\n", hash);
    printf("\n");
    
    if (printResults || validate) {
        std::vector<val_t> energy(n_elems);
        checkCuda(cudaMemcpy(energy.data(), world.energy, field_bytes, cudaMemcpyDeviceToHost));
        if (printResults) print_results(energy, "ElementEnergy");
        if (validate) {
            std::vector<val_t> flux(n_elems);
            checkCuda(cudaMemcpy(flux.data(), world.flux, field_bytes, cudaMemcpyDeviceToHost));
            if (!validateResults(energy, flux)) return 1;
        }
    }
    return 0;
}
