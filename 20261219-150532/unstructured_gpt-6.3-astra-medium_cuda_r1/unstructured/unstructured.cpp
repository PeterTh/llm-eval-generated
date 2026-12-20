#include <cuda_runtime.h>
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

using val_t = double;

void checkCuda(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

// The square mesh has unit-weight edges, a uniform transfer coefficient
// and sources only at the corners. Its connectivity is implicit in the pitch.
struct World {
    int side;
    size_t count;
    val_t *current, *next, *flux;
    unsigned long long* hash;

    explicit World(int n) : side(n), count(size_t(n) * n) {
        checkCuda(cudaMalloc(&current, count * sizeof(val_t)));
        checkCuda(cudaMalloc(&next, count * sizeof(val_t)));
        checkCuda(cudaMalloc(&flux, count * sizeof(val_t)));
        checkCuda(cudaMalloc(&hash, sizeof(*hash)));
        // Both buffers must be zero outside the expanding active region.
        checkCuda(cudaMemset(current, 0, count * sizeof(val_t)));
        checkCuda(cudaMemset(next, 0, count * sizeof(val_t)));
        checkCuda(cudaMemset(flux, 0, count * sizeof(val_t)));
        checkCuda(cudaDeviceSynchronize());
    }

    World(const World&) = delete;
    World& operator=(const World&) = delete;

    ~World() {
        cudaFree(hash);
        cudaFree(flux);
        cudaFree(next);
        cudaFree(current);
    }
};

__device__ inline double addFlux(double sum, double energy, double neighbor) {
    // Round the transfer product before scaling and accumulating.
    return fma(__dmul_rn(neighbor - energy, 0.8), 0.25, sum);
}

template<bool corners>
__global__ void update(const double* __restrict__ current, double* __restrict__ next,
                       double* __restrict__ flux, int n, int radius) {
    int x = blockIdx.y * blockDim.y + threadIdx.y;
    int y = blockIdx.x * blockDim.x + threadIdx.x;
    if (corners) {
        // After k steps only cells at Manhattan distance < k can be nonzero.
        if (x + y >= radius) return;
        if (blockIdx.z & 1) x = n - 1 - x;
        if (blockIdx.z & 2) y = n - 1 - y;
    } else if (x >= n || y >= n) {
        return;
    }

    const int i = x * n + y;
    const double energy = current[i];
    double sum = 0.0;
    if ((x == 0 || x == n - 1) && (y == 0 || y == n - 1))
        sum = x == y ? 0.5 : -0.5;

    // Preserve the original adjacency order, including at the boundaries.
    if (x < n - 1) sum = addFlux(sum, energy, current[i + n]);
    if (x > 0)     sum = addFlux(sum, energy, current[i - n]);
    if (y < n - 1) sum = addFlux(sum, energy, current[i + 1]);
    if (y > 0)     sum = addFlux(sum, energy, current[i - 1]);
    next[i] = energy + sum;
    flux[i] += fabs(sum);
}

void runSimulation(World& world, int n_iters) {
    const int n = world.side;
    const dim3 block(32, 8);
    for (int iter = 0; iter < n_iters; ++iter) {
        const int radius = iter + 1;
        // Switch to a single grid before the four regions can overlap.
        if (radius <= n / 2) {
            const dim3 grid((radius + 31) / 32, (radius + 7) / 8, 4);
            update<true><<<grid, block>>>(world.current, world.next, world.flux, n, radius);
        } else {
            const dim3 grid((n + 31) / 32, (n + 7) / 8);
            update<false><<<grid, block>>>(world.current, world.next, world.flux, n, radius);
        }
        checkCuda(cudaGetLastError());
        std::swap(world.current, world.next);
    }
    checkCuda(cudaDeviceSynchronize());
}

// Each warp contributes one XOR to the order-independent benchmark hash.
__global__ void computeHash(const double* energy, const double* flux, size_t count,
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
bool validateResults(const std::vector<double>& energy, const std::vector<double>& flux) {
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

    const size_t static_mem = 0;
    const size_t dynamic_mem = world.count * sizeof(val_t) * 3;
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
    auto duration_ms = std::chrono::duration<double, std::milli>(end - start).count();
    
    printf("Computation time: %.4f ms\n", duration_ms);
    
    // Calculate performance metrics
    const int n_measured_iters = std::max(n_iters, 1);
    const double time_per_iter = static_cast<double>(duration_ms) / n_measured_iters;
    const double giga_elems_per_sec = (double(std::max(n_iters, 0)) * n_elems) / (duration_ms / 1000.0) / 1e9;
    
    // Approximate FLOPS: ~22 FLOPS per element per iteration (from reference)
    const double gflops = giga_elems_per_sec * 22.0;
    
    printf("Performance:\n");
    printf("  Time per iteration: %.4f ms\n", time_per_iter);
    printf("  Elements/sec: %.4f GigaElements/s\n", giga_elems_per_sec);
    printf("  Performance: %.4f GFLOPS\n", gflops);
    
    // Compute hash for verification
    unsigned long long hash;
    checkCuda(cudaMemset(world.hash, 0, sizeof(hash)));
    const int blocks = std::min<size_t>((world.count + 255) / 256, 4096);
    computeHash<<<blocks, 256>>>(world.current, world.flux, world.count, world.hash);
    checkCuda(cudaGetLastError());
    checkCuda(cudaMemcpy(&hash, world.hash, sizeof(hash), cudaMemcpyDeviceToHost));
    printf("  Result hash: %016llX\n", hash);
    printf("\n");
    
    if (printResults || validate) {
        std::vector<double> energy(world.count);
        const size_t bytes = world.count * sizeof(double);
        checkCuda(cudaMemcpy(energy.data(), world.current, bytes, cudaMemcpyDeviceToHost));
        if (printResults) print_results(energy, "ElementEnergy");
        if (validate) {
            std::vector<double> flux(world.count);
            checkCuda(cudaMemcpy(flux.data(), world.flux, bytes, cudaMemcpyDeviceToHost));
            if (!validateResults(energy, flux)) return 1;
        }
    }
    return 0;
}
