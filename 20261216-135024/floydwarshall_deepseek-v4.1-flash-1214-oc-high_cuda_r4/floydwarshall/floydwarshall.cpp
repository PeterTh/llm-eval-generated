#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>
#include <cooperative_groups.h>

#include "../common/results_output.hpp"

constexpr unsigned int INF = 1000000000;
constexpr unsigned int MAX_DISTANCE = 200;

inline constexpr size_t idx2(const size_t i, const size_t j, const size_t n) noexcept {
    return j * n + i;
}

void initializeDistanceMatrix(std::vector<unsigned int>& dist, const size_t numNodes,
                              const unsigned int rangeMin, const unsigned int rangeMax) {
    unsigned int seed = 42;
    const double range = static_cast<double>(rangeMax - rangeMin) + 1.0;

    for (size_t i = 0; i < numNodes * numNodes; ++i) {
        dist[i] = rangeMin + (unsigned int)(range * rand_r(&seed) / (double)RAND_MAX);
    }

    for (size_t i = 0; i < numNodes; ++i) {
        dist[idx2(i, i, numNodes)] = 0;
    }
}

void initializePathMatrix(std::vector<unsigned int>& path, const size_t numNodes) {
    for (size_t j = 0; j < numNodes; ++j) {
        for (size_t i = 0; i < numNodes; ++i) {
            path[idx2(i, j, numNodes)] = j;
            path[idx2(j, i, numNodes)] = i;
        }
        path[idx2(j, j, numNodes)] = j;
    }
}

__device__ __forceinline__ void relaxElement(unsigned int* __restrict__ dist,
                                             unsigned int* __restrict__ path,
                                             const size_t n, const size_t k,
                                             const size_t i, const size_t j) {
    const size_t ij = i * n + j;
    const unsigned int distIJ = dist[ij];
    const unsigned int distIK = dist[i * n + k];
    const unsigned int distKJ = dist[k * n + j];
    const unsigned int newDist = distIK + distKJ;
    if (newDist < distIJ) {
        dist[ij] = newDist;
        path[ij] = static_cast<unsigned int>(k);
    }
}

// Cooperative persistent kernel: one grid-wide synchronization per intermediate node.
// Each block owns whole rows, so the inner loop over j is fully coalesced.
__global__ __launch_bounds__(128)
void floydWarshallCooperativeKernel(unsigned int* __restrict__ dist,
                                    unsigned int* __restrict__ path,
                                    const size_t n) {
    namespace cg = cooperative_groups;
    cg::grid_group grid = cg::this_grid();

    const size_t rowStride = static_cast<size_t>(gridDim.x);
    const size_t threadStride = static_cast<size_t>(blockDim.x);

    for (size_t k = 0; k < n; ++k) {
        for (size_t i = static_cast<size_t>(blockIdx.x); i < n; i += rowStride) {
            const size_t rowBase = i * n;
            const size_t kRowBase = k * n;
            const unsigned int distIK = dist[rowBase + k];
            for (size_t j = static_cast<size_t>(threadIdx.x); j < n; j += threadStride) {
                const size_t ij = rowBase + j;
                const unsigned int distIJ = dist[ij];
                const unsigned int distKJ = dist[kRowBase + j];
                const unsigned int newDist = distIK + distKJ;
                if (newDist < distIJ) {
                    dist[ij] = newDist;
                    path[ij] = static_cast<unsigned int>(k);
                }
            }
        }
        grid.sync();
    }
}

// Fallback used only when cooperative launch is unavailable on the device.
__global__ __launch_bounds__(256)
void floydWarshallSingleKernel(unsigned int* __restrict__ dist,
                               unsigned int* __restrict__ path,
                               const size_t n, const size_t k) {
    const size_t row = static_cast<size_t>(blockIdx.x);
    if (row >= n) return;
    const size_t rowBase = row * n;
    const size_t kRowBase = k * n;
    const unsigned int distIK = dist[rowBase + k];
    for (size_t j = static_cast<size_t>(threadIdx.x); j < n; j += blockDim.x) {
        const size_t ij = rowBase + j;
        const unsigned int distIJ = dist[ij];
        const unsigned int distKJ = dist[kRowBase + j];
        const unsigned int newDist = distIK + distKJ;
        if (newDist < distIJ) {
            dist[ij] = newDist;
            path[ij] = static_cast<unsigned int>(k);
        }
    }
}

static void checkCuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error during %s: %s\n", what, cudaGetErrorString(err));
        exit(1);
    }
}

void floydWarshall(std::vector<unsigned int>& dist,
                   std::vector<unsigned int>& path,
                   const size_t numNodes) {
    if (numNodes == 0) return;

    const size_t elements = numNodes * numNodes;
    const size_t bytes = elements * sizeof(unsigned int);

    unsigned int* d_dist = nullptr;
    unsigned int* d_path = nullptr;
    checkCuda(cudaMalloc(&d_dist, bytes), "cudaMalloc(dist)");
    checkCuda(cudaMalloc(&d_path, bytes), "cudaMalloc(path)");
    checkCuda(cudaMemcpy(d_dist, dist.data(), bytes, cudaMemcpyHostToDevice), "copy dist to device");
    checkCuda(cudaMemcpy(d_path, path.data(), bytes, cudaMemcpyHostToDevice), "copy path to device");

    int device = 0;
    checkCuda(cudaGetDevice(&device), "cudaGetDevice");
    int cooperativeSupported = 0;
    checkCuda(cudaDeviceGetAttribute(&cooperativeSupported, cudaDevAttrCooperativeLaunch, device),
              "cudaDeviceGetAttribute");

    int numSms = 0;
    checkCuda(cudaDeviceGetAttribute(&numSms, cudaDevAttrMultiProcessorCount, device),
              "cudaDeviceGetAttribute");

    bool launched = false;
    if (cooperativeSupported) {
        constexpr int kBlockSize = 128;
        int blocksPerSm = 0;
        checkCuda(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                      &blocksPerSm, floydWarshallCooperativeKernel, kBlockSize, 0),
                  "occupancy query");
        size_t maxBlocks = static_cast<size_t>(blocksPerSm) * static_cast<size_t>(numSms);
        if (maxBlocks == 0) maxBlocks = 1;
        size_t gridBlocks = std::min(maxBlocks, numNodes);
        if (gridBlocks == 0) gridBlocks = 1;

        size_t n = numNodes;
        unsigned int* distPtr = d_dist;
        unsigned int* pathPtr = d_path;
        void* args[] = {&distPtr, &pathPtr, &n};
        cudaError_t err = cudaLaunchCooperativeKernel(
            reinterpret_cast<void*>(floydWarshallCooperativeKernel),
            dim3(static_cast<unsigned int>(gridBlocks)), dim3(kBlockSize), args, 0, nullptr);
        if (err == cudaSuccess) {
            launched = true;
        } else {
            cudaGetLastError();
        }
    }

    if (!launched) {
        constexpr int kBlockSize = 256;
        dim3 grid(static_cast<unsigned int>(numNodes));
        for (size_t k = 0; k < numNodes; ++k) {
            floydWarshallSingleKernel<<<grid, kBlockSize>>>(d_dist, d_path, numNodes, k);
        }
    }

    checkCuda(cudaGetLastError(), "kernel launch");
    checkCuda(cudaDeviceSynchronize(), "kernel execution");
    checkCuda(cudaMemcpy(dist.data(), d_dist, bytes, cudaMemcpyDeviceToHost), "copy dist to host");
    checkCuda(cudaMemcpy(path.data(), d_path, bytes, cudaMemcpyDeviceToHost), "copy path to host");

    checkCuda(cudaFree(d_dist), "cudaFree(dist)");
    checkCuda(cudaFree(d_path), "cudaFree(path)");
}

bool validateResult(const std::vector<unsigned int>& dist, const size_t numNodes) {
    for (size_t i = 0; i < numNodes; ++i) {
        if (dist[idx2(i, i, numNodes)] != 0) {
            printf("Validation failed: diagonal element [%zu,%zu] is not zero\n", i, i);
            return false;
        }
    }

    for (size_t i = 0; i < std::min(numNodes, static_cast<size_t>(10)); ++i) {
        for (size_t j = 0; j < std::min(numNodes, static_cast<size_t>(10)); ++j) {
            for (size_t k = 0; k < numNodes; ++k) {
                const unsigned int distIJ = dist[idx2(j, i, numNodes)];
                const unsigned int distIK = dist[idx2(k, i, numNodes)];
                const unsigned int distKJ = dist[idx2(j, k, numNodes)];

                if (distIK < INF && distKJ < INF) {
                    if (distIK + distKJ < distIJ) {
                        printf("Validation failed: triangle inequality violated at [%zu,%zu,%zu]\n",
                               i, j, k);
                        return false;
                    }
                }
            }
        }
    }

    return true;
}

void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -n <num>     Number of nodes in the graph (default: 512)\n");
    printf("  -v           Enable validation\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

int main(int argc, char** argv) {
    size_t numNodes = 512;
    bool validate = false;
    bool printResults = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            numNodes = atoi(argv[++i]);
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

    printf("Floyd-Warshall All-Pairs Shortest Path Benchmark\n");
    printf("Number of nodes: %zu\n", numNodes);
    printf("Validation: %s\n", validate ? "enabled" : "disabled");

    std::vector<unsigned int> dist(numNodes * numNodes);
    std::vector<unsigned int> path(numNodes * numNodes);

    printf("Initializing graph...\n");
    initializeDistanceMatrix(dist, numNodes, 1, MAX_DISTANCE);
    initializePathMatrix(path, numNodes);

    // Ensure the CUDA context is initialized before timing the computation.
    cudaFree(nullptr);

    printf("Computing shortest paths...\n");
    auto start = std::chrono::high_resolution_clock::now();

    floydWarshall(dist, path, numNodes);

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    printf("Computation time: %ld ms\n", duration.count());

    double ops = (double)numNodes * numNodes * numNodes;
    double gflops = ops / (duration.count() / 1000.0) / 1e9;
    printf("Performance: %.3f GOPS\n", gflops);

    if (printResults) {
        print_results_int(dist, "DistanceMatrix");
    }

    if (validate) {
        printf("Validating result...\n");
        bool valid = validateResult(dist, numNodes);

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
