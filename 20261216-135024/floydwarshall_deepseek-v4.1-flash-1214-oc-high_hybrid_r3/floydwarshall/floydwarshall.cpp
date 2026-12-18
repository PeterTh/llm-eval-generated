#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <mpi.h>
#include <cuda_runtime.h>
#include <omp.h>

#include "../common/results_output.hpp"

constexpr unsigned int INF = 1000000000;
constexpr unsigned int MAX_DISTANCE = 200;

// Index calculation for flattened 2D array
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
    
    // Set diagonal to zero (distance from node to itself is 0)
    for (size_t i = 0; i < numNodes; ++i) {
        dist[idx2(i, i, numNodes)] = 0;
    }
}

void initializePathMatrix(std::vector<unsigned int>& path, const size_t numNodes) {
    // Equivalent to the original initialization, but each element is written once
    // so it can be safely parallelized with OpenMP.
    #pragma omp parallel for schedule(static)
    for (size_t j = 0; j < numNodes; ++j) {
        for (size_t i = 0; i < numNodes; ++i) {
            path[idx2(i, j, numNodes)] = j;
        }
    }
}

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err_ = (call);                                              \
        if (err_ != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,    \
                    cudaGetErrorString(err_));                                  \
            MPI_Abort(MPI_COMM_WORLD, 1);                                       \
        }                                                                       \
    } while (0)

// Row-major update for all local rows:
//   D[r][j] = min(D[r][j], D[r][k] + D[k][j])
//   P[r][j] = k on improvement
// Vectorized kernel for n divisible by 4 (uint4 loads/stores).
__global__ void fwKernelVec(unsigned int* __restrict__ D,
                            unsigned int* __restrict__ P,
                            const unsigned int* __restrict__ rowK,
                            const size_t localRows,
                            const size_t n,
                            const unsigned int k)
{
    const size_t n4 = n >> 2;
    const size_t col = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= n4) {
        return;
    }

    const uint4 rk = reinterpret_cast<const uint4*>(rowK)[col];
    const size_t j0 = col * 4;

    for (size_t row = blockIdx.y; row < localRows; row += gridDim.y) {
        const size_t rowBase = row * n;
        const unsigned int dik = D[rowBase + k];
        const size_t base = rowBase + j0;

        uint4 cur = *reinterpret_cast<uint4*>(D + base);
        const unsigned int nx = dik + rk.x;
        const unsigned int ny = dik + rk.y;
        const unsigned int nz = dik + rk.z;
        const unsigned int nw = dik + rk.w;

        const bool cx = nx < cur.x;
        const bool cy = ny < cur.y;
        const bool cz = nz < cur.z;
        const bool cw = nw < cur.w;

        if (cx || cy || cz || cw) {
            uint4 pv = *reinterpret_cast<uint4*>(P + base);
            if (cx) { cur.x = nx; pv.x = k; }
            if (cy) { cur.y = ny; pv.y = k; }
            if (cz) { cur.z = nz; pv.z = k; }
            if (cw) { cur.w = nw; pv.w = k; }
            *reinterpret_cast<uint4*>(D + base) = cur;
            *reinterpret_cast<uint4*>(P + base) = pv;
        }
    }
}

// Scalar fallback kernel for arbitrary n (still executed on the GPU).
__global__ void fwKernelScalar(unsigned int* __restrict__ D,
                               unsigned int* __restrict__ P,
                               const unsigned int* __restrict__ rowK,
                               const size_t localRows,
                               const size_t n,
                               const unsigned int k)
{
    for (size_t col = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         col < n;
         col += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const unsigned int rkj = rowK[col];
        for (size_t row = blockIdx.y; row < localRows; row += gridDim.y) {
            const size_t rowBase = row * n;
            const unsigned int dik = D[rowBase + k];
            const unsigned int newDist = dik + rkj;
            const size_t pos = rowBase + col;
            if (newDist < D[pos]) {
                D[pos] = newDist;
                P[pos] = k;
            }
        }
    }
}

static void launchFloydWarshallKernel(unsigned int* d_dist,
                                      unsigned int* d_path,
                                      const unsigned int* d_rowK,
                                      const size_t localRows,
                                      const size_t n,
                                      const unsigned int k)
{
    if (localRows == 0) {
        return;
    }

    const unsigned int gridY = static_cast<unsigned int>(
        std::min<size_t>(localRows, 65535));
    if ((n % 4) == 0) {
        const size_t n4 = n / 4;
        unsigned int threads = 256;
        if (n4 < threads) {
            threads = static_cast<unsigned int>((n4 < 32) ? 32 : n4);
        }
        const unsigned int gridX = static_cast<unsigned int>((n4 + threads - 1) / threads);
        fwKernelVec<<<dim3(gridX, gridY), threads>>>(d_dist, d_path, d_rowK, localRows, n, k);
    } else {
        unsigned int threads = 256;
        if (n < threads) {
            threads = static_cast<unsigned int>((n < 32) ? 32 : n);
        }
        const unsigned int gridX = static_cast<unsigned int>((n + threads - 1) / threads);
        fwKernelScalar<<<dim3(gridX, gridY), threads>>>(d_dist, d_path, d_rowK, localRows, n, k);
    }
    CUDA_CHECK(cudaGetLastError());
}

bool validateResult(const std::vector<unsigned int>& dist, const size_t numNodes) {
    // Basic sanity checks
    
    // 1. Diagonal should be zero
    for (size_t i = 0; i < numNodes; ++i) {
        if (dist[idx2(i, i, numNodes)] != 0) {
            printf("Validation failed: diagonal element [%zu,%zu] is not zero\n", i, i);
            return false;
        }
    }
    
    // 2. Triangle inequality: dist[i][k] + dist[k][j] >= dist[i][j]
    // Check a sample of paths to avoid O(n^3) validation time
    for (size_t i = 0; i < std::min(numNodes, static_cast<size_t>(10)); ++i) {
        for (size_t j = 0; j < std::min(numNodes, static_cast<size_t>(10)); ++j) {
            for (size_t k = 0; k < numNodes; ++k) {
                const unsigned int distIJ = dist[idx2(j, i, numNodes)];
                const unsigned int distIK = dist[idx2(k, i, numNodes)];
                const unsigned int distKJ = dist[idx2(j, k, numNodes)];
                
                // Check for overflow before addition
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
    MPI_Init(&argc, &argv);
    int rank = 0;
    int worldSize = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &worldSize);

    // Map local ranks to available GPUs on this host.
    MPI_Comm shmComm = MPI_COMM_NULL;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &shmComm);
    int localRank = 0;
    MPI_Comm_rank(shmComm, &localRank);

    int deviceCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    if (deviceCount <= 0) {
        if (rank == 0) {
            fprintf(stderr, "No CUDA device found\n");
        }
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    const int deviceId = localRank % deviceCount;
    CUDA_CHECK(cudaSetDevice(deviceId));

    size_t numNodes = 512;
    bool validate = false;
    bool printResults = false;
    
    // Parse command line arguments (all ranks)
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            numNodes = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            printResults = true;
        } else if (strcmp(argv[i], "-h") == 0) {
            if (rank == 0) {
                printUsage(argv[0]);
            }
            CUDA_CHECK(cudaDeviceReset());
            MPI_Comm_free(&shmComm);
            MPI_Finalize();
            return 0;
        } else {
            if (rank == 0) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            CUDA_CHECK(cudaDeviceReset());
            MPI_Comm_free(&shmComm);
            MPI_Finalize();
            return 1;
        }
    }
    
    if (rank == 0) {
        printf("Floyd-Warshall All-Pairs Shortest Path Benchmark\n");
        printf("Number of nodes: %zu\n", numNodes);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    const size_t rowStart = (numNodes * static_cast<size_t>(rank)) / static_cast<size_t>(worldSize);
    const size_t rowEnd = (numNodes * static_cast<size_t>(rank + 1)) / static_cast<size_t>(worldSize);
    const size_t localRows = rowEnd - rowStart;
    const size_t localCount = localRows * numNodes;

    // Initialize on rank 0 with exact original RNG semantics, then distribute rows.
    std::vector<unsigned int> dHost(localCount);
    std::vector<unsigned int> pHost(localCount);

    std::vector<int> counts(worldSize);
    std::vector<int> displs(worldSize);
    for (int r = 0; r < worldSize; ++r) {
        const size_t rs = (numNodes * static_cast<size_t>(r)) / static_cast<size_t>(worldSize);
        const size_t re = (numNodes * static_cast<size_t>(r + 1)) / static_cast<size_t>(worldSize);
        counts[r] = static_cast<int>((re - rs) * numNodes);
        displs[r] = static_cast<int>(rs * numNodes);
    }

    std::vector<unsigned int> fullDist;
    std::vector<unsigned int> fullPath;
    if (rank == 0) {
        printf("Initializing graph...\n");
        fullDist.resize(numNodes * numNodes);
        fullPath.resize(numNodes * numNodes);
        initializeDistanceMatrix(fullDist, numNodes, 1, MAX_DISTANCE);
        initializePathMatrix(fullPath, numNodes);
    }

    MPI_Scatterv(rank == 0 ? fullDist.data() : nullptr,
                 counts.data(), displs.data(), MPI_UNSIGNED,
                 dHost.data(), static_cast<int>(localCount), MPI_UNSIGNED,
                 0, MPI_COMM_WORLD);
    MPI_Scatterv(rank == 0 ? fullPath.data() : nullptr,
                 counts.data(), displs.data(), MPI_UNSIGNED,
                 pHost.data(), static_cast<int>(localCount), MPI_UNSIGNED,
                 0, MPI_COMM_WORLD);

    if (rank == 0) {
        // The root keeps the gathered result in this buffer later.
        fullPath.clear();
        fullPath.shrink_to_fit();
    }

    // Device buffers
    unsigned int* d_dist = nullptr;
    unsigned int* d_path = nullptr;
    unsigned int* d_rowK[2] = {nullptr, nullptr};
    const size_t allocCount = (localCount > 0) ? localCount : 1;
    CUDA_CHECK(cudaMalloc(&d_dist, allocCount * sizeof(unsigned int)));
    CUDA_CHECK(cudaMalloc(&d_path, allocCount * sizeof(unsigned int)));
    const size_t rowBytes = ((numNodes > 0) ? numNodes : 1) * sizeof(unsigned int);
    CUDA_CHECK(cudaMalloc(&d_rowK[0], rowBytes));
    CUDA_CHECK(cudaMalloc(&d_rowK[1], rowBytes));

    if (localCount > 0) {
        CUDA_CHECK(cudaMemcpy(d_dist, dHost.data(), localCount * sizeof(unsigned int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_path, pHost.data(), localCount * sizeof(unsigned int), cudaMemcpyHostToDevice));
    }
    dHost.clear();
    dHost.shrink_to_fit();
    pHost.clear();
    pHost.shrink_to_fit();

    // Pinned host row buffer for MPI broadcast staging
    unsigned int* h_row = nullptr;
    CUDA_CHECK(cudaMallocHost(&h_row, rowBytes));

    // Owner rank of each row k
    std::vector<int> owner(numNodes);
    for (int r = 0; r < worldSize; ++r) {
        const size_t rs = (numNodes * static_cast<size_t>(r)) / static_cast<size_t>(worldSize);
        const size_t re = (numNodes * static_cast<size_t>(r + 1)) / static_cast<size_t>(worldSize);
        for (size_t k = rs; k < re; ++k) {
            owner[k] = r;
        }
    }

    // Run Floyd-Warshall
    if (rank == 0) {
        printf("Computing shortest paths...\n");
    }
    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    const int nInt = static_cast<int>(numNodes);
    for (size_t k = 0; k < numNodes; ++k) {
        const int kOwner = owner[k];
        if (rank == kOwner) {
            // Ensure the previous kernel iteration has finished updating row k
            CUDA_CHECK(cudaStreamSynchronize(0));
            const unsigned int* rowPtr = d_dist + (k - rowStart) * numNodes;
            CUDA_CHECK(cudaMemcpy(h_row, rowPtr, numNodes * sizeof(unsigned int), cudaMemcpyDeviceToHost));
        }
        MPI_Bcast(h_row, nInt, MPI_UNSIGNED, kOwner, MPI_COMM_WORLD);
        // Double-buffered row vector: avoids a race with the previous kernel
        unsigned int* rowDev = d_rowK[k & 1];
        CUDA_CHECK(cudaMemcpy(rowDev, h_row, numNodes * sizeof(unsigned int), cudaMemcpyHostToDevice));
        launchFloydWarshallKernel(d_dist, d_path, rowDev, localRows, numNodes,
                                  static_cast<unsigned int>(k));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    long localDurationMs = duration.count();
    long maxDurationMs = 0;
    MPI_Reduce(&localDurationMs, &maxDurationMs, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("Computation time: %ld ms\n", maxDurationMs);
        double ops = (double)numNodes * numNodes * numNodes;
        double gflops = ops / (maxDurationMs / 1000.0) / 1e9;
        printf("Performance: %.3f GOPS\n", gflops);
    }

    // Print results / validation: gather row blocks back to the root
    int localRet = 0;
    if (printResults || validate) {
        std::vector<unsigned int> hostLocal(localCount);
        if (localCount > 0) {
            CUDA_CHECK(cudaMemcpy(hostLocal.data(), d_dist,
                                  localCount * sizeof(unsigned int), cudaMemcpyDeviceToHost));
        }
        std::vector<unsigned int> gathered;
        if (rank == 0) {
            gathered.resize(numNodes * numNodes);
        }
        MPI_Gatherv(hostLocal.data(), static_cast<int>(localCount), MPI_UNSIGNED,
                    rank == 0 ? gathered.data() : nullptr,
                    counts.data(), displs.data(), MPI_UNSIGNED, 0, MPI_COMM_WORLD);

        if (rank == 0) {
            if (printResults) {
                print_results_int(gathered, "DistanceMatrix");
            }
            if (validate) {
                printf("Validating result...\n");
                bool valid = validateResult(gathered, numNodes);
                if (valid) {
                    printf("Validation: PASSED\n");
                } else {
                    printf("Validation: FAILED\n");
                    localRet = 1;
                }
            }
        }
    }

    CUDA_CHECK(cudaFreeHost(h_row));
    CUDA_CHECK(cudaFree(d_rowK[0]));
    CUDA_CHECK(cudaFree(d_rowK[1]));
    CUDA_CHECK(cudaFree(d_dist));
    CUDA_CHECK(cudaFree(d_path));
    CUDA_CHECK(cudaDeviceReset());
    MPI_Comm_free(&shmComm);
    MPI_Finalize();

    return localRet;
}
