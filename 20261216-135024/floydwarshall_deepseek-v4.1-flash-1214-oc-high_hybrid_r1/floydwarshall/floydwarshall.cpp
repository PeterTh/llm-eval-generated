#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>
#include <mpi.h>
#include <omp.h>

#include "../common/results_output.hpp"

constexpr unsigned int INF = 1000000000;
constexpr unsigned int MAX_DISTANCE = 200;
constexpr unsigned int CUDA_BLOCK_SIZE = 256;
constexpr size_t CUDA_ROWS_PER_BLOCK = 4;

// Index calculation for flattened 2D array
inline constexpr size_t idx2(const size_t i, const size_t j, const size_t n) noexcept {
    return j * n + i;
}

inline void cudaCheck(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(err));
        MPI_Abort(MPI_COMM_WORLD, 1);
        std::exit(1);
    }
}

__global__ void floydWarshallKernel(unsigned int* __restrict__ dist,
                                    unsigned int* __restrict__ path,
                                    const unsigned int* __restrict__ rowK,
                                    const size_t localRows,
                                    const size_t numNodes,
                                    const size_t k) {
    const size_t j = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (j >= numNodes) {
        return;
    }

    const unsigned int distKJ = rowK[j];
    const size_t rowBegin = static_cast<size_t>(blockIdx.y) * CUDA_ROWS_PER_BLOCK;
    const size_t rowEnd = (rowBegin + CUDA_ROWS_PER_BLOCK < localRows)
                              ? (rowBegin + CUDA_ROWS_PER_BLOCK)
                              : localRows;

    for (size_t r = rowBegin; r < rowEnd; ++r) {
        const size_t base = r * numNodes;
        const unsigned int distIK = dist[base + k];
        const unsigned int newDist = distIK + distKJ;
        const unsigned int distIJ = dist[base + j];

        if (newDist < distIJ) {
            dist[base + j] = newDist;
            path[base + j] = static_cast<unsigned int>(k);
        }
    }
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

void initializePathMatrix(std::vector<unsigned int>& path, const size_t numNodes,
                          const size_t rowStart, const size_t localRows) {
    #pragma omp parallel for schedule(static)
    for (size_t r = 0; r < localRows; ++r) {
        const unsigned int rowValue = static_cast<unsigned int>(rowStart + r);
        unsigned int* row = path.data() + r * numNodes;
        for (size_t j = 0; j < numNodes; ++j) {
            row[j] = rowValue;
        }
    }
}

void floydWarshall(unsigned int* dDist,
                   unsigned int* dPath,
                   const size_t numNodes,
                   const size_t rowStart,
                   const size_t localRows,
                   const int rank,
                   const int worldSize) {
    unsigned int* hostRow[2] = {nullptr, nullptr};
    unsigned int* dRowK[2] = {nullptr, nullptr};
    cudaEvent_t rowFreeEvent[2] = {nullptr, nullptr};
    cudaStream_t stream = nullptr;

    const size_t bufBytes = std::max<size_t>(numNodes, 1) * sizeof(unsigned int);
    cudaCheck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream create");

    for (int b = 0; b < 2; ++b) {
        cudaCheck(cudaMallocHost(reinterpret_cast<void**>(&hostRow[b]), bufBytes), "host row alloc");
        cudaCheck(cudaMalloc(reinterpret_cast<void**>(&dRowK[b]), bufBytes), "device row alloc");
        cudaCheck(cudaEventCreateWithFlags(&rowFreeEvent[b], cudaEventDisableTiming), "event create");
    }

    const size_t baseRows = numNodes / static_cast<size_t>(worldSize);
    const size_t remRows = numNodes % static_cast<size_t>(worldSize);

    for (size_t k = 0; k < numNodes; ++k) {
        size_t owner;
        if (k < remRows * (baseRows + 1)) {
            owner = k / (baseRows + 1);
        } else {
            owner = remRows + (k - remRows * (baseRows + 1)) / baseRows;
        }

        const int b = static_cast<int>(k & 1);
        if (k >= 2) {
            cudaCheck(cudaEventSynchronize(rowFreeEvent[b]), "row buffer event sync");
        }

        if (static_cast<size_t>(rank) == owner) {
            const size_t localRow = k - rowStart;
            cudaCheck(cudaMemcpyAsync(hostRow[b],
                                      dDist + localRow * numNodes,
                                      numNodes * sizeof(unsigned int),
                                      cudaMemcpyDeviceToHost,
                                      stream),
                      "row D2H");
            cudaCheck(cudaStreamSynchronize(stream), "row D2H sync");
        }

        MPI_Bcast(hostRow[b], static_cast<int>(numNodes), MPI_UNSIGNED,
                  static_cast<int>(owner), MPI_COMM_WORLD);

        cudaCheck(cudaMemcpyAsync(dRowK[b], hostRow[b],
                                  numNodes * sizeof(unsigned int),
                                  cudaMemcpyHostToDevice, stream),
                  "row H2D");
        cudaCheck(cudaEventRecord(rowFreeEvent[b], stream), "row event record");

        if (localRows > 0) {
            const dim3 block(CUDA_BLOCK_SIZE);
            const dim3 grid(static_cast<unsigned int>((numNodes + CUDA_BLOCK_SIZE - 1) / CUDA_BLOCK_SIZE),
                            static_cast<unsigned int>((localRows + CUDA_ROWS_PER_BLOCK - 1) /
                                                      CUDA_ROWS_PER_BLOCK));
            floydWarshallKernel<<<grid, block, 0, stream>>>(dDist, dPath, dRowK[b],
                                                            localRows, numNodes, k);
            cudaCheck(cudaGetLastError(), "kernel launch");
        }
    }

    cudaCheck(cudaStreamSynchronize(stream), "final stream sync");

    for (int b = 0; b < 2; ++b) {
        cudaCheck(cudaEventDestroy(rowFreeEvent[b]), "event destroy");
        cudaCheck(cudaFree(dRowK[b]), "device row free");
        cudaCheck(cudaFreeHost(hostRow[b]), "host row free");
    }
    cudaCheck(cudaStreamDestroy(stream), "stream destroy");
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
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    int rank = 0;
    int worldSize = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &worldSize);

    size_t numNodes = 512;
    bool validate = false;
    bool printResults = false;
    bool showHelp = false;
    bool badOption = false;
    
    // Parse command line arguments
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            numNodes = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            printResults = true;
        } else if (strcmp(argv[i], "-h") == 0) {
            showHelp = true;
        } else {
            if (rank == 0) {
                printf("Unknown option: %s\n", argv[i]);
            }
            badOption = true;
        }
    }

    if (showHelp) {
        if (rank == 0) {
            printUsage(argv[0]);
        }
        MPI_Finalize();
        return 0;
    }
    if (badOption) {
        if (rank == 0) {
            printUsage(argv[0]);
        }
        MPI_Finalize();
        return 1;
    }

    int localRank = 0;
    MPI_Comm nodeComm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &nodeComm);
    MPI_Comm_rank(nodeComm, &localRank);
    MPI_Comm_free(&nodeComm);

    int deviceCount = 0;
    cudaError_t deviceStatus = cudaGetDeviceCount(&deviceCount);
    if (deviceStatus != cudaSuccess || deviceCount <= 0) {
        if (rank == 0) {
            fprintf(stderr, "CUDA error: no usable GPU device found\n");
        }
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
    cudaCheck(cudaSetDevice(localRank % deviceCount), "set device");

    if (rank == 0) {
        printf("Floyd-Warshall All-Pairs Shortest Path Benchmark\n");
        printf("Number of nodes: %zu\n", numNodes);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing graph...\n");
        fflush(stdout);
    }

    const size_t baseRows = numNodes / static_cast<size_t>(worldSize);
    const size_t remRows = numNodes % static_cast<size_t>(worldSize);
    const size_t rowStart = static_cast<size_t>(rank) * baseRows +
                            std::min(static_cast<size_t>(rank), remRows);
    const size_t localRows = baseRows + (static_cast<size_t>(rank) < remRows ? 1 : 0);
    const size_t localElements = localRows * numNodes;

    std::vector<int> counts(worldSize);
    std::vector<int> displs(worldSize);
    for (int r = 0; r < worldSize; ++r) {
        const size_t rStart = static_cast<size_t>(r) * baseRows +
                              std::min(static_cast<size_t>(r), remRows);
        const size_t rRows = baseRows + (static_cast<size_t>(r) < remRows ? 1 : 0);
        displs[r] = static_cast<int>(rStart * numNodes);
        counts[r] = static_cast<int>(rRows * numNodes);
    }

    std::vector<unsigned int> fullDist;
    if (rank == 0) {
        fullDist.resize(numNodes * numNodes);
        initializeDistanceMatrix(fullDist, numNodes, 1, MAX_DISTANCE);
    }

    std::vector<unsigned int> localDistHost(localElements);
    MPI_Scatterv(rank == 0 ? fullDist.data() : nullptr,
                 counts.data(), displs.data(), MPI_UNSIGNED,
                 localDistHost.data(), static_cast<int>(localElements), MPI_UNSIGNED,
                 0, MPI_COMM_WORLD);

    if (rank == 0) {
        std::vector<unsigned int>().swap(fullDist);
    }

    std::vector<unsigned int> localPathHost(localElements);
    initializePathMatrix(localPathHost, numNodes, rowStart, localRows);

    unsigned int* dDist = nullptr;
    unsigned int* dPath = nullptr;
    const size_t allocElements = std::max<size_t>(localElements, 1);
    cudaCheck(cudaMalloc(reinterpret_cast<void**>(&dDist), allocElements * sizeof(unsigned int)),
              "dist alloc");
    cudaCheck(cudaMalloc(reinterpret_cast<void**>(&dPath), allocElements * sizeof(unsigned int)),
              "path alloc");
    if (localElements > 0) {
        cudaCheck(cudaMemcpy(dDist, localDistHost.data(),
                             localElements * sizeof(unsigned int), cudaMemcpyHostToDevice),
                  "dist H2D");
        cudaCheck(cudaMemcpy(dPath, localPathHost.data(),
                             localElements * sizeof(unsigned int), cudaMemcpyHostToDevice),
                  "path H2D");
    }

    if (rank == 0) {
        printf("Computing shortest paths...\n");
        fflush(stdout);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    floydWarshall(dDist, dPath, numNodes, rowStart, localRows, rank, worldSize);

    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    if (localElements > 0) {
        cudaCheck(cudaMemcpy(localDistHost.data(), dDist,
                             localElements * sizeof(unsigned int), cudaMemcpyDeviceToHost),
                  "dist D2H");
    }

    std::vector<unsigned int> gatheredDist;
    if (printResults || validate) {
        if (rank == 0) {
            gatheredDist.resize(numNodes * numNodes);
        }
        MPI_Gatherv(localDistHost.data(), static_cast<int>(localElements), MPI_UNSIGNED,
                    rank == 0 ? gatheredDist.data() : nullptr,
                    counts.data(), displs.data(), MPI_UNSIGNED,
                    0, MPI_COMM_WORLD);
    }

    if (rank == 0) {
        printf("Computation time: %ld ms\n", duration.count());

        // Calculate operations per second
        // Floyd-Warshall has O(n³) complexity
        double ops = (double)numNodes * numNodes * numNodes;
        double gflops = ops / (duration.count() / 1000.0) / 1e9;
        printf("Performance: %.3f GOPS\n", gflops);

        // Print results for external validation (integer hash-based)
        if (printResults) {
            print_results_int(gatheredDist, "DistanceMatrix");
        }
    }

    int validResult = 1;
    if (validate) {
        if (rank == 0) {
            printf("Validating result...\n");
            bool valid = validateResult(gatheredDist, numNodes);
            if (valid) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
            }
            validResult = valid ? 1 : 0;
        }
        MPI_Bcast(&validResult, 1, MPI_INT, 0, MPI_COMM_WORLD);
    }

    cudaCheck(cudaFree(dPath), "path free");
    cudaCheck(cudaFree(dDist), "dist free");

    MPI_Finalize();
    return validResult ? 0 : 1;
}
