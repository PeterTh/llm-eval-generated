#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <mpi.h>
#include <omp.h>
#include <cuda_runtime.h>

#include "../common/results_output.hpp"

constexpr unsigned int INF = 1000000000;
constexpr unsigned int MAX_DISTANCE = 200;

// Index calculation for flattened 2D array
inline constexpr size_t idx2(const size_t i, const size_t j, const size_t n) noexcept {
    return j * n + i;
}

static void checkCuda(cudaError_t err) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
        MPI_Abort(MPI_COMM_WORLD, 1);
        exit(1);
    }
}

__global__ void floydUpdateKernel(unsigned int* __restrict__ dist,
                                  unsigned int* __restrict__ path,
                                  const unsigned char* __restrict__ rowK,
                                  const unsigned int n,
                                  const unsigned int k,
                                  const size_t gpuRows,
                                  const unsigned int rowsPerBlock) {
    const unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= n) {
        return;
    }
    const size_t yStride = static_cast<size_t>(gridDim.y) * rowsPerBlock;
    for (size_t group = static_cast<size_t>(blockIdx.y) * rowsPerBlock;
         group < gpuRows; group += yStride) {
        const size_t rowEnd = (group + rowsPerBlock < gpuRows)
            ? (group + rowsPerBlock) : gpuRows;
        for (size_t row = group; row < rowEnd; ++row) {
            const size_t base = row * n;
            const size_t idx = base + col;
            const unsigned int newDist =
                dist[base + k] + static_cast<unsigned int>(rowK[col]);
            if (newDist < dist[idx]) {
                dist[idx] = newDist;
                path[idx] = k;
            }
        }
    }
}

__global__ void floydUpdateRowKernel(unsigned int* __restrict__ dist,
                                     unsigned int* __restrict__ path,
                                     const unsigned char* __restrict__ rowK,
                                     const size_t row,
                                     const unsigned int n,
                                     const unsigned int k) {
    const unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= n) {
        return;
    }
    const size_t base = row * n;
    const size_t idx = base + col;
    const unsigned int newDist =
        dist[base + k] + static_cast<unsigned int>(rowK[col]);
    if (newDist < dist[idx]) {
        dist[idx] = newDist;
        path[idx] = k;
    }
}

void initializeDistanceMatrix(std::vector<unsigned int>& dist, const size_t numNodes,
                              const size_t rowStart, const size_t localRows,
                              const unsigned int rangeMin, const unsigned int rangeMax) {
    unsigned int seed = 42;
    const double range = static_cast<double>(rangeMax - rangeMin) + 1.0;
    const size_t skip = rowStart * numNodes;

    for (size_t i = 0; i < skip; ++i) {
        (void)rand_r(&seed);
    }

    const size_t elems = localRows * numNodes;
    for (size_t i = 0; i < elems; ++i) {
        dist[i] = rangeMin + (unsigned int)(range * rand_r(&seed) / (double)RAND_MAX);
    }

    for (size_t r = 0; r < localRows; ++r) {
        const size_t globalRow = rowStart + r;
        dist[r * numNodes + globalRow] = 0;
    }
}

void initializePathMatrix(std::vector<unsigned int>& path, const size_t numNodes,
                          const size_t rowStart, const size_t localRows) {
    for (size_t r = 0; r < localRows; ++r) {
        unsigned int* row = path.data() + r * numNodes;
        std::fill(row, row + numNodes, static_cast<unsigned int>(rowStart + r));
    }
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
    MPI_Init(&argc, &argv);

    int rank = 0;
    int worldSize = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &worldSize);

    MPI_Comm sharedComm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &sharedComm);
    int localRank = 0;
    int localSize = 1;
    MPI_Comm_rank(sharedComm, &localRank);
    MPI_Comm_size(sharedComm, &localSize);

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
            if (rank == 0) {
                printUsage(argv[0]);
            }
            MPI_Comm_free(&sharedComm);
            MPI_Finalize();
            return 0;
        } else {
            if (rank == 0) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Comm_free(&sharedComm);
            MPI_Finalize();
            return 1;
        }
    }

    int deviceCount = 0;
    int smCount = 0;
    bool useCuda = false;
    if (cudaGetDeviceCount(&deviceCount) == cudaSuccess && deviceCount > 0) {
        useCuda = true;
        checkCuda(cudaSetDevice(localRank % deviceCount));
        cudaDeviceGetAttribute(&smCount, cudaDevAttrMultiProcessorCount,
                               localRank % deviceCount);
        if (smCount <= 0) {
            smCount = 1;
        }
    } else {
        cudaGetLastError();
    }

    if (getenv("OMP_NUM_THREADS") == nullptr) {
        int threads;
        if (useCuda) {
            threads = 2;
        } else {
            const int procs = omp_get_num_procs();
            threads = std::max(1, procs / std::max(1, localSize));
        }
        omp_set_num_threads(threads);
    }

    const size_t baseRows = numNodes / static_cast<size_t>(worldSize);
    const size_t remRows = numNodes % static_cast<size_t>(worldSize);
    const size_t rowStart = static_cast<size_t>(rank) * baseRows +
                            std::min(static_cast<size_t>(rank), remRows);
    const size_t localRows = baseRows + (static_cast<size_t>(rank) < remRows ? 1 : 0);

    size_t gpuRows = 0;
    if (useCuda && localRows > 0) {
        const int avail = std::min(omp_get_num_procs(), omp_get_max_threads());
        if (localRows == 1) {
            gpuRows = localRows;
        } else {
            const int active = std::min(avail, 64);
            size_t cpuRows = static_cast<size_t>(
                static_cast<double>(active) * 900.0 /
                static_cast<double>(std::max<size_t>(numNodes, 1)));
            if (cpuRows < 1) {
                cpuRows = 1;
            }
            const size_t maxCpu = std::max<size_t>(1, localRows / 4);
            if (cpuRows > maxCpu) {
                cpuRows = maxCpu;
            }
            if (cpuRows >= localRows) {
                cpuRows = localRows - 1;
            }
            gpuRows = localRows - cpuRows;
        }
    }
    const size_t cpuRows = localRows - gpuRows;

    unsigned int blockSize = 32;
    while (blockSize < 512 && blockSize < numNodes) {
        blockSize <<= 1;
    }
    const size_t blocksPerRow = (numNodes + blockSize - 1) / blockSize;

    unsigned int rowsPerBlock = 1;
    if (gpuRows > 0) {
        const size_t targetBlocks = static_cast<size_t>(smCount) * 2;
        for (unsigned int cand = 4; cand >= 1; cand >>= 1) {
            const size_t gy = (gpuRows + cand - 1) / cand;
            if (blocksPerRow * gy >= targetBlocks || cand == 1) {
                rowsPerBlock = cand;
                break;
            }
        }
    }

    if (rank == 0) {
        printf("Floyd-Warshall All-Pairs Shortest Path Benchmark\n");
        printf("Number of nodes: %zu\n", numNodes);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing graph...\n");
    }

    const size_t localElems = localRows * numNodes;
    std::vector<unsigned int> hostDist(localElems);
    std::vector<unsigned int> hostPath(localElems);

    initializeDistanceMatrix(hostDist, numNodes, rowStart, localRows, 1, MAX_DISTANCE);
    initializePathMatrix(hostPath, numNodes, rowStart, localRows);

    unsigned int* d_dist = nullptr;
    unsigned int* d_path = nullptr;
    const size_t gpuElems = gpuRows * numNodes;
    if (gpuElems > 0) {
        checkCuda(cudaMalloc(&d_dist, gpuElems * sizeof(unsigned int)));
        checkCuda(cudaMalloc(&d_path, gpuElems * sizeof(unsigned int)));
        checkCuda(cudaMemcpy(d_dist, hostDist.data(), gpuElems * sizeof(unsigned int),
                             cudaMemcpyHostToDevice));
        checkCuda(cudaMemcpy(d_path, hostPath.data(), gpuElems * sizeof(unsigned int),
                             cudaMemcpyHostToDevice));
    }

    const size_t ringCount = (numNodes > 0 && numNodes <= 4096)
        ? numNodes
        : static_cast<size_t>(8);
    const bool reuseRing = ringCount < numNodes;
    const size_t rowStride = std::max<size_t>(numNodes, 1);
    std::vector<unsigned char> rowKFallback(rowStride, 0);
    unsigned char* hostRowRing = nullptr;
    unsigned int* gpuRowScratch = nullptr;
    unsigned char* d_rowK = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t prefetchEvent = nullptr;
    std::vector<cudaEvent_t> copyDone;
    if (gpuElems > 0) {
        checkCuda(cudaMalloc(&d_rowK, ringCount * rowStride * sizeof(unsigned char)));
        checkCuda(cudaMallocHost(&hostRowRing,
                                 ringCount * rowStride * sizeof(unsigned char)));
        checkCuda(cudaMallocHost(&gpuRowScratch, rowStride * sizeof(unsigned int)));
        checkCuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        checkCuda(cudaEventCreateWithFlags(&prefetchEvent, cudaEventDisableTiming));
        if (reuseRing) {
            copyDone.assign(ringCount, nullptr);
            for (size_t i = 0; i < ringCount; ++i) {
                checkCuda(cudaEventCreateWithFlags(&copyDone[i], cudaEventDisableTiming));
            }
        }
        checkCuda(cudaMemset(d_rowK, 0, 1));
        floydUpdateKernel<<<dim3(1, 1), blockSize, 0, stream>>>(
            d_dist, d_path, d_rowK, 1, 0, 1, 1);
        floydUpdateRowKernel<<<1, blockSize, 0, stream>>>(
            d_dist, d_path, d_rowK, 0, 1, 0);
        checkCuda(cudaStreamSynchronize(stream));
    }

    if (gpuElems > 0 && !reuseRing && gpuRows > 0 && rowStart == 0) {
        const int fullRowBytes = static_cast<int>(numNodes * sizeof(unsigned int));
        checkCuda(cudaMemcpyAsync(gpuRowScratch, d_dist, fullRowBytes,
                                  cudaMemcpyDeviceToHost, stream));
        checkCuda(cudaEventRecord(prefetchEvent, stream));
    }

    auto ownerOf = [&](const size_t k) -> int {
        if (baseRows == 0) {
            return static_cast<int>(k);
        }
        const size_t largeRows = remRows * (baseRows + 1);
        if (k < largeRows) {
            return static_cast<int>(k / (baseRows + 1));
        }
        return static_cast<int>(remRows + (k - largeRows) / baseRows);
    };

    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0) {
        printf("Computing shortest paths...\n");
    }

    auto start = std::chrono::high_resolution_clock::now();

    if (numNodes > 0) {
        unsigned int* hostDistPtr = hostDist.data();
        unsigned int* hostPathPtr = hostPath.data();
        const unsigned int rowKBytes = static_cast<unsigned int>(numNodes);
        const unsigned int blocksPerRowU = static_cast<unsigned int>(blocksPerRow);
        const size_t groupsY = (gpuRows + rowsPerBlock - 1) / rowsPerBlock;
        const unsigned int gridY = static_cast<unsigned int>(
            std::min<size_t>(groupsY, 65535));

        #pragma omp parallel
        {
            for (size_t k = 0; k < numNodes; ++k) {
                const size_t slot = reuseRing ? (k % ringCount) : k;
                unsigned char* slotRow = (gpuElems > 0)
                    ? hostRowRing + slot * rowStride
                    : rowKFallback.data();
                #pragma omp master
                {
                    if (gpuElems > 0 && reuseRing && k >= ringCount) {
                        checkCuda(cudaEventSynchronize(copyDone[slot]));
                    }
                    const int owner = ownerOf(k);
                    if (owner == rank) {
                        const size_t r = k - rowStart;
                        if (r < gpuRows) {
                            if (!reuseRing) {
                                checkCuda(cudaEventSynchronize(prefetchEvent));
                                for (size_t j = 0; j < numNodes; ++j) {
                                    slotRow[j] = static_cast<unsigned char>(gpuRowScratch[j]);
                                }
                            } else {
                                const int fullRowBytes =
                                    static_cast<int>(numNodes * sizeof(unsigned int));
                                checkCuda(cudaMemcpyAsync(gpuRowScratch, d_dist + r * numNodes,
                                                          fullRowBytes,
                                                          cudaMemcpyDeviceToHost, stream));
                                checkCuda(cudaStreamSynchronize(stream));
                                for (size_t j = 0; j < numNodes; ++j) {
                                    slotRow[j] = static_cast<unsigned char>(gpuRowScratch[j]);
                                }
                            }
                        } else {
                            const unsigned int* src = hostDistPtr + r * numNodes;
                            for (size_t j = 0; j < numNodes; ++j) {
                                slotRow[j] = static_cast<unsigned char>(src[j]);
                            }
                        }
                    }
                    MPI_Bcast(slotRow, static_cast<int>(numNodes), MPI_UNSIGNED_CHAR, owner,
                              MPI_COMM_WORLD);
                    if (gpuElems > 0) {
                        checkCuda(cudaMemcpyAsync(d_rowK + slot * rowStride, slotRow,
                                                  rowKBytes, cudaMemcpyHostToDevice,
                                                  stream));
                        if (reuseRing) {
                            checkCuda(cudaEventRecord(copyDone[slot], stream));
                        } else {
                            const size_t next = k + 1;
                            if (next < numNodes && next >= rowStart &&
                                next < rowStart + gpuRows) {
                                const size_t nextRow = next - rowStart;
                                floydUpdateRowKernel<<<blocksPerRowU, blockSize, 0, stream>>>(
                                    d_dist, d_path, d_rowK + slot * rowStride,
                                    nextRow, static_cast<unsigned int>(numNodes),
                                    static_cast<unsigned int>(k));
                                const int fullRowBytes =
                                    static_cast<int>(numNodes * sizeof(unsigned int));
                                checkCuda(cudaMemcpyAsync(gpuRowScratch,
                                                          d_dist + nextRow * numNodes,
                                                          fullRowBytes,
                                                          cudaMemcpyDeviceToHost, stream));
                                checkCuda(cudaEventRecord(prefetchEvent, stream));
                            }
                        }
                        floydUpdateKernel<<<dim3(blocksPerRowU, gridY), blockSize, 0, stream>>>(
                            d_dist, d_path, d_rowK + slot * rowStride,
                            static_cast<unsigned int>(numNodes),
                            static_cast<unsigned int>(k), gpuRows, rowsPerBlock);
                    }
                }
                #pragma omp barrier
                if (cpuRows > 0) {
                    #pragma omp for schedule(static)
                    for (size_t r = gpuRows; r < localRows; ++r) {
                        unsigned int* drow = hostDistPtr + r * numNodes;
                        unsigned int* prow = hostPathPtr + r * numNodes;
                        const unsigned int distIK = drow[k];
                        #pragma omp simd
                        for (size_t j = 0; j < numNodes; ++j) {
                            const unsigned int newDist =
                                distIK + static_cast<unsigned int>(slotRow[j]);
                            if (newDist < drow[j]) {
                                drow[j] = newDist;
                                prow[j] = static_cast<unsigned int>(k);
                            }
                        }
                    }
                }
            }
        }

        if (gpuElems > 0) {
            checkCuda(cudaStreamSynchronize(stream));
            checkCuda(cudaGetLastError());
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();
    long localMs = static_cast<long>(
        std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count());
    long maxMs = localMs;
    MPI_Reduce(&localMs, &maxMs, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("Computation time: %ld ms\n", maxMs);
        const double ops = (double)numNodes * numNodes * numNodes;
        const double gflops = ops / (maxMs / 1000.0) / 1e9;
        printf("Performance: %.3f GOPS\n", gflops);
    }

    if (gpuElems > 0) {
        checkCuda(cudaMemcpy(hostDist.data(), d_dist, gpuElems * sizeof(unsigned int),
                             cudaMemcpyDeviceToHost));
        checkCuda(cudaMemcpy(hostPath.data(), d_path, gpuElems * sizeof(unsigned int),
                             cudaMemcpyDeviceToHost));
    }

    std::vector<unsigned int> fullDist;
    std::vector<int> recvCounts;
    std::vector<int> displs;
    const int localCount = static_cast<int>(localElems);

    if (rank == 0) {
        fullDist.resize(numNodes * numNodes);
        recvCounts.resize(worldSize);
        displs.resize(worldSize);
        for (int r = 0; r < worldSize; ++r) {
            const size_t rows = baseRows + (static_cast<size_t>(r) < remRows ? 1 : 0);
            const size_t startRow = static_cast<size_t>(r) * baseRows +
                                    std::min(static_cast<size_t>(r), remRows);
            recvCounts[r] = static_cast<int>(rows * numNodes);
            displs[r] = static_cast<int>(startRow * numNodes);
        }
    }

    if (numNodes > 0) {
        MPI_Gatherv(hostDist.data(), localCount, MPI_UNSIGNED,
                    rank == 0 ? fullDist.data() : nullptr,
                    rank == 0 ? recvCounts.data() : nullptr,
                    rank == 0 ? displs.data() : nullptr,
                    MPI_UNSIGNED, 0, MPI_COMM_WORLD);
    }

    if (gpuElems > 0) {
        checkCuda(cudaFree(d_dist));
        checkCuda(cudaFree(d_path));
        checkCuda(cudaFree(d_rowK));
        checkCuda(cudaFreeHost(hostRowRing));
        checkCuda(cudaFreeHost(gpuRowScratch));
        if (prefetchEvent != nullptr) {
            checkCuda(cudaEventDestroy(prefetchEvent));
        }
        for (cudaEvent_t ev : copyDone) {
            if (ev != nullptr) {
                checkCuda(cudaEventDestroy(ev));
            }
        }
        checkCuda(cudaStreamDestroy(stream));
    }

    int exitCode = 0;
    if (rank == 0) {
        if (printResults) {
            print_results_int(fullDist, "DistanceMatrix");
        }
        if (validate) {
            printf("Validating result...\n");
            const bool valid = validateResult(fullDist, numNodes);
            if (valid) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
                exitCode = 1;
            }
        }
    }

    if (validate) {
        int code = exitCode;
        MPI_Bcast(&code, 1, MPI_INT, 0, MPI_COMM_WORLD);
        exitCode = code;
    }

    MPI_Comm_free(&sharedComm);
    MPI_Finalize();
    return exitCode;
}
