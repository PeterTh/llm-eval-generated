#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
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

#define FW_BLOCK_X 128
#define FW_BLOCK_Y 8

// Index calculation for flattened 2D array
inline constexpr size_t idx2(const size_t i, const size_t j, const size_t n) noexcept {
    return j * n + i;
}

// Advance the glibc rand_r LCG state by the requested number of steps.
// rand_r performs three LCG updates per call.
static uint32_t lcg_advance(uint32_t x, uint64_t steps) noexcept {
    uint64_t a_p = 1, c_p = 0;
    uint64_t a_b = 1103515245ULL, c_b = 12345ULL;
    while (steps != 0) {
        if (steps & 1ULL) {
            c_p = (a_b * c_p + c_b) & 0xffffffffULL;
            a_p = (a_b * a_p) & 0xffffffffULL;
        }
        c_b = (a_b * c_b + c_b) & 0xffffffffULL;
        a_b = (a_b * a_b) & 0xffffffffULL;
        steps >>= 1;
    }
    return static_cast<uint32_t>((a_p * static_cast<uint64_t>(x) + c_p) & 0xffffffffULL);
}

static uint32_t jump_rand_seed(uint32_t seed, uint64_t calls) noexcept {
    return lcg_advance(seed, 3ULL * calls);
}

static size_t rank_row_start(int rank, size_t numNodes, int numRanks) noexcept {
    const size_t base = numNodes / static_cast<size_t>(numRanks);
    const size_t rem = numNodes % static_cast<size_t>(numRanks);
    const size_t r = static_cast<size_t>(rank);
    return r * base + std::min(r, rem);
}

static int owner_rank_of_row(size_t k, size_t numNodes, int numRanks) noexcept {
    const size_t base = numNodes / static_cast<size_t>(numRanks);
    const size_t rem = numNodes % static_cast<size_t>(numRanks);
    const size_t big = rem * (base + 1);
    if (k < big) {
        return static_cast<int>(k / (base + 1));
    }
    return static_cast<int>(rem + (k - big) / base);
}

static size_t chunk_start(int tid, size_t total, int numThreads) noexcept {
    const size_t base = total / static_cast<size_t>(numThreads);
    const size_t rem = total % static_cast<size_t>(numThreads);
    const size_t t = static_cast<size_t>(tid);
    return t * base + std::min(t, rem);
}

__global__ __launch_bounds__(FW_BLOCK_X * FW_BLOCK_Y)
void fw_update_kernel(unsigned int* __restrict__ dist,
                      unsigned int* __restrict__ path,
                      const unsigned int* __restrict__ pivot,
                      int rows, int n, int k) {
    __shared__ unsigned int sPivot[FW_BLOCK_X];
    __shared__ unsigned int sCol[FW_BLOCK_Y];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int j = blockIdx.x * FW_BLOCK_X + tx;
    const int row = blockIdx.y * FW_BLOCK_Y + ty;

    if (ty == 0) {
        sPivot[tx] = (j < n) ? pivot[j] : 0u;
    }
    if (tx == 0) {
        if (row < rows) {
            sCol[ty] = dist[static_cast<size_t>(row) * static_cast<size_t>(n) +
                            static_cast<size_t>(k)];
        } else {
            sCol[ty] = 0u;
        }
    }
    __syncthreads();

    if (row >= rows || j >= n) {
        return;
    }

    unsigned int* drow = dist + static_cast<size_t>(row) * static_cast<size_t>(n);
    unsigned int* prow = path + static_cast<size_t>(row) * static_cast<size_t>(n);
    const unsigned int dik = sCol[ty];
    const unsigned int newDist = dik + sPivot[tx];
    if (newDist < drow[j]) {
        drow[j] = newDist;
        prow[j] = static_cast<unsigned int>(k);
    }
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
    int numRanks = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &numRanks);

    size_t numNodes = 512;
    bool validate = false;
    bool printResults = false;
    int parseStatus = 0;
    bool showHelp = false;

    // Parse command line arguments
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            long long parsed = atoll(argv[++i]);
            numNodes = parsed > 0 ? static_cast<size_t>(parsed) : 0;
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            printResults = true;
        } else if (strcmp(argv[i], "-h") == 0) {
            showHelp = true;
        } else {
            if (rank == 0) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            parseStatus = 1;
        }
    }

    if (parseStatus != 0) {
        MPI_Finalize();
        return 1;
    }
    if (showHelp) {
        if (rank == 0) {
            printUsage(argv[0]);
        }
        MPI_Finalize();
        return 0;
    }

    if (rank == 0) {
        printf("Floyd-Warshall All-Pairs Shortest Path Benchmark\n");
        printf("Number of nodes: %zu\n", numNodes);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing graph...\n");
        fflush(stdout);
    }

    // Determine GPUs available to this rank on its shared-memory node.
    MPI_Comm nodeComm = MPI_COMM_NULL;
#ifdef MPI_COMM_TYPE_SHARED
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &nodeComm);
#else
    MPI_Comm_dup(MPI_COMM_WORLD, &nodeComm);
#endif
    int localRank = rank;
    int nodeSize = numRanks;
    MPI_Comm_rank(nodeComm, &localRank);
    MPI_Comm_size(nodeComm, &nodeSize);

    int deviceCount = 0;
    cudaError_t cudaErr = cudaGetDeviceCount(&deviceCount);
    if (cudaErr != cudaSuccess) {
        deviceCount = 0;
        cudaGetLastError();
    }

    std::vector<int> deviceIds;
    if (deviceCount > 0) {
        if (nodeSize >= deviceCount) {
            deviceIds.push_back(localRank % deviceCount);
        } else {
            for (int d = localRank; d < deviceCount; d += nodeSize) {
                deviceIds.push_back(d);
            }
        }
    }

    const bool useGpu = !deviceIds.empty();

    const size_t rowStart = rank_row_start(rank, numNodes, numRanks);
    const size_t rowEnd = rank_row_start(rank + 1, numNodes, numRanks);
    const size_t localRows = rowEnd - rowStart;
    const size_t localElems = localRows * numNodes;

    std::vector<unsigned int> localDist(localElems > 0 ? localElems : 1);
    std::vector<unsigned int> localPath(localElems > 0 ? localElems : 1);

    int numThreads = 1;
    if (useGpu) {
        int maxDevices = static_cast<int>(deviceIds.size());
        if (localRows == 0) {
            numThreads = 1;
        } else {
            numThreads = std::max(1, std::min(maxDevices, static_cast<int>(localRows)));
        }
    } else {
        int procs = omp_get_num_procs() / std::max(1, numRanks);
        procs = std::max(1, procs);
        if (localRows > 0) {
            procs = std::min(procs, static_cast<int>(localRows));
        } else {
            procs = 1;
        }
        numThreads = procs;
    }

    const double range = static_cast<double>(MAX_DISTANCE - 1) + 1.0;

    // Parallel exact initialization of the owned rows using OpenMP.
    #pragma omp parallel for num_threads(numThreads) schedule(static)
    for (int t = 0; t < numThreads; ++t) {
        const size_t cStart = chunk_start(t, localRows, numThreads);
        const size_t cEnd = chunk_start(t + 1, localRows, numThreads);
        if (cStart >= cEnd) {
            continue;
        }

        const size_t globalFirstRow = rowStart + cStart;
        unsigned int seed = jump_rand_seed(
            42u, static_cast<uint64_t>(globalFirstRow) * static_cast<uint64_t>(numNodes));

        const size_t baseIndex = cStart * numNodes;
        const size_t count = (cEnd - cStart) * numNodes;
        for (size_t x = 0; x < count; ++x) {
            localDist[baseIndex + x] =
                1u + static_cast<unsigned int>(
                         range * rand_r(&seed) / static_cast<double>(RAND_MAX));
        }

        for (size_t r = cStart; r < cEnd; ++r) {
            const size_t globalRow = rowStart + r;
            if (globalRow < numNodes) {
                localDist[r * numNodes + globalRow] = 0;
            }
            unsigned int* prow = &localPath[r * numNodes];
            std::fill(prow, prow + numNodes, static_cast<unsigned int>(globalRow));
        }
    }

    if (rank == 0) {
        printf("Computing shortest paths...\n");
        fflush(stdout);
    }

    std::vector<unsigned int*> dDistArr(static_cast<size_t>(numThreads), nullptr);
    std::vector<unsigned int*> dPathArr(static_cast<size_t>(numThreads), nullptr);
    std::vector<unsigned int*> dPivotArr(static_cast<size_t>(numThreads), nullptr);
    std::vector<cudaStream_t> streamArr(static_cast<size_t>(numThreads), nullptr);
    std::vector<cudaEvent_t> eventArr(static_cast<size_t>(numThreads), nullptr);
    unsigned int* bcastHostPinned = nullptr;

    // Set up GPUs, streams and copy the initialized graph before timing the
    // Floyd-Warshall computation (as in the original benchmark).
    if (useGpu) {
        cudaSetDevice(deviceIds[0]);
        cudaHostAlloc(reinterpret_cast<void**>(&bcastHostPinned),
                      numNodes * sizeof(unsigned int),
                      cudaHostAllocDefault | cudaHostAllocPortable);

        #pragma omp parallel num_threads(numThreads)
        {
            const int tid = omp_get_thread_num();
            const int dev = deviceIds[static_cast<size_t>(tid) % deviceIds.size()];
            const size_t cStart = chunk_start(tid, localRows, numThreads);
            const size_t cEnd = chunk_start(tid + 1, localRows, numThreads);
            const size_t cRows = cEnd - cStart;

            if (cRows > 0) {
                cudaSetDevice(dev);
                const size_t elems = cRows * numNodes;
                unsigned int* dDist = nullptr;
                unsigned int* dPath = nullptr;
                unsigned int* dPivot = nullptr;
                cudaStream_t stream = nullptr;
                cudaEvent_t h2dDone = nullptr;

                cudaMalloc(reinterpret_cast<void**>(&dDist), elems * sizeof(unsigned int));
                cudaMalloc(reinterpret_cast<void**>(&dPath), elems * sizeof(unsigned int));
                cudaMalloc(reinterpret_cast<void**>(&dPivot),
                           numNodes * sizeof(unsigned int));
                cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
                cudaEventCreateWithFlags(&h2dDone, cudaEventDisableTiming);

                cudaMemcpyAsync(dDist, &localDist[cStart * numNodes],
                                elems * sizeof(unsigned int),
                                cudaMemcpyHostToDevice, stream);
                cudaMemcpyAsync(dPath, &localPath[cStart * numNodes],
                                elems * sizeof(unsigned int),
                                cudaMemcpyHostToDevice, stream);
                cudaStreamSynchronize(stream);

                dDistArr[static_cast<size_t>(tid)] = dDist;
                dPathArr[static_cast<size_t>(tid)] = dPath;
                dPivotArr[static_cast<size_t>(tid)] = dPivot;
                streamArr[static_cast<size_t>(tid)] = stream;
                eventArr[static_cast<size_t>(tid)] = h2dDone;
            }
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    const auto start = std::chrono::high_resolution_clock::now();

    if (useGpu) {
        #pragma omp parallel num_threads(numThreads)
        {
            const int tid = omp_get_thread_num();
            const int dev = deviceIds[static_cast<size_t>(tid) % deviceIds.size()];
            const size_t cStart = chunk_start(tid, localRows, numThreads);
            const size_t cEnd = chunk_start(tid + 1, localRows, numThreads);
            const size_t cRows = cEnd - cStart;
            const size_t elems = cRows * numNodes;

            unsigned int* dDist = dDistArr[static_cast<size_t>(tid)];
            unsigned int* dPath = dPathArr[static_cast<size_t>(tid)];
            unsigned int* dPivot = dPivotArr[static_cast<size_t>(tid)];
            cudaStream_t stream = streamArr[static_cast<size_t>(tid)];
            cudaEvent_t h2dDone = eventArr[static_cast<size_t>(tid)];
            if (cRows > 0) {
                cudaSetDevice(dev);
            }

            for (size_t k = 0; k < numNodes; ++k) {
                if (k >= rowStart && k < rowEnd) {
                    const size_t lo = k - rowStart;
                    if (lo >= cStart && lo < cEnd) {
                        cudaMemcpyAsync(bcastHostPinned,
                                        dDist + (lo - cStart) * numNodes,
                                        numNodes * sizeof(unsigned int),
                                        cudaMemcpyDeviceToHost, stream);
                        cudaStreamSynchronize(stream);
                    }
                }

                #pragma omp barrier
                if (tid == 0) {
                    const int owner = owner_rank_of_row(k, numNodes, numRanks);
                    MPI_Bcast(bcastHostPinned, static_cast<int>(numNodes), MPI_UNSIGNED,
                              owner, MPI_COMM_WORLD);
                }
                #pragma omp barrier

                if (cRows > 0) {
                    cudaMemcpyAsync(dPivot, bcastHostPinned,
                                    numNodes * sizeof(unsigned int),
                                    cudaMemcpyHostToDevice, stream);
                    cudaEventRecord(h2dDone, stream);

                    const int gridX =
                        static_cast<int>((numNodes + FW_BLOCK_X - 1) / FW_BLOCK_X);
                    const int gridY =
                        static_cast<int>((cRows + FW_BLOCK_Y - 1) / FW_BLOCK_Y);
                    fw_update_kernel<<<dim3(gridX, gridY),
                                       dim3(FW_BLOCK_X, FW_BLOCK_Y),
                                       0, stream>>>(
                        dDist, dPath, dPivot,
                        static_cast<int>(cRows),
                        static_cast<int>(numNodes),
                        static_cast<int>(k));

                    // Ensures the pivot copy finished before the pinned host
                    // buffer is reused on the next iteration.
                    cudaEventSynchronize(h2dDone);
                }

                #pragma omp barrier
            }

            if (cRows > 0) {
                cudaStreamSynchronize(stream);
                cudaMemcpyAsync(&localDist[cStart * numNodes], dDist,
                                elems * sizeof(unsigned int),
                                cudaMemcpyDeviceToHost, stream);
                cudaMemcpyAsync(&localPath[cStart * numNodes], dPath,
                                elems * sizeof(unsigned int),
                                cudaMemcpyDeviceToHost, stream);
                cudaStreamSynchronize(stream);
            }
        }
    } else {
        std::vector<unsigned int> bcastHost(numNodes);

        #pragma omp parallel num_threads(numThreads)
        {
            const int tid = omp_get_thread_num();
            const size_t cStart = chunk_start(tid, localRows, numThreads);
            const size_t cEnd = chunk_start(tid + 1, localRows, numThreads);

            for (size_t k = 0; k < numNodes; ++k) {
                if (k >= rowStart && k < rowEnd) {
                    const size_t lo = k - rowStart;
                    if (lo >= cStart && lo < cEnd) {
                        std::memcpy(bcastHost.data(),
                                    &localDist[lo * numNodes],
                                    numNodes * sizeof(unsigned int));
                    }
                }

                #pragma omp barrier
                if (tid == 0) {
                    const int owner = owner_rank_of_row(k, numNodes, numRanks);
                    MPI_Bcast(bcastHost.data(), static_cast<int>(numNodes),
                              MPI_UNSIGNED, owner, MPI_COMM_WORLD);
                }
                #pragma omp barrier

                for (size_t r = cStart; r < cEnd; ++r) {
                    unsigned int* drow = &localDist[r * numNodes];
                    unsigned int* prow = &localPath[r * numNodes];
                    const unsigned int dik = drow[k];
                    for (size_t j = 0; j < numNodes; ++j) {
                        const unsigned int newDist = dik + bcastHost[j];
                        if (newDist < drow[j]) {
                            drow[j] = newDist;
                            prow[j] = static_cast<unsigned int>(k);
                        }
                    }
                }

                #pragma omp barrier
            }
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    const auto end = std::chrono::high_resolution_clock::now();
    const auto duration =
        std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    if (useGpu) {
        #pragma omp parallel num_threads(numThreads)
        {
            const int tid = omp_get_thread_num();
            const int dev = deviceIds[static_cast<size_t>(tid) % deviceIds.size()];
            const size_t cStart = chunk_start(tid, localRows, numThreads);
            const size_t cEnd = chunk_start(tid + 1, localRows, numThreads);
            if (cEnd > cStart) {
                cudaSetDevice(dev);
                cudaFree(dDistArr[static_cast<size_t>(tid)]);
                cudaFree(dPathArr[static_cast<size_t>(tid)]);
                cudaFree(dPivotArr[static_cast<size_t>(tid)]);
                cudaEventDestroy(eventArr[static_cast<size_t>(tid)]);
                cudaStreamDestroy(streamArr[static_cast<size_t>(tid)]);
            }
        }
        cudaFreeHost(bcastHostPinned);
    }

    if (rank == 0) {
        printf("Computation time: %ld ms\n", static_cast<long>(duration.count()));

        const double ops = static_cast<double>(numNodes) * numNodes * numNodes;
        const double gflops = ops / (duration.count() / 1000.0) / 1e9;
        printf("Performance: %.3f GOPS\n", gflops);
        fflush(stdout);
    }

    std::vector<unsigned int> fullDist;
    if (printResults || validate) {
        std::vector<int> counts(static_cast<size_t>(numRanks));
        std::vector<int> displs(static_cast<size_t>(numRanks));
        for (int r = 0; r < numRanks; ++r) {
            const size_t rStart = rank_row_start(r, numNodes, numRanks);
            const size_t rEnd = rank_row_start(r + 1, numNodes, numRanks);
            counts[static_cast<size_t>(r)] =
                static_cast<int>((rEnd - rStart) * numNodes);
            displs[static_cast<size_t>(r)] = static_cast<int>(rStart * numNodes);
        }
        if (rank == 0) {
            fullDist.resize(numNodes * numNodes);
        }
        MPI_Gatherv(localDist.data(),
                    static_cast<int>(localElems),
                    MPI_UNSIGNED,
                    rank == 0 ? fullDist.data() : nullptr,
                    counts.data(), displs.data(),
                    MPI_UNSIGNED, 0, MPI_COMM_WORLD);
    }

    if (printResults && rank == 0) {
        print_results_int(fullDist, "DistanceMatrix");
    }

    int exitCode = 0;
    if (validate) {
        if (rank == 0) {
            printf("Validating result...\n");
            const bool valid = validateResult(fullDist, numNodes);
            if (valid) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
                exitCode = 1;
            }
        }
        MPI_Bcast(&exitCode, 1, MPI_INT, 0, MPI_COMM_WORLD);
    }

    if (nodeComm != MPI_COMM_NULL) {
        MPI_Comm_free(&nodeComm);
    }
    MPI_Finalize();
    return exitCode;
}
