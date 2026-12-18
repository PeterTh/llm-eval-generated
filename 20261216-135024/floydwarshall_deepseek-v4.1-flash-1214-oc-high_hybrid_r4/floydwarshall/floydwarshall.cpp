#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstddef>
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

static inline void checkCuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(err));
        MPI_Abort(MPI_COMM_WORLD, 1);
        exit(1);
    }
}

// GPU update kernel: each block processes one row of the local row block.
// Row k (broadcast by its MPI owner) is supplied in rowK.
__global__ void fwKernelRow(unsigned int* __restrict__ dist,
                            unsigned int* __restrict__ path,
                            const unsigned int* __restrict__ rowK,
                            int n, int rows, int k) {
    const int i = blockIdx.x;
    if (i >= rows) return;

    unsigned int* __restrict__ drow = dist + static_cast<size_t>(i) * n;
    unsigned int* __restrict__ prow = path + static_cast<size_t>(i) * n;
    const unsigned int dik = drow[k];

    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        const unsigned int nd = dik + rowK[j];
        if (nd < drow[j]) {
            drow[j] = nd;
            prow[j] = static_cast<unsigned int>(k);
        }
    }
}

// Vectorized variant for n divisible by 4 (16-byte aligned rows).
__global__ void fwKernelRowVec(unsigned int* __restrict__ dist,
                               unsigned int* __restrict__ path,
                               const unsigned int* __restrict__ rowK,
                               int n, int rows, int k) {
    const int i = blockIdx.x;
    if (i >= rows) return;

    const int n4 = n >> 2;
    unsigned int* drow = dist + static_cast<size_t>(i) * n;
    unsigned int* prow = path + static_cast<size_t>(i) * n;
    const unsigned int dik = drow[k];

    const uint4* __restrict__ rk4 = reinterpret_cast<const uint4*>(rowK);
    uint4* __restrict__ dr4 = reinterpret_cast<uint4*>(drow);
    uint4* __restrict__ pr4 = reinterpret_cast<uint4*>(prow);

    for (int j4 = threadIdx.x; j4 < n4; j4 += blockDim.x) {
        uint4 a = dr4[j4];
        const uint4 b = rk4[j4];

        const unsigned int c0 = dik + b.x;
        const unsigned int c1 = dik + b.y;
        const unsigned int c2 = dik + b.z;
        const unsigned int c3 = dik + b.w;
        const bool u0 = c0 < a.x;
        const bool u1 = c1 < a.y;
        const bool u2 = c2 < a.z;
        const bool u3 = c3 < a.w;

        if (u0 | u1 | u2 | u3) {
            if (u0) a.x = c0;
            if (u1) a.y = c1;
            if (u2) a.z = c2;
            if (u3) a.w = c3;
            dr4[j4] = a;

            uint4 p = pr4[j4];
            if (u0) p.x = static_cast<unsigned int>(k);
            if (u1) p.y = static_cast<unsigned int>(k);
            if (u2) p.z = static_cast<unsigned int>(k);
            if (u3) p.w = static_cast<unsigned int>(k);
            pr4[j4] = p;
        }
    }
}

bool validateResult(const std::vector<unsigned int>& dist, const size_t numNodes) {
    // 1. Diagonal should be zero
    for (size_t i = 0; i < numNodes; ++i) {
        if (dist[idx2(i, i, numNodes)] != 0) {
            printf("Validation failed: diagonal element [%zu,%zu] is not zero\n", i, i);
            return false;
        }
    }

    // 2. Triangle inequality: dist[i][k] + dist[k][j] >= dist[i][j]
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
    int rank = 0, numRanks = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &numRanks);
    const bool isRoot = (rank == 0);

    size_t numNodes = 512;
    bool validate = false;
    bool printResults = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            numNodes = static_cast<size_t>(atoi(argv[++i]));
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            printResults = true;
        } else if (strcmp(argv[i], "-h") == 0) {
            if (isRoot) printUsage(argv[0]);
            MPI_Finalize();
            return 0;
        } else {
            if (isRoot) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 1;
        }
    }

    if (isRoot) {
        printf("Floyd-Warshall All-Pairs Shortest Path Benchmark\n");
        printf("Number of nodes: %zu\n", numNodes);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // Map each rank to a local GPU (round-robin over local node ranks).
    MPI_Comm localComm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &localComm);
    int localRank = 0, localSize = 1;
    MPI_Comm_rank(localComm, &localRank);
    MPI_Comm_size(localComm, &localSize);
    MPI_Comm_free(&localComm);

    int deviceCount = 0;
    checkCuda(cudaGetDeviceCount(&deviceCount), "cudaGetDeviceCount");
    if (deviceCount <= 0) {
        fprintf(stderr, "No CUDA-capable device found\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    checkCuda(cudaSetDevice(localRank % deviceCount), "cudaSetDevice");
    cudaStream_t stream = nullptr;
    checkCuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");

    const size_t n = numNodes;
    const size_t globalStart = (n * static_cast<size_t>(rank)) / static_cast<size_t>(numRanks);
    const size_t globalEnd = (n * static_cast<size_t>(rank + 1)) / static_cast<size_t>(numRanks);
    const int localRows = static_cast<int>(globalEnd - globalStart);

    // Hybrid intra-node split: most rows on GPU (CUDA), a slice on the CPU (OpenMP).
    int cpuRows = 0;
    if (localRows > 1) {
        cpuRows = std::max(1, localRows / 8);
        if (cpuRows >= localRows) cpuRows = localRows - 1;
    }
    const int gpuRows = localRows - cpuRows;

    // OpenMP thread count: divide node cores among co-located MPI ranks, cap by work.
    int ompThreads = 1;
    if (cpuRows > 0) {
        const int procs = omp_get_num_procs();
        const int perRank = std::max(1, procs / std::max(1, localSize));
        ompThreads = std::max(1, std::min(perRank, cpuRows));
        omp_set_num_threads(ompThreads);
    }

    // Device buffers (GPU-owned rows) and broadcast row buffer.
    unsigned int* d_dist = nullptr;
    unsigned int* d_path = nullptr;
    unsigned int* d_rowK = nullptr;
    const size_t gpuElems = static_cast<size_t>(gpuRows) * n;
    const size_t cpuElems = static_cast<size_t>(cpuRows) * n;

    if (gpuRows > 0) {
        checkCuda(cudaMalloc(&d_dist, gpuElems * sizeof(unsigned int)), "cudaMalloc dist");
        checkCuda(cudaMalloc(&d_path, gpuElems * sizeof(unsigned int)), "cudaMalloc path");
    }
    if (n > 0) {
        checkCuda(cudaMalloc(&d_rowK, n * sizeof(unsigned int)), "cudaMalloc rowK");
    }

    unsigned int* rowKBuf = nullptr;
    size_t rowKBytes = (n > 0 ? n : 1) * sizeof(unsigned int);
    checkCuda(cudaHostAlloc(reinterpret_cast<void**>(&rowKBuf), rowKBytes, cudaHostAllocDefault),
              "cudaHostAlloc rowK");

    // Host buffers for CPU-owned rows.
    std::vector<unsigned int> cpuDist(cpuElems);
    std::vector<unsigned int> cpuPath(cpuElems);

    if (isRoot) printf("Initializing graph...\n");

    // Reproduce the exact sequential RNG stream from the original benchmark.
    {
        unsigned int seed = 42;
        const double range = static_cast<double>(MAX_DISTANCE - 1) + 1.0;
        const size_t skip = globalStart * n;
        for (size_t t = 0; t < skip; ++t) {
            (void)rand_r(&seed);
        }

        // Temporary buffers for GPU-owned rows so initial values can be generated
        // with the exact sequential rand_r stream.
        std::vector<unsigned int> initDistGpu(gpuElems);
        std::vector<unsigned int> initPathGpu(gpuElems);

        for (int ri = 0; ri < localRows; ++ri) {
            const size_t gr = globalStart + static_cast<size_t>(ri);
            unsigned int* drow;
            unsigned int* prow;
            if (ri < gpuRows) {
                drow = initDistGpu.data() + static_cast<size_t>(ri) * n;
                prow = initPathGpu.data() + static_cast<size_t>(ri) * n;
            } else {
                const size_t ci = static_cast<size_t>(ri - gpuRows);
                drow = cpuDist.data() + ci * n;
                prow = cpuPath.data() + ci * n;
            }
            for (size_t j = 0; j < n; ++j) {
                drow[j] = 1u + static_cast<unsigned int>(
                    range * rand_r(&seed) / static_cast<double>(RAND_MAX));
                prow[j] = static_cast<unsigned int>(gr);
            }
            if (gr < n) drow[gr] = 0;  // diagonal
        }

        if (gpuRows > 0) {
            checkCuda(cudaMemcpy(d_dist, initDistGpu.data(), gpuElems * sizeof(unsigned int),
                                 cudaMemcpyHostToDevice), "H2D dist init");
            checkCuda(cudaMemcpy(d_path, initPathGpu.data(), gpuElems * sizeof(unsigned int),
                                 cudaMemcpyHostToDevice), "H2D path init");
        }
    }

    // Precompute owner rank of each global row k.
    std::vector<int> rowOwner(n, 0);
    for (int r = 0; r < numRanks; ++r) {
        const size_t s = (n * static_cast<size_t>(r)) / static_cast<size_t>(numRanks);
        const size_t e = (n * static_cast<size_t>(r + 1)) / static_cast<size_t>(numRanks);
        for (size_t k = s; k < e; ++k) rowOwner[k] = r;
    }

    if (isRoot) printf("Computing shortest paths...\n");

    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    const bool useVec = (n > 0) && ((n % 4) == 0);
    int blockSize = 128;
    if (useVec) {
        const int n4 = static_cast<int>(n >> 2);
        if (n4 >= 256) blockSize = 256;
        else if (n4 >= 128) blockSize = 128;
        else blockSize = std::max(32, ((n4 + 31) / 32) * 32);
    } else {
        if (n >= 512) blockSize = 256;
        else if (n >= 128) blockSize = 128;
        else blockSize = std::max(32, ((static_cast<int>(n) + 31) / 32) * 32);
    }

    for (size_t k = 0; k < n; ++k) {
        // Ensure previous iteration's GPU work finished on all ranks so that
        // rowKBuf / row ownership handoff and device buffers are coherent.
        if (gpuRows > 0) {
            checkCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
        }

        const int owner = rowOwner[k];
        const int localK = static_cast<int>(static_cast<ptrdiff_t>(k) - static_cast<ptrdiff_t>(globalStart));
        if (rank == owner) {
            if (localK < gpuRows) {
                checkCuda(cudaMemcpy(rowKBuf, d_dist + static_cast<size_t>(localK) * n,
                                     n * sizeof(unsigned int), cudaMemcpyDeviceToHost),
                          "D2H row k");
            } else {
                const size_t ci = static_cast<size_t>(localK - gpuRows);
                memcpy(rowKBuf, cpuDist.data() + ci * n, n * sizeof(unsigned int));
            }
        }

        MPI_Bcast(rowKBuf, static_cast<int>(n), MPI_UNSIGNED, owner, MPI_COMM_WORLD);

        // GPU slice (asynchronous, overlaps with CPU slice below).
        if (gpuRows > 0) {
            if (n > 0) {
                checkCuda(cudaMemcpyAsync(d_rowK, rowKBuf, n * sizeof(unsigned int),
                                          cudaMemcpyHostToDevice, stream), "H2D rowK");
            }
            if (useVec) {
                fwKernelRowVec<<<gpuRows, blockSize, 0, stream>>>(
                    d_dist, d_path, d_rowK, static_cast<int>(n), gpuRows, static_cast<int>(k));
            } else {
                fwKernelRow<<<gpuRows, blockSize, 0, stream>>>(
                    d_dist, d_path, d_rowK, static_cast<int>(n), gpuRows, static_cast<int>(k));
            }
            checkCuda(cudaGetLastError(), "kernel launch");
        }

        // CPU slice (OpenMP), executing concurrently with the GPU kernel.
        if (cpuRows > 0) {
            const int nInt = static_cast<int>(n);
            const int kInt = static_cast<int>(k);
            const unsigned int* __restrict__ rk = rowKBuf;
            unsigned int* __restrict__ cdist = cpuDist.data();
            unsigned int* __restrict__ cpath = cpuPath.data();
#pragma omp parallel for schedule(static)
            for (int ci = 0; ci < cpuRows; ++ci) {
                unsigned int* __restrict__ row = cdist + static_cast<size_t>(ci) * nInt;
                unsigned int* __restrict__ prow = cpath + static_cast<size_t>(ci) * nInt;
                const unsigned int dik = row[kInt];
                for (int j = 0; j < nInt; ++j) {
                    const unsigned int nd = dik + rk[j];
                    if (nd < row[j]) {
                        row[j] = nd;
                        prow[j] = static_cast<unsigned int>(kInt);
                    }
                }
            }
        }
    }

    if (gpuRows > 0) {
        checkCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize end");
    }

    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();

    if (isRoot) {
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
        printf("Computation time: %ld ms\n", duration.count());
        double ops = static_cast<double>(numNodes) * numNodes * numNodes;
        double gflops = ops / (duration.count() / 1000.0) / 1e9;
        printf("Performance: %.3f GOPS\n", gflops);
    }

    // Gather the full distance matrix on rank 0 for output/validation.
    std::vector<unsigned int> fullDist;
    if (printResults || validate) {
        std::vector<unsigned int> localHost(static_cast<size_t>(localRows) * n);
        if (gpuRows > 0) {
            checkCuda(cudaMemcpy(localHost.data(), d_dist, gpuElems * sizeof(unsigned int),
                                 cudaMemcpyDeviceToHost), "D2H gather");
        }
        if (cpuRows > 0) {
            memcpy(localHost.data() + gpuElems, cpuDist.data(),
                   cpuElems * sizeof(unsigned int));
        }

        std::vector<int> counts, displs;
        if (isRoot) {
            fullDist.resize(n * n);
            counts.resize(numRanks);
            displs.resize(numRanks);
            for (int r = 0; r < numRanks; ++r) {
                const size_t s = (n * static_cast<size_t>(r)) / static_cast<size_t>(numRanks);
                const size_t e = (n * static_cast<size_t>(r + 1)) / static_cast<size_t>(numRanks);
                counts[r] = static_cast<int>((e - s) * n);
                displs[r] = static_cast<int>(s * n);
            }
        }
        MPI_Gatherv(localHost.data(), static_cast<int>(localHost.size()), MPI_UNSIGNED,
                    isRoot ? fullDist.data() : nullptr,
                    isRoot ? counts.data() : nullptr,
                    isRoot ? displs.data() : nullptr,
                    MPI_UNSIGNED, 0, MPI_COMM_WORLD);
    }

    int ret = 0;
    if (isRoot) {
        if (printResults) {
            print_results_int(fullDist, "DistanceMatrix");
        }
        if (validate) {
            printf("Validating result...\n");
            bool valid = validateResult(fullDist, numNodes);
            if (valid) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
                ret = 1;
            }
        }
    }

    if (gpuRows > 0) {
        cudaFree(d_dist);
        cudaFree(d_path);
    }
    if (n > 0) cudaFree(d_rowK);
    cudaFreeHost(rowKBuf);
    cudaStreamDestroy(stream);
    MPI_Finalize();
    return ret;
}
