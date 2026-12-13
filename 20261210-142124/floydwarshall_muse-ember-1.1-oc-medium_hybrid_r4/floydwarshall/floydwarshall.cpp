// Hybrid MPI + OpenMP + CUDA Floyd-Warshall.
//
// Parallelization strategy (unconditional):
//  * MPI: 1-D row-block decomposition of the distance matrix over ranks.
//    Rank r owns a contiguous block of rows i. For pivot k only row k and
//    column k of the owned rows are needed, so each iteration needs one
//    broadcast of a single row (n integers): O(n^2) total communication
//    versus O(n^3) work. Near-perfect load balance with contiguous blocks.
//  * OpenMP: one persistent team per MPI rank. Each thread drives one GPU
//    and computes a slice of the rank's row block. The number of threads /
//    GPUs per rank is adapted to the number of ranks sharing the node
//    (via MPI_Comm_split_type(MPI_COMM_TYPE_SHARED)), so total threads on
//    a node ~= number of GPUs regardless of how many ranks are launched.
//    The master OpenMP thread (the MPI thread) performs the per-iteration
//    pivot-row broadcast; host-side path initialization and result
//    validation are also OpenMP-parallelized.
//  * CUDA: dist/path blocks live on the GPU for the whole computation.
//    One kernel launch per pivot k per GPU slice; threads map to columns
//    j (contiguous, coalesced), pivot row held in a device buffer, dik is
//    a per-row scalar loaded from cache. Only the pivot row crosses the
//    PCIe/NVLink + MPI path each iteration (pinned host staging buffer).
//
// Storage is row-major: element (i,j) at dist[i*n+j] (identical to the
// original idx2(j,i,n)=i*n+j). The inner loop over j is contiguous in
// both dist and the pivot row on host and device.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <sched.h>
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

#define CUDA_CHECK(expr)                                                          \
    do {                                                                          \
        cudaError_t _e = (expr);                                                  \
        if (_e != cudaSuccess) {                                                  \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #expr, __FILE__,      \
                    __LINE__, cudaGetErrorString(_e));                            \
            MPI_Abort(MPI_COMM_WORLD, 1);                                         \
            exit(1);                                                              \
        }                                                                         \
    } while (0)

// Index calculation for flattened 2D array (kept from the original code)
inline constexpr size_t idx2(const size_t i, const size_t j, const size_t n) noexcept {
    return j * n + i;
}

// ---------------------------------------------------------------------------
// CUDA kernel: one thread per (i,j) element of this GPU's row slice.
//   dist[i][j] = min(dist[i][j], dist[i][k] + dist[k][j])
//   path[i][j] = k                       if improved
// ---------------------------------------------------------------------------
__global__ void floydWarshallKernel(unsigned int* __restrict__ dist,
                                    unsigned int* __restrict__ path,
                                    const unsigned int* __restrict__ pivotRow,
                                    const int n, const int k) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = blockIdx.y;
    if (j >= n) return;
    const size_t base = (size_t)i * (size_t)n;
    const unsigned int dik = dist[base + k];          // scalar per row (cached)
    const unsigned int cand = dik + pivotRow[j];      // pivotRow[j] = dist[k][j]
    if (cand < dist[base + j]) {
        dist[base + j] = cand;
        path[base + j] = (unsigned int)k;
    }
}

// Contiguous near-equal row block [start, start+count) for rank r of np.
static void rowBlock(const size_t n, const int np, const int r,
                     size_t& start, size_t& count) {
    const size_t base = n / (size_t)np;
    const size_t rem = n % (size_t)np;
    count = base + ((size_t)r < rem ? 1 : 0);
    start = (size_t)r * base + std::min<size_t>((size_t)r, rem);
}

static int ownerOfRow(const size_t n, const int np, const size_t row) {
    const size_t base = n / (size_t)np;
    const size_t rem = n % (size_t)np;
    const size_t cutoff = rem * (base + 1);
    if (row < cutoff) return (int)(row / (base + 1));
    return (int)(rem + (row - cutoff) / base);
}

// Identical generation to the original code: single rand_r sequence,
// seed 42, linear (row-major) order, then zero diagonal.
static void initializeDistanceMatrix(std::vector<unsigned int>& dist,
                                     const size_t numNodes,
                                     const unsigned int rangeMin,
                                     const unsigned int rangeMax) {
    unsigned int seed = 42;
    const double range = static_cast<double>(rangeMax - rangeMin) + 1.0;
    for (size_t i = 0; i < numNodes * numNodes; ++i) {
        dist[i] = rangeMin + (unsigned int)(range * rand_r(&seed) / (double)RAND_MAX);
    }
    for (size_t i = 0; i < numNodes; ++i) {
        dist[idx2(i, i, numNodes)] = 0;
    }
}

// Original path initialization sets path[i][j] = i for every element
// (both assignments in the original double loop yield the row index).
static void initializePathRows(unsigned int* path, const size_t n,
                               const size_t rowBegin, const size_t rowEnd) {
    for (size_t i = rowBegin; i < rowEnd; ++i) {
#pragma omp simd
        for (size_t j = 0; j < n; ++j) path[i * n + j] = (unsigned int)i;
    }
}

static bool validateResult(const std::vector<unsigned int>& dist, const size_t numNodes) {
    for (size_t i = 0; i < numNodes; ++i) {
        if (dist[idx2(i, i, numNodes)] != 0) {
            printf("Validation failed: diagonal element [%zu,%zu] is not zero\n", i, i);
            return false;
        }
    }
    // Triangle inequality on a sample of paths (as in the original).
    int failed = 0;
    const size_t lim = std::min(numNodes, static_cast<size_t>(10));
#pragma omp parallel
    {
#pragma omp for collapse(2) schedule(static)
        for (size_t i = 0; i < lim; ++i) {
            for (size_t j = 0; j < lim; ++j) {
                bool bad = false;
                for (size_t k = 0; k < numNodes && !bad; ++k) {
                    const unsigned int distIJ = dist[idx2(j, i, numNodes)];
                    const unsigned int distIK = dist[idx2(k, i, numNodes)];
                    const unsigned int distKJ = dist[idx2(j, k, numNodes)];
                    if (distIK < INF && distKJ < INF && distIK + distKJ < distIJ) bad = true;
                }
                if (bad) {
#pragma omp atomic write
                    failed = 1;
                }
            }
        }
    }
    if (failed) {
        printf("Validation failed: triangle inequality violated\n");
        return false;
    }
    return true;
}

static void printUsage(const char* progName) {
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
    if (provided < MPI_THREAD_FUNNELED) {
        fprintf(stderr, "MPI_THREAD_FUNNELED not provided\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    int rank = 0, np = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &np);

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
            if (rank == 0) printUsage(argv[0]);
            MPI_Finalize();
            return 0;
        } else {
            if (rank == 0) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 1;
        }
    }
    const size_t n = numNodes;
    const int nInt = (int)n;

    // ---- GPU / node topology -------------------------------------------------
    int gpuCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&gpuCount));
    if (gpuCount <= 0) {
        fprintf(stderr, "No CUDA devices available\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    MPI_Comm nodeComm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &nodeComm);
    int nodeRank = 0, nodeSize = 1;
    MPI_Comm_rank(nodeComm, &nodeRank);
    MPI_Comm_size(nodeComm, &nodeSize);

    // OpenMP threads (GPUs) per rank: ceil(gpuCount / ranks-per-node),
    // capped by available GPUs and the OpenMP thread pool. This spreads
    // the node's GPUs evenly over its ranks (1 rank/node -> all GPUs;
    // ranks == GPUs -> 1 thread/rank).
    int threadsPerRank = (gpuCount + nodeSize - 1) / nodeSize;
    threadsPerRank = std::max(1, std::min(gpuCount, threadsPerRank));
    threadsPerRank = std::min(threadsPerRank, omp_get_max_threads());
    threadsPerRank = std::max(1, threadsPerRank);

    auto deviceForThread = [&](int t) {
        return (nodeRank * threadsPerRank + t) % gpuCount;
    };

    // ---- This rank's row block ------------------------------------------------
    size_t myStart = 0, myRows = 0;
    rowBlock(n, np, rank, myStart, myRows);

    // Per-thread row slices (shared with all OpenMP threads).
    std::vector<size_t> sliceStart(threadsPerRank), sliceRows(threadsPerRank);
    {
        const size_t base = myRows / (size_t)threadsPerRank;
        const size_t rem = myRows % (size_t)threadsPerRank;
        size_t off = 0;
        for (int t = 0; t < threadsPerRank; ++t) {
            sliceRows[t] = base + ((size_t)t < rem ? 1 : 0);
            sliceStart[t] = off;
            off += sliceRows[t];
        }
    }
    auto sliceOfLocalRow = [&](size_t localRow) {
        for (int t = 0; t < threadsPerRank; ++t)
            if (localRow < sliceStart[t] + sliceRows[t]) return t;
        return threadsPerRank - 1;
    };

    // ---- Intra-node shared-memory pivot broadcast ------------------------------
    // When every rank is on this node, pivot rows are exchanged through an
    // MPI shared-memory window with an atomic sequence counter per rank,
    // avoiding OpenMPI collective latency on the per-iteration critical
    // path. Multi-node runs use MPI_Ibcast instead (see prefetch below).
    const bool useSharedBcast = (nodeSize == np && np > 1);
    MPI_Win shmWin = MPI_WIN_NULL;
    std::vector<unsigned int*> segDataByWorld(np, nullptr);
    std::vector<uint64_t*> segSeqByWorld(np, nullptr);
    std::vector<uint64_t*> segAckByWorld(np, nullptr);
    unsigned int* mySegData = nullptr;
    uint64_t* mySegSeq = nullptr;
    uint64_t* mySegAck = nullptr;
    uint64_t myLastPublishedSeq = 0;  // master thread only
    if (useSharedBcast) {
        const size_t seqOff = ((n * sizeof(unsigned int)) + 7) & ~(size_t)7;
        const size_t ackOff = seqOff + sizeof(uint64_t);
        const MPI_Aint segBytes = (MPI_Aint)(ackOff + (size_t)nodeSize * sizeof(uint64_t));
        void* base = nullptr;
        MPI_Win_allocate_shared(segBytes, 1, MPI_INFO_NULL, nodeComm, &base, &shmWin);
        std::vector<int> nodeRankOf(np);
        MPI_Allgather(&nodeRank, 1, MPI_INT, nodeRankOf.data(), 1, MPI_INT,
                      MPI_COMM_WORLD);
        for (int r = 0; r < np; ++r) {
            MPI_Aint sz = 0;
            int dispUnit = 1;
            void* ptr = nullptr;
            MPI_Win_shared_query(shmWin, nodeRankOf[r], &sz, &dispUnit, &ptr);
            segDataByWorld[r] = (unsigned int*)ptr;
            segSeqByWorld[r] = (uint64_t*)((char*)ptr + seqOff);
            segAckByWorld[r] = (uint64_t*)((char*)ptr + ackOff);
        }
        mySegData = segDataByWorld[rank];
        mySegSeq = segSeqByWorld[rank];
        mySegAck = segAckByWorld[rank];
        *mySegSeq = 0;
        for (int c = 0; c < nodeSize; ++c) mySegAck[c] = 0;
        MPI_Win_sync(shmWin);
    }

    if (rank == 0) {
        printf("Floyd-Warshall All-Pairs Shortest Path Benchmark\n");
        printf("Number of nodes: %zu\n", numNodes);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // ---- Initialize distance matrix on rank 0, scatter row blocks -------------
    std::vector<unsigned int> distHost((size_t)myRows * n);
    std::vector<unsigned int> fullDist;
    if (rank == 0) {
        fullDist.assign(n * n, 0);
        printf("Initializing graph...\n");
        initializeDistanceMatrix(fullDist, n, 1, MAX_DISTANCE);
    }
    {
        std::vector<int> counts(np), displs(np);
        for (int r = 0; r < np; ++r) {
            size_t s, c;
            rowBlock(n, np, r, s, c);
            counts[r] = (int)(c * n);
            displs[r] = (int)(s * n);
        }
        MPI_Scatterv(rank == 0 ? fullDist.data() : nullptr, counts.data(), displs.data(),
                     MPI_UNSIGNED, distHost.data(), (int)(myRows * n),
                     MPI_UNSIGNED, 0, MPI_COMM_WORLD);
    }
    // Path for owned rows (host copy, uploaded per GPU slice below).
    std::vector<unsigned int> pathHost((size_t)myRows * n);
    if (myRows > 0) initializePathRows(pathHost.data(), n, 0, myRows);

    // Double-buffered pinned host staging buffers for pivot rows
    // (current + prefetched next), overlapped with GPU compute below.
    unsigned int* pinnedPivot = nullptr;
    const size_t pinnedElems = std::max<size_t>(2 * n, 16384);
    CUDA_CHECK(cudaHostAlloc(&pinnedPivot, pinnedElems * sizeof(unsigned int),
                             cudaHostAllocDefault));

    // Per-thread device buffers (filled inside the parallel region).
    // devPivot holds two buffers per thread: devPivot[2*t + (k&1)].
    std::vector<unsigned int*> devDist(threadsPerRank, nullptr);
    std::vector<unsigned int*> devPath(threadsPerRank, nullptr);
    std::vector<unsigned int*> devPivot(2 * (size_t)threadsPerRank, nullptr);
    // Completion events for the async pivot uploads, 2 per thread, used to
    // guarantee a pinned staging slot is no longer being read before reuse.
    std::vector<cudaEvent_t> evPivot(2 * (size_t)threadsPerRank, nullptr);

    // Pre-initialize CUDA contexts on every device this rank will use, in
    // the main thread, before synchronization/timing. First use of a
    // device otherwise pays lazy context-creation cost inside the OpenMP
    // region, skewing ranks against each other.
    for (int t = 0; t < threadsPerRank; ++t) {
        CUDA_CHECK(cudaSetDevice(deviceForThread(t)));
        unsigned int* scratch = nullptr;
        CUDA_CHECK(cudaMalloc(&scratch, sizeof(unsigned int)));
        CUDA_CHECK(cudaFree(scratch));
    }

    if (rank == 0) printf("Computing shortest paths...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    // Warm up collective connections (one-time lazy BTL setup) so it is not
    // attributed to the timed compute loop. Not needed on the shared-memory
    // broadcast path, which avoids MPI collectives in the loop entirely.
    if (!useSharedBcast && n > 0)
        MPI_Bcast(pinnedPivot, nInt, MPI_UNSIGNED, 0, MPI_COMM_WORLD);

    std::chrono::high_resolution_clock::time_point tStart, tEnd;

    // ---- Persistent OpenMP team: each thread drives one GPU -------------------
#pragma omp parallel num_threads(threadsPerRank) default(shared)
    {
        const int t = omp_get_thread_num();
        const int dev = deviceForThread(t);
        const size_t sRows = sliceRows[t];
        const size_t sOff = sliceStart[t];  // offset in rows within this rank

        CUDA_CHECK(cudaSetDevice(dev));
        if (sRows > 0) {
            CUDA_CHECK(cudaMalloc(&devDist[t], sRows * n * sizeof(unsigned int)));
            CUDA_CHECK(cudaMalloc(&devPath[t], sRows * n * sizeof(unsigned int)));
            CUDA_CHECK(cudaMemcpy(devDist[t], distHost.data() + sOff * n,
                                  sRows * n * sizeof(unsigned int),
                                  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(devPath[t], pathHost.data() + sOff * n,
                                  sRows * n * sizeof(unsigned int),
                                  cudaMemcpyHostToDevice));
        }
        CUDA_CHECK(cudaMalloc(&devPivot[2 * t], n * sizeof(unsigned int)));
        CUDA_CHECK(cudaMalloc(&devPivot[2 * t + 1], n * sizeof(unsigned int)));
        CUDA_CHECK(cudaEventCreateWithFlags(&evPivot[2 * t], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&evPivot[2 * t + 1], cudaEventDisableTiming));
#pragma omp barrier

        const int threads = 256;
        const int blocksX = (nInt + threads - 1) / threads;

        // Software pipeline: pivot row k+1 is fetched/broadcast while the
        // kernel for k is still running on the GPUs. Double buffers:
        // slot (k&1) is in use by kernel k, slot ((k+1)&1) is prefetched.
        MPI_Request bcastReq = MPI_REQUEST_NULL;
#pragma omp master
        {
            tStart = std::chrono::high_resolution_clock::now();
            if (n > 0) {
                const int owner = ownerOfRow(n, np, 0);
                if (useSharedBcast) {
                    if (owner == rank) {
                        const size_t localRow = 0 - myStart;
                        const int ot = sliceOfLocalRow(localRow);
                        const size_t localInSlice = localRow - sliceStart[ot];
                        CUDA_CHECK(cudaSetDevice(deviceForThread(ot)));
                        CUDA_CHECK(cudaMemcpy(pinnedPivot,
                                              devDist[ot] + localInSlice * n,
                                              n * sizeof(unsigned int),
                                              cudaMemcpyDeviceToHost));
                        memcpy(mySegData, pinnedPivot, n * sizeof(unsigned int));
                        __atomic_store_n(mySegSeq, (uint64_t)1, __ATOMIC_RELEASE);
                        myLastPublishedSeq = 1;
                    } else {
                        uint64_t* srcSeq = segSeqByWorld[owner];
                        long spin = 0;
                        while (__atomic_load_n(srcSeq, __ATOMIC_ACQUIRE) < 1) {
#if defined(__x86_64__) || defined(__i386__)
                            __builtin_ia32_pause();
#endif
                            if (++spin > 1000000) { spin = 0; sched_yield(); }
                        }
                        memcpy(pinnedPivot, segDataByWorld[owner],
                               n * sizeof(unsigned int));
                        __atomic_store_n(&segAckByWorld[owner][nodeRank],
                                         (uint64_t)1, __ATOMIC_RELEASE);
                    }
                } else {
                    if (owner == rank && myRows > 0) {
                        const size_t localRow = 0 - myStart;
                        const int ot = sliceOfLocalRow(localRow);
                        const size_t localInSlice = localRow - sliceStart[ot];
                        CUDA_CHECK(cudaSetDevice(deviceForThread(ot)));
                        CUDA_CHECK(cudaMemcpy(pinnedPivot,
                                              devDist[ot] + localInSlice * n,
                                              n * sizeof(unsigned int),
                                              cudaMemcpyDeviceToHost));
                    }
                    MPI_Bcast(pinnedPivot, nInt, MPI_UNSIGNED, owner, MPI_COMM_WORLD);
                }
            }
        }
#pragma omp barrier
        if (n > 0) {
            CUDA_CHECK(cudaSetDevice(dev));
            CUDA_CHECK(cudaMemcpyAsync(devPivot[2 * t], pinnedPivot,
                                       n * sizeof(unsigned int),
                                       cudaMemcpyHostToDevice, 0));
            CUDA_CHECK(cudaEventRecord(evPivot[2 * t], 0));
        }
#pragma omp barrier

        for (size_t k = 0; k < n; ++k) {
            const int cur = (int)(k & 1);
            // Launch kernel k over this slice (chunked for gridDim.y <= 65535).
            // It is stream-ordered after the async pivot-row upload above.
            for (size_t chunk = 0; chunk < sRows; chunk += 65535) {
                const size_t chunkRows = std::min<size_t>(sRows - chunk, 65535);
                dim3 block(threads);
                dim3 grid((unsigned)blocksX, (unsigned)chunkRows);
                floydWarshallKernel<<<grid, block, 0, 0>>>(
                    devDist[t] + chunk * n, devPath[t] + chunk * n,
                    devPivot[2 * t + cur], nInt, (int)k);
            }
            if (k + 1 >= n) break;
#pragma omp barrier  // all threads have enqueued kernel k

            // Prefetch pivot row k+1 (master / MPI thread only). The owner
            // copy is stream-ordered after kernel k updated that row; the
            // broadcast then overlaps the tail of kernel k on the GPUs.
            const int ownerNext = ownerOfRow(n, np, k + 1);
            unsigned int* pinnedNext = pinnedPivot + ((k + 1) & 1) * n;
#pragma omp master
            {
                // Wait until every local upload from this pinned slot has
                // finished reading it (events sit between upload and kernel
                // in each stream, so this does not wait for any kernel).
                for (int tt = 0; tt < threadsPerRank; ++tt) {
                    CUDA_CHECK(cudaSetDevice(deviceForThread(tt)));
                    CUDA_CHECK(cudaEventSynchronize(evPivot[2 * tt + ((k + 1) & 1)]));
                }
                if (useSharedBcast) {
                    const uint64_t wantSeq = (uint64_t)(k + 2);
                    if (ownerNext == rank) {
                        // Flow control: do not overwrite the segment until
                        // every consumer acknowledged the previous publish.
                        if (myLastPublishedSeq > 0) {
                            for (int c = 0; c < nodeSize; ++c) {
                                if (c == nodeRank) continue;
                                long spin = 0;
                                while (__atomic_load_n(&mySegAck[c], __ATOMIC_ACQUIRE) <
                                       myLastPublishedSeq) {
#if defined(__x86_64__) || defined(__i386__)
                                    __builtin_ia32_pause();
#endif
                                    if (++spin > 1000000) { spin = 0; sched_yield(); }
                                }
                            }
                        }
                        const size_t localRow = (k + 1) - myStart;
                        const int ot = sliceOfLocalRow(localRow);
                        const size_t localInSlice = localRow - sliceStart[ot];
                        CUDA_CHECK(cudaSetDevice(deviceForThread(ot)));
                        CUDA_CHECK(cudaMemcpyAsync(pinnedNext,
                                                   devDist[ot] + localInSlice * n,
                                                   n * sizeof(unsigned int),
                                                   cudaMemcpyDeviceToHost, 0));
                        CUDA_CHECK(cudaStreamSynchronize(0));
                        memcpy(mySegData, pinnedNext, n * sizeof(unsigned int));
                        __atomic_store_n(mySegSeq, wantSeq, __ATOMIC_RELEASE);
                        myLastPublishedSeq = wantSeq;
                    } else {
                        unsigned int* srcData = segDataByWorld[ownerNext];
                        uint64_t* srcSeq = segSeqByWorld[ownerNext];
                        long spin = 0;
                        while (__atomic_load_n(srcSeq, __ATOMIC_ACQUIRE) < wantSeq) {
#if defined(__x86_64__) || defined(__i386__)
                            __builtin_ia32_pause();
#endif
                            if (++spin > 1000000) { spin = 0; sched_yield(); }
                        }
                        memcpy(pinnedNext, srcData, n * sizeof(unsigned int));
                        __atomic_store_n(&segAckByWorld[ownerNext][nodeRank],
                                         wantSeq, __ATOMIC_RELEASE);
                    }
                } else {
                    if (ownerNext == rank) {
                        const size_t localRow = (k + 1) - myStart;
                        const int ot = sliceOfLocalRow(localRow);
                        const size_t localInSlice = localRow - sliceStart[ot];
                        CUDA_CHECK(cudaSetDevice(deviceForThread(ot)));
                        CUDA_CHECK(cudaMemcpyAsync(pinnedNext,
                                                   devDist[ot] + localInSlice * n,
                                                   n * sizeof(unsigned int),
                                                   cudaMemcpyDeviceToHost, 0));
                        CUDA_CHECK(cudaStreamSynchronize(0));
                    }
                    MPI_Ibcast(pinnedNext, nInt, MPI_UNSIGNED, ownerNext,
                               MPI_COMM_WORLD, &bcastReq);
                }
            }
#pragma omp barrier  // broadcast issued / shared copy done; GPUs run kernel k
            if (!useSharedBcast) {
#pragma omp master
                {
                    MPI_Wait(&bcastReq, MPI_STATUS_IGNORE);
                }
#pragma omp barrier  // broadcast complete on every rank
            }
            CUDA_CHECK(cudaSetDevice(dev));
            CUDA_CHECK(cudaMemcpyAsync(devPivot[2 * t + (1 - cur)], pinnedNext,
                                       n * sizeof(unsigned int),
                                       cudaMemcpyHostToDevice, 0));
            CUDA_CHECK(cudaEventRecord(evPivot[2 * t + (1 - cur)], 0));
            // Loop: kernel k+1 enqueues after this upload on the same stream.
        }

        // Copy owned slices back to the host block (inside the timed region).
        CUDA_CHECK(cudaSetDevice(dev));
        CUDA_CHECK(cudaDeviceSynchronize());
        if (sRows > 0) {
            CUDA_CHECK(cudaMemcpy(distHost.data() + sOff * n, devDist[t],
                                  sRows * n * sizeof(unsigned int),
                                  cudaMemcpyDeviceToHost));
        }
#pragma omp barrier
#pragma omp master
        {
            tEnd = std::chrono::high_resolution_clock::now();
        }
    }  // end OpenMP parallel region

    double localSecs = std::chrono::duration<double>(tEnd - tStart).count();
    double secs = 0.0;
    MPI_Reduce(&localSecs, &secs, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    long long elapsedMs = 0;
    if (rank == 0) {
        elapsedMs = static_cast<long long>(secs * 1000.0);
        printf("Computation time: %lld ms\n", elapsedMs);
        double ops = (double)n * (double)n * (double)n;
        double gflops = (secs > 0) ? ops / secs / 1e9 : 0.0;
        printf("Performance: %.3f GOPS\n", gflops);
    }

    // ---- Gather full result on rank 0 -----------------------------------------
    if (rank == 0) {
        std::vector<int> counts(np), displs(np);
        for (int r = 0; r < np; ++r) {
            size_t s, c;
            rowBlock(n, np, r, s, c);
            counts[r] = (int)(c * n);
            displs[r] = (int)(s * n);
        }
        MPI_Gatherv(distHost.data(), (int)(myRows * n), MPI_UNSIGNED,
                    fullDist.data(), counts.data(), displs.data(),
                    MPI_UNSIGNED, 0, MPI_COMM_WORLD);
    } else {
        MPI_Gatherv(distHost.data(), (int)(myRows * n), MPI_UNSIGNED,
                    nullptr, nullptr, nullptr, MPI_UNSIGNED, 0, MPI_COMM_WORLD);
    }

    // Cleanup device buffers (one device context per OpenMP thread is gone
    // with the team; free via the devices used by this rank's threads).
    for (int t = 0; t < threadsPerRank; ++t) {
        CUDA_CHECK(cudaSetDevice(deviceForThread(t)));
        if (devDist[t]) CUDA_CHECK(cudaFree(devDist[t]));
        if (devPath[t]) CUDA_CHECK(cudaFree(devPath[t]));
        if (devPivot[2 * t]) CUDA_CHECK(cudaFree(devPivot[2 * t]));
        if (devPivot[2 * t + 1]) CUDA_CHECK(cudaFree(devPivot[2 * t + 1]));
        if (evPivot[2 * t]) CUDA_CHECK(cudaEventDestroy(evPivot[2 * t]));
        if (evPivot[2 * t + 1]) CUDA_CHECK(cudaEventDestroy(evPivot[2 * t + 1]));
    }
    CUDA_CHECK(cudaFreeHost(pinnedPivot));
    if (useSharedBcast) MPI_Win_free(&shmWin);
    MPI_Comm_free(&nodeComm);

    if (printResults && rank == 0) {
        print_results_int(fullDist, "DistanceMatrix");
    }

    if (validate && rank == 0) {
        printf("Validating result...\n");
        const bool valid = validateResult(fullDist, n);
        MPI_Finalize();
        if (valid) {
            printf("Validation: PASSED\n");
            return 0;
        }
        printf("Validation: FAILED\n");
        return 1;
    }

    MPI_Finalize();
    return 0;
}
