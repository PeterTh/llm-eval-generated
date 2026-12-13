// Floyd-Warshall all-pairs shortest paths: hybrid MPI + OpenMP + CUDA.
//
// Parallel decomposition
// ----------------------
// Original layout is idx2(j,i) = j*n + i (i contiguous).  MPI ranks own
// disjoint horizontal slabs of rows j (contiguous memory), each rank owns
// (all columns i x its rows).  For intermediate node k a rank needs:
//   * global pivot row      dist[k][*]   (all i)   -- one MPI_Bcast per k
//   * its local pivot column dist[*][k]             -- already local
//   * its local sub-matrix  dist[j][i]              -- resident on its GPU
// Hence communication is O(n^2) words total against O(n^3/P) work.
//
// Within a rank, OpenMP host threads each launch CUDA kernels for a row
// slab of the local sub-matrix on their own CUDA stream (concurrent
// launches, no host-side serialisation of the launch path).  The device
// kernel is the classic k-loop body with i mapped to contiguous threads
// (coalesced), the pivot row read coalesced once per thread and reused
// across warps via L1, and the pivot-column element broadcast within a
// warp.  Strict "<" update preserves the original tie-breaking for both
// dist and path (path[idx] = k), so results are bit-identical.
//
// The program unconditionally uses MPI (even for a single rank), OpenMP
// host parallelism (path initialisation, validation-side gather, kernel
// launches) and CUDA (all k iterations on device).  No fallback path.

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

// Index calculation for flattened 2D array (identical to the original)
inline constexpr size_t idx2(const size_t i, const size_t j, const size_t n) noexcept {
    return j * n + i;
}

#define CHECK_CUDA(call)                                                        \
    do {                                                                        \
        cudaError_t _e = (call);                                                \
        if (_e != cudaSuccess) {                                                \
            fprintf(stderr, "[rank %d] CUDA error %s at %s:%d: %s\n",           \
                    fw_rank, cudaGetErrorName(_e), __FILE__, __LINE__,          \
                    cudaGetErrorString(_e));                                  \
            MPI_Abort(MPI_COMM_WORLD, 1);                                       \
        }                                                                       \
    } while (0)

static int fw_rank = 0;

// ---------------------------------------------------------------- CUDA kernel
// One thread per column i; loops over RPT rows j reusing dist[k][i].
template <int RPT>
__global__ void __launch_bounds__(256)
floyd_warshall_kernel(const unsigned int* __restrict__ pivot_row,
                      unsigned int* __restrict__ dist,
                      unsigned int* __restrict__ path,
                      const int n, const int rows, const int k) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const unsigned int dist_ik = pivot_row[i];
    const int j_base = blockIdx.y * RPT;
#pragma unroll
    for (int r = 0; r < RPT; ++r) {
        const int j = j_base + r;
        if (j >= rows) break;
        const size_t row_off = static_cast<size_t>(j) * n;
        const unsigned int dist_kj = dist[row_off + k];
        const unsigned int new_dist = dist_ik + dist_kj;
        const size_t idx = row_off + i;
        if (new_dist < dist[idx]) {
            dist[idx] = new_dist;
            path[idx] = static_cast<unsigned int>(k);
        }
    }
}

__global__ void warmup_kernel() {}

template <int RPT>
static void launch_fw(const unsigned int* pivot_row, unsigned int* dist,
                      unsigned int* path, int n, int rows, int k,
                      cudaStream_t stream) {
    if (rows <= 0 || n <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<unsigned int>((n + 255) / 256),
              static_cast<unsigned int>((rows + RPT - 1) / RPT));
    floyd_warshall_kernel<RPT><<<grid, block, 0, stream>>>(pivot_row, dist,
                                                           path, n, rows, k);
    CHECK_CUDA(cudaGetLastError());
}

// ------------------------------------------------------------- original utils
// Bit-identical sequential seeding (rand_r, seed 42) on rank 0.
static void initializeDistanceMatrix(std::vector<unsigned int>& dist,
                                     const size_t numNodes) {
    unsigned int seed = 42;
    const double range =
        static_cast<double>(MAX_DISTANCE - 1) + 1.0;  // rangeMin = 1
    for (size_t i = 0; i < numNodes * numNodes; ++i) {
        dist[i] = 1u + (unsigned int)(range * rand_r(&seed) / (double)RAND_MAX);
    }
    for (size_t i = 0; i < numNodes; ++i) {
        dist[idx2(i, i, numNodes)] = 0;
    }
}

static bool validateResult(const std::vector<unsigned int>& dist,
                           const size_t numNodes) {
    for (size_t i = 0; i < numNodes; ++i) {
        if (dist[idx2(i, i, numNodes)] != 0) {
            printf("Validation failed: diagonal element [%zu,%zu] is not zero\n",
                   i, i);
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
                        printf("Validation failed: triangle inequality violated "
                               "at [%zu,%zu,%zu]\n",
                               i, j, k);
                        return false;
                    }
                }
            }
        }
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
    fflush(stdout);
}

// Row partition helpers (balanced contiguous slabs).
static int partition_count(int n, int p, int r) {
    const int base = (p > 0) ? n / p : n;
    const int rem = (p > 0) ? n % p : 0;
    return base + ((r < rem) ? 1 : 0);
}
static int partition_start(int n, int p, int r) {
    const int base = (p > 0) ? n / p : n;
    const int rem = (p > 0) ? n % p : 0;
    return r * base + std::min(r, rem);
}
static int owner_of_row(int row, int n, int p) {
    for (int r = 0; r < p; ++r) {
        const int s = partition_start(n, p, r);
        const int c = partition_count(n, p, r);
        if (row >= s && row < s + c) return r;
    }
    return 0;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &fw_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    const int rank = fw_rank;
    const int p = world_size;
    const bool is_root = (rank == 0);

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
            if (is_root) printUsage(argv[0]);
            MPI_Finalize();
            return 0;
        } else {
            if (is_root) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 1;
        }
    }

    if (is_root) {
        printf("Floyd-Warshall All-Pairs Shortest Path Benchmark\n");
        printf("Number of nodes: %zu\n", numNodes);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        fflush(stdout);
    }

    const int n = static_cast<int>(numNodes);

    // Balanced row slabs and element counts for Scatterv/Gatherv.
    std::vector<int> row_counts(p), row_starts(p);
    std::vector<int> elem_counts(p), elem_displs(p);
    for (int r = 0; r < p; ++r) {
        row_counts[r] = partition_count(n, p, r);
        row_starts[r] = partition_start(n, p, r);
        elem_counts[r] = static_cast<int>(static_cast<size_t>(row_counts[r]) * numNodes);
        elem_displs[r] = static_cast<int>(static_cast<size_t>(row_starts[r]) * numNodes);
    }
    const int my_rows = row_counts[rank];
    const int my_start = row_starts[rank];
    const size_t my_elems = static_cast<size_t>(my_rows) * numNodes;

    // ------------------------------------------------------------- CUDA device
    int device_count = 0;
    CHECK_CUDA(cudaGetDeviceCount(&device_count));
    if (device_count <= 0) {
        fprintf(stderr, "[rank %d] no CUDA device available\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    // One GPU per MPI rank per node (local rank modulo device count).
    int node_rank = 0;
    {
        MPI_Comm shared = MPI_COMM_NULL;
        MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &shared);
        if (shared != MPI_COMM_NULL) {
            MPI_Comm_rank(shared, &node_rank);
            MPI_Comm_free(&shared);
        }
    }
    const int device = node_rank % device_count;
    CHECK_CUDA(cudaSetDevice(device));
    if (is_root) {
        cudaDeviceProp prop;
        if (cudaGetDeviceProperties(&prop, device) == cudaSuccess) {
            printf("Devices: %d MPI rank(s), device %d: %s (compute %d.%d)\n",
                   p, device, prop.name, prop.major, prop.minor);
            fflush(stdout);
        }
    }

    // ------------------------------------------------- initialise (rank 0) + scatter
    if (is_root) printf("Initializing graph...\n");
    if (is_root) fflush(stdout);
    std::vector<unsigned int> full_dist;
    if (is_root) {
        full_dist.assign(numNodes * numNodes, 0u);
        if (numNodes > 0) initializeDistanceMatrix(full_dist, numNodes);
    }
    std::vector<unsigned int> local_dist(my_elems);
    MPI_Scatterv(is_root ? full_dist.data() : nullptr, elem_counts.data(),
                 elem_displs.data(), MPI_UNSIGNED, local_dist.data(),
                 static_cast<int>(my_elems), MPI_UNSIGNED, 0, MPI_COMM_WORLD);

    // Path slab: path[j][i] = j for every cell (equivalent to the original
    // double loop, whose two assignments both reduce to the row index).
    std::vector<unsigned int> local_path(my_elems);
    {
        const int omp_threads = std::max(1, omp_get_max_threads());
#pragma omp parallel for schedule(static) num_threads(std::min(omp_threads, 64))
        for (int jj = 0; jj < my_rows; ++jj) {
            const unsigned int gj = static_cast<unsigned int>(my_start + jj);
            unsigned int* row = local_path.data() + static_cast<size_t>(jj) * numNodes;
            for (size_t i = 0; i < numNodes; ++i) row[i] = gj;
        }
    }

    // ---------------------------------------------------------- device buffers
    const size_t alloc_elems = std::max<size_t>(my_elems, 1);
    unsigned int* d_dist = nullptr;
    unsigned int* d_path = nullptr;
    unsigned int* d_pivot = nullptr;
    CHECK_CUDA(cudaMalloc(&d_dist, alloc_elems * sizeof(unsigned int)));
    CHECK_CUDA(cudaMalloc(&d_path, alloc_elems * sizeof(unsigned int)));
    CHECK_CUDA(cudaMalloc(&d_pivot, std::max<size_t>(numNodes, 1) * sizeof(unsigned int)));
    if (my_elems > 0) {
        CHECK_CUDA(cudaMemcpy(d_dist, local_dist.data(), my_elems * sizeof(unsigned int),
                              cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_path, local_path.data(), my_elems * sizeof(unsigned int),
                              cudaMemcpyHostToDevice));
    }

    // Pinned host buffer for the pivot row (one MPI_Bcast per k).
    unsigned int* pivot_host = nullptr;
    if (n > 0) {
        CHECK_CUDA(cudaHostAlloc(&pivot_host, static_cast<size_t>(n) * sizeof(unsigned int),
                                 cudaHostAllocDefault));
    }

    // One CUDA stream per OpenMP slab (capped; oversubscribed thread pools
    // would only add launch overhead for these short per-k kernels).
    int slabs = std::max(1, omp_get_max_threads());
    slabs = std::min(slabs, 8);
    if (my_elems < (1u << 16)) slabs = 1;
    slabs = std::min(slabs, std::max(1, my_rows));
    std::vector<cudaStream_t> streams(static_cast<size_t>(slabs));
    for (int s = 0; s < slabs; ++s) {
        // Default (blocking) streams: implicitly synchronise with the
        // legacy default stream used for the synchronous pivot copies.
        CHECK_CUDA(cudaStreamCreate(&streams[s]));
        warmup_kernel<<<1, 1, 0, streams[s]>>>();
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    if (is_root) printf("Computing shortest paths...\n");
    if (is_root) fflush(stdout);

    // ------------------------------------------------------------------- timing
    MPI_Barrier(MPI_COMM_WORLD);
    const auto t_start = std::chrono::high_resolution_clock::now();

    // Cap rows-per-thread: 4-way register reuse for large slabs, 1 otherwise
    // (keeps enough blocks to fill the GPU for small graphs).
    const bool use_rpt4 = (my_elems >= (1u << 20));

    // ------------------------------------------------------------ main k loop
    for (int k = 0; k < n; ++k) {
        const int owner = owner_of_row(k, n, p);
        if (rank == owner) {
            // Device-wide sync first: pivot row k was last written by the
            // previous iteration's kernel, possibly on another slab stream
            // than streams[0], so a per-stream sync is not sufficient here.
            CHECK_CUDA(cudaDeviceSynchronize());
            const size_t off = static_cast<size_t>(k - my_start) * numNodes;
            CHECK_CUDA(cudaMemcpy(pivot_host, d_dist + off,
                                  static_cast<size_t>(n) * sizeof(unsigned int),
                                  cudaMemcpyDeviceToHost));
        }
        MPI_Bcast(pivot_host, n, MPI_UNSIGNED, owner, MPI_COMM_WORLD);
        // Synchronous H2D: makes the pivot visible to every slab stream
        // (host completion of the copy orders it before later launches).
        CHECK_CUDA(cudaMemcpy(d_pivot, pivot_host,
                              static_cast<size_t>(n) * sizeof(unsigned int),
                              cudaMemcpyHostToDevice));

        if (my_rows > 0) {
            const int chunk = (my_rows + slabs - 1) / slabs;
#pragma omp parallel num_threads(slabs)
            {
                // CUDA's current device is per-host-thread state: worker
                // threads default to device 0, so select this rank's
                // device explicitly before launching on its streams.
                CHECK_CUDA(cudaSetDevice(device));
                const int tid = omp_get_thread_num();
                const int r0 = tid * chunk;
                const int r1 = std::min(my_rows, r0 + chunk);
                if (r1 > r0) {
                    unsigned int* sdist = d_dist + static_cast<size_t>(r0) * numNodes;
                    unsigned int* spath = d_path + static_cast<size_t>(r0) * numNodes;
                    if (use_rpt4) {
                        launch_fw<4>(d_pivot, sdist, spath, n, r1 - r0, k, streams[tid]);
                    } else {
                        launch_fw<1>(d_pivot, sdist, spath, n, r1 - r0, k, streams[tid]);
                    }
                }
                // Join point for this k: barrier at region end then exposes
                // the updated pivot row of the next iteration.
                CHECK_CUDA(cudaStreamSynchronize(streams[tid]));
            }
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    const auto t_end = std::chrono::high_resolution_clock::now();
    const double seconds =
        std::chrono::duration_cast<std::chrono::duration<double>>(t_end - t_start).count();
    const long long ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(t_end - t_start).count();

    // ------------------------------------------------------------- gather back
    for (int s = 0; s < slabs; ++s) CHECK_CUDA(cudaStreamSynchronize(streams[s]));
    if (my_elems > 0) {
        CHECK_CUDA(cudaMemcpy(local_dist.data(), d_dist,
                              my_elems * sizeof(unsigned int), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(local_path.data(), d_path,
                              my_elems * sizeof(unsigned int), cudaMemcpyDeviceToHost));
    }

    std::vector<unsigned int> full_path;
    if (is_root) {
        full_path.assign(numNodes * numNodes, 0u);
        // full_dist already holds the initial matrix everywhere; Gatherv
        // overwrites every slab (counts cover all n*n elements).
    }
    MPI_Gatherv(local_dist.data(), static_cast<int>(my_elems), MPI_UNSIGNED,
                is_root ? full_dist.data() : nullptr, elem_counts.data(),
                elem_displs.data(), MPI_UNSIGNED, 0, MPI_COMM_WORLD);
    MPI_Gatherv(local_path.data(), static_cast<int>(my_elems), MPI_UNSIGNED,
                is_root ? full_path.data() : nullptr, elem_counts.data(),
                elem_displs.data(), MPI_UNSIGNED, 0, MPI_COMM_WORLD);

    // --------------------------------------------------------------- cleanup
    for (int s = 0; s < slabs; ++s) cudaStreamDestroy(streams[s]);
    if (pivot_host) cudaFreeHost(pivot_host);
    cudaFree(d_pivot);
    cudaFree(d_path);
    cudaFree(d_dist);

    if (is_root) {
        printf("Computation time: %lld ms\n", ms);
        double ops = static_cast<double>(numNodes) * numNodes * numNodes;
        double gflops = (seconds > 0.0) ? (ops / seconds / 1e9) : 0.0;
        printf("Performance: %.3f GOPS\n", gflops);

        if (printResults) {
            print_results_int(full_dist, "DistanceMatrix");
        }
        int rc = 0;
        if (validate) {
            printf("Validating result...\n");
            const bool valid = validateResult(full_dist, numNodes);
            printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
            rc = valid ? 0 : 1;
        }
        MPI_Finalize();
        return rc;
    }

    MPI_Finalize();
    return 0;
}
