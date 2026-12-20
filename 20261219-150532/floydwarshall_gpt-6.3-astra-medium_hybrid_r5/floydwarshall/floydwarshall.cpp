#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <climits>
#include <vector>
#include <mpi.h>
#include <omp.h>
#include <cuda_runtime.h>
#include "../common/results_output.hpp"

constexpr unsigned INF = 1000000000;
constexpr unsigned MAX_DISTANCE = 200;
constexpr int B = 64;
// Every pair has a direct edge of weight at most MAX_DISTANCE + 1.
// Store distances in bytes, but promote both operands before adding.
using Distance = unsigned char;
static_assert(MAX_DISTANCE + 1 < UCHAR_MAX);

inline size_t idx2(size_t i, size_t j, size_t n) { return j * n + i; }

void check(cudaError_t status, int line) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA failure at line %d: %s\n", line, cudaGetErrorString(status));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}
#define CUDA(call) check((call), __LINE__)

// glibc rand_r advances its 32-bit LCG three times per result. Compose
// affine maps by squaring to start each row at its exact serial seed.
unsigned rowSeed(size_t offset) {
    unsigned seed = 42;
#ifdef __GLIBC__
    unsigned a = 1103515245u, b = 12345u;
    for (size_t steps = 3 * offset; steps; steps >>= 1) {
        if (steps & 1) seed = a * seed + b;
        b *= a + 1;
        a *= a;
    }
#else
    for (size_t i = 0; i < offset; ++i) rand_r(&seed);
#endif
    return seed;
}

void initialize(Distance* data, size_t first, size_t rows, size_t n, size_t pitch) {
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < rows; ++i) {
        Distance* row = data + i * pitch;
        size_t global = first + i;
        size_t count = global < n ? n : 0;
        unsigned seed = rowSeed(global * n);
        for (size_t j = 0; j < count; ++j)
            row[j] = 1 + unsigned(double(MAX_DISTANCE) * rand_r(&seed) / RAND_MAX);
        std::fill(row + count, row + pitch, UCHAR_MAX);
        row[global] = 0;
    }
}

// The pivot row and column cannot improve at step k (zero diagonal).
// Leaving them untouched makes a single barrier per step sufficient.
__global__ void closeDiagonal(Distance* tile, size_t pitch) {
    __shared__ int d[B][B];
    int x = threadIdx.x, y = threadIdx.y;
    for (int i = y; i < B; i += 16)
        d[i][x] = tile[i * pitch + x];
    __syncthreads();
    for (int k = 0; k < B; ++k) {
        int right = d[k][x];
        #pragma unroll
        for (int i = y; i < B; i += 16)
            if (i != k && x != k)
                d[i][x] = min(d[i][x], d[i][k] + right);
        __syncthreads();
    }
    for (int i = y; i < B; i += 16)
        tile[i * pitch + x] = d[i][x];
}

enum Phase { Row, Column, Interior };

// Once the diagonal is closed, both panels are independent min-plus
// products. The interior then consumes those two completed panels.
template<Phase phase>
__global__ void relax(Distance* data, const Distance* panel, size_t pitch,
                      int pivot, int localPivot, int begin = 0, int skip = -1) {
    int r = phase == Row ? localPivot : begin + int(blockIdx.y);
    if (phase == Interior && r == skip) return;
    int c = phase == Column ? pivot : int(blockIdx.x);
    if ((phase != Row && r == localPivot) || (phase != Column && c == pivot)) return;
    Distance* base = data + size_t(r) * B * pitch;
    Distance* out = base + c * B;
    const Distance* left = base + pivot * B;
    const Distance* right = panel + c * B;
    __shared__ int a[B][B], b[B][B];
    int x = threadIdx.x, y = threadIdx.y;
    int acc[8][2];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int u = y + 8*i, v = x + 32*j;
            size_t pos = u * pitch + v;
            a[u][v] = left[pos];
            b[u][v] = right[pos];
            acc[i][j] = out[pos];
        }
    }
    __syncthreads();
    #pragma unroll 8
    for (int k = 0; k < B; ++k) {
        int b0 = b[k][x], b1 = b[k][x+32];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int v = a[y + 8*i][k];
            acc[i][0] = min(acc[i][0], v + b0);
            acc[i][1] = min(acc[i][1], v + b1);
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        size_t pos = (y + 8*i) * pitch + x;
        out[pos] = acc[i][0];
        out[pos+32] = acc[i][1];
    }
}

void floydWarshall(Distance* data, Distance* remote, Distance* staging,
                   int tiles, int rank, int ranks, MPI_Comm active, MPI_Win shared) {
    size_t pitch = size_t(tiles) * B;
    size_t bytes = B * pitch;
    int first = size_t(tiles) * rank / ranks;
    int local = size_t(tiles) * (rank + 1) / ranks - first;
    dim3 threads(32, 8);
    cudaEvent_t ready;
    CUDA(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    auto buffer = [&](int k) {
        return shared == MPI_WIN_NULL ? staging : staging + (k % 2) * bytes;
    };
    auto prepare = [&](int k) {
        Distance* row = data + (k - first) * bytes;
        closeDiagonal<<<1, dim3(B,16)>>>(row + k * B, pitch);
        relax<Row><<<tiles, threads>>>(data, row, pitch, k, k - first);
        if (ranks > 1) {
            CUDA(cudaMemcpyAsync(buffer(k), row, bytes, cudaMemcpyDeviceToHost));
            CUDA(cudaEventRecord(ready));
        }
    };
    if (rank == 0) prepare(0);
    for (int k = 0; k < tiles; ++k) {
        int owner = ((size_t(k) + 1) * ranks - 1) / tiles;
        int p = k - first;
        Distance* panel = rank == owner ? data + p * bytes : remote;
        if (ranks > 1) {
            if (rank == owner) CUDA(cudaEventSynchronize(ready));
            if (shared != MPI_WIN_NULL) {
                // All GPUs on this node share two pinned slots. The barrier
                // publishes this slot and retires reads of the previous one.
                MPI_Win_sync(shared);
                MPI_Barrier(active);
                MPI_Win_sync(shared);
            } else {
                MPI_Bcast(staging, int(bytes), MPI_UNSIGNED_CHAR, owner, active);
            }
            if (rank != owner)
                CUDA(cudaMemcpy(remote, buffer(k), bytes, cudaMemcpyHostToDevice));
        }
        relax<Column><<<dim3(1,local), threads>>>(data, panel, pitch, k, p);

        // Update the next owner's pivot row first. The remaining rows read
        // only the current panel, so their work can overlap the broadcast.
        int next = p + 1;
        bool ahead = ranks > 1 && next >= 0 && next < local;
        if (ahead) {
            relax<Interior><<<tiles, threads>>>(data, panel, pitch, k, p, next);
            prepare(k + 1);
        }
        relax<Interior><<<dim3(tiles,local), threads>>>(
            data, panel, pitch, k, p, 0, ahead ? next : -1);
        if (ranks == 1 && k + 1 < tiles) prepare(k + 1);
        CUDA(cudaGetLastError());
    }
    CUDA(cudaDeviceSynchronize());
    CUDA(cudaEventDestroy(ready));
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

int run(int argc, char** argv, int rank, int world) {
    int n = 512;
    bool validate = false, printResults = false;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "-n") && i + 1 < argc) {
            n = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "-v")) {
            validate = true;
        } else if (!strcmp(argv[i], "-r")) {
            printResults = true;
        } else if (!strcmp(argv[i], "-h")) {
            if (!rank) printUsage(argv[0]);
            return 0;
        } else {
            if (!rank) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            return 1;
        }
    }
    if (n < 0 || n > 65535 * B) {
        if (!rank) fprintf(stderr, "Unsupported node count: %d\n", n);
        return 1;
    }
    int tiles = std::max(1, (n + B - 1) / B);
    int ranks = std::min(world, tiles);
    MPI_Comm active;
    MPI_Comm_split(MPI_COMM_WORLD, rank < ranks ? 0 : MPI_UNDEFINED, rank, &active);
    if (rank >= ranks) return 0;

    MPI_Comm node;
    MPI_Comm_split_type(active, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
    int localRank, devices, nodeSize;
    MPI_Comm_size(node, &nodeSize);
    MPI_Comm_rank(node, &localRank);
    MPI_Comm_free(&node);
    CUDA(cudaGetDeviceCount(&devices));
    if (!devices) {
        fprintf(stderr, "No CUDA device available\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    CUDA(cudaSetDevice(localRank % devices));

    if (!rank) {
        printf("Floyd-Warshall All-Pairs Shortest Path Benchmark\n");
        printf("Number of nodes: %d\n", n);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing graph...\n");
    }
    size_t pitch = tiles * B;
    auto startRow = [=](int r) { return int(size_t(tiles) * r / ranks) * B; };
    int first = startRow(rank), rows = startRow(rank + 1) - first;
    size_t bytes = rows * pitch;
    std::vector<Distance> host(bytes);
    initialize(host.data(), first, rows, n, pitch);
    Distance *data, *remote = nullptr, *staging = nullptr;
    MPI_Win shared = MPI_WIN_NULL;
    CUDA(cudaMalloc(&data, bytes));
    CUDA(cudaMemcpy(data, host.data(), bytes, cudaMemcpyHostToDevice));
    if (ranks > 1) {
        CUDA(cudaMalloc(&remote, B * pitch));
        if (nodeSize == ranks) {
            MPI_Aint length = 2 * B * pitch;
            MPI_Win_allocate_shared(rank ? 0 : length, 1, MPI_INFO_NULL, active,
                                    &staging, &shared);
            int unit;
            MPI_Win_shared_query(shared, 0, &length, &unit, &staging);
            MPI_Win_lock_all(0, shared);
            CUDA(cudaHostRegister(staging, length, cudaHostRegisterDefault));
        } else {
            CUDA(cudaMallocHost(&staging, B * pitch));
        }
    }
    // Resolve lazy CUDA module loading and PTX compilation before timing.
    cudaFuncAttributes attributes;
    CUDA(cudaFuncGetAttributes(&attributes, closeDiagonal));
    CUDA(cudaFuncGetAttributes(&attributes, relax<Row>));
    CUDA(cudaFuncGetAttributes(&attributes, relax<Column>));
    CUDA(cudaFuncGetAttributes(&attributes, relax<Interior>));
    CUDA(cudaDeviceSynchronize());
    if (!rank) printf("Computing shortest paths...\n");
    MPI_Barrier(active);
    double start = MPI_Wtime();
    floydWarshall(data, remote, staging, tiles, rank, ranks, active, shared);
    double elapsed = MPI_Wtime() - start, seconds;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, active);
    if (!rank) {
        printf("Computation time: %.3f ms\n", seconds * 1000);
        printf("Performance: %.3f GOPS\n", double(n) * n * n / seconds / 1e9);
    }
    if (validate || printResults)
        CUDA(cudaMemcpy(host.data(), data, bytes, cudaMemcpyDeviceToHost));
    CUDA(cudaFree(data));
    if (ranks > 1) {
        CUDA(cudaFree(remote));
        if (shared != MPI_WIN_NULL) {
            CUDA(cudaHostUnregister(staging));
            MPI_Win_unlock_all(shared);
            MPI_Win_free(&shared);
        } else {
            CUDA(cudaFreeHost(staging));
        }
    }

    int status = 0;
    if (validate || printResults) {
        // Count complete rows so even matrices larger than INT_MAX bytes
        // fit in the MPI_Gatherv count and displacement fields.
        if (ranks > 1) {
            std::vector<int> counts(ranks), offsets(ranks);
            for (int r = 0; r < ranks; ++r) {
                offsets[r] = startRow(r);
                counts[r] = startRow(r + 1) - offsets[r];
            }
            if (!rank) host.resize(pitch * pitch);
            MPI_Datatype row;
            MPI_Type_contiguous(int(pitch), MPI_UNSIGNED_CHAR, &row);
            MPI_Type_commit(&row);
            MPI_Gatherv(rank ? host.data() : MPI_IN_PLACE, rows, row, host.data(),
                        counts.data(), offsets.data(), row, 0, active);
            MPI_Type_free(&row);
        }
        if (!rank) {
            std::vector<unsigned> dist(size_t(n) * n);
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < n; ++i)
                std::copy_n(host.data() + i * pitch, n, dist.data() + size_t(i) * n);
            if (printResults) print_results_int(dist, "DistanceMatrix");
            if (validate) {
                printf("Validating result...\n");
                status = !validateResult(dist, n);
                printf("Validation: %s\n", status ? "FAILED" : "PASSED");
            }
        }
        MPI_Bcast(&status, 1, MPI_INT, 0, active);
    }
    MPI_Comm_free(&active);
    return status;
}

int main(int argc, char** argv) {
    int provided, rank, world;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) MPI_Abort(MPI_COMM_WORLD, 1);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world);
    int status = run(argc, argv, rank, world);
    MPI_Finalize();
    return status;
}
