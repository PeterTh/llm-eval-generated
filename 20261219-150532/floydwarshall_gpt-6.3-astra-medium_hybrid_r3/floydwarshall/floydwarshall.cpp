#include <algorithm>
#include <cuda_runtime.h>
#include <mpi.h>
#include <omp.h>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../common/results_output.hpp"

constexpr unsigned int INF = 1000000000;
constexpr unsigned int MAX_DISTANCE = 200;

// Index calculation for flattened 2D array
inline constexpr size_t idx2(const size_t i, const size_t j, const size_t n) noexcept {
    return j * n + i;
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

// Direct edges are at most 201 (including rand_r == RAND_MAX). Distances
// only decrease. Use 255 for padding and widen before adding two edges.
using Distance = unsigned char;
using Index = unsigned int;
constexpr int B = 32;

void check(cudaError_t status, int line) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA failure at line %d: %s\n", line, cudaGetErrorString(status));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}
#define CUDA(call) check((call), __LINE__)

unsigned int seedAt(size_t offset) {
    unsigned int seed = 42;
#ifdef __GLIBC__
    // glibc rand_r advances its 32-bit LCG three times per result.
    // Exponentiate the affine map to start each row independently.
    unsigned int a = 1103515245u, b = 12345u;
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

void initialize(Distance* host, int first, int rows, int pitch, int n) {
    #pragma omp parallel num_threads(std::min(omp_get_max_threads(), (rows + 31) / 32))
    {
        int begin = static_cast<long long>(rows) * omp_get_thread_num() / omp_get_num_threads();
        int end = static_cast<long long>(rows) * (omp_get_thread_num() + 1) / omp_get_num_threads();
        unsigned int seed = seedAt(size_t(first + begin) * n);
        for (int i = begin; i < end; ++i) {
            Distance* row = host + size_t(i) * pitch;
            int width = first + i < n ? n : 0;
            for (int j = 0; j < width; ++j)
                row[j] = 1 + unsigned(double(MAX_DISTANCE) * rand_r(&seed) / RAND_MAX);
            std::fill(row + width, row + pitch, 255);
            row[first + i] = 0;
        }
    }
}

__global__ void initPaths(Index* path, size_t count, int first, int pitch) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += size_t(blockDim.x) * gridDim.x)
        path[i] = first + i / pitch;
}

// One warp holds the diagonal tile, one row per lane. Save the pivot
// column as it stood immediately before each scalar Floyd-Warshall step.
__global__ void diagonal(const Distance* tile, int pitch, Distance* columns) {
    int lane = threadIdx.x;
    unsigned int row[B];
    #pragma unroll
    for (int j = 0; j < B; ++j) row[j] = tile[size_t(lane) * pitch + j];
    #pragma unroll
    for (int k = 0; k < B; ++k) {
        unsigned int ik = row[k];
        columns[k * B + lane] = ik;
        #pragma unroll
        for (int j = 0; j < B; ++j)
            row[j] = min(row[j], ik + __shfl_sync(0xffffffff, row[j], k));
    }
}

// Each warp advances one column of the pivot rows, or one row of the
// local pivot columns. Record both operands in exact k order so even
// strict-improvement path updates agree with the unblocked recurrence.
template<bool pivotRows>
__global__ void panel(Distance* dist, Index* path, int pitch, int pivot, int first,
                      const Distance* input, Distance* output) {
    int lane = threadIdx.x;
    int line = blockIdx.x * blockDim.y + threadIdx.y;
    if (!pivotRows && (first + line) / B == pivot / B) return;
    size_t pos = pivotRows ? size_t(lane) * pitch + line
                           : size_t(line) * pitch + pivot + lane;
    unsigned int value = dist[pos], via = UINT_MAX, snapshot = 0;
    #pragma unroll
    for (int k = 0; k < B; ++k) {
        unsigned int edge = __shfl_sync(0xffffffff, value, k);
        if (lane == k) snapshot = value;
        unsigned int other = pivotRows ? input[k * B + lane]
                                       : input[size_t(k) * pitch + pivot + lane];
        if (edge + other < value) {
            value = edge + other;
            via = pivot + k;
        }
    }
    if (pivotRows) output[size_t(lane) * pitch + line] = snapshot;
    else output[size_t(line) * B + lane] = snapshot;
    dist[pos] = value;
    if (via != UINT_MAX) path[pos] = via;
}

__global__ void update(Distance* dist, Index* path, int pitch, int pivot, int first,
                       const Distance* left, const Distance* top) {
    int r = blockIdx.y * B, c = blockIdx.x * B;
    if (first + r == pivot || c == pivot) return;
    __shared__ unsigned int a[B][B], b[B][B];
    int x = threadIdx.x, y = threadIdx.y;
    unsigned int value[4], via[4];
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        int i = y + t * 8;
        a[i][x] = left[size_t(r + i) * B + x];
        b[i][x] = top[size_t(i) * pitch + c + x];
        size_t pos = size_t(r + i) * pitch + c + x;
        value[t] = dist[pos];
        via[t] = UINT_MAX;
    }
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < B; ++k) {
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            unsigned int candidate = a[y + t * 8][k] + b[k][x];
            if (candidate < value[t]) {
                value[t] = candidate;
                via[t] = pivot + k;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        size_t pos = size_t(r + y + t * 8) * pitch + c + x;
        dist[pos] = value[t];
        if (via[t] != UINT_MAX) path[pos] = via[t];
    }
}

// Contiguous groups of whole tiles, with at most one tile of imbalance.
int boundary(int rank, int tiles, int ranks) {
    return B * ((tiles / ranks) * rank + std::min(rank, tiles % ranks));
}

double floydWarshall(Distance* dist, Index* path, int pitch, int first, int rows,
                   int rank, int ranks, MPI_Comm comm) {
    Distance *top, *left, *columns, *exchange = nullptr;
    int bytes = pitch * B;
    CUDA(cudaMalloc(&top, bytes));
    CUDA(cudaMalloc(&left, rows * B));
    CUDA(cudaMalloc(&columns, B * B));
    if (ranks > 1) CUDA(cudaMallocHost(&exchange, bytes));
    CUDA(cudaDeviceSynchronize());
    MPI_Barrier(comm);
    double start = MPI_Wtime();
    int owner = 0;
    for (int pivot = 0; pivot < pitch; pivot += B) {
        if (pivot == boundary(owner + 1, pitch / B, ranks)) ++owner;
        if (rank == owner) {
            size_t base = size_t(pivot - first) * pitch;
            diagonal<<<1, B>>>(dist + base + pivot, pitch, columns);
            panel<true><<<pitch / 8, dim3(B, 8)>>>(dist + base, path + base, pitch,
                                                    pivot, first, columns, top);
            CUDA(cudaGetLastError());
            if (ranks > 1) CUDA(cudaMemcpy(exchange, top, bytes, cudaMemcpyDeviceToHost));
        }
        if (ranks > 1) {
            MPI_Bcast(exchange, bytes, MPI_UNSIGNED_CHAR, owner, comm);
            if (rank != owner) CUDA(cudaMemcpy(top, exchange, bytes, cudaMemcpyHostToDevice));
        }
        panel<false><<<rows / 8, dim3(B, 8)>>>(dist, path, pitch, pivot, first, top, left);
        update<<<dim3(pitch / B, rows / B), dim3(B, 8)>>>(dist, path, pitch, pivot,
                                                           first, left, top);
        CUDA(cudaGetLastError());
    }
    CUDA(cudaDeviceSynchronize());
    double elapsed = MPI_Wtime() - start, seconds;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, comm);
    if (!rank) printf("Computation time: %.3f ms\n", seconds * 1000);
    if (exchange) CUDA(cudaFreeHost(exchange));
    CUDA(cudaFree(columns));
    CUDA(cudaFree(left));
    CUDA(cudaFree(top));
    return seconds;
}

// Collect only when a consumer needs the matrix. Bound each MPI count
// independently of the size of the full graph.
std::vector<Index> collect(Distance* host, int n, int pitch, int rank, int ranks,
                           MPI_Comm comm) {
    std::vector<Index> result;
    if (!rank) result.resize(size_t(n) * n);
    for (int p = 0; p < ranks; ++p) {
        if (rank && p != rank) continue;
        int first = boundary(p, pitch / B, ranks);
        int end = std::min(n, boundary(p + 1, pitch / B, ranks));
        int chunk = std::min(INT_MAX / pitch, boundary(1, pitch / B, ranks));
        for (int row = first; row < end; row += chunk) {
            int count = std::min(chunk, end - row);
            if (rank) {
                MPI_Send(host + size_t(row - first) * pitch, count * pitch,
                         MPI_UNSIGNED_CHAR, 0, 0, comm);
            } else {
                if (p) MPI_Recv(host, count * pitch, MPI_UNSIGNED_CHAR, p, 0, comm,
                                MPI_STATUS_IGNORE);
                #pragma omp parallel for num_threads(std::min(omp_get_max_threads(), (count + 31) / 32))
                for (int i = 0; i < count; ++i)
                    std::copy_n(host + size_t(i + (p ? 0 : row)) * pitch, n,
                                result.data() + size_t(row + i) * n);
            }
        }
    }
    return result;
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
    if (n < 0 || n > INT_MAX / B - B) {
        if (!rank) fprintf(stderr, "Invalid graph size\n");
        return 1;
    }
    if (!rank) {
        printf("Floyd-Warshall All-Pairs Shortest Path Benchmark\n");
        printf("Number of nodes: %d\n", n);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing graph...\n");
    }
    int tiles = std::max(1, (n + B - 1) / B);
    int ranks = std::min(world, tiles);
    MPI_Comm comm;
    MPI_Comm_split(MPI_COMM_WORLD, rank < ranks ? 0 : MPI_UNDEFINED, rank, &comm);
    if (rank >= ranks) return 0;
    MPI_Comm local;
    MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local);
    int localRank, devices;
    MPI_Comm_rank(local, &localRank);
    MPI_Comm_free(&local);
    CUDA(cudaGetDeviceCount(&devices));
    if (!devices) {
        fprintf(stderr, "No CUDA device available\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    CUDA(cudaSetDevice(localRank % devices));
    int pitch = tiles * B, first = boundary(rank, tiles, ranks);
    int rows = boundary(rank + 1, tiles, ranks) - first;
    size_t count = size_t(rows) * pitch;
    Distance *host, *dist;
    Index* path;
    CUDA(cudaMallocHost(&host, count));
    CUDA(cudaMalloc(&dist, count));
    CUDA(cudaMalloc(&path, count * sizeof(Index)));
    initialize(host, first, rows, pitch, n);
    CUDA(cudaMemcpy(dist, host, count, cudaMemcpyHostToDevice));
    initPaths<<<std::min(size_t(65535), (count + 255) / 256), 256>>>(path, count, first, pitch);
    CUDA(cudaGetLastError());
    if (!rank) printf("Computing shortest paths...\n");
    double seconds = floydWarshall(dist, path, pitch, first, rows, rank, ranks, comm);
    if (!rank) printf("Performance: %.3f GOPS\n", double(n) * n * n / seconds / 1e9);
    CUDA(cudaFree(path));
    bool valid = true;
    if (validate || printResults) {
        CUDA(cudaMemcpy(host, dist, count, cudaMemcpyDeviceToHost));
        auto result = collect(host, n, pitch, rank, ranks, comm);
        if (!rank && printResults) print_results_int(result, "DistanceMatrix");
        if (!rank && validate) {
            printf("Validating result...\n");
            valid = validateResult(result, n);
            printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
        }
    }
    CUDA(cudaFree(dist));
    CUDA(cudaFreeHost(host));
    MPI_Comm_free(&comm);
    return valid ? 0 : 1;
}

int main(int argc, char** argv) {
    int provided, rank, world;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) MPI_Abort(MPI_COMM_WORLD, 1);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world);
    int status = run(argc, argv, rank, world);
    MPI_Bcast(&status, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Finalize();
    return status;
}
