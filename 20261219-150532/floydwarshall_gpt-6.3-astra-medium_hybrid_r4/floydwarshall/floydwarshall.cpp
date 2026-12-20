#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>
#define OMPI_SKIP_MPICXX 1
#define MPICH_SKIP_MPICXX 1
#include <mpi.h>
#include <omp.h>

#include "../common/results_output.hpp"

constexpr unsigned INF = 1000000000;
constexpr unsigned MAX_DISTANCE = 200;
constexpr int B = 32;
// Every real pair has a direct edge of weight at most 201. Arithmetic
// uses wider registers, so 255 safely isolates padding from real vertices.
using Distance = unsigned char;
static_assert(MAX_DISTANCE + 1 < 255);

#define CUDA(call) do { \
    cudaError_t error = (call); \
    if (error != cudaSuccess) { \
        fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(error)); \
        MPI_Abort(MPI_COMM_WORLD, 1); \
    } \
} while (0)

inline size_t idx2(size_t i, size_t j, size_t n) { return j * n + i; }

unsigned seedAt(size_t offset) {
    unsigned seed = 42;
#ifdef __GLIBC__
    // glibc rand_r advances its 32-bit LCG three times per result.
    // Exponentiate the affine map to start each row independently.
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

void initialize(Distance* data, size_t first, size_t rows, size_t pitch, size_t n) {
    #pragma omp parallel num_threads(std::min(omp_get_max_threads(), int(rows)))
    {
        size_t begin = rows * omp_get_thread_num() / omp_get_num_threads();
        size_t end = rows * (omp_get_thread_num() + 1) / omp_get_num_threads();
        unsigned seed = seedAt((first + begin) * n);
        for (size_t i = begin; i < end; ++i) {
            Distance* row = data + i * pitch;
            size_t count = first + i < n ? n : 0;
            for (size_t j = 0; j < count; ++j)
                row[j] = 1 + unsigned(double(MAX_DISTANCE) * rand_r(&seed) / RAND_MAX);
            std::fill(row + count, row + pitch, 255);
            row[first + i] = 0;
        }
    }
}

__global__ void initPaths(unsigned* path, size_t count, size_t pitch, unsigned first) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += size_t(gridDim.x) * blockDim.x)
        path[i] = first + i / pitch;
}

// Record the pivot operands as they were at each individual k. Using
// fully closed panels instead would change which k first wins a tie.
__global__ void diagonal(Distance* d, unsigned* path, size_t pitch, int pivot,
                         Distance* top, Distance* diagCol) {
    __shared__ unsigned tile[B][B];
    int x = threadIdx.x, y = threadIdx.y;
    size_t pos = y * pitch + pivot + x;
    unsigned value = tile[y][x] = d[pos];
    int via = -1;
    for (int k = 0; k < B; ++k) {
        __syncthreads();
        if (y == k) top[pos] = value;
        if (x == k) diagCol[k * B + y] = value;
        unsigned candidate = tile[y][k] + tile[k][x];
        // The zero diagonal guarantees neither operand is written this step.
        if (candidate < value) {
            tile[y][x] = value = candidate;
            via = k;
        }
    }
    d[pos] = value;
    if (via >= 0) path[pos] = pivot + via;
}

// One warp advances one independent column (top) or row (left).
template<bool Top>
__global__ void panel(Distance* d, unsigned* path, size_t pitch, int pivot,
                      int localPivot, Distance* top, const Distance* diagCol,
                      Distance* left) {
    int lane = threadIdx.x;
    int line = blockIdx.x * blockDim.y + threadIdx.y;
    if (line / B == (Top ? pivot : localPivot) / B) return;
    size_t pos = Top ? lane * pitch + line : line * pitch + pivot + lane;
    unsigned value = d[pos], history = 0;
    int via = -1;
    #pragma unroll
    for (int k = 0; k < B; ++k) {
        if (lane == k) history = value;
        unsigned other = Top ? diagCol[k * B + lane] : top[k * pitch + pivot + lane];
        unsigned candidate = __shfl_sync(0xffffffff, value, k) + other;
        if (candidate < value) {
            value = candidate;
            via = k;
        }
    }
    if (Top) top[pos] = history;
    else left[size_t(line) * B + lane] = history;
    d[pos] = value;
    if (via >= 0) path[pos] = pivot + via;
}

__global__ void update(Distance* d, unsigned* path, size_t pitch, int pivot,
                       int localPivot, const Distance* top, const Distance* left,
                       int firstRow, int skipRow) {
    int row = firstRow + blockIdx.y * B, col = blockIdx.x * B;
    if (row == localPivot || row == skipRow || col == pivot) return;
    __shared__ unsigned a[B][B], b[B][B];
    int x = threadIdx.x, y = threadIdx.y;
    constexpr int Rows = 8;
    unsigned best[Rows];
    // Low six bits order equal distances, with zero favoring the old path.
    #pragma unroll
    for (int t = 0; t < Rows; ++t) {
        int i = y + t * (B / Rows);
        a[i][x] = (unsigned(left[size_t(row + i) * B + x]) << 6) + x + 1;
        b[i][x] = unsigned(top[i * pitch + col + x]) << 6;
        best[t] = unsigned(d[(row + i) * pitch + col + x]) << 6;
    }
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < B; ++k) {
        #pragma unroll
        for (int t = 0; t < Rows; ++t)
            best[t] = min(best[t], a[y + t * (B / Rows)][k] + b[k][x]);
    }
    #pragma unroll
    for (int t = 0; t < Rows; ++t) {
        size_t pos = (row + y + t * (B / Rows)) * pitch + col + x;
        if (best[t] & 63) {
            d[pos] = best[t] >> 6;
            path[pos] = pivot + (best[t] & 63) - 1;
        }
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

int run(int argc, char** argv, int rank, int ranks) {
    size_t n = 512;
    bool validate = false, printResults = false;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "-n") && i + 1 < argc) {
            long value = strtol(argv[++i], nullptr, 10);
            if (value < 0 || value > 65535 * B) {
                if (!rank) fprintf(stderr, "Invalid graph size\n");
                return 1;
            }
            n = value;
        } else if (!strcmp(argv[i], "-v")) validate = true;
        else if (!strcmp(argv[i], "-r")) printResults = true;
        else {
            bool help = !strcmp(argv[i], "-h");
            if (!rank) {
                if (!help) printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            return !help;
        }
    }
    if (!rank) {
        printf("Floyd-Warshall All-Pairs Shortest Path Benchmark\n");
        printf("Number of nodes: %zu\n", n);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing graph...\n");
    }

    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
    int localRank, devices;
    MPI_Comm_rank(node, &localRank);
    MPI_Comm_free(&node);
    CUDA(cudaGetDeviceCount(&devices));
    if (!devices) {
        fprintf(stderr, "No CUDA device available\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    CUDA(cudaSetDevice(localRank % devices));

    const int blocks = std::max(1, int((n + B - 1) / B));
    const size_t pitch = blocks * B;
    const int active = std::min(blocks, ranks);
    MPI_Comm comm;
    MPI_Comm_split(MPI_COMM_WORLD, rank < active ? 0 : MPI_UNDEFINED, rank, &comm);
    if (rank >= active) return 0;

    // Contiguous block rows keep each broadcast panel contiguous in memory.
    auto startRow = [=](int r) { return size_t(r) * blocks / active * B; };
    size_t first = startRow(rank), rows = startRow(rank + 1) - first;
    size_t count = rows * pitch, panelSize = B * pitch;
    std::vector<Distance> local(count);
    initialize(local.data(), first, rows, pitch, n);
    Distance *d, *top, *left, *diagCol, *staging = nullptr;
    unsigned* path;
    CUDA(cudaMalloc(&d, count));
    CUDA(cudaMalloc(&path, count * sizeof(unsigned)));
    CUDA(cudaMalloc(&top, panelSize * (active > 1 ? 2 : 1)));
    cudaStream_t compute, transfer;
    cudaEvent_t ready, consumed[2];
    CUDA(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking));
    CUDA(cudaStreamCreateWithFlags(&transfer, cudaStreamNonBlocking));
    CUDA(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    for (auto& event : consumed) CUDA(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    CUDA(cudaMalloc(&left, rows * B));
    CUDA(cudaMalloc(&diagCol, B * B));
    if (active > 1) CUDA(cudaMallocHost(&staging, panelSize));
    CUDA(cudaMemcpy(d, local.data(), count, cudaMemcpyHostToDevice));
    initPaths<<<std::min(size_t(65535), (count + 255) / 256), 256>>>(path, count, pitch, first);
    CUDA(cudaDeviceSynchronize());
    if (!rank) printf("Computing shortest paths...\n");
    MPI_Barrier(comm);
    double start = MPI_Wtime();
    int owner = 0;
    for (int pivot = 0; pivot < int(pitch); pivot += B) {
        if (size_t(pivot) >= startRow(owner + 1)) ++owner;
        int localPivot = rank == owner ? pivot - int(first) : -B;
        int slot = active > 1 ? (pivot / B) % 2 : 0;
        Distance* current = top + slot * panelSize;
        if (active > 1 && pivot >= 2 * B)
            CUDA(cudaStreamWaitEvent(transfer, consumed[slot], 0));
        cudaStream_t stream = active > 1 ? transfer : compute;
        if (rank == owner) {
            if (active > 1 && pivot) CUDA(cudaStreamWaitEvent(transfer, ready, 0));
            size_t offset = localPivot * pitch;
            diagonal<<<1, dim3(B,B), 0, stream>>>(d + offset, path + offset, pitch,
                                                    pivot, current, diagCol);
            panel<true><<<pitch / 8, dim3(B,8), 0, stream>>>(
                d + offset, path + offset, pitch, pivot, localPivot, current, diagCol, left);
            if (active > 1) {
                CUDA(cudaMemcpyAsync(staging, current, panelSize, cudaMemcpyDeviceToHost, transfer));
                CUDA(cudaStreamSynchronize(transfer));
            }
        }
        if (active > 1) {
            MPI_Bcast(staging, panelSize, MPI_UNSIGNED_CHAR, owner, comm);
            if (rank != owner) {
                CUDA(cudaMemcpyAsync(current, staging, panelSize, cudaMemcpyHostToDevice, transfer));
                CUDA(cudaStreamSynchronize(transfer));
            }
        }
        panel<false><<<rows / 8, dim3(B,8), 0, compute>>>(
            d, path, pitch, pivot, localPivot, current, diagCol, left);

        // Finish the next owner's pivot strip first. Its diagonal, panel
        // and broadcast can run while the rest of this grid is still busy.
        int next = pivot + B - int(first);
        if (active > 1 && next >= 0 && next < int(rows)) {
            update<<<dim3(blocks, 1), dim3(B,4), 0, compute>>>(
                d, path, pitch, pivot, localPivot, current, left, next, -B);
            CUDA(cudaEventRecord(ready, compute));
        } else {
            next = -B;
        }
        update<<<dim3(blocks, rows / B), dim3(B,4), 0, compute>>>(
            d, path, pitch, pivot, localPivot, current, left, 0, next);
        if (active > 1) CUDA(cudaEventRecord(consumed[slot], compute));
        CUDA(cudaGetLastError());
    }
    CUDA(cudaDeviceSynchronize());
    double elapsed = MPI_Wtime() - start, seconds = 0;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, comm);
    if (!rank) {
        printf("Computation time: %ld ms\n", long(seconds * 1000));
        printf("Performance: %.3f GOPS\n", double(n) * n * n / seconds / 1e9);
    }

    int status = 0;
    if (printResults || validate) {
        // Strip padding and gather in bounded chunks (MPI counts are int).
        size_t length = (std::min(n, first + rows) - first) * n;
        if (length)
            CUDA(cudaMemcpy2D(local.data(), n, d, pitch, n, length / n, cudaMemcpyDeviceToHost));
        constexpr size_t chunk = 1 << 26;
        if (rank) {
            for (size_t i = 0; i < length; i += chunk)
                MPI_Send(local.data() + i, std::min(chunk, length - i), MPI_UNSIGNED_CHAR, 0, 0, comm);
        } else {
            std::vector<unsigned> dist(n * n);
            for (int r = 0; r < active; ++r) {
                size_t begin = startRow(r) * n, end = std::min(n, startRow(r + 1)) * n;
                if (r) local.resize(std::min(chunk, end - begin));
                for (size_t i = begin; i < end; i += chunk) {
                    size_t size = std::min(chunk, end - i);
                    if (r) MPI_Recv(local.data(), size, MPI_UNSIGNED_CHAR, r, 0, comm, MPI_STATUS_IGNORE);
                    std::copy_n(local.data() + (r ? 0 : i), size, dist.data() + i);
                }
            }
            if (printResults) print_results_int(dist, "DistanceMatrix");
            if (validate) {
                printf("Validating result...\n");
                status = !validateResult(dist, n);
                printf("Validation: %s\n", status ? "FAILED" : "PASSED");
            }
        }
    }
    for (auto event : consumed) CUDA(cudaEventDestroy(event));
    CUDA(cudaEventDestroy(ready));
    CUDA(cudaStreamDestroy(transfer));
    CUDA(cudaStreamDestroy(compute));
    CUDA(cudaFree(d));
    CUDA(cudaFree(path));
    CUDA(cudaFree(top));
    CUDA(cudaFree(left));
    CUDA(cudaFree(diagCol));
    if (staging) CUDA(cudaFreeHost(staging));
    MPI_Comm_free(&comm);
    return status;
}

int main(int argc, char** argv) {
    int provided, rank, ranks;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) MPI_Abort(MPI_COMM_WORLD, 1);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    int status = run(argc, argv, rank, ranks);
    MPI_Bcast(&status, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Finalize();
    return status;
}
