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

using Weight = unsigned char;
constexpr int B = 32;
constexpr int SHIFT = 6;  // 0 retains the old path, 1..32 identify a new pivot.
static_assert(MAX_DISTANCE + 1 < 255);

#define CUDA_CHECK(call) do { \
    cudaError_t error = (call); \
    if (error != cudaSuccess) { \
        fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #call, cudaGetErrorString(error)); \
        MPI_Abort(MPI_COMM_WORLD, 1); \
    } \
} while (0)

// Start each worker at its exact position in the original row-major stream.
unsigned seedAt(size_t offset) {
    unsigned seed = 42;
#ifdef __GLIBC__
    // glibc rand_r advances its affine congruential generator three times.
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

void initialize(Weight* dist, size_t first, int rows, int pitch, size_t n) {
    const int workers = std::min(omp_get_max_threads(), (rows + B - 1) / B);
    #pragma omp parallel num_threads(workers)
    {
        const int tid = omp_get_thread_num(), threads = omp_get_num_threads();
        const size_t begin = size_t(rows) * tid / threads;
        const size_t end = size_t(rows) * (tid + 1) / threads;
        unsigned seed = seedAt((first + begin) * n);
        for (size_t i = begin; i < end; ++i) {
            Weight* row = dist + i * pitch;
            if (first + i < n) {
                for (size_t j = 0; j < n; ++j)
                    row[j] = 1 + unsigned(double(MAX_DISTANCE) * rand_r(&seed) / RAND_MAX);
                std::fill(row + n, row + pitch, 255);
            } else {
                std::fill(row, row + pitch, 255);
            }
            row[first + i] = 0;
        }
    }
}

__global__ void initializePaths(unsigned* path, int first, int pitch, size_t count) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += size_t(gridDim.x) * blockDim.x)
        path[i] = first + i / pitch;
}

// Save each diagonal-tile entry just before the later of its two endpoints
// becomes a pivot. Each warp owns one row, with double-buffered pivot rows.
__global__ void diagonal(const Weight* tile, int pitch, unsigned* snapshot) {
    __shared__ unsigned pivot[2][B];
    const int x = threadIdx.x, y = threadIdx.y;
    unsigned d = tile[y * pitch + x];
    #pragma unroll
    for (int k = 0; k < B; ++k) {
        if (y == k) pivot[k & 1][x] = d;
        __syncthreads();
        if (max(x, y) == k) snapshot[y * B + x] = d;
        d = min(d, __shfl_sync(0xffffffff, d, k) + pivot[k & 1][x]);
    }
}

// For pivot k, any improved route into k has a first intermediate t < k.
// The diagonal snapshot supplies the remaining distance t -> k. The same
// argument with the last intermediate gives the outgoing row of k.
__global__ void panels(const Weight* dist, const Weight* slab, const unsigned* diag,
                       unsigned* left, unsigned* right, int pitch, int base, int rows) {
    __shared__ unsigned a[B][B], b[B][B];
    const int x = threadIdx.x, start = blockIdx.x * B;
    const bool incoming = blockIdx.y == 0;
    if (incoming && start >= rows) return;
    for (int y = threadIdx.y; y < B; y += blockDim.y) {
        a[y][x] = incoming ? dist[size_t(start + y) * pitch + base + x] : diag[y * B + x];
        b[y][x] = incoming ? diag[y * B + x] : slab[y * pitch + start + x];
    }
    __syncthreads();
    #pragma unroll
    for (int y = threadIdx.y; y < B; y += 8) {
        unsigned d = incoming ? a[y][x] : b[y][x];
        const int k = incoming ? x : y;
        #pragma unroll
        for (int t = 0; t < B; ++t)
            if (t < k) d = min(d, a[y][t] + b[t][x]);
        if (incoming) left[(start + y) * B + x] = (d << SHIFT) + x + 1;
        else right[y * pitch + start + x] = d << SHIFT;
    }
}

// Each warp updates eight rows across one or two adjacent tiles. A packed
// unsigned min compares distance first and breaks ties in serial pivot order.
template<int Width>
__global__ void relax(Weight* dist, unsigned* path, const unsigned* left,
                      const unsigned* right, int pitch, int base, int firstTile,
                      int skipTile) {
    __shared__ unsigned a[B][B], b[Width][B][B];
    const int tile = firstTile + blockIdx.y;
    const int row = (tile + (tile >= skipTile)) * B;
    const int x = threadIdx.x, col = blockIdx.x * B * Width + x;
    unsigned best[8][Width];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int y = threadIdx.y + 4 * i;
        a[y][x] = left[(row + y) * B + x];
        #pragma unroll
        for (int j = 0; j < Width; ++j) {
            b[j][y][x] = right[y * pitch + col + j * B];
            best[i][j] = unsigned(dist[size_t(row + y) * pitch + col + j * B]) << SHIFT;
        }
    }
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < B; ++k) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            #pragma unroll
            for (int j = 0; j < Width; ++j)
                best[i][j] = min(best[i][j], a[threadIdx.y + 4 * i][k] + b[j][k][x]);
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        #pragma unroll
        for (int j = 0; j < Width; ++j) {
            const size_t pos = size_t(row + threadIdx.y + 4 * i) * pitch + col + j * B;
            const unsigned winner = best[i][j] & ((1u << SHIFT) - 1);
            if (winner) {
                dist[pos] = best[i][j] >> SHIFT;
                path[pos] = base + winner - 1;
            }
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
    size_t numNodes = 512;
    bool validate = false;
    bool printResults = false;
    
    // Parse command line arguments
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            numNodes = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            printResults = true;
        } else if (strcmp(argv[i], "-h") == 0) {
            if (!rank) printUsage(argv[0]);
            return 0;
        } else {
            if (!rank) printf("Unknown option: %s\n", argv[i]);
            if (!rank) printUsage(argv[0]);
            return 1;
        }
    }
    
    if (numNodes > INT_MAX / B - B) {
        if (!rank) fprintf(stderr, "Graph size exceeds supported panel size\n");
        return 1;
    }
    if (!rank) {
        printf("Floyd-Warshall All-Pairs Shortest Path Benchmark\n");
        printf("Number of nodes: %zu\n", numNodes);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing graph...\n");
    }

    MPI_Comm local;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local);
    int localRank, devices;
    MPI_Comm_rank(local, &localRank);
    MPI_Comm_free(&local);
    CUDA_CHECK(cudaGetDeviceCount(&devices));
    if (!devices) {
        fprintf(stderr, "Rank %d requires a CUDA device\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    CUDA_CHECK(cudaSetDevice(localRank % devices));

    const int tiles = (numNodes + B - 1) / B, pitch = tiles * B;
    const int active = std::min(ranks, tiles);
    MPI_Comm work;
    MPI_Comm_split(MPI_COMM_WORLD, rank < active ? 0 : MPI_UNDEFINED, rank, &work);
    std::vector<unsigned> result;
    if (rank < active) {
        const auto firstRow = [=](int r) { return int(size_t(tiles) * r / active) * B; };
        const int first = firstRow(rank), rows = firstRow(rank + 1) - first;
        const size_t count = size_t(rows) * pitch;
        const int slabSize = B * pitch;
        std::vector<Weight> host(count);
        initialize(host.data(), first, rows, pitch, numNodes);

        Weight *dist, *buffer = nullptr, *staging = nullptr;
        cudaEvent_t ready{};
        unsigned *path, *diag, *left, *right;
        CUDA_CHECK(cudaMalloc(&dist, count));
        CUDA_CHECK(cudaMalloc(&path, count * sizeof(unsigned)));
        CUDA_CHECK(cudaMalloc(&diag, B * B * sizeof(unsigned)));
        CUDA_CHECK(cudaMalloc(&left, rows * B * sizeof(unsigned)));
        CUDA_CHECK(cudaMalloc(&right, slabSize * sizeof(unsigned)));
        if (active > 1) {
            CUDA_CHECK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
            CUDA_CHECK(cudaMalloc(&buffer, slabSize));
            CUDA_CHECK(cudaMallocHost(&staging, slabSize));
        }
        CUDA_CHECK(cudaMemcpy(dist, host.data(), count, cudaMemcpyHostToDevice));
        initializePaths<<<std::min(size_t(65535), (count + 255) / 256), 256>>>(path, first, pitch, count);
        CUDA_CHECK(cudaDeviceSynchronize());
        if (!rank) printf("Computing shortest paths...\n");
        MPI_Barrier(work);
        const double start = MPI_Wtime();
        int owner = 0;
        for (int base = 0; base < pitch; base += B) {
            if (base == firstRow(owner + 1)) ++owner;
            Weight* slab = buffer;
            if (rank == owner) slab = dist + size_t(base - first) * pitch;
            if (active > 1) {
                if (rank == owner) {
                    if (base == 0)
                        CUDA_CHECK(cudaMemcpy(staging, slab, slabSize, cudaMemcpyDeviceToHost));
                    else
                        CUDA_CHECK(cudaEventSynchronize(ready));
                }
                MPI_Bcast(staging, slabSize, MPI_UNSIGNED_CHAR, owner, work);
                if (rank != owner)
                    CUDA_CHECK(cudaMemcpy(slab, staging, slabSize, cudaMemcpyHostToDevice));
            }
            diagonal<<<1, dim3(B, B)>>>(slab + base, pitch, diag);
            panels<<<dim3(tiles, 2), dim3(B, 8)>>>(dist, slab, diag, left, right, pitch, base, rows);
            // Finish the next owner's pivot rows first so its broadcast
            // can progress while the GPU updates the rest of the partition.
            const int localTiles = rows / B;
            const int next = (base + B - first) / B;
            const bool ahead = active > 1 && next >= 0 && next < localTiles;
            if (ahead) {
                relax<1><<<tiles, dim3(B, 4)>>>(dist, path, left, right, pitch, base, next, localTiles);
                CUDA_CHECK(cudaMemcpyAsync(staging, dist + size_t(next) * slabSize,
                                           slabSize, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaEventRecord(ready));
            }
            const int remaining = localTiles - ahead, skip = ahead ? next : localTiles;
            if (remaining > 0) {
                if (tiles % 2 == 0 && tiles >= 128)
                    relax<2><<<dim3(tiles / 2, remaining), dim3(B, 4)>>>(
                        dist, path, left, right, pitch, base, 0, skip);
                else
                    relax<1><<<dim3(tiles, remaining), dim3(B, 4)>>>(
                        dist, path, left, right, pitch, base, 0, skip);
            }
            CUDA_CHECK(cudaGetLastError());
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        const double elapsed = MPI_Wtime() - start;
        double seconds;
        MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, work);
        if (!rank) {
            printf("Computation time: %.3f ms\n", seconds * 1000);
            printf("Performance: %.3f GOPS\n", double(numNodes) * numNodes * numNodes / seconds / 1e9);
        }

        // Only materialize the full matrix when the caller needs it. Transfer
        // strips so neither MPI counts nor displacements overflow an int.
        if (printResults || validate) {
            CUDA_CHECK(cudaMemcpy(host.data(), dist, count, cudaMemcpyDeviceToHost));
            if (!rank) result.resize(numNodes * numNodes);
            // Rank zero's partition is the smallest, so its buffer can be reused.
            const int strip = std::min(firstRow(1), INT_MAX / pitch);
            if (!rank) {
                for (int r = 0; r < active; ++r) {
                    for (int i = firstRow(r); i < firstRow(r + 1); i += strip) {
                        const int nr = std::min(strip, firstRow(r + 1) - i);
                        if (r) MPI_Recv(host.data(), nr * pitch, MPI_UNSIGNED_CHAR, r, 0, work, MPI_STATUS_IGNORE);
                        const Weight* src = host.data() + (r ? 0 : size_t(i) * pitch);
                        #pragma omp parallel for schedule(static) num_threads(std::min(omp_get_max_threads(), (nr + B - 1) / B))
                        for (int y = 0; y < nr; ++y)
                            if (i + y < int(numNodes))
                                std::copy_n(src + size_t(y) * pitch, numNodes, result.data() + size_t(i + y) * numNodes);
                    }
                }
            } else {
                for (int i = 0; i < rows; i += strip)
                    MPI_Send(host.data() + size_t(i) * pitch, std::min(strip, rows - i) * pitch,
                             MPI_UNSIGNED_CHAR, 0, 0, work);
            }
        }
        if (active > 1) {
            CUDA_CHECK(cudaEventDestroy(ready));
            CUDA_CHECK(cudaFreeHost(staging));
            CUDA_CHECK(cudaFree(buffer));
        }
        CUDA_CHECK(cudaFree(right));
        CUDA_CHECK(cudaFree(left));
        CUDA_CHECK(cudaFree(diag));
        CUDA_CHECK(cudaFree(path));
        CUDA_CHECK(cudaFree(dist));
        MPI_Comm_free(&work);
    } else if (!rank) {
        printf("Computing shortest paths...\nComputation time: 0 ms\nPerformance: 0.000 GOPS\n");
    }
    int status = 0;
    if (!rank) {
        if (printResults) print_results_int(result, "DistanceMatrix");
        if (validate) {
            printf("Validating result...\n");
            status = !validateResult(result, numNodes);
            printf("Validation: %s\n", status ? "FAILED" : "PASSED");
        }
    }
    MPI_Bcast(&status, 1, MPI_INT, 0, MPI_COMM_WORLD);
    return status;
}

int main(int argc, char** argv) {
    int provided, rank, ranks;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) MPI_Abort(MPI_COMM_WORLD, 1);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    const int status = run(argc, argv, rank, ranks);
    MPI_Finalize();
    return status;
}
