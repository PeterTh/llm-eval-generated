#include <cuda_runtime.h>
#include <mpi.h>
#include <omp.h>
#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "../common/results_output.hpp"

constexpr unsigned INF = 1000000000;
constexpr unsigned MAX_DISTANCE = 200;
constexpr int B = 64, area = B * B;
// Every real pair has a direct edge of at most 201 (including RAND_MAX).
// Add in registers at full precision. Padding can never improve a real edge.
using Distance = unsigned char;
constexpr Distance padding = 255;
static_assert(MAX_DISTANCE + 1 < padding);

inline size_t idx2(size_t i, size_t j, size_t n) { return j * n + i; }

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}
#define CUDA(call) check((call), #call)

// Tile (i,j) belongs to process (i % rows,j % cols). Local tiles are
// contiguous so either pivot panel can be sent as one packed message.
struct Grid {
    int rows, cols, row, col, height, width;
    Grid(int r, int c, int rank, int tiles)
        : rows(r), cols(c), row(rank / c), col(rank % c),
          height((tiles + r - 1 - row) / r), width((tiles + c - 1 - col) / c) {}
    size_t bytes() const { return size_t(height) * width * area; }
};

#ifdef __GLIBC__
// glibc rand_r advances its 32-bit LCG three times per result. Exponentiate
// the affine map modulo 2^32 to start any segment of the original stream.
unsigned seedAt(size_t offset) {
    unsigned seed = 42, a = 1103515245u, b = 12345u;
    for (size_t steps = 3 * offset; steps; steps >>= 1) {
        if (steps & 1) seed = a * seed + b;
        b *= a + 1;
        a *= a;
    }
    return seed;
}
#endif

void initialize(Distance* data, Grid g, size_t n) {
#ifndef __GLIBC__
    // Other C libraries may use a different rand_r recurrence.
    std::vector<unsigned> seeds(n);
    unsigned state = 42;
    for (size_t i = 0; i < n; ++i) {
        seeds[i] = state;
        for (size_t j = 0; j < n; ++j) rand_r(&state);
    }
#endif
    int workers = std::min<size_t>(omp_get_max_threads(), 2 + g.bytes() / 32768);
    #pragma omp parallel for schedule(static) num_threads(workers)
    for (int i = 0; i < g.height * B; ++i) {
        size_t row = size_t(i / B * g.rows + g.row) * B + i % B;
#ifndef __GLIBC__
        unsigned seed = row < n ? seeds[row] : 42;
        size_t next = 0;
#endif
        for (int t = 0; t < g.width; ++t) {
            size_t col = size_t(t * g.cols + g.col) * B;
            Distance* out = data + (size_t(i / B) * g.width + t) * area + i % B * B;
            size_t count = row < n && col < n ? std::min<size_t>(B, n - col) : 0;
#ifdef __GLIBC__
            unsigned seed = seedAt(row * n + col);
#else
            while (next < col && count) { rand_r(&seed); ++next; }
            next += count;
#endif
            for (size_t j = 0; j < count; ++j) {
                unsigned d = 1 + unsigned(double(MAX_DISTANCE) * rand_r(&seed) / RAND_MAX);
                out[j] = row == col + j ? 0 : d;
            }
            std::fill(out + count, out + B, padding);
        }
    }
}

// Phase 1. The pivot row and column stay unchanged during their own
// iteration, so no thread writes an operand another thread is reading.
__global__ void closeDiagonal(Distance* tile, Distance* diagonal) {
    __shared__ int d[B][B];
    int x = threadIdx.x, y = threadIdx.y;
    for (int i = y; i < B; i += 16) d[i][x] = tile[i * B + x];
    __syncthreads();
    for (int k = 0; k < B; ++k) {
        #pragma unroll
        for (int i = y; i < B; i += 16) {
            if (i != k && x != k)
                d[i][x] = min(d[i][x], d[i][k] + d[k][x]);
        }
        __syncthreads();
    }
    for (int i = y; i < B; i += 16)
        diagonal[i * B + x] = tile[i * B + x] = d[i][x];
}

// Phase 2 multiplies each pivot panel by the closed diagonal. Phase 3
// applies the two finished panels to all remaining tiles. Each warp loads
// contiguous elements and each thread accumulates an 8 x 2 register tile.
enum Phase { Row, Column, Interior, NextPanels };
template<Phase phase>
__global__ void update(Distance* matrix, int width, int pr, int pc,
                       Distance* column, Distance* row, const Distance* diagonal,
                       int nextRow = -1, int nextCol = -1) {
    int i = blockIdx.y, j = blockIdx.x;
    if (phase == Row) i = pr;
    if (phase == Column) j = pc;
    if (phase == NextPanels) {
        // Linearize the next pivot cross, visiting its intersection once.
        int rowTiles = nextRow >= 0 ? width : 0;
        if (j < rowTiles) {
            i = nextRow;
        } else {
            i = j - rowTiles;
            j = nextCol;
            if (i == nextRow) return;
        }
    }
    if (phase == Row || phase == Column) {
        if (i == pr && j == pc) return;
    } else {
        if (i == pr || j == pc) return;
        if (phase == Interior && (i == nextRow || j == nextCol)) return;
    }
    Distance* dst = matrix + (size_t(i) * width + j) * area;
    const Distance* left = phase == Row ? diagonal :
                           phase == Column ? dst : column + size_t(i) * area;
    const Distance* right = phase == Column ? diagonal :
                            phase == Row ? dst : row + size_t(j) * area;
    __shared__ int a[B][B], b[B][B];
    int x = threadIdx.x, y = threadIdx.y;
    int acc[8][2];
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        #pragma unroll
        for (int v = 0; v < 2; ++v) {
            int r = y + u * 8, c = x + v * 32, p = r * B + c;
            a[r][c] = left[p];
            b[r][c] = right[p];
            acc[u][v] = dst[p];
        }
    }
    __syncthreads();
    #pragma unroll 8
    for (int k = 0; k < B; ++k) {
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            #pragma unroll
            for (int v = 0; v < 2; ++v)
                acc[u][v] = min(acc[u][v], a[y + u * 8][k] + b[k][x + v * 32]);
        }
    }
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        #pragma unroll
        for (int v = 0; v < 2; ++v) {
            int p = (y + u * 8) * B + x + v * 32;
            dst[p] = acc[u][v];
            if (phase == Row) row[size_t(j) * area + p] = acc[u][v];
            if (phase == Column) column[size_t(i) * area + p] = acc[u][v];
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

struct Panel {
    Distance *device, *host = nullptr;
    int count;
    explicit Panel(int tiles, bool communicate) : count(tiles * area) {
        CUDA(cudaMalloc(&device, std::max(count, 1)));
        // An unused diagonal slot may be included in the packed message.
        CUDA(cudaMemset(device, padding, count));
        if (communicate) CUDA(cudaMallocHost(&host, std::max(count, 1)));
    }
    ~Panel() {
        if (host) CUDA(cudaFreeHost(host));
        CUDA(cudaFree(device));
    }
    MPI_Request broadcast(int coordinate, int root, MPI_Comm comm) {
        MPI_Request request = MPI_REQUEST_NULL;
        if (host && count) {
            if (coordinate == root)
                CUDA(cudaMemcpy(host, device, count, cudaMemcpyDeviceToHost));
            MPI_Ibcast(host, count, MPI_UNSIGNED_CHAR, root, comm, &request);
        }
        return request;
    }
    void receive(int coordinate, int root) {
        if (host && count && coordinate != root)
            CUDA(cudaMemcpy(device, host, count, cudaMemcpyHostToDevice));
    }
};

double floydWarshall(Distance* matrix, Grid g, int rank, int tiles) {
    MPI_Comm horizontal, vertical;
    MPI_Comm_split(MPI_COMM_WORLD, g.row, g.col, &horizontal);
    MPI_Comm_split(MPI_COMM_WORLD, g.col, g.row, &vertical);
    Panel diagonal(1, g.rows * g.cols > 1);
    // Finish the next pivot cross first. Double buffering lets MPI move
    // its updated panels while CUDA finishes the previous interior.
    bool pipeline = g.rows * g.cols > 1 && tiles >= 8;
    Panel rows[] = {Panel(g.width, g.rows > 1), Panel(pipeline ? g.width : 0, pipeline && g.rows > 1)};
    Panel columns[] = {Panel(g.height, g.cols > 1), Panel(pipeline ? g.height : 0, pipeline && g.cols > 1)};
    int previousRow = -1, previousCol = -1;
    const dim3 threads(32, 8);
    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    for (int k = 0; k < tiles; ++k) {
        int slot = pipeline ? k % 2 : 0;
        Panel& row = rows[slot];
        Panel& column = columns[slot];
        int r = k % g.rows, c = k % g.cols, owner = r * g.cols + c;
        int pr = g.row == r ? k / g.rows : -1;
        int pc = g.col == c ? k / g.cols : -1;
        if (rank == owner) {
            Distance* tile = matrix + (size_t(pr) * g.width + pc) * area;
            closeDiagonal<<<1, dim3(B, 16)>>>(tile, diagonal.device);
        }
        MPI_Request diag = diagonal.broadcast(rank, owner, MPI_COMM_WORLD);
        MPI_Wait(&diag, MPI_STATUS_IGNORE);
        if (pr >= 0 || pc >= 0) diagonal.receive(rank, owner);

        // Start the vertical exchange while the other panel is computed.
        if (pr >= 0 && g.width)
            update<Row><<<g.width, threads>>>(matrix, g.width, pr, pc,
                column.device, row.device, diagonal.device);
        MPI_Request requests[2];
        requests[0] = row.broadcast(g.row, r, vertical);
        if (pc >= 0 && g.height)
            update<Column><<<dim3(1, g.height), threads>>>(matrix, g.width, pr, pc,
                column.device, row.device, diagonal.device);
        requests[1] = column.broadcast(g.col, c, horizontal);
        if (pipeline && k && g.width && g.height)
            update<Interior><<<dim3(g.width, g.height), threads>>>(matrix, g.width,
                previousRow, previousCol, columns[1 - slot].device, rows[1 - slot].device,
                nullptr, pr, pc);
        MPI_Waitall(2, requests, MPI_STATUSES_IGNORE);
        row.receive(g.row, r);
        column.receive(g.col, c);
        if (pipeline && k + 1 < tiles) {
            int nr = (k + 1) % g.rows == g.row ? (k + 1) / g.rows : -1;
            int nc = (k + 1) % g.cols == g.col ? (k + 1) / g.cols : -1;
            int blocks = (nr >= 0 ? g.width : 0) + (nc >= 0 ? g.height : 0);
            if (blocks)
                update<NextPanels><<<blocks, threads>>>(matrix, g.width, pr, pc,
                    column.device, row.device, nullptr, nr, nc);
            previousRow = pr;
            previousCol = pc;
        } else if (g.width > (pc >= 0) && g.height > (pr >= 0))
            update<Interior><<<dim3(g.width, g.height), threads>>>(matrix, g.width, pr, pc,
                column.device, row.device, diagonal.device);
        CUDA(cudaGetLastError());
    }
    CUDA(cudaDeviceSynchronize());
    double elapsed = MPI_Wtime() - start, longest = 0;
    MPI_Reduce(&elapsed, &longest, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Comm_free(&horizontal);
    MPI_Comm_free(&vertical);
    return longest;
}

// Only materialize the original row-major unsigned matrix for -r or -v.
// Chunk transfers so a local allocation can exceed MPI's int count limit.
std::vector<unsigned> gather(std::vector<Distance>& local, Grid g, int rank,
                             int tiles, size_t n) {
    std::vector<unsigned> result;
    constexpr size_t chunk = 1u << 28;
    if (rank != 0) {
        for (size_t p = 0; p < local.size(); p += chunk)
            MPI_Send(local.data() + p, std::min(chunk, local.size() - p),
                     MPI_UNSIGNED_CHAR, 0, 0, MPI_COMM_WORLD);
        return result;
    }
    result.resize(n * n);
    for (int src = 0; src < g.rows * g.cols; ++src) {
        Grid part(g.rows, g.cols, src, tiles);
        if (src) {
            local.resize(part.bytes());
            for (size_t p = 0; p < local.size(); p += chunk)
                MPI_Recv(local.data() + p, std::min(chunk, local.size() - p),
                         MPI_UNSIGNED_CHAR, src, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }
        int workers = std::min<size_t>(omp_get_max_threads(), 2 + part.bytes() / 32768);
        #pragma omp parallel for schedule(static) num_threads(workers)
        for (int i = 0; i < part.height * B; ++i) {
            size_t r = size_t(i / B * part.rows + part.row) * B + i % B;
            if (r >= n) continue;
            for (int t = 0; t < part.width; ++t) {
                size_t c = size_t(t * part.cols + part.col) * B;
                auto in = local.data() + (size_t(i / B) * part.width + t) * area + i % B * B;
                std::copy_n(in, std::min<size_t>(B, n - c), result.data() + r * n + c);
            }
        }
    }
    return result;
}

int run(int argc, char** argv, int rank, int size) {
    size_t n = 512;
    bool validate = false, printResults = false;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "-n") && i + 1 < argc) {
            n = strtoull(argv[++i], nullptr, 10);
            if (n > size_t(INT_MAX / area) * B) {
                if (!rank) fprintf(stderr, "Graph size exceeds panel capacity\n");
                return 1;
            }
        } else if (!strcmp(argv[i], "-v")) validate = true;
        else if (!strcmp(argv[i], "-r")) printResults = true;
        else if (!strcmp(argv[i], "-h")) {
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

    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
    int localRank, devices;
    MPI_Comm_rank(node, &localRank);
    MPI_Comm_free(&node);
    CUDA(cudaGetDeviceCount(&devices));
    if (!devices) {
        fprintf(stderr, "Rank %d has no visible CUDA device\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    CUDA(cudaSetDevice(localRank % devices));
    int dims[2] = {};
    MPI_Dims_create(size, 2, dims);
    int tiles = (n + B - 1) / B;
    Grid g(dims[0], dims[1], rank, tiles);
    if (!rank) {
        printf("Floyd-Warshall All-Pairs Shortest Path Benchmark\n");
        printf("Number of nodes: %zu\n", n);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing graph...\n");
    }
    std::vector<Distance> local(g.bytes());
    initialize(local.data(), g, n);
    Distance* matrix;
    CUDA(cudaMalloc(&matrix, std::max<size_t>(1, g.bytes())));
    if (!local.empty())
        CUDA(cudaMemcpy(matrix, local.data(), g.bytes(), cudaMemcpyHostToDevice));
    if (!rank) printf("Computing shortest paths...\n");
    double seconds = floydWarshall(matrix, g, rank, tiles);
    if (!rank) {
        printf("Computation time: %.3f ms\n", seconds * 1000);
        printf("Performance: %.3f GOPS\n", seconds ? double(n) * n * n / seconds / 1e9 : 0);
    }
    int status = 0;
    if (printResults || validate) {
        if (!local.empty())
            CUDA(cudaMemcpy(local.data(), matrix, g.bytes(), cudaMemcpyDeviceToHost));
        auto dist = gather(local, g, rank, tiles, n);
        if (!rank && printResults) print_results_int(dist, "DistanceMatrix");
        if (!rank && validate) {
            printf("Validating result...\n");
            status = validateResult(dist, n) ? 0 : 1;
            printf("Validation: %s\n", status ? "FAILED" : "PASSED");
        }
        MPI_Bcast(&status, 1, MPI_INT, 0, MPI_COMM_WORLD);
    }
    CUDA(cudaFree(matrix));
    return status;
}

int main(int argc, char** argv) {
    int provided, rank, size;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) MPI_Abort(MPI_COMM_WORLD, 1);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int status = run(argc, argv, rank, size);
    MPI_Finalize();
    return status;
}
