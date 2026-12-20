#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <mpi.h>

#include "../common/results_output.hpp"

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA failure: %s\n", cudaGetErrorString(status));
        #pragma omp critical(mpi_abort)
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

static void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cuBLAS failure: %d\n", int(status));
        #pragma omp critical(mpi_abort)
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

__host__ __device__
constexpr double getPseudoRndValue(const size_t N, const size_t i, const size_t j) noexcept {
    return (((i + 1) * (i + j + 1) * 1299709) % (N * N)) / static_cast<double>(N * N);
}


// Generate only the input panels needed by this GPU, using global indices.
__global__ void initPanel(double* data, size_t n, size_t row, size_t col,
                          size_t height, size_t width) {
    const size_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= width) return;
    for (size_t i = blockIdx.y; i < height; i += gridDim.y)
        data[i * width + j] = getPseudoRndValue(n, row + i, col + j);
}

struct Tile {
    size_t row, col, rows, cols;
    bool empty() const { return !rows || !cols; }
};

Tile tileFor(int index, const int grid[2], size_t n) {
    const int i = index / grid[1], j = index % grid[1];
    const size_t row = n * i / grid[0], col = n * j / grid[1];
    return {row, col, n * (i + 1) / grid[0] - row, n * (j + 1) / grid[1] - col};
}

struct Worker {
    int device;
    Tile tile;
    double *a, *b, *c;
    cublasHandle_t handle;
    std::vector<double> output;

    void initialize(size_t n) {
        check(cudaSetDevice(device));
        check(cublasCreate(&handle));
        check(cudaMalloc(&a, tile.rows * n * sizeof(double)));
        check(cudaMalloc(&b, n * tile.cols * sizeof(double)));
        check(cudaMalloc(&c, tile.rows * tile.cols * sizeof(double)));
        dim3 blocksA((n + 255) / 256, std::min<size_t>(tile.rows, 65535));
        dim3 blocksB((tile.cols + 255) / 256, std::min<size_t>(n, 65535));
        initPanel<<<blocksA, 256>>>(a, n, tile.row, 0, tile.rows, n);
        check(cudaGetLastError());
        initPanel<<<blocksB, 256>>>(b, n, 0, tile.col, n, tile.cols);
        check(cudaGetLastError());
        // Load the cuBLAS kernels before timing. The measured call overwrites C.
        multiply(n, std::min<size_t>(n, 128));
    }

    void multiply(int n, int depth) {
        check(cudaSetDevice(device));
        const double alpha = 1.0, beta = 0.0;
        // cuBLAS sees column-major storage, so compute C^T = B^T A^T.
        check(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                          tile.cols, tile.rows, depth, &alpha, b, tile.cols,
                          a, n, &beta, c, tile.cols));
        check(cudaDeviceSynchronize());
    }

    void finish(size_t extent, double* result) {
        check(cudaSetDevice(device));
        if (tile.row < extent && tile.col < extent) {
            const size_t rows = std::min(tile.rows, extent - tile.row);
            const size_t cols = std::min(tile.cols, extent - tile.col);
            if (!result) output.resize(rows * cols);
            double* dst = result ? result + tile.row * extent + tile.col : output.data();
            check(cudaMemcpy2D(dst, (result ? extent : cols) * sizeof(double),
                               c, tile.cols * sizeof(double), cols * sizeof(double),
                               rows, cudaMemcpyDeviceToHost));
        }
        check(cudaFree(a));
        check(cudaFree(b));
        check(cudaFree(c));
        check(cublasDestroy(handle));
    }
};

// Transfer only the requested square. Derived datatypes place each remote
// rectangle directly into row-major order and avoid an int limit on its area.
void gather(const std::vector<Worker>& workers, const std::vector<int>& counts,
            int rank, const int grid[2], size_t n, size_t extent, double* result) {
    int index = counts[0];
    for (int source = 1; source < int(counts.size()); ++source) {
        for (int w = 0; w < counts[source]; ++w, ++index) {
            if (rank != 0 && rank != source) continue;
            Tile t = tileFor(index, grid, n);
            if (t.empty() || t.row >= extent || t.col >= extent) continue;
            const int rows = std::min(t.rows, extent - t.row);
            const int cols = std::min(t.cols, extent - t.col);
            MPI_Datatype block;
            MPI_Type_vector(rows, cols, rank == 0 ? int(extent) : cols, MPI_DOUBLE, &block);
            MPI_Type_commit(&block);
            if (rank == 0)
                MPI_Recv(result + t.row * extent + t.col, 1, block, source, 0,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            else
                MPI_Send(workers[w].output.data(), 1, block, 0, 0, MPI_COMM_WORLD);
            MPI_Type_free(&block);
        }
    }
}

bool validateResult(const std::vector<double>& C, size_t N, size_t stride) {
    // Recompute the original five-by-five sample independently on the CPU.
    constexpr size_t checkPoints[] = {0, 1, 2, 3, 4};

    for (size_t pi = 0; pi < 5; ++pi) {
        for (size_t pj = 0; pj < 5; ++pj) {
            const size_t i = checkPoints[pi] % N;
            const size_t j = checkPoints[pj] % N;

            double expected = 0.0;
            for (size_t k = 0; k < N; ++k) {
                expected += getPseudoRndValue(N, i, k) * getPseudoRndValue(N, k, j);
            }

            const double actual = C[i * stride + j];
            const double relError = std::abs((actual - expected) / (expected + 1e-10));

            if (!(relError <= 1e-6)) {
                printf("Validation failed at (%zu, %zu): expected %.10f, got %.10f (error: %.10e)\n",
                       i, j, expected, actual, relError);
                return false;
            }
        }
    }

    return true;
}

void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -n <num>     Matrix size N (computes NxN * NxN) (default: 512)\n");
    printf("  -v           Enable validation\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}


int benchmark(int argc, char** argv, int rank, int ranks) {
    size_t N = 512;
    bool validate = false, printResults = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            char* end;
            const long size = strtol(argv[++i], &end, 10);
            if (*end || size <= 0 || size > INT_MAX) {
                if (!rank) fprintf(stderr, "Invalid matrix size: %s\n", argv[i]);
                return 1;
            }
            N = size;
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            printResults = true;
        } else if (strcmp(argv[i], "-h") == 0) {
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

    if (!rank) {
        printf("Matrix Multiplication Benchmark\n");
        printf("Matrix size: %zu x %zu\n", N, N);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing matrices...\n");
    }

    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
    int localRank, localRanks, devices;
    MPI_Comm_rank(node, &localRank);
    MPI_Comm_size(node, &localRanks);
    MPI_Comm_free(&node);
    check(cudaGetDeviceCount(&devices));
    if (!devices) {
        fprintf(stderr, "Rank %d has no visible CUDA device\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // Stripe visible GPUs across local ranks, including single-GPU job bindings.
    const int count = std::max(1, (devices + localRanks - 1 - localRank) / localRanks);
    std::vector<int> counts(ranks);
    MPI_Allgather(&count, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
    const int offset = std::accumulate(counts.begin(), counts.begin() + rank, 0);
    int grid[2] = {};
    MPI_Dims_create(std::accumulate(counts.begin(), counts.end(), 0), 2, grid);
    std::vector<Worker> workers(count);
    #pragma omp parallel for num_threads(count) schedule(static)
    for (int w = 0; w < count; ++w) {
        Worker& worker = workers[w];
        worker.device = (localRank + w * localRanks) % devices;
        worker.tile = tileFor(offset + w, grid, N);
        if (!worker.tile.empty()) worker.initialize(N);
    }

    if (!rank) printf("Computing matrix multiplication...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    #pragma omp parallel for num_threads(count) schedule(static)
    for (int w = 0; w < count; ++w)
        if (!workers[w].tile.empty()) workers[w].multiply(N, N);
    const double elapsed = MPI_Wtime() - start;
    double seconds;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (!rank) {
        printf("Computation time: %.3f ms\n", seconds * 1000);
        printf("Performance: %.3f GFLOPS\n", 2.0 * N * N * N / seconds / 1e9);
    }

    const size_t extent = printResults ? N : (validate ? std::min<size_t>(N, 5) : 0);
    std::vector<double> result(rank == 0 ? extent * extent : 0);
    #pragma omp parallel for num_threads(count) schedule(static)
    for (int w = 0; w < count; ++w)
        if (!workers[w].tile.empty()) workers[w].finish(extent, rank == 0 ? result.data() : nullptr);
    if (extent) gather(workers, counts, rank, grid, N, extent, result.data());

    int failed = 0;
    if (!rank && printResults) print_results(result, "MatrixC");
    if (validate) {
        if (!rank) {
            printf("Validating result...\n");
            failed = !validateResult(result, N, extent);
            printf("Validation: %s\n", failed ? "FAILED" : "PASSED");
        }
        MPI_Bcast(&failed, 1, MPI_INT, 0, MPI_COMM_WORLD);
    }
    return failed;
}

int main(int argc, char** argv) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_SERIALIZED, &provided);
    if (provided < MPI_THREAD_SERIALIZED) MPI_Abort(MPI_COMM_WORLD, 1);
    int rank, ranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    const int status = benchmark(argc, argv, rank, ranks);
    MPI_Finalize();
    return status;
}
