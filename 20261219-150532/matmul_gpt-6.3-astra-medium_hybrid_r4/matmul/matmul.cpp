#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <mpi.h>
#include <omp.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include "../common/results_output.hpp"

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
        std::abort();
    }
}

static void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cuBLAS error %d\n", static_cast<int>(status));
        std::abort();
    }
}

__host__ __device__ double getPseudoRndValue(size_t n, size_t i, size_t j) {
    return (((i + 1) * (i + j + 1) * 1299709) % (n * n)) / static_cast<double>(n * n);
}

// Each GPU can reconstruct its input panels independently from global indices.
__global__ void initPanel(double* data, size_t n, size_t row, size_t col,
                          size_t rows, size_t cols) {
    for (size_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < rows * cols;
         idx += gridDim.x * blockDim.x) {
        data[idx] = getPseudoRndValue(n, row + idx / cols, col + idx % cols);
    }
}

struct Tile {
    size_t row, col, rows, cols;
    size_t offset(size_t stride) const { return row * stride + col; }
};

static Tile tileFor(int index, const int dims[2], size_t n) {
    const size_t i = index / dims[1], j = index % dims[1];
    const size_t row = i * n / dims[0], col = j * n / dims[1];
    return {row, col, (i + 1) * n / dims[0] - row, (j + 1) * n / dims[1] - col};
}

struct Worker {
    int device;
    Tile tile;
    double *a = nullptr, *b = nullptr, *c = nullptr;
    cublasHandle_t handle;

    void initialize(int id, Tile region, size_t n) {
        device = id;
        tile = region;
        check(cudaSetDevice(device));
        check(cublasCreate(&handle));
        check(cudaMalloc(&a, tile.rows * n * sizeof(double)));
        check(cudaMalloc(&b, n * tile.cols * sizeof(double)));
        check(cudaMalloc(&c, tile.rows * tile.cols * sizeof(double)));
        initPanel<<<std::min(size_t(65535), (tile.rows * n + 255) / 256), 256>>>
            (a, n, tile.row, 0, tile.rows, n);
        check(cudaGetLastError());
        initPanel<<<std::min(size_t(65535), (n * tile.cols + 255) / 256), 256>>>
            (b, n, 0, tile.col, n, tile.cols);
        check(cudaGetLastError());
        // Load the cuBLAS kernel before timing with a short inner dimension.
        multiply(n, std::min(n, size_t(32)));
        synchronize();
    }

    void multiply(int n, int inner) {
        check(cudaSetDevice(device));
        const double alpha = 1.0, beta = 0.0;
        // Column-major cuBLAS sees the row-major buffers as C^T = B^T A^T.
        check(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, tile.cols, tile.rows, inner,
                          &alpha, b, tile.cols, a, n, &beta, c, tile.cols));
    }

    void synchronize() {
        check(cudaSetDevice(device));
        check(cudaDeviceSynchronize());
    }

    void finish(double* output, size_t stride, double* samples) {
        check(cudaSetDevice(device));
        if (output) {
            check(cudaMemcpy2D(output, stride * sizeof(double), c, tile.cols * sizeof(double),
                               tile.cols * sizeof(double), tile.rows, cudaMemcpyDeviceToHost));
        }
        if (samples && tile.row < 5 && tile.col < 5) {
            check(cudaMemcpy2D(samples + tile.offset(5), 5 * sizeof(double),
                               c, tile.cols * sizeof(double),
                               std::min(tile.cols, 5 - tile.col) * sizeof(double),
                               std::min(tile.rows, 5 - tile.row), cudaMemcpyDeviceToHost));
        }
        check(cudaFree(a));
        check(cudaFree(b));
        check(cudaFree(c));
        check(cublasDestroy(handle));
    }
};

static bool validateResult(size_t n, const double* samples) {
    for (size_t i = 0; i < std::min(n, size_t(5)); ++i) {
        for (size_t j = 0; j < std::min(n, size_t(5)); ++j) {
            double expected = 0.0;
            for (size_t k = 0; k < n; ++k)
                expected += getPseudoRndValue(n, i, k) * getPseudoRndValue(n, k, j);
            const double actual = samples[i * 5 + j];
            const double error = std::abs((actual - expected) / (expected + 1e-10));
            if (!(error <= 1e-6)) {
                printf("Validation failed at (%zu, %zu): expected %.10f, got %.10f (error: %.10e)\n",
                       i, j, expected, actual, error);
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

static int benchmark(int argc, char** argv, int rank, int ranks) {
    size_t n = 512;
    bool validate = false, printResults = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            char* end;
            n = strtoull(argv[++i], &end, 10);
            if (*end || !n || n > INT_MAX || n > SIZE_MAX / sizeof(double) / n) {
                if (!rank) fprintf(stderr, "Invalid matrix size: %s\n", argv[i]);
                return 1;
            }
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
        printf("Matrix Multiplication Benchmark\nMatrix size: %zu x %zu\n", n, n);
        printf("Validation: %s\nInitializing matrices...\n", validate ? "enabled" : "disabled");
    }

    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
    int localRank, localRanks, devices;
    MPI_Comm_rank(node, &localRank);
    MPI_Comm_size(node, &localRanks);
    MPI_Comm_free(&node);
    check(cudaGetDeviceCount(&devices));
    if (!devices) {
        fprintf(stderr, "Rank %d has no CUDA device\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // Stripe visible GPUs across node-local ranks, including single-GPU bindings.
    const int count = std::max(1, (devices + localRanks - 1 - localRank) / localRanks);
    std::vector<int> counts(ranks);
    MPI_Allgather(&count, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
    int total = 0, first = 0;
    for (int r = 0; r < ranks; ++r) {
        if (r == rank) first = total;
        total += counts[r];
    }
    int dims[2] = {};
    MPI_Dims_create(total, 2, dims);
    std::vector<Worker> workers(count);
    const int threads = std::min(count, omp_get_max_threads());
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int w = 0; w < count; ++w) {
        Tile tile = tileFor(first + w, dims, n);
        if (tile.rows && tile.cols)
            workers[w].initialize((localRank + w * localRanks) % devices, tile, n);
    }

    if (!rank) printf("Computing matrix multiplication...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int w = 0; w < count; ++w)
        if (workers[w].c) workers[w].multiply(n, n);
    // Submit all work first, even when fewer host threads than GPUs are available.
    for (auto& worker : workers)
        if (worker.c) worker.synchronize();
    double elapsed = MPI_Wtime() - start, seconds;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (!rank) {
        printf("Computation time: %.3f ms\n", seconds * 1000);
        printf("Performance: %.3f GFLOPS\n", 2.0 * n * n * n / seconds / 1e9);
    }

    double samples[25] = {};
    std::vector<double> result;
    std::vector<std::vector<double>> buffers(count);
    if (printResults && !rank) result.resize(n * n);
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int w = 0; w < count; ++w) {
        if (!workers[w].c) continue;
        Tile t = workers[w].tile;
        double* output = nullptr;
        if (printResults) {
            if (rank) {
                buffers[w].resize(t.rows * t.cols);
                output = buffers[w].data();
            } else {
                output = result.data() + t.offset(n);
            }
        }
        workers[w].finish(output, rank ? t.cols : n, validate ? samples : nullptr);
    }

    if (printResults) {
        // Receive packed tiles directly into their strided row-major positions.
        int source = 0, next = counts[0];
        const int begin = rank ? first : count;
        const int end = rank ? first + count : total;
        for (int id = begin; id < end; ++id) {
            Tile t = tileFor(id, dims, n);
            if (!t.rows || !t.cols) continue;
            MPI_Datatype block;
            MPI_Type_vector(t.rows, t.cols, rank ? t.cols : n, MPI_DOUBLE, &block);
            MPI_Type_commit(&block);
            if (rank) {
                MPI_Send(buffers[id - first].data(), 1, block, 0, 0, MPI_COMM_WORLD);
            } else {
                while (id >= next) next += counts[++source];
                MPI_Recv(result.data() + t.offset(n), 1, block, source, 0,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            }
            MPI_Type_free(&block);
        }
        if (!rank) print_results(result, "MatrixC");
    }
    int failed = 0;
    if (validate) {
        double combined[25];
        MPI_Reduce(samples, combined, 25, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        if (!rank) {
            printf("Validating result...\n");
            failed = !validateResult(n, combined);
            printf("Validation: %s\n", failed ? "FAILED" : "PASSED");
        }
        MPI_Bcast(&failed, 1, MPI_INT, 0, MPI_COMM_WORLD);
    }
    return failed;
}

int main(int argc, char** argv) {
    int provided, rank, ranks;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) MPI_Abort(MPI_COMM_WORLD, 1);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    int status = benchmark(argc, argv, rank, ranks);
    MPI_Finalize();
    return status;
}
