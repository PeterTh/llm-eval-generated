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

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
        std::abort();
    }
}

void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cuBLAS error %d\n", int(status));
        std::abort();
    }
}

__host__ __device__ double value(size_t n, size_t i, size_t j) {
    return (((i + 1) * (i + j + 1) * 1299709) % (n * n)) / double(n * n);
}

__global__ void initialize(double* data, size_t n, int row, int col,
                           size_t count, int width) {
    for (size_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < count;
         idx += gridDim.x * blockDim.x) {
        data[idx] = value(n, row + idx / width, col + idx % width);
    }
}

struct Tile {
    int row, col, rows, cols;
    bool empty() const { return !rows || !cols; }
};

Tile partition(int id, const int grid[2], size_t n) {
    int i = id / grid[1], j = id % grid[1];
    int row = i * n / grid[0], col = j * n / grid[1];
    return {row, col, int((i + 1) * n / grid[0]) - row,
                      int((j + 1) * n / grid[1]) - col};
}

struct Worker {
    Tile tile;
    int device;
    double *a, *b, *c;
    bool sharedInput;
    cublasHandle_t handle;
    std::vector<double> output;

    void prepare(int n) {
        check(cudaSetDevice(device));
        check(cublasCreate(&handle));
        size_t na = size_t(tile.rows) * n, nb = size_t(n) * tile.cols;
        check(cudaMalloc(&b, nb * sizeof(double)));
        check(cudaMalloc(&c, size_t(tile.rows) * tile.cols * sizeof(double)));
        // A and B have identical entries. If B spans all columns, its
        // corresponding rows already contain the entire local A panel.
        sharedInput = tile.cols == n;
        if (sharedInput) {
            a = b + size_t(tile.row) * n;
        } else {
            check(cudaMalloc(&a, na * sizeof(double)));
            initialize<<<std::min<size_t>(65535, (na + 255) / 256), 256>>>(
                a, n, tile.row, 0, na, n);
            check(cudaGetLastError());
        }
        initialize<<<std::min<size_t>(65535, (nb + 255) / 256), 256>>>(
            b, n, 0, tile.col, nb, tile.cols);
        check(cudaGetLastError());
        // Load cuBLAS kernels before timing, using a bounded submatrix.
        multiply(n, 256);
        check(cudaDeviceSynchronize());
    }

    void multiply(int n, int limit = INT_MAX) {
        check(cudaSetDevice(device));
        const double one = 1, zero = 0;
        // Column-major cuBLAS sees the row-major buffers as C^T = B^T A^T.
        check(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                          std::min(tile.cols, limit), std::min(tile.rows, limit),
                          std::min(n, limit), &one, b, tile.cols,
                          a, n, &zero, c, tile.cols));
    }

    void finish(bool results, bool validate) {
        check(cudaSetDevice(device));
        int rows = results ? tile.rows : std::min(tile.rows, 5);
        int cols = results ? tile.cols : std::min(tile.cols, 5);
        if (results || validate) {
            output.resize(size_t(rows) * cols);
            check(cudaMemcpy2D(output.data(), cols * sizeof(double), c,
                               tile.cols * sizeof(double), cols * sizeof(double),
                               rows, cudaMemcpyDeviceToHost));
        }
        check(cublasDestroy(handle));
        if (!sharedInput) check(cudaFree(a));
        check(cudaFree(b));
        check(cudaFree(c));
    }

    bool checkRow(int n, int i, bool results) const {
        if (i >= tile.rows) return true;
        int stride = results ? tile.cols : std::min(tile.cols, 5);
        for (int j = 0; j < std::min(tile.cols, 5); ++j) {
            double expected = 0;
            for (int k = 0; k < n; ++k)
                expected += value(n, tile.row + i, k) * value(n, k, tile.col + j);
            double actual = output[size_t(i) * stride + j];
            double error = std::abs((actual - expected) / (expected + 1e-10));
            if (!(error <= 1e-6)) {
                printf("Validation failed at (%d, %d): expected %.10f, got %.10f (error: %.10e)\n",
                       tile.row + i, tile.col + j, expected, actual, error);
                return false;
            }
        }
        return true;
    }
};

// Only -r needs a complete, row-major matrix. Describe rows with MPI types
// so even tiles with more than INT_MAX elements use bounded counts.
void gather(const std::vector<Worker>& workers, const std::vector<int>& counts,
            int rank, const int grid[2], int n) {
    if (rank != 0) {
        for (const auto& w : workers) {
            if (w.tile.empty()) continue;
            MPI_Datatype row;
            MPI_Type_contiguous(w.tile.cols, MPI_DOUBLE, &row);
            MPI_Type_commit(&row);
            MPI_Send(w.output.data(), w.tile.rows, row, 0, 0, MPI_COMM_WORLD);
            MPI_Type_free(&row);
        }
        return;
    }
    std::vector<double> matrix(size_t(n) * n);
    int id = 0;
    for (int src = 0; src < int(counts.size()); ++src) {
        for (int i = 0; i < counts[src]; ++i, ++id) {
            Tile t = partition(id, grid, n);
            if (t.empty()) continue;
            double* dest = matrix.data() + size_t(t.row) * n + t.col;
            if (src == 0) {
                for (int r = 0; r < t.rows; ++r)
                    std::copy_n(workers[i].output.data() + size_t(r) * t.cols,
                                t.cols, dest + size_t(r) * n);
            } else {
                MPI_Datatype block;
                MPI_Type_vector(t.rows, t.cols, n, MPI_DOUBLE, &block);
                MPI_Type_commit(&block);
                MPI_Recv(dest, 1, block, src, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                MPI_Type_free(&block);
            }
        }
    }
    print_results(matrix, "MatrixC");
}

void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -n <num>     Matrix size N (computes NxN * NxN) (default: 512)\n");
    printf("  -v           Enable validation\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

int run(int argc, char** argv, int rank, int ranks) {
    int n = 512;
    bool validate = false, results = false;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "-n") && i + 1 < argc) {
            char* end;
            long size = strtol(argv[++i], &end, 10);
            if (*end || size <= 0 || size > INT_MAX || size_t(size) > SIZE_MAX / sizeof(double) / size) {
                if (!rank) fprintf(stderr, "Invalid matrix size: %s\n", argv[i]);
                return 1;
            }
            n = int(size);
        } else if (!strcmp(argv[i], "-v")) {
            validate = true;
        } else if (!strcmp(argv[i], "-r")) {
            results = true;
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
    if (!rank) {
        printf("Matrix Multiplication Benchmark\nMatrix size: %d x %d\n", n, n);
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
        fprintf(stderr, "Rank %d has no visible CUDA device\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    // Stripe devices among node-local ranks, including single-GPU visibility.
    int count = std::max(1, (devices + localRanks - 1 - localRank) / localRanks);
    std::vector<int> counts(ranks);
    MPI_Allgather(&count, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
    int base = 0, total = 0;
    for (int r = 0; r < ranks; ++r) {
        if (r < rank) base += counts[r];
        total += counts[r];
    }
    int grid[2] = {};
    MPI_Dims_create(total, 2, grid);
    std::vector<Worker> workers(count);
    int threads = std::min(count, omp_get_max_threads());
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int i = 0; i < count; ++i) {
        Worker& w = workers[i];
        w.tile = partition(base + i, grid, n);
        w.device = (localRank + i * localRanks) % devices;
        if (!w.tile.empty()) w.prepare(n);
    }

    if (!rank) printf("Computing matrix multiplication...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    #pragma omp parallel num_threads(threads)
    {
        #pragma omp for schedule(static) nowait
        for (int i = 0; i < count; ++i)
            if (!workers[i].tile.empty()) workers[i].multiply(n);
        #pragma omp for schedule(static)
        for (int i = 0; i < count; ++i) {
            if (workers[i].tile.empty()) continue;
            check(cudaSetDevice(workers[i].device));
            check(cudaDeviceSynchronize());
        }
    }
    double elapsed = MPI_Wtime() - start, seconds;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (!rank) {
        printf("Computation time: %.6f ms\n", 1000 * seconds);
        printf("Performance: %.3f GFLOPS\n", 2.0 * n * n * n / seconds / 1e9);
    }
    #pragma omp parallel for num_threads(threads)
    for (int i = 0; i < count; ++i)
        if (!workers[i].tile.empty()) workers[i].finish(results, validate);
    if (results) gather(workers, counts, rank, grid, n);
    int valid = 1;
    if (validate) {
        if (!rank) printf("Validating result...\n");
        int validators = std::min(5 * count, omp_get_max_threads());
        #pragma omp parallel for collapse(2) num_threads(validators) reduction(&:valid)
        for (int i = 0; i < count; ++i)
            for (int row = 0; row < 5; ++row)
                valid &= workers[i].checkRow(n, row, results);
        MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        if (!rank) printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
    }
    return valid ? 0 : 1;
}

int main(int argc, char** argv) {
    int provided, rank, ranks;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) MPI_Abort(MPI_COMM_WORLD, 1);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    int status = run(argc, argv, rank, ranks);
    MPI_Finalize();
    return status;
}
