#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <mpi.h>
#include <omp.h>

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

__host__ __device__ constexpr double getPseudoRndValue(size_t N, size_t i, size_t j) noexcept {
    return (((i + 1) * (i + j + 1) * 1299709) % (N * N)) / static_cast<double>(N * N);
}

struct Tile {
    size_t row, col, rows, cols;
};

// Give each horizontal band height proportional to its number of GPUs.
// This keeps tiles nearly square even for prime worker counts.
Tile partition(size_t n, int id, int workers) {
    const int bands = std::lround(std::sqrt(workers));
    const int band = ((static_cast<long long>(id) + 1) * bands - 1) / workers;
    const int first = static_cast<long long>(band) * workers / bands;
    const int next = (band + 1LL) * workers / bands;
    const size_t row = n * first / workers;
    const size_t col = n * (id - first) / (next - first);
    return {row, col, n * next / workers - row,
            n * (id - first + 1) / (next - first) - col};
}

__global__ void initMatrix(double* data, size_t n, Tile tile) {
    for (size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
         idx < tile.rows * tile.cols; idx += gridDim.x * blockDim.x) {
        data[idx] = getPseudoRndValue(n, tile.row + idx / tile.cols, tile.col + idx % tile.cols);
    }
}

struct Worker {
    int device;
    Tile tile;
    cublasHandle_t handle;
    double *a, *b, *c;
    std::vector<double> output;

    bool active() const { return tile.rows && tile.cols; }

    void initialize(size_t n) {
        check(cudaSetDevice(device));
        check(cublasCreate(&handle));
        const size_t aSize = tile.rows * n;
        const size_t bSize = n * tile.cols;
        check(cudaMalloc(&a, (aSize + bSize + tile.rows * tile.cols) * sizeof(double)));
        b = a + aSize;
        c = b + bSize;
        initMatrix<<<std::min<size_t>(65535, (aSize + 255) / 256), 256>>>(
            a, n, {tile.row, 0, tile.rows, n});
        initMatrix<<<std::min<size_t>(65535, (bSize + 255) / 256), 256>>>(
            b, n, {0, tile.col, n, tile.cols});
        check(cudaGetLastError());
        // Load cuBLAS kernels before timing using a bounded submatrix.
        multiply(n, 128);
        check(cudaDeviceSynchronize());
    }

    void multiply(size_t n, size_t limit = INT_MAX) {
        check(cudaSetDevice(device));
        const double one = 1.0, zero = 0.0;
        // cuBLAS sees row-major buffers as transposes: C^T = B^T A^T.
        check(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                          std::min(tile.cols, limit), std::min(tile.rows, limit),
                          std::min(n, limit), &one, b, tile.cols,
                          a, n, &zero, c, tile.cols));
    }

    bool validate(size_t n) {
        double samples[5][5];
        if (tile.row >= 5 || tile.col >= 5) return true;
        const size_t rows = std::min(tile.rows, 5 - tile.row);
        const size_t cols = std::min(tile.cols, 5 - tile.col);
        check(cudaMemcpy2D(samples, sizeof(samples[0]), c, tile.cols * sizeof(double),
                           cols * sizeof(double), rows, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < rows; ++i) {
            for (size_t j = 0; j < cols; ++j) {
                double expected = 0.0;
                for (size_t k = 0; k < n; ++k)
                    expected += getPseudoRndValue(n, tile.row + i, k) *
                                getPseudoRndValue(n, k, tile.col + j);
                const double error = std::abs((samples[i][j] - expected) / (expected + 1e-10));
                if (!(error <= 1e-6)) {
                    printf("Validation failed at (%zu, %zu): expected %.10f, got %.10f (error: %.10e)\n",
                           tile.row + i, tile.col + j, expected, samples[i][j], error);
                    return false;
                }
            }
        }
        return true;
    }
};

// Transfer complete tiles only for -r. Derived types avoid MPI's int limit
// on the total number of elements and place rows directly in the final array.
void gather(std::vector<Worker>& local, const std::vector<int>& offsets,
            int rank, size_t n, std::vector<double>& result) {
    if (rank == 0) {
        for (int src = 1; src < static_cast<int>(offsets.size()) - 1; ++src) {
            for (int id = offsets[src]; id < offsets[src + 1]; ++id) {
                const Tile t = partition(n, id, offsets.back());
                if (!t.rows || !t.cols) continue;
                MPI_Datatype block;
                MPI_Type_vector(t.rows, t.cols, n, MPI_DOUBLE, &block);
                MPI_Type_commit(&block);
                MPI_Recv(result.data() + t.row * n + t.col, 1, block, src, 0,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                MPI_Type_free(&block);
            }
        }
    } else {
        for (const Worker& w : local) {
            if (!w.active()) continue;
            MPI_Datatype row;
            MPI_Type_contiguous(w.tile.cols, MPI_DOUBLE, &row);
            MPI_Type_commit(&row);
            MPI_Send(w.output.data(), w.tile.rows, row, 0, 0, MPI_COMM_WORLD);
            MPI_Type_free(&row);
        }
    }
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
    size_t n = 512;
    bool validate = false, printResults = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            char* end;
            const long value = std::strtol(argv[++i], &end, 10);
            if (*end || value <= 0 || value > INT_MAX ||
                static_cast<size_t>(value) > std::sqrt(SIZE_MAX / (3 * sizeof(double)))) {
                if (!rank) fprintf(stderr, "Invalid matrix size: %s\n", argv[i]);
                return 1;
            }
            n = value;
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

    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
    int nodeRank, nodeRanks, devices;
    MPI_Comm_rank(node, &nodeRank);
    MPI_Comm_size(node, &nodeRanks);
    MPI_Comm_free(&node);
    check(cudaGetDeviceCount(&devices));
    if (!devices) {
        fprintf(stderr, "Rank %d has no visible CUDA device\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    // Stripe visible GPUs across local ranks, also supporting one GPU masked per rank.
    const int count = std::max(1, (devices + nodeRanks - 1 - nodeRank) / nodeRanks);
    std::vector<int> offsets(ranks + 1);
    MPI_Allgather(&count, 1, MPI_INT, offsets.data() + 1, 1, MPI_INT, MPI_COMM_WORLD);
    for (int i = 1; i <= ranks; ++i) offsets[i] += offsets[i - 1];

    if (!rank) {
        printf("Matrix Multiplication Benchmark\n");
        printf("Matrix size: %zu x %zu\n", n, n);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing matrices...\n");
    }
    std::vector<Worker> local(count);
    #pragma omp parallel for num_threads(count) schedule(static)
    for (int i = 0; i < count; ++i) {
        Worker& w = local[i];
        w.device = (nodeRank + i * nodeRanks) % devices;
        w.tile = partition(n, offsets[rank] + i, offsets.back());
        if (w.active()) w.initialize(n);
    }

    if (!rank) printf("Computing matrix multiplication...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    #pragma omp parallel for num_threads(count) schedule(static)
    for (int i = 0; i < count; ++i)
        if (local[i].active()) local[i].multiply(n);
    #pragma omp parallel for num_threads(count) schedule(static)
    for (int i = 0; i < count; ++i) {
        if (!local[i].active()) continue;
        check(cudaSetDevice(local[i].device));
        check(cudaDeviceSynchronize());
    }
    const double elapsed = MPI_Wtime() - start;
    double seconds;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (!rank) {
        printf("Computation time: %.3f ms\n", seconds * 1000);
        printf("Performance: %.3f GFLOPS\n", 2.0 * n * n * n / seconds / 1e9);
    }

    std::vector<double> result;
    if (printResults && !rank) result.resize(n * n);
    int valid = 1;
    #pragma omp parallel for num_threads(count) schedule(static) reduction(&:valid)
    for (int i = 0; i < count; ++i) {
        Worker& w = local[i];
        if (!w.active()) continue;
        check(cudaSetDevice(w.device));
        if (printResults) {
            const Tile t = w.tile;
            if (rank) w.output.resize(t.rows * t.cols);
            double* dest = rank ? w.output.data() : result.data() + t.row * n + t.col;
            check(cudaMemcpy2D(dest, (rank ? t.cols : n) * sizeof(double),
                               w.c, t.cols * sizeof(double), t.cols * sizeof(double),
                               t.rows, cudaMemcpyDeviceToHost));
        }
        if (validate) valid &= w.validate(n);
        check(cublasDestroy(w.handle));
        check(cudaFree(w.a));
    }
    if (printResults) {
        gather(local, offsets, rank, n, result);
        if (!rank) print_results(result, "MatrixC");
    }
    if (validate) {
        if (!rank) printf("Validating result...\n");
        MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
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
    const int status = run(argc, argv, rank, ranks);
    MPI_Finalize();
    return status;
}
