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
#include <omp.h>

#include "../common/results_output.hpp"

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA failure: %s\n", cudaGetErrorString(status));
        std::abort();
    }
}

static void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cuBLAS failure: %d\n", int(status));
        std::abort();
    }
}

__host__ __device__ constexpr double getPseudoRndValue(size_t N, size_t i, size_t j) {
    return (((i + 1) * (i + j + 1) * 1299709) % (N * N)) / static_cast<double>(N * N);
}

__global__ void initMatrix(double* data, size_t n, size_t row, size_t col,
                           size_t rows, size_t cols) {
    for (size_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < rows * cols;
         idx += gridDim.x * blockDim.x) {
        data[idx] = getPseudoRndValue(n, row + idx / cols, col + idx % cols);
    }
}

struct Tile {
    int row, col, rows, cols;
};

// A near-square grid limits replicated input data. Each tile owns the entire
// inner dimension, so no communication or cross-device summation is needed.
static Tile partition(int n, int id, int count) {
    // Give wider bands proportionally more rows for non-square GPU counts.
    int bands = int(std::sqrt(count) + 0.5);
    int narrow = count / bands, extra = count % bands;
    int wideEnd = extra * (narrow + 1);
    int width = narrow + (id < wideEnd);
    int j = (id < wideEnd ? id : id - wideEnd) % width;
    int first = id - j;
    auto boundary = [n](int index, int parts) {
        return int(static_cast<long long>(n) * index / parts);
    };
    int row = boundary(first, count), col = boundary(j, width);
    return {row, col, boundary(first + width, count) - row, boundary(j + 1, width) - col};
}

struct Worker {
    int device;
    Tile tile;
    double *a = nullptr, *b = nullptr, *c = nullptr;
    cublasHandle_t handle;
    std::vector<double> output;

    void initialize(int n) {
        auto [row, col, rows, cols] = tile;
        if (!rows || !cols) return;
        check(cudaSetDevice(device));
        check(cublasCreate(&handle));
        auto panel = [n](double*& data, int i, int j, int m, int k) {
            size_t elements = size_t(m) * k;
            check(cudaMalloc(&data, elements * sizeof(double)));
            int blocks = std::min<size_t>(65535, (elements + 255) / 256);
            initMatrix<<<blocks, 256>>>(data, n, i, j, m, k);
            check(cudaGetLastError());
        };
        panel(a, row, 0, rows, n);
        // For a single GPU both full matrices are identical.
        if (rows == n && cols == n) b = a;
        else panel(b, 0, col, n, cols);
        check(cudaMalloc(&c, size_t(rows) * cols * sizeof(double)));
        // Load cuBLAS kernels before timing using a bounded submatrix.
        multiply(n, 128);
        check(cudaDeviceSynchronize());
    }

    void multiply(int n, int limit = INT_MAX) {
        if (!c) return;
        check(cudaSetDevice(device));
        const double alpha = 1.0, beta = 0.0;
        // cuBLAS uses column-major storage. Compute C^T = B^T A^T.
        check(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                          std::min(tile.cols, limit), std::min(tile.rows, limit),
                          std::min(n, limit), &alpha, b, tile.cols, a, n, &beta, c, tile.cols));
    }

    void finish(int extent) {
        if (!c) return;
        check(cudaSetDevice(device));
        int rows = std::min(tile.rows, extent - tile.row);
        int cols = std::min(tile.cols, extent - tile.col);
        if (rows > 0 && cols > 0) {
            size_t pitch = size_t(cols) * sizeof(double);
            output.resize(size_t(rows) * cols);
            check(cudaMemcpy2D(output.data(), pitch, c, size_t(tile.cols) * sizeof(double),
                               pitch, rows, cudaMemcpyDeviceToHost));
        }
        check(cublasDestroy(handle));
        check(cudaFree(c));
        if (b != a) check(cudaFree(b));
        check(cudaFree(a));
    }
};

// Gather only the requested top-left square. Receive directly into row-major
// positions, splitting large tiles to stay within MPI's integer count limit.
static std::vector<double> collect(int n, int extent, int rank, const std::vector<int>& offsets,
                                   const std::vector<Worker>& workers) {
    std::vector<double> result;
    if (!rank) result.resize(size_t(extent) * extent);
    for (int owner = 0; owner + 1 < int(offsets.size()); ++owner) {
        if (rank && rank != owner) continue;
        for (int id = offsets[owner]; id < offsets[owner + 1]; ++id) {
            auto [row, col, rows, cols] = partition(n, id, offsets.back());
            rows = std::min(rows, extent - row);
            cols = std::min(cols, extent - col);
            if (rows <= 0 || cols <= 0) continue;
            for (int start = 0; start < rows; ) {
                int chunk = std::min(rows - start, INT_MAX / cols);
                if (rank == owner) {
                    const double* src = workers[id - offsets[owner]].output.data() + size_t(start) * cols;
                    if (rank) {
                        MPI_Send(src, chunk * cols, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD);
                    } else {
                        for (int i = 0; i < chunk; ++i)
                            std::copy_n(src + size_t(i) * cols, cols,
                                        result.data() + size_t(row + start + i) * extent + col);
                    }
                } else {
                    MPI_Datatype rectangle;
                    MPI_Type_vector(chunk, cols, extent, MPI_DOUBLE, &rectangle);
                    MPI_Type_commit(&rectangle);
                    MPI_Recv(result.data() + size_t(row + start) * extent + col, 1, rectangle,
                             owner, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                    MPI_Type_free(&rectangle);
                }
                start += chunk;
            }
        }
    }
    return result;
}

static bool validateResult(const std::vector<double>& result, size_t n, size_t extent) {
    for (size_t i = 0; i < std::min<size_t>(5, n); ++i) {
        for (size_t j = 0; j < std::min<size_t>(5, n); ++j) {
            double expected = 0.0;
            for (size_t k = 0; k < n; ++k)
                expected += getPseudoRndValue(n, i, k) * getPseudoRndValue(n, k, j);
            double actual = result[i * extent + j];
            double error = std::abs((actual - expected) / (expected + 1e-10));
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
    int n = 512;
    bool validate = false, printResults = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            char* end;
            long value = std::strtol(argv[++i], &end, 10);
            if (*end || value <= 0 || value > INT_MAX) {
                if (!rank) fprintf(stderr, "Invalid matrix size: %s\n", argv[i]);
                return 1;
            }
            n = int(value);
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
        printf("Matrix size: %d x %d\n", n, n);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing matrices...\n");
    }

    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
    int localRank, localSize, devices;
    MPI_Comm_rank(node, &localRank);
    MPI_Comm_size(node, &localSize);
    MPI_Comm_free(&node);
    check(cudaGetDeviceCount(&devices));
    if (!devices) {
        fprintf(stderr, "Rank %d has no CUDA device\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    // Assign visible devices cyclically, including scheduler-bound ranks
    // that each see only one GPU.
    int count = std::max(1, (devices + localSize - 1 - localRank) / localSize);
    std::vector<int> offsets(ranks + 1);
    MPI_Allgather(&count, 1, MPI_INT, offsets.data() + 1, 1, MPI_INT, MPI_COMM_WORLD);
    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    std::vector<Worker> workers(count);
    int threads = std::min(count, omp_get_max_threads());
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int i = 0; i < count; ++i) {
        workers[i].device = (localRank + i * localSize) % devices;
        workers[i].tile = partition(n, offsets[rank] + i, offsets.back());
        workers[i].initialize(n);
    }

    if (!rank) printf("Computing matrix multiplication...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int i = 0; i < count; ++i) workers[i].multiply(n);
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int i = 0; i < count; ++i) {
        if (workers[i].c) {
            check(cudaSetDevice(workers[i].device));
            check(cudaDeviceSynchronize());
        }
    }
    double elapsed = MPI_Wtime() - start, seconds;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (!rank) {
        printf("Computation time: %ld ms\n", static_cast<long>(seconds * 1000));
        printf("Performance: %.3f GFLOPS\n", 2.0 * n * n * n / seconds / 1e9);
    }

    int extent = printResults ? n : (validate ? std::min(5, n) : 0);
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int i = 0; i < count; ++i) workers[i].finish(extent);

    int status = 0;
    if (extent) {
        auto result = collect(n, extent, rank, offsets, workers);
        if (!rank && printResults) print_results(result, "MatrixC");
        if (validate) {
            if (!rank) {
                printf("Validating result...\n");
                status = validateResult(result, n, extent) ? 0 : 1;
                printf("Validation: %s\n", status ? "FAILED" : "PASSED");
            }
            MPI_Bcast(&status, 1, MPI_INT, 0, MPI_COMM_WORLD);
        }
    }
    return status;
}

int main(int argc, char** argv) {
    int provided, rank, ranks;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    if (provided < MPI_THREAD_FUNNELED) {
        if (!rank) fprintf(stderr, "MPI_THREAD_FUNNELED is required\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    int status = benchmark(argc, argv, rank, ranks);
    MPI_Finalize();
    return status;
}
