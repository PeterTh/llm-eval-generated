#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../common/results_output.hpp"

#include <mpi.h>
#include <omp.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cusolverDn.h>

#define CHECK(call)                                                                                          \
    do {                                                                                                     \
        auto status = (call);                                                                                \
        if (status != 0) {                                                                                   \
            fprintf(stderr, "%s failed (status %d) at line %d\n", #call, int(status), __LINE__);             \
            MPI_Abort(MPI_COMM_WORLD, 1);                                                                    \
        }                                                                                                    \
    } while (0)

template <class T = double> struct DeviceBuffer {
    T* data = nullptr;
    explicit DeviceBuffer(size_t count) {
        if (count)
            CHECK(cudaMalloc(&data, count * sizeof(T)));
    }
    ~DeviceBuffer() { cudaFree(data); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

// glibc rand_r advances its 32-bit LCG three times per result. Exponentiate
// the affine map so threads can start at any row of the original stream.
unsigned rowSeed(size_t offset) {
    unsigned seed = 42;
#ifdef __GLIBC__
    unsigned a = 1103515245u, b = 12345u;
    for (size_t steps = 3 * offset; steps; steps >>= 1) {
        if (steps & 1)
            seed = a * seed + b;
        b *= a + 1;
        a *= a;
    }
#else
    while (offset--)
        rand_r(&seed);
#endif
    return seed;
}

// Block columns are cyclically assigned to ranks and packed column-major
// on each GPU. Only the lower triangle of A is accessed.
struct Matrix {
    int n, rank, ranks, block, cols;
    DeviceBuffer<> a, panel;
    double* host;
    cublasHandle_t blas, bulk;
    cusolverDnHandle_t solver;
    cudaStream_t stream;
    cudaEvent_t ready;
    const double one = 1, zero = 0, minus = -1;

    int localColumns(int end) const {
        int tiles = end / block;
        return (tiles / ranks) * block + (tiles % ranks > rank    ? block
                                          : tiles % ranks == rank ? end % block
                                                                  : 0);
    }
    size_t index(int row, int col) const { return size_t(col) * n + row; }

    Matrix(int size, int id, int count)
        : n(size), rank(id), ranks(count), block(std::min(n, std::clamp((n / ranks / 32) * 32, 32, 256))),
          cols(localColumns(n)), a(index(0, cols)), panel(index(0, block)) {
        CHECK(cudaMallocHost(&host, (index(0, block) + 1) * sizeof(double)));
        CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CHECK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
        CHECK(cublasCreate(&blas));
        CHECK(cublasCreate(&bulk));
        CHECK(cublasSetStream(bulk, stream));
        CHECK(cusolverDnCreate(&solver));
    }
    ~Matrix() {
        cusolverDnDestroy(solver);
        cublasDestroy(bulk);
        cublasDestroy(blas);
        cudaEventDestroy(ready);
        cudaStreamDestroy(stream);
        cudaFreeHost(host);
    }

    void generate() {
        // Each local column of B^T is one complete row of the seeded B.
        std::vector<double> rows(index(0, cols));
#pragma omp parallel for schedule(static)
        for (int j = 0; j < cols; ++j) {
            int global = (j / block * ranks + rank) * block + j % block;
            unsigned seed = rowSeed(index(0, global));
            for (int i = 0; i < n; ++i)
                rows[index(i, j)] = rand_r(&seed) / double(RAND_MAX) - 0.5;
        }
        DeviceBuffer<> b(rows.size());
        if (cols)
            CHECK(cudaMemcpy(b.data, rows.data(), rows.size() * sizeof(double), cudaMemcpyHostToDevice));
        if (ranks == 1) {
            CHECK(cublasDsyrk(blas, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, n, n, &one, b.data, n, &zero, a.data,
                              n));
        } else {
            // Broadcast B rows once, multiplying only the prefix of local
            // columns that intersects this block row of the lower triangle.
            for (int k = 0; k < n; k += block) {
                int w = std::min(block, n - k), owner = k / block % ranks;
                int prefix = localColumns(k + w);
                double* src = rank == owner ? rows.data() + index(0, localColumns(k)) : host;
                MPI_Bcast(src, n * w, MPI_DOUBLE, owner, MPI_COMM_WORLD);
                if (!prefix)
                    continue;
                CHECK(cudaMemcpy(panel.data, src, index(0, w) * sizeof(double), cudaMemcpyHostToDevice));
                CHECK(cublasDgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, w, prefix, n, &one, panel.data, n, b.data,
                                  n, &zero, a.data + k, n));
            }
        }
        std::fill_n(host, block, double(n));
        CHECK(cudaMemcpy(panel.data, host, block * sizeof(double), cudaMemcpyHostToDevice));
        for (int k = rank * block; k < n; k += ranks * block)
            CHECK(cublasDaxpy(blas, std::min(block, n - k), &one, panel.data, 1,
                              a.data + index(k, localColumns(k)), n + 1));
        CHECK(cudaDeviceSynchronize());
    }

    // Apply a packed L panel to each remaining local block column. The next
    // pivot column takes priority so its factorization and broadcast can run
    // concurrently with the other updates on a separate CUDA stream.
    void update(double* dest, int k, int w, bool reconstruct) {
        int first = k / block + !reconstruct;
        int tile = first + (rank - first % ranks + ranks) % ranks;
        for (int j = tile * block; j < n; j += ranks * block) {
            auto handle = reconstruct || j == k + w ? blas : bulk;
            CHECK(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T, n - j, std::min(block, n - j), w,
                              reconstruct ? &one : &minus, panel.data + j - k, n - k, panel.data + j - k,
                              n - k, &one, dest + index(j, localColumns(j)), n));
        }
    }

    bool factor(double& elapsed) {
        int width = ranks == 1 ? n : block;
        int length = 0;
        DeviceBuffer<int> info(1);
        if (cols)
            CHECK(cusolverDnDpotrf_bufferSize(solver, CUBLAS_FILL_MODE_LOWER, width, a.data, n, &length));
        DeviceBuffer<> work(length);
        MPI_Barrier(MPI_COMM_WORLD);
        const double start = MPI_Wtime();
        for (int k = 0; k < n; k += width) {
            int owner = k / width % ranks, w = std::min(width, n - k), m = n - k;
            int error = 0;
            if (owner == rank) {
                double* d = a.data + index(k, localColumns(k));
                CHECK(
                    cusolverDnDpotrf(solver, CUBLAS_FILL_MODE_LOWER, w, d, n, work.data, length, info.data));
                if (m > w) {
                    CHECK(cublasDtrsm(blas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T,
                                      CUBLAS_DIAG_NON_UNIT, m - w, w, &one, d, n, d + w, n));
                    CHECK(cudaMemcpy2D(host, m * sizeof(double), d, n * sizeof(double), m * sizeof(double), w,
                                       cudaMemcpyDeviceToHost));
                }
                CHECK(cudaMemcpy(&error, info.data, sizeof(int), cudaMemcpyDeviceToHost));
            }
            if (ranks > 1) {
                // Piggyback solver status on the panel. Wait for the previous
                // upload before MPI reuses the pinned receive buffer.
                int count = m > w ? m * w : 0;
                if (k)
                    CHECK(cudaEventSynchronize(ready));
                host[count] = error;
                MPI_Bcast(host, count + 1, MPI_DOUBLE, owner, MPI_COMM_WORLD);
                error = int(host[count]);
            }
            CHECK(cudaStreamSynchronize(stream));
            if (error) {
                if (!rank)
                    printf("Error: Matrix is not positive definite at diagonal element %d\n", k + error - 1);
                return false;
            }
            if (m == w)
                break;
            CHECK(cudaMemcpyAsync(panel.data, host, size_t(m) * w * sizeof(double), cudaMemcpyHostToDevice));
            CHECK(cudaEventRecord(ready));
            CHECK(cudaStreamWaitEvent(stream, ready));
            update(a.data, k, w, false);
        }
        CHECK(cudaDeviceSynchronize());
        elapsed = MPI_Wtime() - start;
        return true;
    }

    bool results(const std::vector<double>& original, bool validate, bool print) {
        std::vector<double> output(print && !rank ? index(0, n) : 0);
        DeviceBuffer<> product(validate ? index(0, cols) : 0);
        if (validate && cols)
            CHECK(cudaMemset(product.data, 0, index(0, cols) * sizeof(double)));
        for (int k = 0; k < n; k += block) {
            int m = n - k, w = std::min(block, m), owner = k / block % ranks;
            if (owner == rank) {
                CHECK(cudaMemcpy2D(host, m * sizeof(double), a.data + index(k, localColumns(k)),
                                   n * sizeof(double), m * sizeof(double), w, cudaMemcpyDeviceToHost));
                for (int j = 0; j < w; ++j)
                    std::fill_n(host + size_t(j) * m, j, 0.0);
            }
            if (validate) {
                MPI_Bcast(host, m * w, MPI_DOUBLE, owner, MPI_COMM_WORLD);
                CHECK(cudaMemcpy(panel.data, host, size_t(m) * w * sizeof(double), cudaMemcpyHostToDevice));
                update(product.data, k, w, true);
            } else if (owner != 0) {
                if (rank == owner)
                    MPI_Send(host, m * w, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD);
                if (!rank)
                    MPI_Recv(host, m * w, MPI_DOUBLE, owner, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            }
            if (print && !rank) {
#pragma omp parallel for schedule(static)
                for (int i = 0; i < m; ++i)
                    for (int j = 0; j < w; ++j)
                        output[index(k, k + i) + j] = host[size_t(j) * m + i];
            }
        }
        if (print && !rank)
            print_results(output, "CholeskyL");
        if (!validate)
            return true;
        if (!rank)
            printf("Validating result...\n");
        double absolute = 0, relative = 0;
        // Both matrices are symmetric, so the lower triangle suffices.
        for (int k = rank * block; k < n; k += ranks * block) {
            int w = std::min(block, n - k), offset = localColumns(k);
            CHECK(cudaMemcpy(host, product.data + index(0, offset), index(0, w) * sizeof(double),
                             cudaMemcpyDeviceToHost));
#pragma omp parallel for reduction(max : absolute, relative)
            for (int j = 0; j < w; ++j) {
                for (int i = k + j; i < n; ++i) {
                    double ref = original[index(i, offset + j)];
                    double diff = fabs(host[index(i, j)] - ref);
                    absolute = std::max(absolute, std::isfinite(diff) ? diff : HUGE_VAL);
                    relative =
                        std::max(relative, std::isfinite(diff) ? diff / (fabs(ref) + 1e-10) : HUGE_VAL);
                }
            }
        }
        double errors[] = {absolute, relative};
        MPI_Allreduce(MPI_IN_PLACE, errors, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        if (!rank) {
            printf("Max absolute error: %.10e\nMax relative error: %.10e\n", errors[0], errors[1]);
            if (errors[1] > 1e-6)
                printf("Validation failed: relative error too large\n");
            printf("Validation: %s\n", errors[1] <= 1e-6 ? "PASSED" : "FAILED");
        }
        return errors[1] <= 1e-6;
    }
};

void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -n <num>     Matrix size (default: 512)\n");
    printf("  -v           Enable validation\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

int run(int argc, char** argv, int rank, int ranks) {
    size_t n = 512;
    bool validate = false;
    bool printResults = false;

    // Parse command line arguments
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            n = std::strtoull(argv[++i], nullptr, 10);
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            printResults = true;
        } else if (strcmp(argv[i], "-h") == 0) {
            if (!rank)
                printUsage(argv[0]);
            return 0;
        } else {
            if (!rank)
                printf("Unknown option: %s\n", argv[i]);
            if (!rank)
                printUsage(argv[0]);
            return 1;
        }
    }

    if (n > (INT_MAX - 1) / 256) {
        if (!rank)
            fprintf(stderr, "Matrix size out of range\n");
        return 1;
    }
    if (!rank) {
        printf("Cholesky Decomposition Benchmark\n");
        printf("Matrix size: %zu x %zu\n", n, n);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Generating positive definite matrix...\n");
    }
    if (!n) {
        if (!rank) {
            printf(
                "Computing Cholesky decomposition...\nComputation time: 0 ms\nPerformance: 0.000 GFLOPS\n");
            if (printResults)
                print_results(std::vector<double>{}, "CholeskyL");
            if (validate)
                printf("Validating result...\nMax absolute error: 0.0000000000e+00\nMax relative error: "
                       "0.0000000000e+00\nValidation: PASSED\n");
        }
        return 0;
    }
    MPI_Comm local;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local);
    int localRank, devices;
    MPI_Comm_rank(local, &localRank);
    MPI_Comm_free(&local);
    CHECK(cudaGetDeviceCount(&devices));
    if (!devices) {
        fprintf(stderr, "Rank %d has no CUDA device\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    CHECK(cudaSetDevice(localRank % devices));
    // Avoid launching a large OpenMP team for a few short rows.
    if (!std::getenv("OMP_NUM_THREADS")) {
        size_t localElements = n * n / ranks;
        omp_set_num_threads(std::min<size_t>(omp_get_max_threads(), 2 + localElements / 65536));
    }
    Matrix matrix(n, rank, ranks);
    matrix.generate();
    std::vector<double> original;
    if (validate && matrix.cols) {
        original.resize(n * matrix.cols);
        CHECK(cudaMemcpy(original.data(), matrix.a.data, original.size() * sizeof(double),
                         cudaMemcpyDeviceToHost));
    }
    if (!rank)
        printf("Computing Cholesky decomposition...\n");
    double elapsed = 0, duration = 0;
    if (!matrix.factor(elapsed)) {
        if (!rank)
            printf("Cholesky decomposition failed\n");
        return 1;
    }
    MPI_Reduce(&elapsed, &duration, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (!rank) {
        printf("Computation time: %ld ms\n", long(duration * 1000));
        printf("Performance: %.3f GFLOPS\n", double(n) * n * n / (3e9 * duration));
    }
    if (validate || printResults)
        return matrix.results(original, validate, printResults) ? 0 : 1;
    return 0;
}

int main(int argc, char** argv) {
    int provided, rank, ranks;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED)
        MPI_Abort(MPI_COMM_WORLD, 1);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    int result = run(argc, argv, rank, ranks);
    MPI_Finalize();
    return result;
}
