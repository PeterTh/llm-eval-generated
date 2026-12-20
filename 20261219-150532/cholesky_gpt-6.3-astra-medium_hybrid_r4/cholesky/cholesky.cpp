#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include <mpi.h>
#include <omp.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cusolverDn.h>

#include "../common/results_output.hpp"

namespace {
int rank, ranks;
constexpr int maxBlock = 256;
constexpr double one = 1., minusOne = -1., zero = 0.;

[[noreturn]] void fail(const char* operation, int code) {
    fprintf(stderr, "Rank %d: %s failed (status %d)\n", rank, operation, code);
    MPI_Abort(MPI_COMM_WORLD, 1);
    std::abort();
}

#define CHECK(call) do { auto status = (call); if (status != 0) fail(#call, status); } while (0)

template<class T>
struct Device {
    T* data = nullptr;
    explicit Device(size_t count) {
        if (count) CHECK(cudaMalloc(&data, count * sizeof(T)));
    }
    ~Device() { cudaFree(data); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
};

// Block t belongs to rank t % ranks. Each local row is contiguous, so the
// column-major CUDA routines see the transpose and factor its upper triangle.
struct Layout {
    int n, block, rows;
    size_t elements;

    int threadCount() const {
        // Avoid launching a large team for a few short rows.
        return std::min(omp_get_max_threads(), int(1 + elements / 32768));
    }
    int before(int t) const {
        return std::min(rows, ((t + ranks - 1 - rank) / ranks) * block);
    }
    int global(int row) const {
        return (row / block * ranks + rank) * block + row % block;
    }
    explicit Layout(int size) : n(size) {
        block = maxBlock;
        while (block > 32 && (n - 1) / block + 1 < ranks) block /= 2;
        rows = n / block / ranks * block;
        if (rank < n / block % ranks) rows += block;
        if (rank == n / block % ranks) rows += n % block;
        elements = size_t(n) * rows;
    }
};

// Jump to the original rand_r state at a row boundary. glibc performs
// three LCG steps per sample. Unsigned arithmetic wraps modulo 2^32.
#ifdef __GLIBC__
unsigned rowSeed(size_t offset) {
    unsigned seed = 42;
    unsigned a = 1103515245u, b = 12345u;
    for (size_t steps = 3 * offset; steps; steps >>= 1) {
        if (steps & 1) seed = a * seed + b;
        b *= a + 1;
        a *= a;
    }
    return seed;
}
#endif

struct Benchmark : Layout {
    cublasHandle_t blas;
    cusolverDnHandle_t solver;
    Device<double> matrix, panel;
    double* host;
    cudaEvent_t copied;

    explicit Benchmark(int size) : Layout(size), matrix(elements),
        panel(ranks > 1 ? size_t(n) * block : 0), host(nullptr) {
        CHECK(cublasCreate(&blas));
        CHECK(cusolverDnCreate(&solver));
        CHECK(cudaEventCreateWithFlags(&copied, cudaEventDisableTiming));
        if (ranks > 1 && n)
            CHECK(cudaMallocHost(&host, size_t(n) * block * sizeof(double)));
    }
    ~Benchmark() {
        if (host) cudaFreeHost(host);
        cudaEventDestroy(copied);
        cusolverDnDestroy(solver);
        cublasDestroy(blas);
    }

    // Stage through pinned memory so MPI need not support device pointers.
    // Wait only for the transfer, allowing queued GPU work to overlap MPI.
    void stage(const double* src, int width, int height) {
        CHECK(cudaMemcpy2DAsync(host, width * sizeof(double), src, n * sizeof(double),
                                width * sizeof(double), height, cudaMemcpyDeviceToHost));
        CHECK(cudaEventRecord(copied));
    }
    const double* broadcast(const double* local, int root, int count) {
        if (ranks == 1) return local;
        CHECK(cudaEventSynchronize(copied));
        CHECK(MPI_Bcast(host, count, MPI_DOUBLE, root, MPI_COMM_WORLD));
        if (rank == root) return local;
        CHECK(cudaMemcpyAsync(panel.data, host, count * sizeof(double), cudaMemcpyHostToDevice));
        CHECK(cudaEventRecord(copied));
        return panel.data;
    }

    // Form the lower triangle of X X^T. For validation, X is already
    // triangular, so only the prefix through the current block contributes.
    void product(const double* x, double* out, bool triangular) {
        for (int j = 0, t = 0; j < n; j += block, ++t) {
            int root = t % ranks, first = before(t), h = std::min(block, n - j);
            int k = triangular ? j + h : n;
            const double* src = rank == root ? x + size_t(first) * n : nullptr;
            if (rank == root && ranks > 1) stage(src, k, h);
            const double* p = broadcast(src, root, k * h);
            if (rank == root) {
                CHECK(cublasDsyrk(blas, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T,
                    h, k, &one, p, n, &zero, out + size_t(first) * n + j, n));
                first += h;
            }
            if (first < rows)
                CHECK(cublasDgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, h, rows - first,
                    k, &one, p, rank == root ? n : k, x + size_t(first) * n, n,
                    &zero, out + size_t(first) * n + j, n));
        }
    }

    void generate() {
        Device<double> x(elements);
        if (rows) {
            auto random = std::make_unique_for_overwrite<double[]>(elements);
#ifndef __GLIBC__
            // Other libc implementations may have a different state transition.
            std::vector<unsigned> seeds(rows);
            unsigned state = 42;
            size_t offset = 0;
            for (int i = 0; i < rows; ++i) {
                for (; offset < size_t(global(i)) * n; ++offset) rand_r(&state);
                seeds[i] = state;
            }
#endif
            #pragma omp parallel for schedule(static) num_threads(threadCount())
            for (int i = 0; i < rows; ++i) {
#ifdef __GLIBC__
                unsigned seed = rowSeed(size_t(global(i)) * n);
#else
                unsigned seed = seeds[i];
#endif
                for (int j = 0; j < n; ++j)
                    random[size_t(i) * n + j] = rand_r(&seed) / double(RAND_MAX) - .5;
            }
            CHECK(cudaMemcpy(x.data, random.get(), elements * sizeof(double), cudaMemcpyHostToDevice));
            CHECK(cudaMemset(matrix.data, 0, elements * sizeof(double)));
        }
        product(x.data, matrix.data, false);
        if (rows) {
            std::vector<double> shift(block, double(n));
            CHECK(cudaMemcpy(x.data, shift.data(), std::min(block, rows) * sizeof(double),
                             cudaMemcpyHostToDevice));
            for (int i = 0; i < rows; i += block)
                CHECK(cublasDaxpy(blas, std::min(block, rows - i), &one, x.data, 1,
                    matrix.data + size_t(i) * n + global(i), n + 1));
        }
        CHECK(cudaDeviceSynchronize());
    }

    // Solve the current block column for a contiguous batch of local rows.
    void solve(int first, int end, int j, int h, const double* p, int ld) {
        if (first >= end) return;
        double* a = matrix.data + size_t(first) * n;
        if (j)
            CHECK(cublasDgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, h, end - first, j,
                &minusOne, p, ld, a, n, &one, a + j, n));
        CHECK(cublasDtrsm(blas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER,
            CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, h, end - first, &one, p + j, ld, a + j, n));
    }

    int factor(double& seconds) {
        int maxTile = ranks == 1 ? n : std::min(n, block);
        int lwork = 0;
        if (rows)
            CHECK(cusolverDnDpotrf_bufferSize(solver, CUBLAS_FILL_MODE_UPPER,
                maxTile, matrix.data, n, &lwork));
        Device<double> work(lwork);
        Device<int> info(1);
        int error = 0;
        CHECK(cudaDeviceSynchronize());
        CHECK(MPI_Barrier(MPI_COMM_WORLD));
        double start = MPI_Wtime();

        auto diagonal = [&](int j, int h, double* a) {
            if (j)
                CHECK(cublasDsyrk(blas, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T,
                    h, j, &minusOne, a, n, &one, a + j, n));
            CHECK(cusolverDnDpotrf(solver, CUBLAS_FILL_MODE_UPPER, h, a + j, n,
                                    work.data, lwork, info.data));
            CHECK(cudaMemcpy(&error, info.data, sizeof(int), cudaMemcpyDeviceToHost));
            if (error < 0) fail("potrf argument", error);
            if (error) error += j;
            if (ranks > 1 && j + h < n) stage(a, j + h, h);
        };

        if (rank == 0) diagonal(0, maxTile, matrix.data);
        for (int j = 0, t = 0; ranks > 1 && j < n; j += block, ++t) {
            int root = t % ranks, h = std::min(block, n - j);
            CHECK(MPI_Bcast(&error, 1, MPI_INT, root, MPI_COMM_WORLD));
            if (error || j + h == n) break;
            const double* local = rank == root ? matrix.data + size_t(before(t)) * n : nullptr;
            const double* p = broadcast(local, root, (j + h) * h);
            int ld = rank == root ? n : j + h;
            int first = before(t + 1);
            // Prioritize the next diagonal block. Its transfer and broadcast
            // can then proceed while the GPU solves the remaining rows.
            if (rank == (t + 1) % ranks) {
                int next = std::min(block, n - j - h);
                solve(first, first + next, j, h, p, ld);
                diagonal(j + h, next, matrix.data + size_t(first) * n);
                first += next;
            }
            solve(first, rows, j, h, p, ld);
        }
        CHECK(cudaDeviceSynchronize());
        double elapsed = MPI_Wtime() - start;
        CHECK(MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD));
        return error;
    }

    void print() {
        std::vector<double> result(rank == 0 ? size_t(n) * n : 0);
        std::vector<double> buffer(rank ? size_t(std::min(rows, block)) * n : 0);
        for (int j = 0, t = 0; j < n; j += block, ++t) {
            int root = t % ranks, count = std::min(block, n - j) * n;
            double* dest = rank ? buffer.data() : result.data() + size_t(j) * n;
            if (rank == root) {
                CHECK(cudaMemcpy(dest, matrix.data + size_t(before(t)) * n,
                                 count * sizeof(double), cudaMemcpyDeviceToHost));
                if (rank) CHECK(MPI_Send(dest, count, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD));
            } else if (!rank) {
                CHECK(MPI_Recv(dest, count, MPI_DOUBLE, root, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE));
            }
        }
        if (!rank) print_results(result, "CholeskyL");
    }

    bool validate(const double* original) {
        Device<double> reconstructed(elements);
        product(matrix.data, reconstructed.data, true);
        auto values = std::make_unique_for_overwrite<double[]>(elements);
        if (rows)
            CHECK(cudaMemcpy(values.get(), reconstructed.data, elements * sizeof(double),
                             cudaMemcpyDeviceToHost));
        double absolute = 0, relative = 0;
        // Both products are symmetric, so the lower triangle gives both maxima.
        #pragma omp parallel for reduction(max:absolute,relative) schedule(static,1) num_threads(threadCount())
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j <= global(i); ++j) {
                size_t index = size_t(i) * n + j;
                double diff = std::abs(values[index] - original[index]);
                if (!std::isfinite(diff)) diff = INFINITY;
                absolute = std::max(absolute, diff);
                relative = std::max(relative, diff / (std::abs(original[index]) + 1e-10));
            }
        }
        double errors[] = {absolute, relative};
        CHECK(MPI_Allreduce(MPI_IN_PLACE, errors, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD));
        bool ok = std::isfinite(errors[0]) && errors[1] <= 1e-6;
        if (!rank) {
            printf("Max absolute error: %.10e\nMax relative error: %.10e\n", errors[0], errors[1]);
            if (!ok) printf("Validation failed: relative error too large\n");
            printf("Validation: %s\n", ok ? "PASSED" : "FAILED");
        }
        return ok;
    }
};

void printUsage(const char* progName) {
    if (rank) return;
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -n <num>     Matrix size (default: 512)\n");
    printf("  -v           Enable validation\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

int run(int argc, char** argv) {
    int n = 512;
    bool validate = false, printResults = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            char* end;
            long size = strtol(argv[++i], &end, 10);
            if (*end || end == argv[i] || size < 0 || size > INT_MAX / maxBlock) {
                if (!rank) fprintf(stderr, "Invalid matrix size: %s\n", argv[i]);
                return 1;
            }
            n = int(size);
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            printResults = true;
        } else if (strcmp(argv[i], "-h") == 0) {
            printUsage(argv[0]);
            return 0;
        } else {
            if (!rank) printf("Unknown option: %s\n", argv[i]);
            printUsage(argv[0]);
            return 1;
        }
    }

    MPI_Comm node;
    CHECK(MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node));
    int localRank, devices;
    CHECK(MPI_Comm_rank(node, &localRank));
    CHECK(MPI_Comm_free(&node));
    CHECK(cudaGetDeviceCount(&devices));
    if (!devices) fail("CUDA device discovery", cudaErrorNoDevice);
    CHECK(cudaSetDevice(localRank % devices));

    if (!rank) {
        printf("Cholesky Decomposition Benchmark\nMatrix size: %d x %d\n", n, n);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Generating positive definite matrix...\n");
    }
    Benchmark benchmark(n);
    benchmark.generate();
    std::unique_ptr<double[]> original;
    if (validate && benchmark.rows) {
        original = std::make_unique_for_overwrite<double[]>(benchmark.elements);
        CHECK(cudaMemcpy(original.get(), benchmark.matrix.data, benchmark.elements * sizeof(double),
                         cudaMemcpyDeviceToHost));
    }
    if (!rank) printf("Computing Cholesky decomposition...\n");
    double seconds = 0;
    int error = n ? benchmark.factor(seconds) : 0;
    if (error) {
        if (!rank) printf("Error: Matrix is not positive definite at diagonal element %d\n"
                          "Cholesky decomposition failed\n", error - 1);
        return 1;
    }
    if (!rank) {
        printf("Computation time: %ld ms\n", long(seconds * 1000));
        printf("Performance: %.3f GFLOPS\n", seconds ? double(n) * n * n / (3e9 * seconds) : 0.);
    }
    if (printResults) benchmark.print();
    if (validate) {
        if (!rank) printf("Validating result...\n");
        if (!benchmark.validate(original.get())) return 1;
    }
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    CHECK(MPI_Comm_size(MPI_COMM_WORLD, &ranks));
    if (provided < MPI_THREAD_FUNNELED) fail("MPI thread support", provided);
    int status;
    try {
        status = run(argc, argv);
    } catch (const std::exception& e) {
        fail(e.what(), 1);
    }
    MPI_Finalize();
    return status;
}
