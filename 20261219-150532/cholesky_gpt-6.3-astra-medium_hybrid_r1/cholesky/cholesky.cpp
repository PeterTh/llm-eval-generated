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
#include <cusolverDn.h>

#include "../common/results_output.hpp"

#define CHECK(call) do { auto checkStatus = (call); if (checkStatus != 0) { \
    fprintf(stderr, "%s failed (status %d) at line %d\n", #call, int(checkStatus), __LINE__); \
    MPI_Abort(MPI_COMM_WORLD, 1); } } while (0)

template<class T> struct Device {
    T* data = nullptr;
    explicit Device(size_t count) {
        if (count) CHECK(cudaMalloc(&data, count * sizeof(T)));
    }
    ~Device() { if (data) cudaFree(data); }
    Device(const Device&) = delete;
};

// glibc rand_r advances this 32-bit LCG three times per result. Exponentiate
// the affine map so each thread can start at its exact position in the stream.
unsigned seedAt(size_t offset) {
    unsigned seed = 42, a = 1103515245u, b = 12345u;
    for (size_t steps = 3 * offset; steps; steps >>= 1) {
        if (steps & 1) seed = a * seed + b;
        b *= a + 1;
        a *= a;
    }
    return seed;
}

struct Matrix {
    int n, rank, ranks, block, cols;
    cublasHandle_t blas;
    cusolverDnHandle_t solver;
    const double one = 1, zero = 0, minus = -1;

    // Consecutive groups of 'block' columns go to successive ranks. Each
    // rank stores its groups contiguously, in column-major order on the GPU.
    int width(int j) const { return std::min(block, n - j); }
    int owner(int j) const { return (j / block) % ranks; }
    size_t index(int j) const { return size_t(j / block / ranks) * block * n; }
    int globalColumn(int c) const {
        return (c / block * ranks + rank) * block + c % block;
    }
    int first(int j) const {
        return j + ((rank - owner(j) + ranks) % ranks) * block;
    }

    Matrix(int size, int id, int count) : n(size), rank(id), ranks(count) {
        block = n >= 32768 ? 512 : (n >= 4096 ? 256 : 128);
        while (block > 32 && n < ranks * block) block /= 2;
        cols = 0;
        for (int j = rank * block; j < n; j += ranks * block) cols += width(j);
        CHECK(cublasCreate(&blas));
        CHECK(cusolverDnCreate(&solver));
    }
    ~Matrix() {
        cusolverDnDestroy(solver);
        cublasDestroy(blas);
    }

    void generate(double* A) {
        // Columns of B^T correspond to rows of the original random matrix.
        const size_t count = size_t(n) * cols;
        std::vector<double> host(count);
        // Other libc implementations may use a different rand_r recurrence.
        unsigned probe = 42;
        rand_r(&probe);
        std::vector<unsigned> seeds;
        if (probe != seedAt(1)) {
            seeds.resize(n);
            unsigned seed = 42;
            for (int i = 0; i < n; ++i) {
                seeds[i] = seed;
                for (int k = 0; k < n; ++k) rand_r(&seed);
            }
        }
        #pragma omp parallel for schedule(static)
        for (int c = 0; c < cols; ++c) {
            int row = globalColumn(c);
            unsigned seed = seeds.empty() ? seedAt(size_t(row) * n) : seeds[row];
            for (int k = 0; k < n; ++k)
                host[size_t(c) * n + k] = rand_r(&seed) / double(RAND_MAX) - 0.5;
        }
        Device<double> B(count), panel(size_t(n) * block);
        if (count) CHECK(cudaMemcpy(B.data, host.data(), count * sizeof(double), cudaMemcpyHostToDevice));
        if (ranks == 1) {
            CHECK(cublasDsyrk(blas, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T,
                              n, n, &one, B.data, n, &zero, A, n));
        } else {
            // Form only block rows on or below the diagonal.
            std::vector<double> receive(size_t(n) * block);
            int active = 0;
            for (int j = 0; j < n; j += block) {
                int w = width(j);
                bool local = owner(j) == rank;
                if (local) active += w;
                double* src = local ? host.data() + index(j) : receive.data();
                MPI_Bcast(src, n * w, MPI_DOUBLE, owner(j), MPI_COMM_WORLD);
                if (!active) continue;
                if (!local) CHECK(cudaMemcpy(panel.data, src, size_t(n) * w * sizeof(double),
                                              cudaMemcpyHostToDevice));
                CHECK(cublasDgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, w, active, n, &one,
                                  local ? B.data + index(j) : panel.data, n,
                                  B.data, n, &zero, A + j, n));
            }
        }
        std::vector<double> shift(block, double(n));
        CHECK(cudaMemcpy(panel.data, shift.data(), block * sizeof(double), cudaMemcpyHostToDevice));
        for (int j = rank * block; j < n; j += ranks * block)
            CHECK(cublasDaxpy(blas, width(j), &one, panel.data, 1, A + index(j) + j, n + 1));
        CHECK(cudaDeviceSynchronize());
    }

    // Factor the diagonal tile, solve the rest of the panel and stage its
    // trailing rows for MPI. The event excludes unrelated trailing updates.
    int factor(double* A) {
        int tile = ranks == 1 ? n : std::min(n, block);
        int lwork = 0;
        CHECK(cusolverDnDpotrf_bufferSize(solver, CUBLAS_FILL_MODE_LOWER, tile, A, n, &lwork));
        Device<double> work(lwork);
        int steps = (n - 1) / tile + 1;
        Device<int> info(steps);
        CHECK(cudaMemset(info.data, 0, steps * sizeof(int)));
        size_t capacity = ranks == 1 ? 0 : size_t(n) * block;
        Device<double> incoming(capacity);
        double* staging = nullptr;
        if (capacity) CHECK(cudaMallocHost(&staging, 2 * capacity * sizeof(double)));
        cudaEvent_t ready, consumed[2];
        CHECK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
        for (auto& e : consumed) CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));

        auto prepare = [&](int j) {
            int w = std::min(tile, n - j), rows = n - j - w;
            double* diag = A + index(j) + j;
            CHECK(cusolverDnDpotrf(solver, CUBLAS_FILL_MODE_LOWER, w, diag, n,
                                    work.data, lwork, info.data + j / tile));
            if (!rows) return;
            CHECK(cublasDtrsm(blas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER,
                               CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, rows, w, &one,
                               diag, n, diag + w, n));
            CHECK(cudaMemcpy2DAsync(staging + (j / tile % 2) * capacity, rows * sizeof(double),
                                    diag + w, n * sizeof(double), rows * sizeof(double),
                                    w, cudaMemcpyDeviceToHost));
            CHECK(cudaEventRecord(ready));
        };

        // Load CUDA library kernels on all ranks before timing. Otherwise
        // lazy initialization occurs serially as panel ownership rotates.
        if (cols) {
            int w = std::min(tile, 512);
            std::vector<double> identity(size_t(w) * w, 0.0);
            for (int i = 0; i < w; ++i) identity[i * (w + 1)] = 1;
            Device<double> warm(2 * identity.size());
            CHECK(cudaMemcpy(warm.data, identity.data(), identity.size() * sizeof(double),
                             cudaMemcpyHostToDevice));
            CHECK(cudaMemset(warm.data + identity.size(), 0, identity.size() * sizeof(double)));
            int size = 0;
            CHECK(cusolverDnDpotrf_bufferSize(solver, CUBLAS_FILL_MODE_LOWER, w, warm.data, w, &size));
            Device<double> temp(size);
            CHECK(cusolverDnDpotrf(solver, CUBLAS_FILL_MODE_LOWER, w, warm.data, w,
                                    temp.data, size, info.data));
            CHECK(cublasDtrsm(blas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER,
                               CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, w, w, &one,
                               warm.data, w, warm.data + identity.size(), w));
            CHECK(cudaMemset(info.data, 0, sizeof(int)));
            CHECK(cudaDeviceSynchronize());
        }
        MPI_Barrier(MPI_COMM_WORLD);
        double start = MPI_Wtime();
        if (rank == 0) prepare(0);
        for (int j = 0; j + tile < n; j += tile) {
            int next = j + tile, rows = n - next, slot = j / tile % 2;
            double* buffer = staging + slot * capacity;
            bool local = rank == owner(j);
            CHECK(cudaEventSynchronize(local ? ready : consumed[slot]));
            MPI_Bcast(buffer, rows * tile, MPI_DOUBLE, owner(j), MPI_COMM_WORLD);
            if (first(next) >= n) continue;
            if (!local) {
                CHECK(cudaMemcpyAsync(incoming.data, buffer, size_t(rows) * tile * sizeof(double),
                                      cudaMemcpyHostToDevice));
                CHECK(cudaEventRecord(consumed[slot]));
            }
            const double* panel = local ? A + index(j) + next : incoming.data;
            int ld = local ? n : rows;
            for (int c = first(next); c < n; c += ranks * block) {
                const double* p = panel + (c - next);
                CHECK(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_T, n - c, width(c),
                                  tile, &minus, p, ld, p, ld, &one, A + index(c) + c, n));
                // One-step lookahead overlaps the next broadcast with GEMMs.
                if (c == next) prepare(c);
            }
        }
        CHECK(cudaDeviceSynchronize());
        double elapsed = MPI_Wtime() - start, seconds = 0;
        MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        std::vector<int> status(steps);
        CHECK(cudaMemcpy(status.data(), info.data, steps * sizeof(int), cudaMemcpyDeviceToHost));
        int failure = INT_MAX;
        for (int i = 0; i < steps; ++i)
            if (status[i]) { failure = i * tile + status[i] - 1; break; }
        MPI_Allreduce(MPI_IN_PLACE, &failure, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        if (rank == 0 && failure == INT_MAX) {
            printf("Computation time: %.3f ms\n", seconds * 1000);
            printf("Performance: %.3f GFLOPS\n", double(n) * n * n / (3e9 * seconds));
        }
        if (staging) CHECK(cudaFreeHost(staging));
        CHECK(cudaEventDestroy(ready));
        for (auto e : consumed) CHECK(cudaEventDestroy(e));
        return failure;
    }

    bool run(bool validate, bool results) {
        size_t count = size_t(n) * cols;
        Device<double> A(count);
        if (!rank) printf("Generating positive definite matrix...\n");
        generate(A.data);
        std::vector<double> original(validate ? count : 0);
        if (validate && count)
            CHECK(cudaMemcpy(original.data(), A.data, count * sizeof(double), cudaMemcpyDeviceToHost));
        if (!rank) printf("Computing Cholesky decomposition...\n");
        int failure = factor(A.data);
        if (failure != INT_MAX) {
            if (!rank) printf("Error: Matrix is not positive definite at diagonal element %d\n"
                              "Cholesky decomposition failed\n", failure);
            return false;
        }
        if (!validate && !results) return true;

        std::vector<double> L(count), scratch(size_t(n) * block);
        if (count) CHECK(cudaMemcpy(L.data(), A.data, count * sizeof(double), cudaMemcpyDeviceToHost));
        #pragma omp parallel for
        for (int c = 0; c < cols; ++c) {
            int global = globalColumn(c);
            std::fill_n(L.data() + size_t(c) * n, global, 0.0);
        }
        if (results) {
            std::vector<double> output(rank == 0 ? size_t(n) * n : 0);
            for (int j = 0; j < n; j += block) {
                int w = width(j);
                if (rank == 0) {
                    if (owner(j)) MPI_Recv(scratch.data(), n * w, MPI_DOUBLE, owner(j), 0,
                                            MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                    auto src = owner(j) ? scratch.data() : L.data() + index(j);
                    #pragma omp parallel for
                    for (int i = j; i < n; ++i)
                        for (int k = 0; k < w; ++k)
                            output[size_t(i) * n + j + k] = src[size_t(k) * n + i];
                } else if (rank == owner(j)) {
                    MPI_Send(L.data() + index(j), n * w, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD);
                }
            }
            if (!rank) print_results(output, "CholeskyL");
        }
        if (!validate) return true;
        if (!rank) printf("Validating result...\n");
        // Sum the outer products of L's block columns. Symmetry makes the
        // lower triangle sufficient for both global error maxima.
        Device<double> panel(size_t(n) * block);
        if (count) CHECK(cudaMemset(A.data, 0, count * sizeof(double)));
        for (int j = 0; j < n; j += block) {
            double* src = owner(j) == rank ? L.data() + index(j) : scratch.data();
            MPI_Bcast(src, n * width(j), MPI_DOUBLE, owner(j), MPI_COMM_WORLD);
            CHECK(cudaMemcpy(panel.data, src, size_t(n) * width(j) * sizeof(double),
                             cudaMemcpyHostToDevice));
            for (int c = first(j); c < n; c += ranks * block)
                CHECK(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_T, n - c, width(c), width(j),
                                  &one, panel.data + c, n, panel.data + c, n,
                                  &one, A.data + index(c) + c, n));
        }
        if (count) CHECK(cudaMemcpy(L.data(), A.data, count * sizeof(double), cudaMemcpyDeviceToHost));
        double absolute = 0, relative = 0;
        #pragma omp parallel for reduction(max:absolute,relative)
        for (int c = 0; c < cols; ++c) {
            int global = globalColumn(c);
            for (int i = global; i < n; ++i) {
                size_t k = size_t(c) * n + i;
                double err = std::abs(L[k] - original[k]);
                if (!std::isfinite(err)) err = INFINITY;
                absolute = std::max(absolute, err);
                relative = std::max(relative, err / (std::abs(original[k]) + 1e-10));
            }
        }
        double errors[] = {absolute, relative};
        MPI_Allreduce(MPI_IN_PLACE, errors, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        bool valid = errors[1] <= 1e-6;
        if (!rank) {
            printf("Max absolute error: %.10e\nMax relative error: %.10e\n", errors[0], errors[1]);
            if (!valid) printf("Validation failed: relative error too large\n");
            printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
        }
        return valid;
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

int benchmark(int argc, char** argv) {
    int rank, ranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    int n = 512;
    bool validate = false, results = false;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "-n") && i + 1 < argc) {
            char* end;
            long size = strtol(argv[++i], &end, 10);
            if (*end || size <= 0 || size > INT_MAX / 512) {
                if (!rank) printf("Invalid matrix size: %s\n", argv[i]);
                return 1;
            }
            n = int(size);
        } else if (!strcmp(argv[i], "-v")) validate = true;
        else if (!strcmp(argv[i], "-r")) results = true;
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
    int local, devices;
    MPI_Comm_rank(node, &local);
    MPI_Comm_free(&node);
    CHECK(cudaGetDeviceCount(&devices));
    if (!devices) {
        fprintf(stderr, "No CUDA device available on rank %d\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    CHECK(cudaSetDevice(local % devices));
    if (!getenv("OMP_NUM_THREADS")) omp_set_num_threads(std::min(16, omp_get_max_threads()));
    if (!rank) {
        printf("Cholesky Decomposition Benchmark\nMatrix size: %d x %d\n", n, n);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }
    return Matrix(n, rank, ranks).run(validate, results) ? 0 : 1;
}

int main(int argc, char** argv) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) MPI_Abort(MPI_COMM_WORLD, 1);
    int result = benchmark(argc, argv);
    MPI_Finalize();
    return result;
}
