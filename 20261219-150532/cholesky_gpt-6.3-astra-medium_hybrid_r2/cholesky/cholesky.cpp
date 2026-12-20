#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <vector>

#include <mpi.h>
#include <omp.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cusolverDn.h>

#include "../common/results_output.hpp"

namespace {
int rank, ranks;

[[noreturn]] void fail(const char* operation, int status) {
    fprintf(stderr, "Rank %d: %s failed (status %d)\n", rank, operation, status);
    MPI_Abort(MPI_COMM_WORLD, 1);
    std::abort();
}

#define CHECK(call) do { const int status_ = (call); if (status_) fail(#call, status_); } while (0)

template<class T>
struct Device {
    T* data = nullptr;
    explicit Device(size_t count) {
        if (count) CHECK(cudaMalloc(&data, count * sizeof(T)));
    }
    ~Device() { if (data) cudaFree(data); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
};

constexpr double one = 1, zero = 0, minusOne = -1;

// Jump to an independent row of the original seed-42 rand_r sequence.
// glibc advances its 32-bit affine generator three times per result.
#ifdef __GLIBC__
unsigned rowSeed(size_t offset) {
    unsigned seed = 42, a = 1103515245u, b = 12345u;
    for (size_t steps = 3 * offset; steps; steps >>= 1) {
        if (steps & 1) seed = a * seed + b;
        b *= a + 1;
        a *= a;
    }
    return seed;
}
#endif

int blockWidth(int n) {
    int width = n < 4096 ? 256 : 512;
    // Keep enough independent panels for the available GPUs on small inputs.
    while (width > 64 && 1 + (n - 1) / width < ranks) width /= 2;
    return std::min(n, width);
}

// Column-major storage. Global block t lives on rank t % ranks at
// local block t / ranks. Each rank stores all rows of its own columns.
struct Matrix {
    const int n, block, blocks, cols;
    const size_t elements;
    Device<double> a, incoming;
    double* stage = nullptr;
    cublasHandle_t blas;
    cusolverDnHandle_t solver;

    int localPrefix(int end) const {
        const int full = end / block;
        return (full / ranks) * block +
               (rank < full % ranks ? block : rank == full % ranks ? end % block : 0);
    }
    int width(int j) const { return std::min(n - j, block); }
    double* column(int j) const { return a.data + size_t(localPrefix(j)) * n; }

    explicit Matrix(int size)
        : n(size), block(blockWidth(n)),
          blocks(1 + (n - 1) / block), cols(localPrefix(n)),
          elements(size_t(n) * cols), a(elements),
          incoming(ranks > 1 ? size_t(n) * block : 0) {
        CHECK(cudaMallocHost(&stage, size_t(n) * block * sizeof(double)));
        CHECK(cublasCreate(&blas));
        CHECK(cusolverDnCreate(&solver));
    }
    ~Matrix() {
        cusolverDnDestroy(solver);
        cublasDestroy(blas);
        cudaFreeHost(stage);
    }

    // B is row-major, so each local row is a contiguous column of B^T.
    void generate() {
        Device<double> rows(elements);
#ifndef __GLIBC__
        unsigned seed = 42;
        std::vector<unsigned> seeds(n);
        for (int i = 0; i < n; ++i) {
            seeds[i] = seed;
            for (int k = 0; k < n; ++k) rand_r(&seed);
        }
#endif
        for (int t = rank; t < blocks; t += ranks) {
            const int j = t * block, w = width(j);
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < w; ++i) {
#ifdef __GLIBC__
                unsigned state = rowSeed(size_t(j + i) * n);
#else
                unsigned state = seeds[j + i];
#endif
                for (int k = 0; k < n; ++k)
                    stage[size_t(i) * n + k] = rand_r(&state) / double(RAND_MAX) - 0.5;
            }
            CHECK(cudaMemcpy(rows.data + size_t(localPrefix(j)) * n, stage,
                             size_t(w) * n * sizeof(double), cudaMemcpyHostToDevice));
        }

        if (ranks == 1) {
            CHECK(cublasDsyrk(blas, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, n, n,
                              &one, rows.data, n, &zero, a.data, n));
        } else {
            generateDistributed(rows.data);
        }

        // Add n I with a strided vector operation on each diagonal block.
        if (!elements) return;
        std::fill_n(stage, block, double(n));
        CHECK(cudaMemcpy(rows.data, stage, block * sizeof(double), cudaMemcpyHostToDevice));
        for (int t = rank; t < blocks; t += ranks) {
            const int j = t * block;
            CHECK(cublasDaxpy(blas, width(j), &one, rows.data, 1, column(j) + j, n + 1));
        }
    }

    void generateDistributed(double* rows) {
        // Form only block rows on or below the diagonal of B B^T.
        for (int t = 0; t < blocks; ++t) {
            const int j = t * block, w = width(j), owner = t % ranks;
            const int count = localPrefix(j + w);
            double* panel = incoming.data;
            if (rank == owner) {
                panel = rows + size_t(count - w) * n;
                CHECK(cudaMemcpy(stage, panel, size_t(w) * n * sizeof(double), cudaMemcpyDeviceToHost));
            }
            MPI_Bcast(stage, w * n, MPI_DOUBLE, owner, MPI_COMM_WORLD);
            if (!count) continue;
            if (rank != owner)
                CHECK(cudaMemcpy(panel, stage, size_t(w) * n * sizeof(double), cudaMemcpyHostToDevice));
            CHECK(cublasDgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, w, count, n, &one,
                              panel, n, rows, n, &zero, a.data + j, n));
        }
    }

    // Rank-w update of local trailing blocks. Rectangles include the
    // unused upper half of each diagonal tile to keep GEMMs large.
    void update(int first, const double* panel, int ld, int j, int w,
                double* target, const double* alpha, const double* beta) {
        for (int t = first; t < blocks; t += ranks) {
            const int i = t * block;
            CHECK(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_T, n - i, width(i), w,
                              alpha, panel + (i - j), ld, panel + (i - j), ld, beta,
                              target + size_t(localPrefix(i)) * n + i, n));
        }
    }

    int factor() {
        const int tile = ranks == 1 ? n : block;
        int workspace;
        CHECK(cusolverDnDpotrf_bufferSize(solver, CUBLAS_FILL_MODE_LOWER, tile,
                                         a.data, n, &workspace));
        Device<double> work(workspace);
        Device<int> info(blocks);
        // Load CUDA solver and triangular-solve kernels before timing.
        // Use a private identity tile so the input remains untouched.
        if (cols) {
            const int w = std::min(tile, 256);
            Device<double> scratch(2 * w * w);
            std::fill_n(stage, w, 1.);
            CHECK(cudaMemset(scratch.data, 0, 2 * w * w * sizeof(double)));
            CHECK(cudaMemcpy(scratch.data + w * w, stage, w * sizeof(double), cudaMemcpyHostToDevice));
            CHECK(cublasDaxpy(blas, w, &one, scratch.data + w * w, 1, scratch.data, w + 1));
            CHECK(cusolverDnDpotrf(solver, CUBLAS_FILL_MODE_LOWER, w, scratch.data, w,
                                   work.data, workspace, info.data));
            CHECK(cublasDtrsm(blas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER,
                              CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, w, w, &one,
                              scratch.data, w, scratch.data + w * w, w));
        }
        CHECK(cudaMemset(info.data, 0, blocks * sizeof(int)));
        CHECK(cudaDeviceSynchronize());

        MPI_Barrier(MPI_COMM_WORLD);
        const double start = MPI_Wtime();
        for (int t = 0; t < blocks; ++t) {
            const int j = t * block, w = ranks == 1 ? n : width(j);
            const int owner = t % ranks, height = n - j, below = height - w;
            double* panel = incoming.data;
            if (rank == owner) {
                panel = column(j) + j;
                CHECK(cusolverDnDpotrf(solver, CUBLAS_FILL_MODE_LOWER, w, panel, n,
                                       work.data, workspace, info.data + t));
                if (height > w)
                    CHECK(cublasDtrsm(blas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER,
                                      CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, height - w, w,
                                      &one, panel, n, panel + w, n));
                if (!below) break;
                // Only the subdiagonal rows are needed by other ranks.
                panel += w;
                CHECK(cudaMemcpy2D(stage, below * sizeof(double), panel, n * sizeof(double),
                                   below * sizeof(double), w, cudaMemcpyDeviceToHost));

                // The next owner updated its leading block first. Finish
                // its previous update while MPI distributes this panel.
                if (t > 0)
                    update(t + ranks, incoming.data, height, j, block,
                           a.data, &minusOne, &one);
            }
            if (!below) break;
            MPI_Bcast(stage, below * w, MPI_DOUBLE, owner, MPI_COMM_WORLD);
            if (rank != owner)
                CHECK(cudaMemcpy(panel, stage, size_t(below) * w * sizeof(double), cudaMemcpyHostToDevice));
            const int first = t + 1 + (rank - (t + 1) % ranks + ranks) % ranks;
            if (first == t + 1) {
                // Look ahead one panel. Keep incoming intact until the
                // deferred updates above have consumed it on this stream.
                const int i = j + w;
                CHECK(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_T, n - i, width(i), w,
                                  &minusOne, panel, below, panel, below,
                                  &one, column(i) + i, n));
            } else {
                update(first, panel, rank == owner ? n : below, j + w, w, a.data, &minusOne, &one);
            }
        }
        CHECK(cudaDeviceSynchronize());
        double elapsed = MPI_Wtime() - start, seconds;
        MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        std::vector<int> status(blocks);
        CHECK(cudaMemcpy(status.data(), info.data, blocks * sizeof(int), cudaMemcpyDeviceToHost));
        int bad = n;
        for (int t = rank; t < blocks; t += ranks)
            if (status[t]) bad = std::min(bad, t * block + status[t] - 1);
        MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        if (!rank) {
            if (bad != n) {
                printf("Error: Matrix is not positive definite at diagonal element %d\n", bad);
                printf("Cholesky decomposition failed\n");
            } else {
                printf("Computation time: %.3f ms\n", seconds * 1000);
                printf("Performance: %.3f GFLOPS\n", double(n) * n * n / (3e9 * seconds));
            }
        }
        return bad == n ? 0 : 1;
    }

    void results() {
        std::vector<double> result(rank == 0 ? size_t(n) * n : 0);
        for (int t = 0; t < blocks; ++t) {
            const int j = t * block, w = width(j), owner = t % ranks;
            if (rank == owner) {
                CHECK(cudaMemcpy(stage, column(j), size_t(n) * w * sizeof(double), cudaMemcpyDeviceToHost));
                if (rank) MPI_Send(stage, n * w, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD);
            }
            if (!rank) {
                if (owner) MPI_Recv(stage, n * w, MPI_DOUBLE, owner, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                #pragma omp parallel for schedule(static)
                for (int i = j; i < n; ++i)
                    for (int k = 0; k < w && j + k <= i; ++k)
                        result[size_t(i) * n + j + k] = stage[size_t(k) * n + i];
            }
        }
        if (!rank) print_results(result, "CholeskyL");
    }

    bool validate(const std::vector<double>& original) {
        Device<double> reconstructed(elements);
        Device<double> localPanel(ranks == 1 ? size_t(n) * block : 0);
        double* panel = ranks == 1 ? localPanel.data : incoming.data;
        // Accumulate L L^T by broadcasting successive block columns of L.
        for (int t = 0; t < blocks; ++t) {
            const int j = t * block, w = width(j), height = n - j, owner = t % ranks;
            if (rank == owner) {
                CHECK(cudaMemcpy2D(stage, height * sizeof(double), column(j) + j, n * sizeof(double),
                                   height * sizeof(double), w, cudaMemcpyDeviceToHost));
                for (int k = 0; k < w; ++k) std::fill_n(stage + size_t(k) * height, k, 0.);
            }
            MPI_Bcast(stage, height * w, MPI_DOUBLE, owner, MPI_COMM_WORLD);
            CHECK(cudaMemcpy(panel, stage, size_t(height) * w * sizeof(double), cudaMemcpyHostToDevice));
            update(t + (rank - owner + ranks) % ranks, panel, height, j, w,
                   reconstructed.data, &one, t ? &one : &zero);
        }

        double absolute = 0, relative = 0;
        for (int t = rank; t < blocks; t += ranks) {
            const int j = t * block, w = width(j);
            const size_t offset = size_t(localPrefix(j)) * n;
            CHECK(cudaMemcpy(stage, reconstructed.data + offset, size_t(n) * w * sizeof(double),
                             cudaMemcpyDeviceToHost));
            // Both products are symmetric, so the lower triangle suffices.
            #pragma omp parallel for reduction(max:absolute,relative)
            for (int k = 0; k < w; ++k) {
                for (int i = j + k; i < n; ++i) {
                    const size_t index = size_t(k) * n + i;
                    const double ref = original[offset + index];
                    const double error = std::abs(stage[index] - ref);
                    absolute = std::max(absolute, std::isfinite(error) ? error : HUGE_VAL);
                    relative = std::max(relative, std::isfinite(error) ?
                                        error / (std::abs(ref) + 1e-10) : HUGE_VAL);
                }
            }
        }
        double errors[] = {absolute, relative};
        MPI_Allreduce(MPI_IN_PLACE, errors, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        const bool valid = errors[1] <= 1e-6;
        if (!rank) {
            printf("Max absolute error: %.10e\n", errors[0]);
            printf("Max relative error: %.10e\n", errors[1]);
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

int run(int argc, char** argv) {
    int n = 512;
    bool validate = false, printResults = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            char* end;
            const long size = std::strtol(argv[++i], &end, 10);
            if (end == argv[i] || *end || size < 0 || size > INT_MAX / 512) {
                if (!rank) fprintf(stderr, "Invalid matrix size: %s\n", argv[i]);
                return 1;
            }
            n = int(size);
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
    int localRank, localSize, devices;
    MPI_Comm_rank(node, &localRank);
    MPI_Comm_size(node, &localSize);
    MPI_Comm_free(&node);
    CHECK(cudaGetDeviceCount(&devices));
    if (!devices) fail("No CUDA device available", 1);
    CHECK(cudaSetDevice(localRank % devices));
    if (!std::getenv("OMP_NUM_THREADS"))
        omp_set_num_threads(std::min(16, std::max(1, omp_get_max_threads() / localSize)));

    if (!rank) {
        printf("Cholesky Decomposition Benchmark\n");
        printf("Matrix size: %d x %d\n", n, n);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Generating positive definite matrix...\n");
    }
    if (n == 0) {
        if (!rank) {
            printf("Computing Cholesky decomposition...\n");
            printf("Computation time: 0.000 ms\nPerformance: 0.000 GFLOPS\n");
            if (printResults) print_results(std::vector<double>{}, "CholeskyL");
            if (validate) {
                printf("Validating result...\nMax absolute error: %.10e\n", 0.);
                printf("Max relative error: %.10e\nValidation: PASSED\n", 0.);
            }
        }
        return 0;
    }
    Matrix matrix(n);
    matrix.generate();
    std::vector<double> original;
    if (validate && matrix.elements) {
        original.resize(matrix.elements);
        CHECK(cudaMemcpy(original.data(), matrix.a.data, matrix.elements * sizeof(double),
                         cudaMemcpyDeviceToHost));
    }
    CHECK(cudaDeviceSynchronize());
    if (!rank) printf("Computing Cholesky decomposition...\n");
    if (matrix.factor()) return 1;
    if (printResults) matrix.results();
    if (validate) {
        if (!rank) printf("Validating result...\n");
        if (!matrix.validate(original)) return 1;
    }
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    if (provided < MPI_THREAD_FUNNELED) fail("MPI thread support", provided);
    int result = 1;
    try {
        result = run(argc, argv);
    } catch (const std::exception& e) {
        fail(e.what(), 1);
    }
    MPI_Finalize();
    return result;
}
