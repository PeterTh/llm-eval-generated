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

namespace {
int rankId, ranks;
constexpr double one = 1, zero = 0, minusOne = -1;

#define CHECK(call) do { \
    const int checkCode = (call); \
    if (checkCode != 0) { \
        fprintf(stderr, "Rank %d: %s failed with status %d at line %d\n", \
                rankId, #call, checkCode, __LINE__); \
        MPI_Abort(MPI_COMM_WORLD, 1); \
    } \
} while (0)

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

struct Pinned {
    double* data = nullptr;
    explicit Pinned(size_t count) {
        if (count) CHECK(cudaMallocHost(&data, count * sizeof(double)));
    }
    ~Pinned() { cudaFreeHost(data); }
    Pinned(const Pinned&) = delete;
    Pinned& operator=(const Pinned&) = delete;
};

// Each process stores complete, column-major block columns in cyclic order.
struct Layout {
    int n, block, cols;
    Layout(int size) : n(size), block(256) {
        while (block > 32 && n < 2LL * ranks * block) block /= 2;
        int full = n / block;
        cols = (full / ranks + (rankId < full % ranks)) * block;
        if (rankId == full % ranks) cols += n % block;
    }
    int global(int local) const {
        return (local / block * ranks + rankId) * block + local % block;
    }
    size_t elements() const { return size_t(n) * cols; }
};

#ifdef __GLIBC__
// glibc rand_r advances its 32-bit LCG three times per result. Exponentiate
// the affine map so independent OpenMP workers start at the exact stream offset.
unsigned seedAt(size_t offset) {
    unsigned seed = 42, mul = 1103515245u, add = 12345;
    for (size_t steps = 3 * offset; steps; steps >>= 1) {
        if (steps & 1) seed = mul * seed + add;
        add *= mul + 1;
        mul *= mul;
    }
    return seed;
}
#endif

void generate(const Layout& l, cublasHandle_t blas, double* a) {
    const int n = l.n;
    if (!l.cols) return;
    const int chunk = std::min(n, 2048);
    Pinned host(size_t(n) * chunk);
    Device<double> b(size_t(n) * chunk);
    Device<double> local(ranks > 1 ? size_t(l.cols) * chunk : 0);
#ifndef __GLIBC__
    std::vector<unsigned> seeds(n);
    unsigned seed = 42;
    for (int i = 0; i < n; ++i) {
        seeds[i] = seed;
        for (int j = 0; j < n; ++j) rand_r(&seed);
    }
#endif
    // Stream B by its inner dimension. Each rank forms only its part of B B^T.
    for (int k = 0; k < n; k += chunk) {
        int width = std::min(chunk, n - k);
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
#ifdef __GLIBC__
            unsigned state = seedAt(size_t(i) * n + k);
#else
            unsigned& state = seeds[i];
#endif
            for (int j = 0; j < width; ++j)
                host.data[size_t(i) * width + j] = rand_r(&state) / double(RAND_MAX) - 0.5;
        }
        CHECK(cudaMemcpy(b.data, host.data, size_t(n) * width * sizeof(double),
                         cudaMemcpyHostToDevice));
        const double* beta = k ? &one : &zero;
        if (ranks == 1) {
            CHECK(cublasDsyrk(blas, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T,
                              n, width, &one, b.data, width, beta, a, n));
        } else {
            for (int j = 0; j < l.cols; j += l.block) {
                int count = std::min(l.block, l.cols - j);
                CHECK(cudaMemcpyAsync(local.data + size_t(j) * width,
                    b.data + size_t(l.global(j)) * width, size_t(count) * width * sizeof(double),
                    cudaMemcpyDeviceToDevice));
            }
            CHECK(cublasDgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, l.cols, width,
                              &one, b.data, width, local.data, width, beta, a, n));
        }
    }
    std::fill_n(host.data, l.cols, double(n));
    CHECK(cudaMemcpy(b.data, host.data, l.cols * sizeof(double), cudaMemcpyHostToDevice));
    for (int j = 0; j < l.cols; j += l.block)
        CHECK(cublasDaxpy(blas, std::min(l.block, l.cols - j), &one, b.data, 1,
                          a + size_t(j) * n + l.global(j), n + 1));
}

// Copy just the active rows into a contiguous buffer for portable MPI.
void pack(const Layout& l, int k, int width, double* a, double* host) {
    size_t pitch = size_t(l.n - k) * sizeof(double);
    size_t col = size_t(k / l.block / ranks) * l.block;
    CHECK(cudaMemcpy2D(host, pitch, a + col * l.n + k, l.n * sizeof(double),
                       pitch, width, cudaMemcpyDeviceToHost));
}

// Apply a panel product to local blocks starting with global block "first".
// Only the lower block triangle is referenced by later panels.
void update(const Layout& l, cublasHandle_t blas, double* a, const double* panel,
            int ld, int k, int width, int first, const double* alpha, bool justFirst = false) {
    int start = ((first + ranks - 1 - rankId) / ranks) * l.block;
    for (int j = start; j < l.cols; j += l.block) {
        int g = l.global(j);
        int count = std::min(l.block, l.cols - j);
        const double* x = panel + (g - k);
        CHECK(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_T, l.n - g, count, width,
                          alpha, x, ld, x, ld, &one, a + size_t(j) * l.n + g, l.n));
        if (justFirst) break;
    }
}

int factor(const Layout& l, cublasHandle_t blas, cusolverDnHandle_t solver,
           double* a, double& seconds) {
    const int n = l.n, block = ranks == 1 ? n : l.block;
    int workSize = 0;
    if (l.cols)
        CHECK(cusolverDnDpotrf_bufferSize(solver, CUBLAS_FILL_MODE_LOWER,
                                          std::min(n, block), a, n, &workSize));
    Device<double> work(workSize);
    const int blocks = (n + block - 1) / block;
    const int owned = (blocks + ranks - 1 - rankId) / ranks;
    Device<int> info(owned);
    size_t capacity = ranks == 1 ? 0 : size_t(n) * block;
    Device<double> panel(capacity);
    Pinned host(capacity);
    std::vector<int> status(owned);

    // Load CUDA library kernels before timing. Use a small independent SPD
    // problem so initialization costs do not dominate short benchmarks.
    if (l.cols) {
        int m = std::min(n, 256);
        std::vector<double> identity(size_t(m) * m);
        for (int j = 0; j < m; ++j) identity[j * (m + 1)] = 1;
        Device<double> scratch(3 * identity.size());
        double* x = scratch.data;
        double* y = x + identity.size();
        CHECK(cudaMemcpy(x, identity.data(), identity.size() * sizeof(double), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(y, x, identity.size() * sizeof(double), cudaMemcpyDeviceToDevice));
        int warmSize;
        CHECK(cusolverDnDpotrf_bufferSize(solver, CUBLAS_FILL_MODE_LOWER, m, x, m, &warmSize));
        Device<double> warmWork(warmSize);
        CHECK(cusolverDnDpotrf(solver, CUBLAS_FILL_MODE_LOWER, m, x, m,
                               warmWork.data, warmSize, info.data));
        if (ranks > 1) {
            CHECK(cublasDtrsm(blas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T,
                              CUBLAS_DIAG_NON_UNIT, m, m, &one, x, m, y, m));
            CHECK(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_T, m, m, m, &one, y, m,
                              y, m, &zero, y + identity.size(), m));
        }
    }
    CHECK(cudaDeviceSynchronize());
    CHECK(MPI_Barrier(MPI_COMM_WORLD));
    double start = MPI_Wtime();
    for (int t = 0; t < blocks; ++t) {
        int k = t * block, width = std::min(block, n - k);
        int owner = t % ranks;
        if (rankId == owner) {
            double* diag = a + size_t(t / ranks) * block * n + k;
            CHECK(cusolverDnDpotrf(solver, CUBLAS_FILL_MODE_LOWER, width, diag,
                                   n, work.data, workSize, info.data + t / ranks));
            int below = n - k - width;
            if (below) {
                CHECK(cublasDtrsm(blas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER,
                                  CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, below, width,
                                  &one, diag, n, diag + width, n));
                pack(l, k, width, a, host.data);
            }
            // The previous iteration updated this diagonal block first.
            // Queue its remaining independent updates behind the panel solve,
            // overlapping them with the broadcast. The old panel stays live
            // until the next receive because consecutive owners differ.
            if (t)
                update(l, blas, a, panel.data, n - k + block, k - block,
                       block, t + 1, &minusOne);
            // The owner can consume its new panel in place during the broadcast.
            if (below) update(l, blas, a, diag, n, k, width, t + 1, &minusOne);
        }
        if (t + 1 == blocks) break;
        int count = (n - k) * width;
        CHECK(MPI_Bcast(host.data, count, MPI_DOUBLE, owner, MPI_COMM_WORLD));
        if (rankId != owner) {
            CHECK(cudaMemcpy(panel.data, host.data, count * sizeof(double), cudaMemcpyHostToDevice));
            bool nextOwner = rankId == (t + 1) % ranks;
            update(l, blas, a, panel.data, n - k, k, width, t + 1, &minusOne, nextOwner);
        }
    }
    if (owned) CHECK(cudaMemcpy(status.data(), info.data, owned * sizeof(int), cudaMemcpyDeviceToHost));
    double elapsed = MPI_Wtime() - start;
    int failure = INT_MAX;
    for (int t = rankId; t < blocks; t += ranks)
        if (status[t / ranks]) {
            failure = t * block + std::max(status[t / ranks], 1) - 1;
            break;
        }
    CHECK(MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD));
    CHECK(MPI_Allreduce(MPI_IN_PLACE, &failure, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD));
    return failure;
}

void results(const Layout& l, double* a) {
    std::vector<double> output(rankId == 0 ? size_t(l.n) * l.n : 0);
    Pinned buffer(size_t(l.n) * l.block);
    for (int k = 0; k < l.n; k += l.block) {
        int width = std::min(l.block, l.n - k);
        int owner = k / l.block % ranks;
        if (rankId == owner) {
            CHECK(cudaMemcpy(buffer.data, a + size_t(k / l.block / ranks) * l.block * l.n,
                             size_t(width) * l.n * sizeof(double), cudaMemcpyDeviceToHost));
            if (owner)
                CHECK(MPI_Send(buffer.data, width * l.n, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD));
        }
        if (!rankId) {
            if (owner)
                CHECK(MPI_Recv(buffer.data, width * l.n, MPI_DOUBLE, owner, 0,
                               MPI_COMM_WORLD, MPI_STATUS_IGNORE));
            #pragma omp parallel for schedule(static)
            for (int i = k; i < l.n; ++i)
                for (int j = 0; j < width && k + j <= i; ++j)
                    output[size_t(i) * l.n + k + j] = buffer.data[size_t(j) * l.n + i];
        }
    }
    if (!rankId) print_results(output, "CholeskyL");
}

bool validate(const Layout& l, cublasHandle_t blas, double* a, double* original) {
    Device<double> product(l.elements());
    if (l.cols) CHECK(cudaMemset(product.data, 0, l.elements() * sizeof(double)));
    size_t capacity = size_t(l.n) * l.block;
    Pinned host(capacity);
    Device<double> panel(capacity);
    for (int k = 0; k < l.n; k += l.block) {
        int width = std::min(l.block, l.n - k);
        int owner = k / l.block % ranks;
        int rows = l.n - k;
        if (rankId == owner) {
            pack(l, k, width, a, host.data);
            #pragma omp parallel for
            for (int j = 0; j < width; ++j)
                std::fill_n(host.data + size_t(j) * rows, j, 0.0);
        }
        CHECK(MPI_Bcast(host.data, rows * width, MPI_DOUBLE, owner, MPI_COMM_WORLD));
        CHECK(cudaMemcpy(panel.data, host.data, size_t(rows) * width * sizeof(double),
                         cudaMemcpyHostToDevice));
        update(l, blas, product.data, panel.data, rows, k, width, k / l.block, &one);
    }
    // Both matrices are symmetric, so the lower triangle gives both maxima.
    Pinned ref(capacity);
    double absolute = 0, relative = 0;
    for (int j = 0; j < l.cols; j += l.block) {
        int width = std::min(l.block, l.cols - j);
        size_t bytes = size_t(width) * l.n * sizeof(double);
        CHECK(cudaMemcpy(host.data, product.data + size_t(j) * l.n, bytes, cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(ref.data, original + size_t(j) * l.n, bytes, cudaMemcpyDeviceToHost));
        #pragma omp parallel for reduction(max:absolute,relative)
        for (int col = 0; col < width; ++col) {
            for (int i = l.global(j + col); i < l.n; ++i) {
                size_t index = size_t(col) * l.n + i;
                double error = std::abs(host.data[index] - ref.data[index]);
                if (!std::isfinite(error)) error = INFINITY;
                absolute = std::max(absolute, error);
                relative = std::max(relative, error / (std::abs(ref.data[index]) + 1e-10));
            }
        }
    }
    double errors[] = {absolute, relative};
    CHECK(MPI_Allreduce(MPI_IN_PLACE, errors, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD));
    bool ok = std::isfinite(errors[0]) && errors[1] <= 1e-6;
    if (!rankId) {
        printf("Max absolute error: %.10e\nMax relative error: %.10e\n", errors[0], errors[1]);
        if (!ok) printf("Validation failed: relative error too large\n");
        printf("Validation: %s\n", ok ? "PASSED" : "FAILED");
    }
    return ok;
}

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
    bool verify = false, report = false;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "-n") && i + 1 < argc) {
            char* end;
            long size = strtol(argv[++i], &end, 10);
            if (*end || size < 0 || size > INT_MAX / 256) {
                if (!rankId) fprintf(stderr, "Invalid matrix size: %s\n", argv[i]);
                return 1;
            }
            n = int(size);
        } else if (!strcmp(argv[i], "-v")) verify = true;
        else if (!strcmp(argv[i], "-r")) report = true;
        else if (!strcmp(argv[i], "-h")) {
            if (!rankId) printUsage(argv[0]);
            return 0;
        } else {
            if (!rankId) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            return 1;
        }
    }

    MPI_Comm node;
    int localRank, devices;
    CHECK(MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rankId, MPI_INFO_NULL, &node));
    CHECK(MPI_Comm_rank(node, &localRank));
    CHECK(MPI_Comm_free(&node));
    CHECK(cudaGetDeviceCount(&devices));
    if (!devices) {
        fprintf(stderr, "Rank %d requires a CUDA device\n", rankId);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    CHECK(cudaSetDevice(localRank % devices));
    if (!std::getenv("OMP_NUM_THREADS"))
        omp_set_num_threads(std::min({omp_get_max_threads(), 16, std::max(1, n / 128)}));
    cublasHandle_t blas;
    cusolverDnHandle_t solver;
    CHECK(cublasCreate(&blas));
    CHECK(cusolverDnCreate(&solver));
    if (!rankId) {
        printf("Cholesky Decomposition Benchmark\nMatrix size: %d x %d\n", n, n);
        printf("Validation: %s\n", verify ? "enabled" : "disabled");
        printf("Generating positive definite matrix...\n");
    }
    Layout l(n);
    Device<double> a(l.elements()), original(verify ? l.elements() : 0);
    generate(l, blas, a.data);
    if (verify && l.cols)
        CHECK(cudaMemcpy(original.data, a.data, l.elements() * sizeof(double), cudaMemcpyDeviceToDevice));

    if (!rankId) printf("Computing Cholesky decomposition...\n");
    double seconds = 0;
    int failure = n ? factor(l, blas, solver, a.data, seconds) : INT_MAX;
    bool success = failure == INT_MAX;
    if (!success) {
        if (!rankId) printf("Error: Matrix is not positive definite at diagonal element %d\n"
                            "Cholesky decomposition failed\n", failure);
    } else {
        if (!rankId) {
            printf("Computation time: %ld ms\n", long(seconds * 1000));
            printf("Performance: %.3f GFLOPS\n", seconds ? double(n) * n * n / (3e9 * seconds) : 0);
        }
        if (report) results(l, a.data);
        if (verify) {
            if (!rankId) printf("Validating result...\n");
            success = validate(l, blas, a.data, original.data);
        }
    }
    CHECK(cusolverDnDestroy(solver));
    CHECK(cublasDestroy(blas));
    return success ? 0 : 1;
}
} // namespace

int main(int argc, char** argv) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) MPI_Abort(MPI_COMM_WORLD, 1);
    CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rankId));
    CHECK(MPI_Comm_size(MPI_COMM_WORLD, &ranks));
    int status = run(argc, argv);
    MPI_Finalize();
    return status;
}
