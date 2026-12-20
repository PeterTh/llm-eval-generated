#include <mpi.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../common/results_output.hpp"

// Generate pseudo-random values for matrix initialization
constexpr double getPseudoRndValue(const size_t N, const size_t i, const size_t j) noexcept {
    return (((i + 1) * (i + j + 1) * 1299709) % (N * N)) / static_cast<double>(N * N);
}

void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -n <num>     Matrix size N (computes NxN * NxN) (default: 512)\n");
    printf("  -v           Enable validation\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

// Each rank owns one rectangle of C. Both input panels can be generated
// directly from global indices without distributing matrices from rank zero.
struct Tile {
    size_t row, col, rows, cols;
};

Tile tileFor(int rank, const int dims[2], size_t n) {
    const int r = rank / dims[1], c = rank % dims[1];
    const size_t row = n * r / dims[0], col = n * c / dims[1];
    return {row, col, n * (r + 1) / dims[0] - row, n * (c + 1) / dims[1] - col};
}

constexpr size_t MR = 4, NR = 8, KC = 256;

size_t roundUp(size_t n, size_t multiple) {
    return (n + multiple - 1) / multiple * multiple;
}

void initPanels(const Tile& t, size_t n, double* a, double* b) {
    for (size_t i = 0; i < t.rows; ++i)
        for (size_t k = 0; k < n; ++k)
            a[i * n + k] = getPseudoRndValue(n, t.row + i, k);

    // Pack B in narrow strips so the inner loop streams contiguous data.
    for (size_t j = 0; j < t.cols; j += NR)
        for (size_t k = 0; k < n; ++k)
            for (size_t x = 0; x < std::min(NR, t.cols - j); ++x)
                b[j * n + k * NR + x] = getPseudoRndValue(n, k, t.col + j + x);
}

// GCC otherwise vectorizes across k and spends most of the loop shuffling
// partial products. Keep basic-block SIMD across the NR columns instead.
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("no-tree-loop-vectorize")))
#endif
void matrixMultiply(const double* a, const double* b, double* c,
                    size_t rows, size_t stride, size_t n) {
    // Keep a small block of C in registers and vectorize across independent
    // columns. Zero padding lets edge blocks use the same kernel.
    for (size_t k0 = 0; k0 < n; k0 += KC) {
        const size_t end = std::min(k0 + KC, n);
        for (size_t i0 = 0; i0 < rows; i0 += 96) {
            for (size_t j = 0; j < stride; j += NR) {
                for (size_t i = i0; i < std::min(i0 + 96, rows); i += MR) {
                    double sums[MR][NR];
                    for (size_t y = 0; y < MR; ++y)
                        std::copy_n(c + (i + y) * stride + j, NR, sums[y]);

                    size_t k = k0;
                    for (; k < end - end % 2; ++k) {
                        const double* strip = b + j * n + k * NR;
                        for (size_t y = 0; y < MR; ++y)
                            for (size_t x = 0; x < NR; ++x)
                                sums[y][x] += a[(i + y) * n + k] * strip[x];
                    }
                    // Match the fused scalar tail of the original dot product
                    // on GCC targets with hardware FMA.
                    if (k < end) {
                        for (size_t y = 0; y < MR; ++y)
                            for (size_t x = 0; x < NR; ++x) {
                                const double lhs = a[(i + y) * n + k];
                                const double rhs = b[j * n + k * NR + x];
#if defined(__GNUC__) && defined(__FMA__)
                                sums[y][x] = std::fma(lhs, rhs, sums[y][x]);
#else
                                sums[y][x] += lhs * rhs;
#endif
                            }
                    }
                    for (size_t y = 0; y < MR; ++y)
                        std::copy_n(sums[y], NR, c + (i + y) * stride + j);
                }
            }
        }
    }
}

// Transfer only real entries, placing each tile directly into row-major order.
MPI_Datatype tileType(const Tile& t, size_t stride) {
    MPI_Datatype type;
    MPI_Type_vector(t.rows, t.cols, stride, MPI_DOUBLE, &type);
    MPI_Type_commit(&type);
    return type;
}

void printDistributed(const double* c, size_t stride, size_t n, int rank, int size,
                      const int dims[2]) {
    const Tile local = tileFor(rank, dims, n);
    if (rank != 0) {
        if (local.rows && local.cols) {
            MPI_Datatype type = tileType(local, stride);
            MPI_Send(c, 1, type, 0, 0, MPI_COMM_WORLD);
            MPI_Type_free(&type);
        }
        return;
    }

    std::vector<double> result(n * n);
    for (size_t i = 0; i < local.rows; ++i)
        std::copy_n(c + i * stride, local.cols, result.data() + i * n);
    for (int src = 1; src < size; ++src) {
        const Tile t = tileFor(src, dims, n);
        if (!t.rows || !t.cols) continue;
        MPI_Datatype type = tileType(t, n);
        MPI_Recv(result.data() + t.row * n + t.col, 1, type, src, 0,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Type_free(&type);
    }
    print_results(result, "MatrixC");
}

bool validateResult(const Tile& t, const double* c, size_t stride, size_t n, int rank) {
    double local[25] = {}, samples[25];
    const size_t count = std::min(n, size_t{5});
    for (size_t i = t.row; i < std::min(count, t.row + t.rows); ++i)
        for (size_t j = t.col; j < std::min(count, t.col + t.cols); ++j)
            local[5 * i + j] = c[(i - t.row) * stride + j - t.col];
    MPI_Reduce(local, samples, 25, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    if (rank != 0) return true;

    for (size_t i = 0; i < count; ++i) {
        for (size_t j = 0; j < count; ++j) {
            double expected = 0.0;
            for (size_t k = 0; k < n; ++k)
                expected += getPseudoRndValue(n, i, k) * getPseudoRndValue(n, k, j);
            const double actual = samples[5 * i + j];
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

int run(int argc, char** argv, int rank, int size) {
    size_t n = 512;
    bool validate = false, printResults = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            const int value = atoi(argv[++i]);
            if (value <= 0) {
                if (rank == 0) printf("Matrix size must be positive.\n");
                return 1;
            }
            n = value;
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            printResults = true;
        } else {
            const bool help = strcmp(argv[i], "-h") == 0;
            if (rank == 0) {
                if (!help) printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            return help ? 0 : 1;
        }
    }

    if (rank == 0) {
        printf("Matrix Multiplication Benchmark\n");
        printf("Matrix size: %zu x %zu\n", n, n);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing matrices...\n");
    }
    int dims[2] = {};
    MPI_Dims_create(size, 2, dims);
    const Tile t = tileFor(rank, dims, n);
    const size_t rows = roundUp(t.rows, MR), stride = roundUp(t.cols, NR);
    std::vector<double> a(rows * n), b(stride * n), c(rows * stride);
    initPanels(t, n, a.data(), b.data());

    if (rank == 0) printf("Computing matrix multiplication...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    matrixMultiply(a.data(), b.data(), c.data(), rows, stride, n);
    const double elapsed = MPI_Wtime() - start;
    double seconds;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        printf("Computation time: %ld ms\n", static_cast<long>(seconds * 1000));
        printf("Performance: %.3f GFLOPS\n", 2.0 * n * n * n / seconds / 1e9);
    }

    if (printResults) printDistributed(c.data(), stride, n, rank, size, dims);
    int status = 0;
    if (validate) {
        if (rank == 0) printf("Validating result...\n");
        status = validateResult(t, c.data(), stride, n, rank) ? 0 : 1;
        if (rank == 0) printf("Validation: %s\n", status ? "FAILED" : "PASSED");
        MPI_Bcast(&status, 1, MPI_INT, 0, MPI_COMM_WORLD);
    }
    return status;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    const int status = run(argc, argv, rank, size);
    MPI_Finalize();
    return status;
}
