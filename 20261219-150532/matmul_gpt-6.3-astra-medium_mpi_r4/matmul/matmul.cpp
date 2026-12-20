#include <algorithm>
#include <mpi.h>
#include <climits>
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

struct Range {
    size_t start, size;
};

Range partition(size_t n, int parts, int index) {
    const size_t base = n / parts, extra = n % parts;
    return {index * base + std::min<size_t>(index, extra),
            base + (static_cast<size_t>(index) < extra)};
}

constexpr size_t width = 8;
constexpr size_t height = 4;
constexpr size_t depth = 256;

// Pack successive 8-column strips of B so the inner loop reads contiguous data.
void initMatrices(double* A, double* B, size_t N, Range rows, Range cols) {
    for (size_t i = 0; i < rows.size; ++i)
        for (size_t k = 0; k < N; ++k)
            A[i * N + k] = getPseudoRndValue(N, rows.start + i, k);

    for (size_t j = 0; j < cols.size; j += width)
        for (size_t k = 0; k < N; ++k)
            for (size_t c = 0; c < std::min(width, cols.size - j); ++c)
                B[j * N + k * width + c] = getPseudoRndValue(N, k, cols.start + j + c);
}

// Keep a small tile in registers, vectorizing across independent columns.
// Blocking k lets many rows reuse the same B panel from cache.
#if defined(__GNUC__) && !defined(__clang__)
// Let SLP vectorize columns without also vectorizing the reduction loop.
__attribute__((optimize("no-tree-loop-vectorize")))
#endif
void matrixMultiply(const double* A, const double* B, double* C,
                    size_t N, size_t rows, size_t cols) {
    for (size_t k0 = 0; k0 < N; k0 += depth) {
        const size_t end = std::min(N, k0 + depth);
        // Reuse a slab of A across column strips while it fits in L2.
        constexpr size_t slab = 96;
        for (size_t i0 = 0; i0 < rows; i0 += slab) {
            const size_t rowEnd = std::min(rows, i0 + slab);
            for (size_t j = 0; j < cols; j += width) {
                const size_t count = std::min(width, cols - j);
                for (size_t i = i0; i < rowEnd; i += height) {
                    const size_t nr = std::min(height, rows - i);
                    double tile[height][width] = {};
                    for (size_t r = 0; r < nr; ++r)
                        std::copy_n(C + (i + r) * cols + j, count, tile[r]);

                    const double* a = A + i * N;
                    const double* b = B + j * N;
                    const size_t pairedEnd = end - end % 2;
                    for (size_t k = k0; k < pairedEnd; ++k)
                        for (size_t r = 0; r < height; ++r)
                            for (size_t c = 0; c < width; ++c)
                                tile[r][c] += a[r * N + k] * b[k * width + c];

                    // Match the scalar remainder of the original dot product.
                    if (pairedEnd < end) {
                        for (size_t r = 0; r < nr; ++r)
                            for (size_t c = 0; c < count; ++c) {
                                const double x = a[r * N + pairedEnd];
                                const double y = b[pairedEnd * width + c];
#if defined(__FMA__) && defined(__GNUC__) && !defined(__clang__)
                                tile[r][c] = std::fma(x, y, tile[r][c]);
#else
                                tile[r][c] += x * y;
#endif
                            }
                    }
                    for (size_t r = 0; r < nr; ++r)
                        std::copy_n(tile[r], count, C + (i + r) * cols + j);
                }
            }
        }
    }
}

// Receive each contiguous local block directly into its global row-major position.
void printDistributed(const std::vector<double>& C, size_t N, int rank, const int dims[2]) {
    if (dims[0] * dims[1] == 1) {
        print_results(C, "MatrixC");
        return;
    }
    if (rank != 0) {
        if (C.empty()) return;
        const Range cols = partition(N, dims[1], rank % dims[1]);
        // Count rows so the element count need not fit in an MPI int.
        MPI_Datatype row;
        MPI_Type_contiguous(cols.size, MPI_DOUBLE, &row);
        MPI_Type_commit(&row);
        MPI_Send(C.data(), C.size() / cols.size, row, 0, 0, MPI_COMM_WORLD);
        MPI_Type_free(&row);
        return;
    }

    std::vector<double> result(N * N);
    for (int p = 0; p < dims[0] * dims[1]; ++p) {
        const Range rows = partition(N, dims[0], p / dims[1]);
        const Range cols = partition(N, dims[1], p % dims[1]);
        if (!rows.size || !cols.size) continue;
        double* dest = result.data() + rows.start * N + cols.start;
        if (p == 0) {
            for (size_t i = 0; i < rows.size; ++i)
                std::copy_n(C.data() + i * cols.size, cols.size, dest + i * N);
        } else {
            MPI_Datatype block;
            MPI_Type_vector(rows.size, cols.size, N, MPI_DOUBLE, &block);
            MPI_Type_commit(&block);
            MPI_Recv(dest, 1, block, p, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Type_free(&block);
        }
    }
    print_results(result, "MatrixC");
}

bool validateResult(const std::vector<double>& C, size_t N, Range rows, Range cols) {
    for (size_t i = rows.start; i < std::min<size_t>(5, rows.start + rows.size); ++i) {
        for (size_t j = cols.start; j < std::min<size_t>(5, cols.start + cols.size); ++j) {
            double expected = 0.0;
            for (size_t k = 0; k < N; ++k)
                expected += getPseudoRndValue(N, i, k) * getPseudoRndValue(N, k, j);
            const double actual = C[(i - rows.start) * cols.size + j - cols.start];
            const double relError = std::abs((actual - expected) / (expected + 1e-10));

            if (relError > 1e-6) {
                printf("Validation failed at (%zu, %zu): expected %.10f, got %.10f (error: %.10e)\n",
                       i, j, expected, actual, relError);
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

int run(int argc, char** argv, int rank, int ranks) {
    size_t N = 512;
    bool validate = false;
    bool printResults = false;

    // Parse command line arguments
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            N = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            printResults = true;
        } else if (strcmp(argv[i], "-h") == 0) {
            if (rank == 0) printUsage(argv[0]);
            return 0;
        } else {
            if (rank == 0) printf("Unknown option: %s\n", argv[i]);
            if (rank == 0) printUsage(argv[0]);
            return 1;
        }
    }

    if (N == 0 || N > INT_MAX) {
        if (rank == 0) fprintf(stderr, "Matrix size must be positive\n");
        return 1;
    }

    int dims[2] = {};
    MPI_Dims_create(ranks, 2, dims);
    const Range rows = partition(N, dims[0], rank / dims[1]);
    const Range cols = partition(N, dims[1], rank % dims[1]);
    if (rank == 0) {
        printf("Matrix Multiplication Benchmark\n");
        printf("Matrix size: %zu x %zu\n", N, N);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing matrices...\n");
    }

    // Zero padding makes the register tile safe on incomplete edges.
    std::vector<double> A((rows.size + height - 1) / height * height * N);
    std::vector<double> B((cols.size + width - 1) / width * width * N);
    std::vector<double> C(rows.size * cols.size);
    initMatrices(A.data(), B.data(), N, rows, cols);

    if (rank == 0) printf("Computing matrix multiplication...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    matrixMultiply(A.data(), B.data(), C.data(), N, rows.size, cols.size);
    const double elapsed = MPI_Wtime() - start;
    double seconds = 0;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        printf("Computation time: %ld ms\n", static_cast<long>(seconds * 1000));
        printf("Performance: %.3f GFLOPS\n", 2.0 * N * N * N / seconds / 1e9);
    }

    if (printResults) printDistributed(C, N, rank, dims);
    if (validate) {
        if (rank == 0) printf("Validating result...\n");
        int valid = validateResult(C, N, rows, cols);
        MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if (rank == 0) printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
        if (!valid) return 1;
    }
    return 0;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, ranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    const int status = run(argc, argv, rank, ranks);
    MPI_Finalize();
    return status;
}
