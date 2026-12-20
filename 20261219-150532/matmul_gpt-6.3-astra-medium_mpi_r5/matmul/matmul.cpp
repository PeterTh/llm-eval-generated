#include <algorithm>
#define OMPI_SKIP_MPICXX 1
#include <mpi.h>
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
    size_t first, count;
};

Range partition(size_t n, int parts, int index) {
    const size_t base = n / parts, extra = n % parts;
    return {base * index + std::min<size_t>(index, extra), base + (size_t(index) < extra)};
}

constexpr size_t MR = 4, NR = 8, KC = 128;

size_t roundUp(size_t n, size_t multiple) {
    return (n + multiple - 1) / multiple * multiple;
}

// B is stored in panels of NR columns so the inner loop reads contiguous
// vectors. Zero padding lets boundary tiles use the same register kernel.
#if defined(__GNUC__) && !defined(__clang__)
// Keep GCC's SIMD packing across columns (SLP). Vectorizing the reduction
// loop instead introduces horizontal shuffles and spills the accumulators.
__attribute__((optimize("no-tree-loop-vectorize")))
#endif
void matrixMultiply(const double* A, const double* B, double* C,
                    size_t rows, size_t stride, size_t n) {
    const size_t paired = n - n % 2;
    for (size_t kk = 0; kk < paired; kk += KC) {
        const size_t end = std::min(kk + KC, paired);
        for (size_t j = 0; j < stride; j += NR) {
            for (size_t i = 0; i < rows; i += MR) {
                double acc[MR][NR];
                for (size_t r = 0; r < MR; ++r)
                    std::copy_n(C + (i + r) * stride + j, NR, acc[r]);

                for (size_t k = kk; k < end; ++k) {
                    const double* b = B + j * n + k * NR;
                    for (size_t r = 0; r < MR; ++r) {
                        const double a = A[i * n + k * MR + r];
                        for (size_t c = 0; c < NR; ++c)
                            acc[r][c] += a * b[c];
                    }
                }
                for (size_t r = 0; r < MR; ++r)
                    std::copy_n(acc[r], NR, C + (i + r) * stride + j);
            }
        }
    }

    // Match the native reference loop's fused scalar tail for odd sizes.
    if (n % 2) {
        for (size_t i = 0; i < rows; ++i)
            for (size_t j = 0; j < stride; j += NR)
                for (size_t c = 0; c < NR; ++c) {
                    double& value = C[i * stride + j + c];
                    value = std::fma(A[(i / MR * n + paired) * MR + i % MR], B[j * n + paired * NR + c], value);
                }
    }
}

bool validateResult(const std::vector<double>& A, const std::vector<double>& B,
                    const std::vector<double>& C, size_t n, Range rows, Range cols,
                    size_t stride) {
    for (size_t i = 0; i < std::min(n, size_t(5)); ++i) {
        if (i < rows.first || i >= rows.first + rows.count) continue;
        for (size_t j = 0; j < std::min(n, size_t(5)); ++j) {
            if (j < cols.first || j >= cols.first + cols.count) continue;
            const size_t r = i - rows.first, c = j - cols.first;
            double expected = 0.0;
            for (size_t k = 0; k < n; ++k)
                expected += A[(r / MR * n + k) * MR + r % MR] * B[(c / NR * n + k) * NR + c % NR];

            const double actual = C[r * stride + c];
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

// Transfer rectangular blocks directly into their final row-major positions.
void reportResults(const std::vector<double>& C, size_t n, size_t stride,
                   int rank, const int dims[2]) {
    std::vector<double> result;
    if (rank == 0) result.resize(n * n);
    const int end = rank == 0 ? dims[0] * dims[1] : rank + 1;
    for (int p = rank; p < end; ++p) {
        const Range rows = partition(n, dims[0], p / dims[1]);
        const Range cols = partition(n, dims[1], p % dims[1]);
        if (!rows.count || !cols.count) continue;
        const size_t offset = rows.first * n + cols.first;
        if (p == 0) {
            for (size_t i = 0; i < rows.count; ++i)
                std::copy_n(C.data() + i * stride, cols.count, result.data() + i * n);
            continue;
        }
        MPI_Datatype block;
        MPI_Type_vector(rows.count, cols.count, rank == 0 ? n : stride, MPI_DOUBLE, &block);
        MPI_Type_commit(&block);
        if (rank == 0)
            MPI_Recv(result.data() + offset, 1, block, p, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        else
            MPI_Send(C.data(), 1, block, 0, 0, MPI_COMM_WORLD);
        MPI_Type_free(&block);
    }
    if (rank == 0) print_results(result, "MatrixC");
}

int run(int argc, char** argv, int rank, int size) {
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

    if (rank == 0) {
        printf("Matrix Multiplication Benchmark\n");
        printf("Matrix size: %zu x %zu\n", N, N);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing matrices...\n");
    }

    // Each rank owns one rectangle of C and generates both input slices
    // locally from global indices. No input broadcasts or partial sums.
    int dims[2] = {};
    MPI_Dims_create(size, 2, dims);
    const Range rows = partition(N, dims[0], rank / dims[1]);
    const Range cols = partition(N, dims[1], rank % dims[1]);
    const size_t height = roundUp(rows.count, MR);
    const size_t stride = roundUp(cols.count, NR);
    std::vector<double> A(height * N), B(stride * N), C(height * stride);
    // Interleave MR rows of A so each inner iteration reads both panels linearly.
    for (size_t i = 0; i < rows.count; i += MR)
        for (size_t k = 0; k < N; ++k)
            for (size_t r = 0; r < std::min(MR, rows.count - i); ++r)
                A[i * N + k * MR + r] = getPseudoRndValue(N, rows.first + i + r, k);
    for (size_t j = 0; j < cols.count; j += NR)
        for (size_t k = 0; k < N; ++k)
            for (size_t c = 0; c < std::min(NR, cols.count - j); ++c)
                B[j * N + k * NR + c] = getPseudoRndValue(N, k, cols.first + j + c);

    if (rank == 0) printf("Computing matrix multiplication...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    matrixMultiply(A.data(), B.data(), C.data(), height, stride, N);
    const double elapsed = MPI_Wtime() - start;
    double seconds = 0;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        printf("Computation time: %ld ms\n", static_cast<long>(seconds * 1000));
        printf("Performance: %.3f GFLOPS\n", 2.0 * N * N * N / seconds / 1e9);
    }

    if (printResults) reportResults(C, N, stride, rank, dims);
    if (validate) {
        if (rank == 0) printf("Validating result...\n");
        const int local = validateResult(A, B, C, N, rows, cols, stride);
        int valid;
        MPI_Allreduce(&local, &valid, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if (rank == 0) printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
        return valid ? 0 : 1;
    }
    return 0;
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
