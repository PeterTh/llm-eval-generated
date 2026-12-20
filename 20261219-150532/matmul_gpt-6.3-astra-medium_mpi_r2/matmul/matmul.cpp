#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mpi.h>
#include <vector>

#include "../common/results_output.hpp"

// Generate pseudo-random values for matrix initialization
constexpr double getPseudoRndValue(const size_t N, const size_t i, const size_t j) noexcept {
    return (((i + 1) * (i + j + 1) * 1299709) % (N * N)) / static_cast<double>(N * N);
}

struct Block {
    size_t row, col, rows, cols;
};

Block blockFor(int rank, const int dims[2], size_t N) {
    const size_t r = rank / dims[1], c = rank % dims[1];
    const size_t row = N * r / dims[0], col = N * c / dims[1];
    return {row, col, N * (r + 1) / dims[0] - row, N * (c + 1) / dims[1] - col};
}

constexpr size_t MR = 6, NR = 8, KC = 256, NC = 96;

void matrixMultiply(const std::vector<double>& A, const std::vector<double>& B, std::vector<double>& C,
                    size_t N, Block block) {
    // Each microtile accumulates in increasing k order. Reuse a panel of
    // packed B across all rows while keeping the active part of A in cache.
    for (size_t kk = 0; kk < N; kk += KC) {
        const size_t end = std::min(N, kk + KC);
        const size_t pairedEnd = end - end % 2;
        for (size_t jj = 0; jj < block.cols; jj += NC) {
            for (size_t i = 0; i < block.rows; i += MR) {
                for (size_t j = jj; j < std::min(jj + NC, block.cols); j += NR) {
                    double sums[MR][NR] = {};
                    const size_t rows = std::min(MR, block.rows - i);
                    const size_t cols = std::min(NR, block.cols - j);
                    if (kk) {
                        for (size_t r = 0; r < rows; ++r)
                            std::copy_n(&C[(i + r) * block.cols + j], cols, sums[r]);
                    }
                    const double* b = B.data() + j * N;
                    for (size_t k = kk; k < pairedEnd; ++k) {
                        for (size_t r = 0; r < MR; ++r)
                            for (size_t c = 0; c < NR; ++c)
                                sums[r][c] += A[(i + r) * N + k] * b[k * NR + c];
                    }
                    // Match the original vectorized dot product's scalar tail.
                    if (pairedEnd < end) {
                        for (size_t r = 0; r < MR; ++r)
                            for (size_t c = 0; c < NR; ++c)
                                sums[r][c] = std::fma(A[(i + r) * N + pairedEnd], b[pairedEnd * NR + c],
                                                      sums[r][c]);
                    }
                    for (size_t r = 0; r < rows; ++r)
                        std::copy_n(sums[r], cols, &C[(i + r) * block.cols + j]);
                }
            }
        }
    }
}

// Receive each rectangular block directly into its global row-major position.
void printDistributed(const std::vector<double>& C, size_t N, int rank, int size, const int dims[2]) {
    if (size == 1) {
        print_results(C, "MatrixC");
        return;
    }
    const Block local = blockFor(rank, dims, N);
    if (rank != 0) {
        if (!C.empty()) {
            MPI_Datatype row;
            MPI_Type_contiguous(local.cols, MPI_DOUBLE, &row);
            MPI_Type_commit(&row);
            MPI_Send(C.data(), local.rows, row, 0, 0, MPI_COMM_WORLD);
            MPI_Type_free(&row);
        }
        return;
    }
    std::vector<double> result(N * N);
    for (size_t i = 0; i < local.rows; ++i)
        std::copy_n(C.data() + i * local.cols, local.cols, result.data() + i * N);
    for (int p = 1; p < size; ++p) {
        const Block b = blockFor(p, dims, N);
        if (!b.rows || !b.cols) continue;
        MPI_Datatype tile;
        MPI_Type_vector(b.rows, b.cols, N, MPI_DOUBLE, &tile);
        MPI_Type_commit(&tile);
        MPI_Recv(&result[b.row * N + b.col], 1, tile, p, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Type_free(&tile);
    }
    print_results(result, "MatrixC");
}

bool validateResult(const std::vector<double>& C, size_t N, Block block) {
    for (size_t i = block.row; i < std::min(block.row + block.rows, size_t{5}); ++i) {
        for (size_t j = block.col; j < std::min(block.col + block.cols, size_t{5}); ++j) {
            double expected = 0.0;
            for (size_t k = 0; k < N; ++k)
                expected += getPseudoRndValue(N, i, k) * getPseudoRndValue(N, k, j);
            const double actual = C[(i - block.row) * block.cols + j - block.col];
            const double relError = std::abs((actual - expected) / (expected + 1e-10));

            if (relError > 1e-6) {
                printf("Validation failed at (%zu, %zu): expected %.10f, got %.10f (error: %.10e)\n", i,
                       j, expected, actual, relError);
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
            if (!rank) printUsage(argv[0]);
            return 0;
        } else {
            if (!rank) printf("Unknown option: %s\n", argv[i]);
            if (!rank) printUsage(argv[0]);
            return 1;
        }
    }

    if (!rank) {
        printf("Matrix Multiplication Benchmark\n");
        printf("Matrix size: %zu x %zu\n", N, N);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing matrices...\n");
    }

    int dims[2] = {};
    MPI_Dims_create(size, 2, dims);
    const Block block = blockFor(rank, dims, N);
    // Generate only the input slices needed here. Zero padding lets the
    // inner loop handle partial tiles without branching.
    std::vector<double> A((block.rows + MR - 1) / MR * MR * N);
    std::vector<double> B((block.cols + NR - 1) / NR * NR * N);
    std::vector<double> C(block.rows * block.cols);
    for (size_t i = 0; i < block.rows; ++i)
        for (size_t k = 0; k < N; ++k)
            A[i * N + k] = getPseudoRndValue(N, block.row + i, k);
    for (size_t j = 0; j < block.cols; j += NR)
        for (size_t k = 0; k < N; ++k)
            for (size_t c = 0; c < std::min(NR, block.cols - j); ++c)
                B[j * N + k * NR + c] = getPseudoRndValue(N, k, block.col + j + c);

    if (!rank) printf("Computing matrix multiplication...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    matrixMultiply(A, B, C, N, block);
    const double elapsed = MPI_Wtime() - start;
    double seconds = 0;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (!rank) {
        printf("Computation time: %ld ms\n", static_cast<long>(seconds * 1000));
        const double gflops = seconds > 0 ? 2.0 * N * N * N / seconds / 1e9 : 0;
        printf("Performance: %.3f GFLOPS\n", gflops);
    }
    if (printResults) printDistributed(C, N, rank, size, dims);
    if (validate) {
        if (!rank) printf("Validating result...\n");
        int valid = validateResult(C, N, block);
        MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if (!rank) printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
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
