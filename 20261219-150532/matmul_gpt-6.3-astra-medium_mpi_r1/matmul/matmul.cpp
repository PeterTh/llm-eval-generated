#define OMPI_SKIP_MPICXX 1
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

struct Tile {
    size_t row, col, rows, cols;
};

Tile tileFor(int rank, const int grid[2], size_t n) {
    const size_t r = rank / grid[1], c = rank % grid[1];
    const size_t row = r * n / grid[0], col = c * n / grid[1];
    return {row, col, (r + 1) * n / grid[0] - row, (c + 1) * n / grid[1] - col};
}

constexpr size_t MR = 4, NR = 8;
constexpr size_t KC = 192, NC = 128;

size_t roundUp(size_t n, size_t multiple) {
    return (n + multiple - 1) / multiple * multiple;
}

// Generate only the input panels needed by this rank. Pack B in strips
// so each inner loop streams contiguous groups of NR values.
void initMatrices(double* a, double* b, Tile tile, size_t n) {
    for (size_t i = 0; i < tile.rows; ++i)
        for (size_t k = 0; k < n; ++k)
            a[i * n + k] = getPseudoRndValue(n, tile.row + i, k);

    for (size_t j = 0; j < tile.cols; j += NR)
        for (size_t k = 0; k < n; ++k)
            for (size_t t = 0; t < std::min(NR, tile.cols - j); ++t)
                b[j * n + k * NR + t] = getPseudoRndValue(n, k, tile.col + j + t);
}

#if defined(__GNUC__) && !defined(__clang__)
// Vectorize across columns (SLP), avoiding costly shuffles across k.
__attribute__((optimize("no-tree-loop-vectorize")))
#endif
void matrixMultiply(const double* a, const double* b, double* c, Tile tile, size_t n) {
    const size_t stride = roundUp(tile.cols, NR);
    const size_t even = n - n % 2;
    for (size_t jj = 0; jj < stride; jj += NC) {
        for (size_t kk = 0; kk < even; kk += KC) {
            const size_t end = std::min(kk + KC, even);
            for (size_t i = 0; i < tile.rows; i += MR) {
                for (size_t j = jj; j < std::min(jj + NC, stride); j += NR) {
                    // Accumulate independent columns in registers, keeping
                    // each dot product in its original increasing k order.
                    double sum[MR][NR];
                    for (size_t r = 0; r < MR; ++r)
                        std::copy_n(c + (i + r) * stride + j, NR, sum[r]);
                    for (size_t k = kk; k < end; ++k) {
                        const double* panel = b + j * n + k * NR;
                        for (size_t r = 0; r < MR; ++r)
                            for (size_t t = 0; t < NR; ++t)
                                sum[r][t] += a[(i + r) * n + k] * panel[t];
                    }
                    for (size_t r = 0; r < MR; ++r)
                        std::copy_n(sum[r], NR, c + (i + r) * stride + j);
                }
            }
        }
    }

    // Match the fused scalar remainder of the original paired dot product.
    if (n % 2) {
        for (size_t i = 0; i < tile.rows; ++i)
            for (size_t j = 0; j < stride; j += NR)
                for (size_t t = 0; t < NR; ++t) {
                    double& x = c[i * stride + j + t];
                    x = std::fma(a[i * n + even], b[j * n + even * NR + t], x);
                }
    }
}

// Transfer only real entries, skipping padding and placing each tile
// directly into the row-major matrix used by print_results.
MPI_Datatype tileType(Tile tile, size_t stride) {
    MPI_Datatype block;
    MPI_Type_vector(tile.rows, tile.cols, stride, MPI_DOUBLE, &block);
    MPI_Type_commit(&block);
    return block;
}

void printDistributedResults(const double* c, size_t n, int rank, int size, const int grid[2]) {
    const Tile local = tileFor(rank, grid, n);
    const size_t stride = roundUp(local.cols, NR);
    if (rank != 0) {
        if (local.rows && local.cols) {
            MPI_Datatype block = tileType(local, stride);
            MPI_Send(c, 1, block, 0, 0, MPI_COMM_WORLD);
            MPI_Type_free(&block);
        }
        return;
    }

    std::vector<double> result(n * n);
    if (local.cols) {
        for (size_t i = 0; i < local.rows; ++i)
            std::copy_n(c + i * stride, local.cols, result.data() + i * n);
    }
    for (int p = 1; p < size; ++p) {
        const Tile tile = tileFor(p, grid, n);
        if (!tile.rows || !tile.cols) continue;
        MPI_Datatype block = tileType(tile, n);
        MPI_Recv(result.data() + tile.row * n + tile.col, 1, block, p, 0,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Type_free(&block);
    }
    print_results(result, "MatrixC");
}

bool validateResult(const double* c, Tile tile, size_t n) {
    for (size_t i = tile.row; i < std::min<size_t>(5, tile.row + tile.rows); ++i) {
        for (size_t j = tile.col; j < std::min<size_t>(5, tile.col + tile.cols); ++j) {
            double expected = 0.0;
            for (size_t k = 0; k < n; ++k)
                expected += getPseudoRndValue(n, i, k) * getPseudoRndValue(n, k, j);
            const double actual = c[(i - tile.row) * roundUp(tile.cols, NR) + j - tile.col];
            const double error = std::abs((actual - expected) / (expected + 1e-10));
            if (error > 1e-6) {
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

int run(int argc, char** argv, int rank, int size) {
    size_t n = 512;
    bool validate = false, printResults = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            const int value = atoi(argv[++i]);
            if (value <= 0) {
                if (!rank) printf("Matrix size must be positive.\n");
                return 1;
            }
            n = value;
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
        printf("Matrix size: %zu x %zu\n", n, n);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing matrices...\n");
    }

    int grid[2] = {};
    MPI_Dims_create(size, 2, grid);
    const Tile tile = tileFor(rank, grid, n);
    const size_t rows = roundUp(tile.rows, MR), cols = roundUp(tile.cols, NR);
    std::vector<double> a(rows * n), b(cols * n), c(rows * cols);
    initMatrices(a.data(), b.data(), tile, n);

    if (!rank) printf("Computing matrix multiplication...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    matrixMultiply(a.data(), b.data(), c.data(), tile, n);
    const double elapsed = MPI_Wtime() - start;
    double duration = 0;
    MPI_Reduce(&elapsed, &duration, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (!rank) {
        printf("Computation time: %ld ms\n", static_cast<long>(duration * 1000));
        printf("Performance: %.3f GFLOPS\n", 2.0 * n * n * n / duration / 1e9);
    }

    if (printResults) printDistributedResults(c.data(), n, rank, size, grid);
    if (validate) {
        if (!rank) printf("Validating result...\n");
        const int local = validateResult(c.data(), tile, n);
        int valid;
        MPI_Allreduce(&local, &valid, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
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
