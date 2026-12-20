#include <climits>
#include <algorithm>
#include <mpi.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../common/results_output.hpp"

void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -n <num>     Matrix size (default: 512)\n");
    printf("  -v           Enable validation\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

namespace {
constexpr int block = 32;
constexpr int lanes = 8;
using Buffer = std::vector<double>;

// Block row t belongs to rank t % ranks, at local block index t / ranks.
// The final block is padded so the product kernel always handles full tiles.
struct Layout {
    int n, rank, ranks, blocks, localBlocks;

    Layout(int size, int id, int count)
        : n(size), rank(id), ranks(count), blocks(size / block + (size % block != 0)),
          localBlocks(blocks / ranks + (rank < blocks % ranks)) {}

    size_t offset(int t) const { return size_t(t / ranks) * block * n; }
    size_t storage() const { return size_t(localBlocks) * block * n; }
    int height(int t) const { return std::min(block, n - t * block); }
    int firstAtOrAfter(int t) const {
        return rank + (t / ranks + (rank < t % ranks)) * ranks;
    }
};

// Pack groups of adjacent pivot rows together for contiguous SIMD loads.
void pack(const double* rows, double* panel, int n, int depth) {
    for (int j = 0; j < block; j += lanes)
        for (int k = 0; k < depth; ++k)
            for (int c = 0; c < lanes; ++c)
                panel[size_t(j) * depth + k * lanes + c] = rows[size_t(j + c) * n + k];
}

// Compute rows * panel^T. Vectorize across independent dot products, keeping
// the original k order and the fused scalar remainder of the reference loop.
void product(const double* rows, const double* panel, int n, int depth,
             double out[][block]) {
    const int bulk = depth - depth % 4;
    for (int j = 0; j < block; j += lanes) {
        const double* p = panel + size_t(j) * depth;
        for (int i = 0; i < block; i += 4) {
            // Two four-wide vectors per row keep eight independent sums
            // in registers. memcpy permits unaligned loads without aliasing.
            using Vec = double __attribute__((vector_size(4 * sizeof(double))));
            Vec acc[4][2] = {};
            const double* a = rows + size_t(i) * n;
            for (int k = 0; k < bulk; ++k) {
                Vec v[2];
                std::memcpy(v, p + k * lanes, sizeof(v));
                for (int r = 0; r < 4; ++r) {
                    const double x = a[size_t(r) * n + k];
                    acc[r][0] += x * v[0];
                    acc[r][1] += x * v[1];
                }
            }
            double sums[4][lanes];
            std::memcpy(sums, acc, sizeof(sums));
            for (int k = bulk; k < depth; ++k)
                for (int r = 0; r < 4; ++r)
                    for (int c = 0; c < lanes; ++c)
                        sums[r][c] = std::fma(a[size_t(r) * n + k], p[k * lanes + c], sums[r][c]);
            for (int r = 0; r < 4; ++r)
                std::copy_n(sums[r], lanes, out[i + r] + j);
        }
    }
}

// Both generation and validation need only the lower half of a Gram matrix.
// For validation the pivot rows of L are zero beyond the diagonal block.
template<bool validating>
bool gram(const Layout& d, const Buffer& rows, Buffer& matrix) {
    Buffer panel(size_t(block) * d.n);
    double errors[2] = {};
    for (int t = 0; t < d.blocks; ++t) {
        const int col = t * block;
        const int depth = validating ? col + d.height(t) : d.n;
        if (d.rank == t % d.ranks)
            pack(rows.data() + d.offset(t), panel.data(), d.n, depth);
        MPI_Bcast(panel.data(), block * depth, MPI_DOUBLE, t % d.ranks, MPI_COMM_WORLD);
        for (int b = d.firstAtOrAfter(t); b < d.blocks; b += d.ranks) {
            double sums[block][block];
            product(rows.data() + d.offset(b), panel.data(), d.n, depth, sums);
            for (int i = 0; i < d.height(b); ++i) {
                double* row = matrix.data() + d.offset(b) + size_t(i) * d.n + col;
                const int width = b == t ? i + 1 : block;
                if constexpr (validating) {
                    for (int j = 0; j < width; ++j) {
                        const double error = std::abs(sums[i][j] - row[j]);
                        errors[0] = std::max(errors[0], error);
                        errors[1] = std::max(errors[1], error / (std::abs(row[j]) + 1e-10));
                    }
                } else {
                    std::copy_n(sums[i], width, row);
                    if (b == t) row[i] += d.n;
                }
            }
        }
    }
    if constexpr (validating) {
        MPI_Allreduce(MPI_IN_PLACE, errors, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        if (!d.rank) {
            printf("Max absolute error: %.10e\n", errors[0]);
            printf("Max relative error: %.10e\n", errors[1]);
            if (errors[1] > 1e-6) printf("Validation failed: relative error too large\n");
        }
        return errors[1] <= 1e-6;
    }
    return true;
}

void generate(const Layout& d, Buffer& matrix) {
    // Stream the original rand_r sequence in global row order without
    // requiring any process to store the entire random matrix.
    Buffer rows(d.storage()), scratch(d.rank ? 0 : size_t(block) * d.n);
    unsigned seed = 42;
    for (int t = 0; t < d.blocks; ++t) {
        const int owner = t % d.ranks;
        const int count = d.height(t) * d.n;
        if (!d.rank) {
            double* dest = owner ? scratch.data() : rows.data() + d.offset(t);
            for (int i = 0; i < count; ++i)
                dest[i] = rand_r(&seed) / double(RAND_MAX) - 0.5;
            if (owner) MPI_Send(dest, count, MPI_DOUBLE, owner, 0, MPI_COMM_WORLD);
        } else if (d.rank == owner) {
            MPI_Recv(rows.data() + d.offset(t), count, MPI_DOUBLE, 0, 0,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }
    }
    gram<false>(d, rows, matrix);
}

// Finish a tile using the already factored prefix and the diagonal block.
// On the diagonal, each new pivot becomes available to subsequent rows.
int solve(const Layout& d, Buffer& matrix, int b, int t, const double* panel) {
    const int col = t * block;
    double* rows = matrix.data() + d.offset(b);
    double sums[block][block];
    product(rows, panel, d.n, col, sums);
    const double* diag = panel + size_t(block) * col;
    for (int i = 0; i < d.height(b); ++i) {
        double* row = rows + size_t(i) * d.n + col;
        const int width = b == t ? i + 1 : block;
        for (int j = 0; j < width; ++j) {
            const double* pivot = b == t ? rows + size_t(j) * d.n + col : diag + j * block;
            double sum = sums[i][j];
            int k = 0;
            for (; k < j - j % 4; ++k) sum += row[k] * pivot[k];
            for (; k < j; ++k) sum = std::fma(row[k], pivot[k], sum);
            const double value = row[j] - sum;
            if (b == t && i == j) {
                if (value <= 0.0) return col + j;
                row[j] = std::sqrt(value);
            } else {
                row[j] = value / pivot[j];
            }
        }
    }
    return -1;
}

bool factor(const Layout& d, Buffer& matrix, Buffer panels[2]) {
    // Look ahead one block. The next owner solves its first local tile
    // immediately, then broadcasts while ranks finish the remaining tiles.
    MPI_Request request = MPI_REQUEST_NULL;
    for (int t = 0; t < d.blocks; ++t) {
        double* panel = panels[t % 2].data();
        const double* prev = panels[1 - t % 2].data();
        const int col = t * block;
        double* diag = panel + size_t(block) * col;
        if (d.rank == t % d.ranks) {
            if (t) solve(d, matrix, t, t - 1, prev);
            const double* rows = matrix.data() + d.offset(t);
            pack(rows, panel, d.n, col);
            const int failed = solve(d, matrix, t, t, panel);
            if (failed >= 0) {
                diag[0] = -double(failed + 1);
            } else {
                for (int i = 0; i < d.height(t); ++i)
                    std::copy_n(rows + size_t(i) * d.n + col, i + 1, diag + i * block);
            }
        }
        MPI_Ibcast(panel, block * (col + block), MPI_DOUBLE, t % d.ranks,
                   MPI_COMM_WORLD, &request);
        if (t)
            for (int b = d.firstAtOrAfter(t + 1); b < d.blocks; b += d.ranks)
                solve(d, matrix, b, t - 1, prev);
        MPI_Wait(&request, MPI_STATUS_IGNORE);
        if (diag[0] < 0) {
            if (!d.rank)
                printf("Error: Matrix is not positive definite at diagonal element %d\n",
                       int(-diag[0]) - 1);
            return false;
        }
    }
    return true;
}

void report(const Layout& d, const Buffer& matrix) {
    Buffer result(d.rank ? 0 : size_t(d.n) * d.n);
    for (int t = 0; t < d.blocks; ++t) {
        const int owner = t % d.ranks;
        const int count = d.height(t) * d.n;
        if (!d.rank) {
            double* dest = result.data() + size_t(t) * block * d.n;
            if (owner)
                MPI_Recv(dest, count, MPI_DOUBLE, owner, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            else
                std::copy_n(matrix.data() + d.offset(t), count, dest);
        } else if (owner == d.rank) {
            MPI_Send(matrix.data() + d.offset(t), count, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD);
        }
    }
    if (!d.rank) print_results(result, "CholeskyL");
}

int run(int argc, char** argv, int rank, int ranks) {
    int n = 512;
    bool validate = false, printResults = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            n = atoi(argv[++i]);
            if (n < 0 || n > INT_MAX / block - block) {
                if (!rank) printf("Invalid matrix size\n");
                return 1;
            }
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
        printf("Cholesky Decomposition Benchmark\n");
        printf("Matrix size: %d x %d\n", n, n);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Generating positive definite matrix...\n");
    }
    Layout d(n, rank, ranks);
    Buffer matrix(d.storage()), original;
    generate(d, matrix);
    if (validate) original = matrix;

    Buffer panels[2];
    for (auto& panel : panels) panel.resize(size_t(d.blocks) * block * block);
    if (!rank) printf("Computing Cholesky decomposition...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    const bool success = factor(d, matrix, panels);
    const double elapsed = MPI_Wtime() - start;
    double seconds = 0;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (!success) {
        if (!rank) printf("Cholesky decomposition failed\n");
        return 1;
    }
    if (!rank) {
        printf("Computation time: %ld ms\n", long(seconds * 1000));
        const double ops = double(n) * n * n / 3.0;
        printf("Performance: %.3f GFLOPS\n", seconds > 0 ? ops / seconds / 1e9 : 0);
    }
    if (printResults) report(d, matrix);
    if (validate) {
        if (!rank) printf("Validating result...\n");
        const bool valid = gram<true>(d, matrix, original);
        if (!rank) printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
        return valid ? 0 : 1;
    }
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, ranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    const int status = run(argc, argv, rank, ranks);
    MPI_Finalize();
    return status;
}
