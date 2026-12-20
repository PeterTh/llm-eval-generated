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
constexpr int B = 48;
constexpr int area = B * B;
using Matrix = std::vector<double>;

// Block-cyclic ownership: tile (i,j) belongs to (i % rows,j % cols).
// Store each local tile column contiguously for the panel broadcasts.
struct Grid {
    int rank, rows, cols, row, col, n, blocks, height, width;
    MPI_Comm horizontal, vertical;

    explicit Grid(int size) : n(size), blocks((n + B - 1) / B) {
        int count, dims[2] = {};
        MPI_Comm_size(MPI_COMM_WORLD, &count);
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Dims_create(count, 2, dims);
        rows = dims[0];
        cols = dims[1];
        row = rank / cols;
        col = rank % cols;
        MPI_Comm_split(MPI_COMM_WORLD, row, col, &horizontal);
        MPI_Comm_split(MPI_COMM_WORLD, col, row, &vertical);
        height = localRows(blocks);
        width = localCols(blocks);
    }

    ~Grid() {
        MPI_Comm_free(&horizontal);
        MPI_Comm_free(&vertical);
    }

    int localRows(int end) const { return (end + rows - 1 - row) / rows; }
    int localCols(int end) const { return (end + cols - 1 - col) / cols; }
    int extent(int i) const { return std::min(B, n - i * B); }
    size_t offset(int i, int j) const {
        return (size_t(j / cols) * height + i / rows) * area;
    }
};

// Skip unowned stretches of the original row-major rand_r stream.
unsigned advance(unsigned seed, size_t count) {
#if defined(__GLIBC__)
    // glibc rand_r applies this affine recurrence three times per result.
    unsigned a = 1103515245u, b = 12345u;
    for (count *= 3; count; count >>= 1) {
        if (count & 1) seed = a * seed + b;
        b *= a + 1;
        a *= a;
    }
#else
    while (count--) rand_r(&seed);
#endif
    return seed;
}

void generateRandom(const Grid& g, Matrix& data) {
    unsigned seed = 42;
    size_t position = 0;
    for (int i = g.row; i < g.blocks; i += g.rows) {
        for (int r = 0; r < g.extent(i); ++r) {
            for (int j = g.col; j < g.blocks; j += g.cols) {
                size_t start = size_t(i * B + r) * g.n + j * B;
                seed = advance(seed, start - position);
                double* dst = data.data() + g.offset(i, j) + r * B;
                for (int c = 0; c < g.extent(j); ++c)
                    dst[c] = rand_r(&seed) / double(RAND_MAX) - 0.5;
                position = start + g.extent(j);
            }
        }
    }
}

// Vectorize across independent entries, keeping k in the original order.
// Keep products separate from additions as in the vectorized dot product.
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
void accumulate(double* __restrict__ dst, const double* left, const double* right,
                int depth) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    for (int i = 0; i < B; i += 4) {
        for (int j = 0; j < B; j += 8) {
            double sums[4][8];
            for (int r = 0; r < 4; ++r)
                std::copy_n(dst + (i+r)*B + j, 8, sums[r]);
            for (int k = 0; k < depth; ++k)
                for (int r = 0; r < 4; ++r)
                    for (int c = 0; c < 8; ++c)
                        sums[r][c] += left[(i+r)*B+k] * right[k*B+j+c];
            for (int r = 0; r < 4; ++r)
                std::copy_n(sums[r], 8, dst + (i+r)*B + j);
        }
    }
}

// Distribute a tile column first along process rows, then down process
// columns. Only the active suffix is sent during factorization.
struct Panel {
    const Grid& g;
    Matrix left, right;
    std::vector<int> counts, offsets;

    explicit Panel(const Grid& grid) : g(grid), left(size_t(g.height)*area),
        right(size_t(g.width)*area), counts(g.rows), offsets(g.rows) {}

    void update(const Matrix& source, Matrix& sums, int k, int first) {
        int begin = g.localRows(first);
        int length = (g.height - begin) * area;
        if (length) {
            if (g.col == k % g.cols)
                std::copy_n(source.data() + g.offset(begin*g.rows+g.row, k),
                            length, left.data() + begin*area);
            MPI_Bcast(left.data() + begin*area, length, MPI_DOUBLE,
                      k % g.cols, g.horizontal);
        }

        // Pack transposed tiles by contributing process row. On square
        // grids a single diagonal rank supplies the entire column.
        std::fill(counts.begin(), counts.end(), 0);
        int start = g.localCols(first)*g.cols + g.col;
        for (int j = start; j < g.blocks; j += g.cols)
            counts[j % g.rows] += area;
        int total = 0;
        for (int r = 0; r < g.rows; ++r) {
            offsets[r] = total;
            total += counts[r];
        }
        int pos = offsets[g.row];
        for (int j = start; j < g.blocks; j += g.cols) {
            if (j % g.rows != g.row) continue;
            const double* tile = left.data() + (j/g.rows)*area;
            for (int c = 0; c < B; ++c)
                for (int r = 0; r < B; ++r)
                    right[pos++] = tile[r*B+c];
        }
        if (!total) return;
        if (g.rows == g.cols)
            MPI_Bcast(right.data(), total, MPI_DOUBLE, g.col, g.vertical);
        else
            MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DOUBLE, right.data(),
                           counts.data(), offsets.data(), MPI_DOUBLE, g.vertical);

        int depth = g.extent(k);
        for (int j = start; j < g.blocks; j += g.cols) {
            const double* rhs = right.data() + offsets[j % g.rows];
            offsets[j % g.rows] += area;
            for (int i = g.localRows(j)*g.rows + g.row; i < g.blocks; i += g.rows) {
                double* dst = sums.data() + g.offset(i,j);
                const double* lhs = left.data() + (i/g.rows)*area;
                accumulate(dst, lhs, rhs, depth - depth % 4);
                for (int t = depth - depth % 4; t < depth; ++t)
                    for (int r = 0; r < B; ++r)
                        for (int c = 0; c < B; ++c)
                            dst[r*B+c] += lhs[r*B+t] * rhs[t*B+c];
            }
        }
    }
};

// Complete each dot product with the terms inside the current tile.
int solve(double* tile, const double* original, const double* diag,
          int height, int width) {
    for (int i = 0; i < height; ++i) {
        for (int j = 0; j < width; ++j) {
            double sum = tile[i*B+j];
            for (int t = 0; t < j; ++t)
                sum += tile[i*B+t] * diag[j*B+t];
            double val = original[i*B+j] - sum;
            if (tile == diag && i == j) {
                if (val <= 0) return i;
                tile[i*B+j] = std::sqrt(val);
                std::fill(tile+i*B+j+1, tile+(i+1)*B, 0.0);
                break;
            }
            tile[i*B+j] = val / diag[j*B+j];
        }
    }
    return -1;
}

bool factor(const Grid& g, const Matrix& original, Matrix& L, Panel& panel) {
    double diag[area];
    for (int k = 0; k < g.blocks; ++k) {
        if (g.col == k % g.cols) {
            if (g.row == k % g.rows) {
                size_t p = g.offset(k,k);
                int bad = solve(&L[p], &original[p], &L[p], g.extent(k), g.extent(k));
                std::copy_n(&L[p], area, diag);
                if (bad >= 0) diag[0] = -(k*B + bad + 1.0);
            }
            MPI_Bcast(diag, area, MPI_DOUBLE, k % g.rows, g.vertical);
        }
        // A valid pivot is positive. Propagate failure before any rank exits.
        MPI_Bcast(diag, 1, MPI_DOUBLE, k % g.cols, g.horizontal);
        if (diag[0] < 0) {
            if (!g.rank) printf("Error: Matrix is not positive definite at diagonal element %d\n",
                                int(-diag[0]-1));
            return false;
        }
        if (g.col == k % g.cols) {
            for (int i = g.localRows(k+1)*g.rows + g.row; i < g.blocks; i += g.rows) {
                size_t p = g.offset(i,k);
                solve(&L[p], &original[p], diag, g.extent(i), g.extent(k));
            }
        }
        panel.update(L, L, k, k+1);
    }
    return true;
}

// Only the external results formatter needs the full row-major matrix.
void printFactor(const Grid& g, const Matrix& L) {
    Matrix full(g.rank ? 0 : size_t(g.n)*g.n);
    double buffer[area];
    for (int i = 0; i < g.blocks; ++i) {
        for (int j = 0; j <= i; ++j) {
            int owner = (i % g.rows)*g.cols + j % g.cols;
            if (g.rank == 0) {
                if (owner)
                    MPI_Recv(buffer, area, MPI_DOUBLE, owner, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                const double* tile = owner ? buffer : &L[g.offset(i,j)];
                for (int r = 0; r < g.extent(i); ++r)
                    std::copy_n(tile + r*B, g.extent(j),
                                full.data() + size_t(i*B+r)*g.n + j*B);
            } else if (g.rank == owner) {
                MPI_Send(&L[g.offset(i,j)], area, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD);
            }
        }
    }
    if (!g.rank) print_results(full, "CholeskyL");
}

bool validate(const Grid& g, const Matrix& L, const Matrix& original, Panel& panel) {
    Matrix reconstructed(L.size());
    for (int k = 0; k < g.blocks; ++k)
        panel.update(L, reconstructed, k, k);
    double errors[2] = {};
    // Both products are symmetric, so the lower triangle contains both maxima.
    for (int j = g.col; j < g.blocks; j += g.cols)
        for (int i = g.localRows(j)*g.rows + g.row; i < g.blocks; i += g.rows)
            for (int r = 0; r < g.extent(i); ++r)
                for (int c = 0; c < g.extent(j); ++c) {
                    size_t p = g.offset(i,j) + r*B+c;
                    double error = std::abs(reconstructed[p] - original[p]);
                    errors[0] = std::max(errors[0], error);
                    errors[1] = std::max(errors[1], error / (std::abs(original[p]) + 1e-10));
                }
    MPI_Allreduce(MPI_IN_PLACE, errors, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    if (!g.rank) {
        printf("Max absolute error: %.10e\n", errors[0]);
        printf("Max relative error: %.10e\n", errors[1]);
        if (errors[1] > 1e-6) printf("Validation failed: relative error too large\n");
    }
    return errors[1] <= 1e-6;
}

int run(int argc, char** argv) {
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    int n = 512;
    bool check = false, results = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            n = atoi(argv[++i]);
            if (n < 0) {
                if (!rank) printf("Invalid matrix size\n");
                return 1;
            }
        } else if (strcmp(argv[i], "-v") == 0) {
            check = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            results = true;
        } else {
            bool help = strcmp(argv[i], "-h") == 0;
            if (!rank) {
                if (!help) printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            return help ? 0 : 1;
        }
    }

    Grid g(n);
    if (!rank) {
        printf("Cholesky Decomposition Benchmark\n");
        printf("Matrix size: %d x %d\n", n, n);
        printf("Validation: %s\n", check ? "enabled" : "disabled");
        printf("Generating positive definite matrix...\n");
    }
    Panel panel(g);
    Matrix original(size_t(g.height)*g.width*area), L(original.size());
    generateRandom(g, L);
    for (int k = 0; k < g.blocks; ++k)
        panel.update(L, original, k, 0);
    for (int k = g.col; k < g.blocks; k += g.cols)
        if (k % g.rows == g.row)
            for (int d = 0; d < g.extent(k); ++d)
                original[g.offset(k,k) + d*B+d] += n;
    // Reuse the random matrix storage for partial dot products and final L.
    std::fill(L.begin(), L.end(), 0.0);

    if (!rank) printf("Computing Cholesky decomposition...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    bool success = factor(g, original, L, panel);
    double elapsed = MPI_Wtime() - start, seconds;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (!success) {
        if (!rank) printf("Cholesky decomposition failed\n");
        return 1;
    }
    if (!rank) {
        printf("Computation time: %ld ms\n", long(seconds * 1000));
        printf("Performance: %.3f GFLOPS\n", seconds ? double(n)*n*n / (3e9*seconds) : 0.0);
    }
    if (results) printFactor(g, L);
    if (check) {
        if (!rank) printf("Validating result...\n");
        bool valid = validate(g, L, original, panel);
        if (!rank) printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
        return valid ? 0 : 1;
    }
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int status = run(argc, argv);
    MPI_Finalize();
    return status;
}
