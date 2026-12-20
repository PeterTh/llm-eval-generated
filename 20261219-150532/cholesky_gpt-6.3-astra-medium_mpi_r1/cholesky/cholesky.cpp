#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mpi.h>
#include <vector>

#include "../common/results_output.hpp"

namespace {
constexpr int B = 48;
constexpr int elements = B * B;

// Column-major tiles, zero padded at the edges.
struct alignas(64) Tile {
    double col[B][B];
};
static_assert(sizeof(Tile) == elements * sizeof(double));
using Matrix = std::vector<Tile>;

// Number of indices in [0,end) owned by a given cyclic coordinate.
int count(int end, int coord, int stride) { return (end + stride - 1 - coord) / stride; }

struct Grid {
    int rank, rows, cols, row, col, blocks, nr, nc;
    MPI_Comm horizontal, vertical;

    Grid(int id, size_t n) : rank(id), blocks((n + B - 1) / B) {
        int size, dims[2] = {};
        MPI_Comm_size(MPI_COMM_WORLD, &size);
        MPI_Dims_create(size, 2, dims);
        rows = dims[0];
        cols = dims[1];
        row = rank / cols;
        col = rank % cols;
        nr = count(blocks, row, rows);
        nc = count(blocks, col, cols);
        MPI_Comm_split(MPI_COMM_WORLD, row, col, &horizontal);
        MPI_Comm_split(MPI_COMM_WORLD, col, row, &vertical);
    }
    ~Grid() {
        MPI_Comm_free(&horizontal);
        MPI_Comm_free(&vertical);
    }
    int owner(int i, int j) const { return (i % rows) * cols + j % cols; }
    size_t index(int i, int j) const { return size_t(j / cols) * nr + i / rows; }
    Matrix matrix() const { return Matrix(size_t(nr) * nc); }
};

// Retain the scalar cleanup of the original compiler-vectorized dot products.
#if defined(__GNUC__) && !defined(__clang__) && defined(__AVX__) && defined(__FMA__)
constexpr int lanes = 4;
#else
constexpr int lanes = 1;
#endif

// Accumulate X Y^T in increasing inner-index order. Vectorize independent
// entries instead of reassociating the terms of a dot product.
void multiplyAdd(Tile &dst, const Tile &x, const Tile &y, int width) {
    const int bulk = width - width % lanes;
    for (int j = 0; j < B; j += 4) {
        for (int i = 0; i < B; i += 8) {
            double acc[4][8];
            for (int c = 0; c < 4; ++c)
                std::copy_n(dst.col[j + c] + i, 8, acc[c]);
            for (int k = 0; k < bulk; ++k)
                for (int c = 0; c < 4; ++c)
                    for (int r = 0; r < 8; ++r)
                        acc[c][r] += x.col[k][i + r] * y.col[k][j + c];
            for (int k = bulk; k < width; ++k)
                for (int c = 0; c < 4; ++c)
                    for (int r = 0; r < 8; ++r)
                        acc[c][r] = std::fma(x.col[k][i + r], y.col[k][j + c], acc[c][r]);
            for (int c = 0; c < 4; ++c)
                std::copy_n(acc[c], 8, dst.col[j + c] + i);
        }
    }
}

// Broadcast the local part of block column k along process rows. Within
// each process column, collect just the tiles needed as right operands.
struct Panel {
    Matrix receive, right, send;
    Tile *left = nullptr, *operand = nullptr;
    std::vector<int> counts, offsets, position;

    explicit Panel(const Grid &g)
        : receive(g.nr), right(g.nc), send(g.rows == g.cols ? 0 : g.nc), counts(g.rows), offsets(g.rows),
          position(g.nc) {}

    void exchange(const Grid &g, Matrix &a, int k, int first) {
        int begin = count(first, g.row, g.rows);
        if (begin < g.nr) {
            Tile *data = g.col == k % g.cols ? &a[g.index(g.row, k)] : receive.data();
            left = data;
            MPI_Bcast(data + begin, (g.nr - begin) * elements, MPI_DOUBLE, k % g.cols, g.horizontal);
        }
        int start = count(first, g.col, g.cols);
        if (start == g.nc) return;
        // On square grids all right operands already reside on one rank.
        if (g.rows == g.cols) {
            Tile *data = g.row == g.col ? left : right.data();
            MPI_Bcast(data + start, (g.nc - start) * elements, MPI_DOUBLE, g.col, g.vertical);
            operand = data;
            for (int t = start; t < g.nc; ++t)
                position[t] = t;
            return;
        }
        operand = right.data();
        std::fill(counts.begin(), counts.end(), 0);
        for (int t = start; t < g.nc; ++t) {
            int j = g.col + t * g.cols;
            int source = j % g.rows;
            if (source == g.row) send[counts[source] / elements] = left[j / g.rows];
            counts[source] += elements;
        }
        offsets[0] = 0;
        for (int r = 1; r < g.rows; ++r)
            offsets[r] = offsets[r - 1] + counts[r - 1];
        MPI_Allgatherv(send.data(), counts[g.row], MPI_DOUBLE, right.data(), counts.data(),
                       offsets.data(), MPI_DOUBLE, g.vertical);
        for (int t = start; t < g.nc; ++t) {
            int source = (g.col + t * g.cols) % g.rows;
            position[t] = offsets[source] / elements;
            offsets[source] += elements;
        }
    }

    void update(const Grid &g, Matrix &sums, int first, int width) const {
        for (int j = g.col + count(first, g.col, g.cols) * g.cols; j < g.blocks; j += g.cols)
            for (int i = g.row + count(j, g.row, g.rows) * g.rows; i < g.blocks; i += g.rows)
                multiplyAdd(sums[g.index(i, j)], left[i / g.rows], operand[position[j / g.cols]], width);
    }
};

int extent(size_t n, int k) { return std::min<size_t>(B, n - size_t(k) * B); }

#ifdef __GLIBC__
// glibc rand_r advances its unsigned linear congruential state three times
// per call. Square the affine map to skip directly to a tile's row segment.
unsigned seedAt(size_t offset) {
    unsigned seed = 42, multiplier = 1103515245u, increment = 12345u;
    for (size_t steps = 3 * offset; steps; steps >>= 1) {
        if (steps & 1) seed = multiplier * seed + increment;
        increment *= multiplier + 1;
        multiplier *= multiplier;
    }
    return seed;
}
#endif

void generate(const Grid &g, Matrix &a, size_t n, Panel &panel) {
    Matrix random = g.matrix();
#ifdef __GLIBC__
    for (int i = g.row; i < g.blocks; i += g.rows)
        for (int j = g.col; j < g.blocks; j += g.cols) {
            Tile &tile = random[g.index(i, j)];
            for (int r = 0; r < extent(n, i); ++r) {
                unsigned seed = seedAt((size_t(i) * B + r) * n + j * B);
                for (int c = 0; c < extent(n, j); ++c)
                    tile.col[c][r] = rand_r(&seed) / double(RAND_MAX) - 0.5;
            }
        }
#else
    // Other C libraries may use a different recurrence. Stream one block
    // row at a time to preserve the native rand_r sequence.
    Matrix strip(g.rank == 0 ? g.blocks : 0);
    unsigned seed = 42;
    for (int i = 0; i < g.blocks; ++i) {
        if (!g.rank) {
            for (int r = 0; r < extent(n, i); ++r)
                for (size_t j = 0; j < n; ++j)
                    strip[j / B].col[j % B][r] = rand_r(&seed) / double(RAND_MAX) - 0.5;
        }
        for (int j = 0; j < g.blocks; ++j) {
            int dest = g.owner(i, j);
            if (!g.rank && dest) MPI_Send(&strip[j], elements, MPI_DOUBLE, dest, 0, MPI_COMM_WORLD);
            if (g.rank == dest) {
                Tile &tile = random[g.index(i, j)];
                if (!dest)
                    tile = strip[j];
                else
                    MPI_Recv(&tile, elements, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            }
        }
    }
#endif
    for (int k = 0; k < g.blocks; ++k) {
        panel.exchange(g, random, k, 0);
        panel.update(g, a, 0, extent(n, k));
    }
    for (int k = 0; k < g.blocks; ++k) {
        if (g.rank == g.owner(k, k))
            for (int d = 0; d < extent(n, k); ++d)
                a[g.index(k, k)].col[d][d] += n;
    }
}

// The diagonal block aliases x during factorization. Previous block
// products are kept separately so each entry uses just one subtraction.
int solve(Tile &x, Tile &sums, const Tile &diagonal, int height, int width) {
    const bool pivot = &x == &diagonal;
    for (int j = 0; j < width; ++j) {
        int start = pivot ? j : 0;
        int bulk = j - j % lanes;
        for (int k = 0; k < bulk; ++k)
            for (int i = start; i < height; ++i)
                sums.col[j][i] += x.col[k][i] * diagonal.col[k][j];
        for (int k = bulk; k < j; ++k)
            for (int i = start; i < height; ++i)
                sums.col[j][i] = std::fma(x.col[k][i], diagonal.col[k][j], sums.col[j][i]);
        if (pivot) {
            std::fill_n(x.col[j], j, 0.0);
            double value = x.col[j][j] - sums.col[j][j];
            if (value <= 0.0) return j;
            x.col[j][j] = std::sqrt(value);
            ++start;
        }
        for (int i = start; i < height; ++i)
            x.col[j][i] = (x.col[j][i] - sums.col[j][i]) / diagonal.col[j][j];
    }
    return -1;
}

bool factor(const Grid &g, Matrix &a, Matrix &sums, size_t n, Panel &panel) {
    Tile diagonal;
    for (int k = 0; k < g.blocks; ++k) {
        const int width = extent(n, k);
        if (g.rank == g.owner(k, k)) {
            size_t idx = g.index(k, k);
            int bad = solve(a[idx], sums[idx], a[idx], width, width);
            diagonal = a[idx];
            if (bad >= 0) diagonal.col[0][0] = -1 - bad;
        }
        MPI_Bcast(&diagonal, elements, MPI_DOUBLE, g.owner(k, k), MPI_COMM_WORLD);
        if (diagonal.col[0][0] < 0) {
            if (!g.rank)
                printf("Error: Matrix is not positive definite at diagonal element %d\n",
                       k * B - 1 - int(diagonal.col[0][0]));
            return false;
        }
        if (g.col == k % g.cols)
            for (int i = g.row + count(k + 1, g.row, g.rows) * g.rows; i < g.blocks; i += g.rows) {
                size_t idx = g.index(i, k);
                solve(a[idx], sums[idx], diagonal, extent(n, i), width);
            }
        panel.exchange(g, a, k, k + 1);
        panel.update(g, sums, k + 1, width);
    }
    return true;
}

bool validateFactor(const Grid &g, Matrix &a, const Matrix &original, Matrix &sums, size_t n,
                    Panel &panel) {
    std::fill(sums.begin(), sums.end(), Tile{});
    for (int k = 0; k < g.blocks; ++k) {
        panel.exchange(g, a, k, k);
        panel.update(g, sums, k, extent(n, k));
    }
    double errors[2] = {};
    for (int j = g.col; j < g.blocks; j += g.cols)
        for (int i = g.row; i < g.blocks; i += g.rows) {
            if (i < j) continue;
            size_t idx = g.index(i, j);
            for (int c = 0; c < extent(n, j); ++c)
                for (int r = i == j ? c : 0; r < extent(n, i); ++r) {
                    double ref = original[idx].col[c][r];
                    double err = std::abs(sums[idx].col[c][r] - ref);
                    errors[0] = std::max(errors[0], err);
                    errors[1] = std::max(errors[1], err / (std::abs(ref) + 1e-10));
                }
        }
    MPI_Allreduce(MPI_IN_PLACE, errors, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    bool valid = errors[1] <= 1e-6;
    if (!g.rank) {
        printf("Max absolute error: %.10e\n", errors[0]);
        printf("Max relative error: %.10e\n", errors[1]);
        if (!valid) printf("Validation failed: relative error too large\n");
        printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
    }
    return valid;
}

void output(const Grid &g, const Matrix &a, size_t n) {
    std::vector<double> result(g.rank ? 0 : n * n);
    Tile buffer;
    for (int i = 0; i < g.blocks; ++i)
        for (int j = 0; j <= i; ++j) {
            int owner = g.owner(i, j);
            if (!g.rank) {
                if (owner)
                    MPI_Recv(&buffer, elements, MPI_DOUBLE, owner, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                const Tile &tile = owner ? buffer : a[g.index(i, j)];
                for (int r = 0; r < extent(n, i); ++r)
                    for (int c = 0; c < extent(n, j); ++c)
                        result[(size_t(i) * B + r) * n + j * B + c] = tile.col[c][r];
            } else if (owner == g.rank) {
                MPI_Send(&a[g.index(i, j)], elements, MPI_DOUBLE, 0, 1, MPI_COMM_WORLD);
            }
        }
    if (!g.rank) print_results(result, "CholeskyL");
}

void printUsage(const char *progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -n <num>     Matrix size (default: 512)\n");
    printf("  -v           Enable validation\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

int run(int argc, char **argv, int rank) {
    size_t n = 512;
    bool validate = false;
    bool printResults = false;

    // Parse command line arguments
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            n = atoi(argv[++i]);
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

    Grid grid(rank, n);
    Panel panel(grid);
    if (!rank) {
        printf("Cholesky Decomposition Benchmark\n");
        printf("Matrix size: %zu x %zu\n", n, n);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Generating positive definite matrix...\n");
    }
    Matrix a = grid.matrix();
    generate(grid, a, n, panel);
    Matrix original;
    if (validate) original = a;
    Matrix sums = grid.matrix();
    if (!rank) printf("Computing Cholesky decomposition...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    bool success = factor(grid, a, sums, n, panel);
    double elapsed = MPI_Wtime() - start, seconds = 0;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (!success) {
        if (!rank) printf("Cholesky decomposition failed\n");
        return 1;
    }
    if (!rank) {
        printf("Computation time: %ld ms\n", long(seconds * 1000));
        printf("Performance: %.3f GFLOPS\n", double(n) * n * n / (3e9 * seconds));
    }
    if (printResults) output(grid, a, n);
    if (validate) {
        if (!rank) printf("Validating result...\n");
        if (!validateFactor(grid, a, original, sums, n, panel)) return 1;
    }
    return 0;
}
} // namespace

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    int status = run(argc, argv, rank);
    MPI_Finalize();
    return status;
}
