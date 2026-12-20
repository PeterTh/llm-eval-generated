#include <algorithm>
#include <mpi.h>
#ifdef __AVX__
#include <immintrin.h>
#endif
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
constexpr int B = 32;
constexpr int elements = B * B;
struct alignas(64) Tile {
    double a[B][B];
};
static_assert(sizeof(Tile) == elements * sizeof(double));

struct Grid {
    int rank, rows, cols, row, col, n, blocks;
    MPI_Comm horizontal, vertical;
    MPI_Datatype tile;

    explicit Grid(int size) : n(size), blocks(size / B + (size % B != 0)) {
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
        MPI_Type_contiguous(elements, MPI_DOUBLE, &tile);
        MPI_Type_commit(&tile);
    }
    ~Grid() {
        MPI_Type_free(&tile);
        MPI_Comm_free(&horizontal);
        MPI_Comm_free(&vertical);
    }
    int owner(int i, int j) const { return (i % rows) * cols + j % cols; }
    int width(int i) const { return std::min(B, n - i * B); }
    int localRows() const { return (blocks + rows - 1 - row) / rows; }
    int localCols() const { return (blocks + cols - 1 - col) / cols; }
};

// Each rank packs only its own lower triangular tiles.
struct Matrix {
    const Grid& g;
    std::vector<size_t> offsets;
    std::vector<Tile> data;

    explicit Matrix(const Grid& grid) : g(grid), offsets(1, 0) {
        for (int i = g.row; i < g.blocks; i += g.rows)
            offsets.push_back(offsets.back() + (i + g.cols - g.col) / g.cols);
        data.resize(offsets.back());
    }
    Tile& operator()(int i, int j) {
        return data[offsets[i / g.rows] + j / g.cols];
    }
};

// Match the native dot product's separate vector multiplies and adds, with
// fused scalar operations for the remaining terms on FMA-capable targets.
inline int bulk(int length) {
#if defined(__AVX__) && defined(__FMA__) && defined(__GNUC__) && !defined(__clang__)
    return length - length % 4;
#else
    return length;
#endif
}

// Accumulate independent outputs in SIMD lanes, keeping k in increasing order.
void product(Tile& c, const Tile& x, const Tile& yt, int length) {
    const int limit = bulk(length);
#ifdef __AVX__
    // Eight accumulators hide add latency and fit in the AVX register file.
    for (int i = 0; i < B; i += 4) {
        for (int j = 0; j < B; j += 8) {
            __m256d lo[4], hi[4];
            for (int r = 0; r < 4; ++r) {
                lo[r] = _mm256_load_pd(&c.a[i+r][j]);
                hi[r] = _mm256_load_pd(&c.a[i+r][j+4]);
            }
            for (int k = 0; k < limit; ++k) {
                auto y0 = _mm256_load_pd(&yt.a[k][j]);
                auto y1 = _mm256_load_pd(&yt.a[k][j+4]);
                for (int r = 0; r < 4; ++r) {
                    auto v = _mm256_broadcast_sd(&x.a[i+r][k]);
                    lo[r] = _mm256_add_pd(lo[r], _mm256_mul_pd(v, y0));
                    hi[r] = _mm256_add_pd(hi[r], _mm256_mul_pd(v, y1));
                }
            }
            for (int r = 0; r < 4; ++r) {
                _mm256_store_pd(&c.a[i+r][j], lo[r]);
                _mm256_store_pd(&c.a[i+r][j+4], hi[r]);
            }
        }
    }
#else
    for (int i = 0; i < B; ++i)
        for (int k = 0; k < limit; ++k)
            for (int j = 0; j < B; ++j)
                c.a[i][j] += x.a[i][k] * yt.a[k][j];
#endif
    for (int k = limit; k < length; ++k)
        for (int i = 0; i < B; ++i)
            for (int j = 0; j < B; ++j)
                c.a[i][j] = std::fma(x.a[i][k], yt.a[k][j], c.a[i][j]);
}

// Broadcast the panel along process rows. Redistribute its transpose down
// process columns. On square grids each column has just one source.
struct Panel {
    const Grid& g;
    std::vector<Tile> left, right, send;
    std::vector<int> counts, starts, index;

    explicit Panel(const Grid& grid) : g(grid), left(g.localRows()),
        right(g.localCols()), send(g.localCols()), counts(g.rows),
        starts(g.rows), index(g.localCols()) {}

    void update(Matrix& target, int k, int first) {
        int begin = (first + g.rows - 1 - g.row) / g.rows;
        int count = g.localRows() - begin;
        if (count)
            MPI_Bcast(left.data() + begin, count, g.tile, k % g.cols, g.horizontal);

        std::fill(counts.begin(), counts.end(), 0);
        int start = (first + g.cols - 1 - g.col) / g.cols;
        for (int t = start; t < g.localCols(); ++t) {
            int j = t * g.cols + g.col;
            int source = j % g.rows;
            index[t] = counts[source]++;
            if (source == g.row) {
                Tile& dst = send[index[t]];
                const Tile& src = left[j / g.rows];
                for (int r = 0; r < B; ++r)
                    for (int s = 0; s < B; ++s)
                        dst.a[s][r] = src.a[r][s];
            }
        }
        int total = 0, sources = 0, root = 0;
        for (int r = 0; r < g.rows; ++r) {
            starts[r] = total;
            total += counts[r];
            if (counts[r]) {
                ++sources;
                root = r;
            }
        }
        if (!total) return;
        if (sources == 1) {
            if (g.row == root) right.swap(send);
            MPI_Bcast(right.data(), total, g.tile, root, g.vertical);
        } else {
            MPI_Allgatherv(send.data(), counts[g.row], g.tile, right.data(),
                           counts.data(), starts.data(), g.tile, g.vertical);
        }

        for (int t = start; t < g.localCols(); ++t) {
            int j = t * g.cols + g.col;
            const Tile& y = right[starts[j % g.rows] + index[t]];
            for (int i = begin * g.rows + g.row; i < g.blocks; i += g.rows)
                if (i >= j) product(target(i,j), left[i / g.rows], y, g.width(k));
        }
    }
};

// Stream one block row at a time to preserve rand_r's sequence without
// allocating a full random matrix on the generating rank.
void generate(Matrix& a, Panel& panel) {
    const Grid& g = a.g;
    std::vector<Tile> random(size_t(g.localRows()) * g.localCols());
    std::vector<Tile> buffer(g.rank == 0 ? g.blocks : 0);
    std::vector<int> offsets(g.cols + 1);
    for (int c = 0; c < g.cols; ++c)
        offsets[c+1] = offsets[c] + (g.blocks + g.cols - 1 - c) / g.cols;
    unsigned seed = 42;
    for (int i = 0; i < g.blocks; ++i) {
        if (g.rank == 0) {
            for (int r = 0; r < g.width(i); ++r)
                for (int j = 0; j < g.blocks; ++j) {
                    Tile& tile = buffer[offsets[j % g.cols] + j / g.cols];
                    for (int s = 0; s < g.width(j); ++s)
                        tile.a[r][s] = rand_r(&seed) / double(RAND_MAX) - 0.5;
                }
            for (int c = 0; c < g.cols; ++c) {
                int dest = g.owner(i,c);
                int count = offsets[c+1] - offsets[c];
                if (!count) continue;
                if (dest == 0)
                    std::copy_n(buffer.data() + offsets[c], count,
                                random.data() + size_t(i / g.rows) * count);
                else
                    MPI_Send(buffer.data() + offsets[c], count, g.tile, dest, 0, MPI_COMM_WORLD);
            }
        } else if (i % g.rows == g.row && g.localCols()) {
            MPI_Recv(random.data() + size_t(i / g.rows) * g.localCols(), g.localCols(),
                     g.tile, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }
    }
    for (int k = 0; k < g.blocks; ++k) {
        if (g.col == k % g.cols)
            for (int t = 0; t < g.localRows(); ++t)
                panel.left[t] = random[size_t(t) * g.localCols() + k / g.cols];
        panel.update(a, k, 0);
    }
    for (int i = g.row; i < g.blocks; i += g.rows)
        if (i % g.cols == g.col)
            for (int r = 0; r < g.width(i); ++r)
                a(i,i).a[r][r] += g.n;
}

// A tile holds partial dot products until its panel is reached. Finish
// those sums before subtracting from A, then overwrite them with L.
int factorDiagonal(Tile& x, const Tile& a, int width) {
    for (int i = 0; i < width; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = x.a[i][j];
            int k = 0;
            for (; k < bulk(j); ++k)
                sum += x.a[i][k] * x.a[j][k];
            for (; k < j; ++k)
                sum = std::fma(x.a[i][k], x.a[j][k], sum);
            double value = a.a[i][j] - sum;
            if (i == j) {
                if (value <= 0.0) return i;
                x.a[i][j] = std::sqrt(value);
            } else {
                x.a[i][j] = value / x.a[j][j];
            }
        }
        std::fill(x.a[i] + i + 1, x.a[i] + B, 0.0);
    }
    return -1;
}

// Solve all independent rows together. Store the new columns contiguously
// while they are being reused, then restore row-major order for the panel.
void solvePanel(Tile& x, const Tile& a, const Tile& diagonal) {
    Tile columns;
    for (int j = 0; j < B; ++j) {
        alignas(64) double sums[B];
        for (int i = 0; i < B; ++i) sums[i] = x.a[i][j];
        int k = 0;
        for (; k < bulk(j); ++k)
            for (int i = 0; i < B; ++i)
                sums[i] += columns.a[k][i] * diagonal.a[j][k];
        for (; k < j; ++k)
            for (int i = 0; i < B; ++i)
                sums[i] = std::fma(columns.a[k][i], diagonal.a[j][k], sums[i]);
        for (int i = 0; i < B; ++i)
            columns.a[j][i] = (a.a[i][j] - sums[i]) / diagonal.a[j][j];
    }
    for (int i = 0; i < B; ++i)
        for (int j = 0; j < B; ++j)
            x.a[i][j] = columns.a[j][i];
}

bool factor(Matrix& a, Matrix& l, Panel& panel) {
    const Grid& g = a.g;
    for (int k = 0; k < g.blocks; ++k) {
        Tile diagonal;
        if (g.rank == g.owner(k,k)) {
            Tile& d = l(k,k);
            int failed = factorDiagonal(d, a(k,k), g.width(k));
            diagonal = d;
            // A valid first pivot is positive. Carry failure in the same broadcast.
            if (failed >= 0) diagonal.a[0][0] = -double(failed + 1);
        }
        MPI_Bcast(&diagonal, 1, g.tile, g.owner(k,k), MPI_COMM_WORLD);
        if (diagonal.a[0][0] < 0) {
            if (!g.rank)
                printf("Error: Matrix is not positive definite at diagonal element %d\n",
                       k * B + int(-diagonal.a[0][0]) - 1);
            return false;
        }
        if (g.col == k % g.cols) {
            for (int i = g.row; i < g.blocks; i += g.rows) {
                if (i <= k) continue;
                Tile& x = l(i,k);
                solvePanel(x, a(i,k), diagonal);
                panel.left[i / g.rows] = x;
            }
        }
        panel.update(l, k, k + 1);
    }
    return true;
}

bool validateCholesky(Matrix& a, Matrix& l, Panel& panel) {
    const Grid& g = a.g;
    Matrix reconstructed(g);
    for (int k = 0; k < g.blocks; ++k) {
        if (g.col == k % g.cols)
            for (int i = g.row; i < g.blocks; i += g.rows)
                if (i >= k) panel.left[i / g.rows] = l(i,k);
        panel.update(reconstructed, k, k);
    }
    double errors[2] = {};
    for (int i = g.row; i < g.blocks; i += g.rows)
        for (int j = g.col; j <= i; j += g.cols)
            for (int r = 0; r < g.width(i); ++r)
                for (int s = 0; s < g.width(j); ++s) {
                    double original = a(i,j).a[r][s];
                    double error = std::abs(reconstructed(i,j).a[r][s] - original);
                    errors[0] = std::max(errors[0], error);
                    errors[1] = std::max(errors[1], error / (std::abs(original) + 1e-10));
                }
    MPI_Allreduce(MPI_IN_PLACE, errors, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    if (!g.rank) {
        printf("Max absolute error: %.10e\n", errors[0]);
        printf("Max relative error: %.10e\n", errors[1]);
        if (errors[1] > 1e-6) printf("Validation failed: relative error too large\n");
    }
    return errors[1] <= 1e-6;
}

void printFactor(Matrix& l) {
    const Grid& g = l.g;
    std::vector<double> result(g.rank ? 0 : size_t(g.n) * g.n);
    for (int i = 0; i < g.blocks; ++i) {
        if (g.rank && i % g.rows != g.row) continue;
        for (int j = 0; j <= i; ++j) {
            int owner = g.owner(i,j);
            if (!g.rank) {
                Tile buffer;
                if (owner)
                    MPI_Recv(&buffer, 1, g.tile, owner, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                const Tile& tile = owner ? buffer : l(i,j);
                for (int r = 0; r < g.width(i); ++r)
                    std::copy_n(tile.a[r], g.width(j),
                                result.data() + size_t(i * B + r) * g.n + j * B);
            } else if (owner == g.rank) {
                MPI_Send(&l(i,j), 1, g.tile, 0, 1, MPI_COMM_WORLD);
            }
        }
    }
    if (!g.rank) print_results(result, "CholeskyL");
}

int run(int argc, char** argv) {
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    int n = 512;
    bool validate = false, printResults = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            n = atoi(argv[++i]);
            if (n < 0) {
                if (!rank) printUsage(argv[0]);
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
    Grid grid(n);
    Matrix a(grid);
    Panel panel(grid);
    generate(a, panel);
    Matrix l(grid);
    if (!rank) printf("Computing Cholesky decomposition...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    bool success = factor(a, l, panel);
    double elapsed = MPI_Wtime() - start, seconds = 0;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (!success) {
        if (!rank) printf("Cholesky decomposition failed\n");
        return 1;
    }
    if (!rank) {
        printf("Computation time: %ld ms\n", long(seconds * 1000));
        double ops = double(n) * n * n / 3.0;
        printf("Performance: %.3f GFLOPS\n", seconds > 0 ? ops / seconds / 1e9 : 0);
    }
    if (printResults) printFactor(l);
    if (validate) {
        if (!rank) printf("Validating result...\n");
        bool valid = validateCholesky(a, l, panel);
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
