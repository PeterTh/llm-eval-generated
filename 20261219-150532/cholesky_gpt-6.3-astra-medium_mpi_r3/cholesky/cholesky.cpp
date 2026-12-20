#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <mpi.h>
#ifdef __AVX__
#include <immintrin.h>
#endif

#include "../common/results_output.hpp"

namespace {
constexpr size_t block = 16;

// Consecutive blocks go to successive ranks. Local rows stay in global order.
struct Layout {
    size_t n, rank, ranks;

    int owner(size_t first) const { return (first / block) % ranks; }

    // Number of local rows strictly before global row end.
    size_t before(size_t end) const {
        const size_t cycle = block * ranks;
        const size_t extra = end % cycle;
        return end / cycle * block +
               (extra > rank * block ? std::min(block, extra - rank * block) : 0);
    }
};

// Keep the scalar remainder of each dot product fused on FMA machines,
// while the vectorized bulk uses separately rounded products and sums.
double dotTail(double sum, const double* x, const double* y, size_t count) {
    for (size_t k = 0; k < count; ++k) {
#ifdef FP_FAST_FMA
        sum = std::fma(x[k], y[k], sum);
#else
        sum += x[k] * y[k];
#endif
    }
    return sum;
}

// Compute several rows against a transposed panel. Independent columns
// occupy SIMD lanes, so every dot product visits k in its original order.
template<size_t rows>
inline void products(const double* x, size_t stride, const double* panel,
                     size_t depth, double (&sums)[rows][block]) {
#ifdef __AVX__
    constexpr size_t vectors = block / 4;
    __m256d accum[rows][vectors] = {};
    for (size_t k = 0; k < depth; ++k) {
        for (size_t r = 0; r < rows; ++r) {
            const __m256d a = _mm256_set1_pd(x[r * stride + k]);
            for (size_t v = 0; v < vectors; ++v) {
                const __m256d b = _mm256_loadu_pd(panel + k * block + v * 4);
                accum[r][v] = _mm256_add_pd(accum[r][v], _mm256_mul_pd(a, b));
            }
        }
    }
    for (size_t r = 0; r < rows; ++r)
        for (size_t v = 0; v < vectors; ++v)
            _mm256_storeu_pd(sums[r] + v * 4, accum[r][v]);
#else
    for (size_t k = 0; k < depth; ++k) {
        for (size_t r = 0; r < rows; ++r) {
            const double a = x[r * stride + k];
            for (size_t j = 0; j < block; ++j)
                sums[r][j] += a * panel[k * block + j];
        }
    }
#endif
}

template<class Consume>
void multiplyPanel(const double* x, size_t stride, size_t count,
                   const double* panel, size_t depth, Consume consume) {
    size_t i = 0;
    for (; i + 2 <= count; i += 2) {
        alignas(64) double sums[2][block] = {};
        products(x + i * stride, stride, panel, depth, sums);
        for (size_t r = 0; r < 2; ++r)
            consume(i + r, sums[r]);
    }
    for (; i < count; ++i) {
        alignas(64) double sums[1][block] = {};
        products(x + i * stride, stride, panel, depth, sums);
        consume(i, sums[0]);
    }
}

void pack(double* panel, const double* rows, size_t stride, size_t width, size_t depth) {
    for (size_t j = 0; j < width; ++j)
        for (size_t k = 0; k < depth; ++k)
            panel[k * block + j] = rows[j * stride + k];
}

// Stream the original rand_r sequence to the owners without replicating B.
void generate(const Layout& d, std::vector<double>& a) {
    std::vector<double> b(a.size()), panel(block * d.n);
    unsigned int seed = 42;
    for (size_t p = 0; p < d.n; p += block) {
        const int owner = d.owner(p);
        const size_t len = std::min(block, d.n - p) * d.n;
        if (d.rank == 0) {
            double* dst = owner ? panel.data() : b.data() + d.before(p) * d.n;
            for (size_t i = 0; i < len; ++i)
                dst[i] = rand_r(&seed) / double(RAND_MAX) - 0.5;
            if (owner)
                MPI_Send(dst, len, MPI_DOUBLE, owner, 0, MPI_COMM_WORLD);
        } else if (d.rank == size_t(owner)) {
            MPI_Recv(b.data() + d.before(p) * d.n, len, MPI_DOUBLE, 0, 0,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }
    }

    // Only the lower triangle of B B^T + n I is needed.
    for (size_t p = 0; p < d.n; p += block) {
        const size_t width = std::min(block, d.n - p);
        const size_t start = d.before(p);
        const int owner = d.owner(p);
        if (d.rank == size_t(owner))
            pack(panel.data(), b.data() + start * d.n, d.n, width, d.n);
        MPI_Bcast(panel.data(), block * d.n, MPI_DOUBLE, owner, MPI_COMM_WORLD);
        if (start == d.before(d.n)) continue;
        const size_t depth = d.n - d.n % 4;
        multiplyPanel(b.data() + start * d.n, d.n, d.before(d.n) - start,
                      panel.data(), depth, [&](size_t i, double* sums) {
            const size_t offset = (start + i) * d.n;
            const size_t cols = d.rank == size_t(owner) ? std::min(i + 1, width) : width;
            for (size_t j = 0; j < cols; ++j) {
                double sum = sums[j];
                for (size_t k = depth; k < d.n; ++k)
                    sum = dotTail(sum, &b[offset + k], &panel[k * block + j], 1);
                a[offset + p + j] = sum;
            }
            if (d.rank == size_t(owner) && i < width)
                a[offset + p + i] += d.n;
        });
    }
}

// Complete a row using the small triangular system inside this panel.
bool solveRow(double* row, const double* diag, size_t stride, double* sums,
              size_t cols, bool diagonal) {
    for (size_t j = 0; j < cols; ++j) {
        const double* pivot = diagonal && j + 1 == cols ? row : diag + j * stride;
        const size_t bulk = j - j % 4;
        double sum = sums[j];
        for (size_t k = 0; k < bulk; ++k)
            sum += row[k] * pivot[k];
        sum = dotTail(sum, row + bulk, pivot + bulk, j - bulk);
        const double val = row[j] - sum;
        if (diagonal && j + 1 == cols) {
            if (val <= 0.0) return false;
            row[j] = std::sqrt(val);
        } else {
            row[j] = val / pivot[j];
        }
    }
    return true;
}

// The owner factors the diagonal block and shares it with its row prefixes.
void beginPanel(const Layout& d, std::vector<double>& a, size_t p,
                double* panel, MPI_Request& request) {
    const size_t width = std::min(block, d.n - p);
    const int owner = d.owner(p);
    if (d.rank == size_t(owner)) {
        double* diag = panel + p * block;
        double* rows = a.data() + d.before(p) * d.n;
        pack(panel, rows, d.n, width, p);
        bool failed = false;
        multiplyPanel(rows, d.n, width, panel, p, [&](size_t i, double* sums) {
            if (failed) return;
            double* row = rows + i * d.n + p;
            if (!solveRow(row, diag, block, sums, i + 1, true)) {
                diag[i * block + i] = -1.0;
                failed = true;
                return;
            }
            std::copy_n(row, i + 1, diag + i * block);
        });
    }
    MPI_Ibcast(panel, (p + width) * block, MPI_DOUBLE, owner, MPI_COMM_WORLD, &request);
}

bool choleskyDecomposition(const Layout& d, std::vector<double>& a) {
    if (!d.n) return true;
    std::vector<double> panel(block * d.n), next(block * d.n);
    MPI_Request request;
    beginPanel(d, a, 0, panel.data(), request);
    for (size_t p = 0; p < d.n; p += block) {
        const size_t width = std::min(block, d.n - p);
        MPI_Wait(&request, MPI_STATUS_IGNORE);
        const double* diag = panel.data() + p * block;
        for (size_t i = 0; i < width; ++i) {
            if (diag[i * block + i] < 0.0) {
                if (!d.rank)
                    printf("Error: Matrix is not positive definite at diagonal element %zu\n", p + i);
                return false;
            }
        }
        const size_t q = p + width;
        if (q == d.n) break;
        auto update = [&](size_t first, size_t end) {
            if (first == end) return;
            double* rows = a.data() + first * d.n;
            multiplyPanel(rows, d.n, end - first, panel.data(), p,
                          [&](size_t i, double* sums) {
                solveRow(rows + i * d.n + p, diag, block, sums, width, false);
            });
        };
        // Finish the next owner's diagonal rows first. Its broadcast can
        // then progress while all ranks work on the rest of this panel.
        const size_t split = d.before(std::min(q + block, d.n));
        update(d.before(q), split);
        beginPanel(d, a, q, next.data(), request);
        update(split, d.before(d.n));
        panel.swap(next);
    }
    return true;
}

bool validateCholesky(const Layout& d, const std::vector<double>& a,
                      const std::vector<double>& original) {
    double errors[2] = {};
    std::vector<double> panel(block * d.n);
    for (size_t p = 0; p < d.n; p += block) {
        const size_t width = std::min(block, d.n - p);
        const size_t start = d.before(p);
        const int owner = d.owner(p);
        if (d.rank == size_t(owner))
            pack(panel.data(), a.data() + start * d.n, d.n, width, p + width);
        MPI_Bcast(panel.data(), (p + width) * block, MPI_DOUBLE, owner, MPI_COMM_WORLD);
        if (start == d.before(d.n)) continue;
        // Symmetry makes the other half redundant. Remaining terms are zero.
        const size_t depth = (p + width) / 4 * 4;
        multiplyPanel(a.data() + start * d.n, d.n, d.before(d.n) - start,
                      panel.data(), depth, [&](size_t i, double* sums) {
            const size_t offset = (start + i) * d.n;
            const size_t cols = d.rank == size_t(owner) ? std::min(i + 1, width) : width;
            for (size_t j = 0; j < cols; ++j) {
                double sum = sums[j];
                for (size_t k = depth; k < p + width; ++k)
                    sum = dotTail(sum, &a[offset + k], &panel[k * block + j], 1);
                const double ref = original[offset + p + j];
                const double error = std::abs(sum - ref);
                errors[0] = std::max(errors[0], error);
                errors[1] = std::max(errors[1], error / (std::abs(ref) + 1e-10));
            }
        });
    }
    MPI_Allreduce(MPI_IN_PLACE, errors, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    if (!d.rank) {
        printf("Max absolute error: %.10e\n", errors[0]);
        printf("Max relative error: %.10e\n", errors[1]);
        if (errors[1] > 1e-6)
            printf("Validation failed: relative error too large\n");
    }
    return errors[1] <= 1e-6;
}

void report(const Layout& d, const std::vector<double>& a) {
    std::vector<double> full(d.rank ? 0 : d.n * d.n);
    for (size_t p = 0; p < d.n; p += block) {
        const int owner = d.owner(p);
        const size_t len = std::min(block, d.n - p) * d.n;
        if (d.rank == size_t(owner)) {
            const double* src = a.data() + d.before(p) * d.n;
            if (owner)
                MPI_Send(src, len, MPI_DOUBLE, 0, 1, MPI_COMM_WORLD);
            else
                std::copy_n(src, len, full.data() + p * d.n);
        } else if (!d.rank) {
            MPI_Recv(full.data() + p * d.n, len, MPI_DOUBLE, owner, 1,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }
    }
    if (!d.rank) print_results(full, "CholeskyL");
}

void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -n <num>     Matrix size (default: 512)\n");
    printf("  -v           Enable validation\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

int run(int argc, char** argv, int rank, int ranks) {
    size_t n = 512;
    bool validate = false, printResults = false;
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
            if (!rank) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            return 1;
        }
    }

    if (!rank) {
        printf("Cholesky Decomposition Benchmark\n");
        printf("Matrix size: %zu x %zu\n", n, n);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Generating positive definite matrix...\n");
    }
    const Layout d{n, size_t(rank), size_t(ranks)};
    std::vector<double> a(d.before(n) * n), original;
    generate(d, a);
    if (validate) original = a;

    if (!rank) printf("Computing Cholesky decomposition...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    const bool success = choleskyDecomposition(d, a);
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
        printf("Performance: %.3f GFLOPS\n", ops / seconds / 1e9);
    }
    if (printResults) report(d, a);
    if (validate) {
        if (!rank) printf("Validating result...\n");
        const bool valid = validateCholesky(d, a, original);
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
