#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../common/results_output.hpp"

#include <omp.h>

namespace {
constexpr size_t panel = 16;
constexpr size_t cols = 8;
constexpr size_t rows = 4;

// Limit the team when there are too few row groups to share effectively.
int teamSize(size_t n) {
    const size_t groups = std::max<size_t>(1, (n + 63) / 64);
    return std::min<size_t>(omp_get_max_threads(), groups);
}

// Transpose a strip so each SIMD load supplies eight independent dot products.
void pack(const double* a, size_t n, size_t width, size_t depth, double* packed) {
    for (size_t k = 0; k < depth; ++k) {
        for (size_t j = 0; j < cols; ++j)
            packed[k * cols + j] = j < width ? a[j * n + k] : 0.0;
    }
}

using Tile = double[rows][cols];

// Keep each sum in increasing k order. The original vectorized dot product
// rounds products separately in groups of four, then contracts its scalar tail.
inline void product(const double* a, size_t n, const double* packed, size_t depth, size_t height,
                    Tile& sums) {
    // Duplicate the last valid row for unused lanes in a partial tile.
    const double* x[rows];
    for (size_t r = 0; r < rows; ++r)
        x[r] = a + std::min(r, height - 1) * n;
    size_t k = 0;
    for (; k < depth / 4 * 4; ++k) {
        for (size_t r = 0; r < rows; ++r) {
#pragma omp simd
            for (size_t c = 0; c < cols; ++c)
                sums[r][c] += x[r][k] * packed[k * cols + c];
        }
    }
    for (; k < depth; ++k) {
        for (size_t r = 0; r < rows; ++r) {
#pragma omp simd
            for (size_t c = 0; c < cols; ++c)
                sums[r][c] = std::fma(x[r][k], packed[k * cols + c], sums[r][c]);
        }
    }
}

// Complete a dot product using only the columns inside the current panel.
inline double finish(double sum, const double* x, const double* y, size_t count) {
    size_t k = 0;
    for (; k < count / 4 * 4; ++k)
        sum += x[k] * y[k];
    for (; k < count; ++k)
        sum = std::fma(x[k], y[k], sum);
    return sum;
}

// Compute the lower triangle of a Gram matrix, sharing each packed strip
// across all its row groups. The final group may contain fewer than four rows.
template <class Store> void gram(const double* a, size_t n, bool triangular, Store store) {
#pragma omp parallel num_threads(teamSize(n))
    {
        std::vector<double> packed(n * cols);
#pragma omp for schedule(dynamic, 1)
        for (size_t j = 0; j < n; j += cols) {
            const size_t width = std::min(cols, n - j);
            const size_t depth = triangular ? j + width : n;
            pack(a + j * n, n, width, depth, packed.data());
            for (size_t i = j; i < n; i += rows) {
                Tile sums{};
                const size_t height = std::min(rows, n - i);
                product(a + i * n, n, packed.data(), depth, height, sums);
                for (size_t r = 0; r < height; ++r)
                    for (size_t c = 0; c < width && j + c <= i + r; ++c)
                        store(i + r, j + c, sums[r][c]);
            }
        }
    }
}
} // namespace

bool choleskyDecomposition(std::vector<double>& A, const size_t n) {
    double* a = A.data();
    std::vector<double> packed(n * panel), sums(n * panel);
    bool success = true;

#pragma omp parallel num_threads(teamSize(n))
    {
        for (size_t b = 0; b < n; b += panel) {
            const size_t end = std::min(n, b + panel);
            // Pack completed columns of the current block of rows.
#pragma omp for collapse(2) schedule(static)
            for (size_t j = b; j < end; j += cols)
                for (size_t k = 0; k < b; k += 64)
                    pack(a + j * n + k, n, std::min(cols, end - j), std::min(size_t(64), b - k),
                         packed.data() + (j - b) * b + k * cols);

            // Compute all contributions from previous panels in parallel.
#pragma omp for schedule(static)
            for (size_t i = b; i < n; i += rows) {
                const size_t height = std::min(rows, n - i);
                for (size_t j = b; j < end; j += cols) {
                    Tile tile{};
                    product(a + i * n, n, packed.data() + (j - b) * b, b, height, tile);
                    for (size_t r = 0; r < height; ++r)
                        std::copy_n(tile[r], cols, sums.data() + (i + r) * panel + (j - b));
                }
            }

            // Only the small diagonal block has sequential pivot dependencies.
#pragma omp single
            {
                for (size_t i = b; i < end && success; ++i) {
                    double* x = a + i * n + b;
                    for (size_t j = b; j <= i; ++j) {
                        const double sum = finish(sums[i * panel + (j - b)], x, a + j * n + b, j - b);
                        const double val = x[j - b] - sum;
                        if (j < i) {
                            x[j - b] = val / a[j * n + j];
                        } else if (val <= 0.0) {
                            printf("Error: Matrix is not positive definite at diagonal element %zu\n", j);
                            success = false;
                        } else {
                            x[j - b] = sqrt(val);
                        }
                    }
                }
            }
            if (!success)
                break;

            // Each remaining row now solves against the same diagonal block.
#pragma omp for schedule(static)
            for (size_t i = end; i < n; ++i) {
                double* x = a + i * n + b;
                for (size_t j = b; j < end; ++j) {
                    const double sum = finish(sums[i * panel + (j - b)], x, a + j * n + b, j - b);
                    x[j - b] = (x[j - b] - sum) / a[j * n + j];
                }
            }
        }

#pragma omp for schedule(static, 8)
        for (size_t i = 0; i < n; ++i)
            std::fill(a + i * n + i + 1, a + (i + 1) * n, 0.0);
    }
    return success;
}

// Generate a symmetric positive definite matrix
void generatePositiveDefiniteMatrix(std::vector<double>& A, const size_t n) {
    // Method: Create A = B * B^T where B is random
    // This guarantees A is positive semi-definite
    // Then add n times the identity to make it strictly positive definite

    std::vector<double> B(n * n);
    unsigned int seed = 42;

    // Generate random matrix B
    for (size_t i = 0; i < n * n; ++i) {
        B[i] = (rand_r(&seed) / (double)RAND_MAX) - 0.5;
    }

    gram(B.data(), n, false, [&](size_t i, size_t j, double value) { A[i * n + j] = A[j * n + i] = value; });

    // Add diagonal dominance to ensure positive definiteness
    for (size_t i = 0; i < n; ++i) {
        A[i * n + i] += n;
    }
}

bool validateCholesky(const std::vector<double>& L, const std::vector<double>& A_orig, const size_t n) {
    // Each column belongs to one worker, so these maxima need no locking.
    std::vector<double> absolute(n), relative(n);
    gram(L.data(), n, true, [&](size_t i, size_t j, double value) {
        const double error = fabs(value - A_orig[i * n + j]);
        absolute[j] = std::max(absolute[j], error);
        relative[j] = std::max(relative[j], error / (fabs(A_orig[i * n + j]) + 1e-10));
    });
    double maxError = 0.0, relError = 0.0;
    for (size_t j = 0; j < n; ++j) {
        maxError = std::max(maxError, absolute[j]);
        relError = std::max(relError, relative[j]);
    }

    printf("Max absolute error: %.10e\n", maxError);
    printf("Max relative error: %.10e\n", relError);

    // Check if error is within tolerance
    if (relError > 1e-6) {
        printf("Validation failed: relative error too large\n");
        return false;
    }

    return true;
}

void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -n <num>     Matrix size (default: 512)\n");
    printf("  -v           Enable validation\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

int main(int argc, char** argv) {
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
            printUsage(argv[0]);
            return 0;
        } else {
            printf("Unknown option: %s\n", argv[i]);
            printUsage(argv[0]);
            return 1;
        }
    }
    
    printf("Cholesky Decomposition Benchmark\n");
    printf("Matrix size: %zu x %zu\n", n, n);
    printf("Validation: %s\n", validate ? "enabled" : "disabled");
    
    // Allocate matrix
    std::vector<double> A(n * n);
    std::vector<double> A_orig;
    
    // Generate positive definite matrix
    printf("Generating positive definite matrix...\n");
    generatePositiveDefiniteMatrix(A, n);
    
    if (validate) {
        A_orig = A; // Save original for validation
    }
    
    // Perform Cholesky decomposition
    printf("Computing Cholesky decomposition...\n");
    auto start = std::chrono::high_resolution_clock::now();
    
    bool success = choleskyDecomposition(A, n);
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    
    if (!success) {
        printf("Cholesky decomposition failed\n");
        return 1;
    }
    
    printf("Computation time: %ld ms\n", duration.count());
    
    // Calculate GFLOPS (approximately n³/3 operations for Cholesky)
    double ops = (double)n * n * n / 3.0;
    double gflops = ops / std::chrono::duration<double>(end - start).count() / 1e9;
    printf("Performance: %.3f GFLOPS\n", gflops);
    
    // Print results for external validation
    if (printResults) {
        print_results(A, "CholeskyL");
    }
    
    // Validation
    if (validate) {
        printf("Validating result...\n");
        bool valid = validateCholesky(A, A_orig, n);
        
        if (valid) {
            printf("Validation: PASSED\n");
            return 0;
        } else {
            printf("Validation: FAILED\n");
            return 1;
        }
    }
    
    return 0;
}
