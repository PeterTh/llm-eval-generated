#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include <omp.h>

#include "../common/results_output.hpp"

namespace {
constexpr size_t block = 32;

// Multiply rows by a packed, transposed block. Vectorize across independent
// outputs so that each dot product still accumulates in increasing k order.
// Match GCC's separate multiply and add for the original vectorized products.
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
void products(const double* rows, size_t stride, const double* packed,
              size_t count, size_t depth, double sums[][block]) {
    size_t i = 0;
    for (; i + 4 <= count; i += 4) {
        for (size_t j = 0; j < block; j += 8) {
            double a[8] = {}, b[8] = {}, c[8] = {}, d[8] = {};
            for (size_t k = 0; k < depth; ++k) {
                const double* x = rows + i * stride + k;
                const double* y = packed + j * depth + k * 8;
                #pragma omp simd
                for (size_t l = 0; l < 8; ++l) {
                    a[l] += x[0] * y[l];
                    b[l] += x[stride] * y[l];
                    c[l] += x[2 * stride] * y[l];
                    d[l] += x[3 * stride] * y[l];
                }
            }
            for (size_t l = 0; l < 8; ++l) {
                sums[i][j + l] = a[l];
                sums[i + 1][j + l] = b[l];
                sums[i + 2][j + l] = c[l];
                sums[i + 3][j + l] = d[l];
            }
        }
    }
    for (; i < count; ++i) {
        std::fill_n(sums[i], block, 0.0);
        for (size_t k = 0; k < depth; ++k) {
            #pragma omp simd
            for (size_t j = 0; j < block; ++j)
                sums[i][j] += rows[i * stride + k] * packed[(j / 8) * depth * 8 + k * 8 + j % 8];
        }
    }
}

// Store each group of eight columns contiguously in the order consumed
// by the inner loop. Pad the last group to keep edge reads in bounds.
void pack(const double* rows, size_t stride, size_t count, size_t depth, double* out) {
    for (size_t j = 0; j < block; j += 8) {
        for (size_t k = 0; k < depth; ++k) {
            for (size_t l = 0; l < 8; ++l)
                out[j * depth + k * 8 + l] = j + l < count ? rows[(j + l) * stride + k] : 0.0;
        }
    }
}

int teamSize(size_t n) {
    const size_t tiles = (n + block - 1) / block;
    return std::min<size_t>(omp_get_max_threads(), std::max<size_t>(1, tiles));
}

// Compute both halves from a single set of dot products.
void gramMatrix(const double* input, double* output, size_t n) {
    #pragma omp parallel num_threads(teamSize(n))
    {
        auto packed = std::make_unique_for_overwrite<double[]>(n * block);
        alignas(64) double sums[block][block];
        #pragma omp for schedule(dynamic, 1)
        for (size_t col = 0; col < n; col += block) {
            const size_t width = std::min(block, n - col);
            // Keep the scalar remainder in the same order as the original dot product.
            const size_t depth = n - n % 4;
            pack(input + col * n, n, width, depth, packed.get());
            for (size_t row = col; row < n; row += block) {
                const size_t count = std::min(block, n - row);
                products(input + row * n, n, packed.get(), count, depth, sums);
                for (size_t i = row; i < row + count; ++i) {
                    for (size_t j = col; j < std::min(i + 1, col + width); ++j) {
                        double sum = sums[i - row][j - col];
                        for (size_t k = depth; k < n; ++k)
                            sum += input[i * n + k] * input[j * n + k];
                        output[i * n + j] = output[j * n + i] = sum;
                    }
                }
            }
        }
    }
}

size_t solveTile(double* A, size_t n, size_t row, size_t col, const double* packed) {
    alignas(64) double sums[block][block];
    const size_t count = std::min(block, n - row);
    products(A + row * n, n, packed, count, col, sums);
    for (size_t i = row; i < row + count; ++i) {
        double* x = A + i * n;
        for (size_t j = col; j < std::min(col + block, i + 1); ++j) {
            const double* y = A + j * n;
            double sum = sums[i - row][j - col];
            for (size_t k = col; k < j; ++k)
                sum += x[k] * y[k];
            const double value = x[j] - sum;
            if (i == j) {
                if (value <= 0.0) return i;
                x[j] = std::sqrt(value);
                std::fill(x + i + 1, x + n, 0.0);
            } else {
                x[j] = value / y[j];
            }
        }
    }
    return n;
}
} // namespace

bool choleskyDecomposition(std::vector<double>& A, const size_t n) {
    const size_t tiles = (n + block - 1) / block;
    // Block row t contributes t full tiles to the packed lower triangle.
    auto storage = std::make_unique_for_overwrite<double[]>(
        tiles * (tiles - 1) / 2 * block * block);
    double* data = A.data();
    std::atomic<size_t> failure{n};

    // The first element of each block row serves as its dependency token.
    // A diagonal task publishes the packed prefix to all readers below it.
    #pragma omp parallel num_threads(teamSize(n))
    #pragma omp single
    for (size_t t = 0; t < tiles; ++t) {
        const size_t col = t * block;
        double* packed = storage.get() + t * (t - 1) / 2 * block * block;
        #pragma omp task depend(inout: data[col * n]) shared(failure)
        {
            if (failure.load() == n) {
                pack(data + col * n, n, std::min(block, n - col), col, packed);
                const size_t result = solveTile(data, n, col, col, packed);
                if (result != n) failure.store(result);
            }
        }
        for (size_t row = col + block; row < n; row += block) {
            #pragma omp task depend(in: data[col * n]) depend(inout: data[row * n]) shared(failure)
            {
                if (failure.load() == n)
                    solveTile(data, n, row, col, packed);
            }
        }
    }
    if (failure.load() != n) {
        printf("Error: Matrix is not positive definite at diagonal element %zu\n", failure.load());
        return false;
    }
    return true;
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
    
    gramMatrix(B.data(), A.data(), n);

    // Add diagonal dominance to ensure positive definiteness
    for (size_t i = 0; i < n; ++i) {
        A[i * n + i] += n;
    }
}

bool validateCholesky(const std::vector<double>& L, const std::vector<double>& A_orig, const size_t n) {
    // Validate by computing L * L^T and comparing with original matrix
    
    std::vector<double> reconstructed(n * n);
    
    gramMatrix(L.data(), reconstructed.data(), n);

    // Compare with original
    double maxError = 0.0;
    double relError = 0.0;
    
    #pragma omp parallel for num_threads(teamSize(n)) reduction(max:maxError,relError)
    for (size_t i = 0; i < n * n; ++i) {
        const double error = fabs(reconstructed[i] - A_orig[i]);
        maxError = std::max(maxError, error);
        
        const double rel = error / (fabs(A_orig[i]) + 1e-10);
        relError = std::max(relError, rel);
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
