#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <omp.h>

#include "../common/results_output.hpp"

// Generate pseudo-random values for matrix initialization
constexpr double getPseudoRndValue(const size_t N, const size_t i, const size_t j) noexcept {
    return (((i + 1) * (i + j + 1) * 1299709) % (N * N)) / static_cast<double>(N * N);
}

void initMatrix(std::vector<double>& mat, const size_t N) {
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            mat[i * N + j] = getPseudoRndValue(N, i, j);
        }
    }
}

namespace {
constexpr size_t rows = 6;
constexpr size_t cols = 8;
constexpr size_t blockK = 128;
constexpr size_t blockJ = 64;

// Keep a small output tile in registers, accumulating in increasing k order.
template<size_t R>
inline void multiplyTile(const double* a, const double* packed, double* c,
                         size_t n, size_t depth, size_t width, bool first) {
    double sum[R][cols] = {};
    if (!first) {
        for (size_t r = 0; r < R; ++r)
            std::copy_n(c + r * n, width, sum[r]);
    }
    for (size_t k = 0; k < depth; ++k) {
        for (size_t r = 0; r < R; ++r) {
            const double value = a[r * n + k];
            #pragma omp simd
            for (size_t j = 0; j < cols; ++j)
                sum[r][j] += value * packed[k * cols + j];
        }
    }
    for (size_t r = 0; r < R; ++r)
        std::copy_n(sum[r], width, c + r * n);
}
} // namespace

void matrixMultiply(const std::vector<double>& A, const std::vector<double>& B,
                    std::vector<double>& C, const size_t N) {
    // Limit tile height on small matrices to expose enough independent work.
    const size_t panels = (N + blockJ - 1) / blockJ;
    const size_t blockI = rows * std::clamp<size_t>(
        (N / rows) * panels / omp_get_max_threads(), 1, 16);

    #pragma omp parallel
    {
        alignas(64) double packed[cols * blockK];
        // Each thread owns its output tiles for the entire reduction.
        #pragma omp for collapse(2) schedule(static)
        for (size_t ii = 0; ii < N; ii += blockI) {
            for (size_t jj = 0; jj < N; jj += blockJ) {
                const size_t endI = std::min(ii + blockI, N);
                const size_t width = std::min(blockJ, N - jj);
                for (size_t kk = 0; kk < N; kk += blockK) {
                    const size_t depth = std::min(blockK, N - kk);
                    // Pack B in contiguous strips for reuse across output rows.
                    for (size_t j = 0; j < width; j += cols) {
                        const size_t count = std::min(cols, width - j);
                        const double* src = B.data() + kk * N + jj + j;
                        size_t i = ii;
                        if (count == cols) {
                            for (size_t k = 0; k < depth; ++k)
                                std::copy_n(src + k * N, cols, packed + k * cols);

                            for (; i + rows <= endI; i += rows)
                                multiplyTile<rows>(A.data() + i * N + kk, packed,
                                    C.data() + i * N + jj + j, N, depth, cols, kk == 0);
                        } else {
                            // Pad only the last strip. Stores use its actual width.
                            for (size_t k = 0; k < depth; ++k) {
                                double* dst = packed + k * cols;
                                std::copy_n(src + k * N, count, dst);
                                std::fill(dst + count, dst + cols, 0.0);
                            }
                        }

                        for (; i < endI; ++i)
                            multiplyTile<1>(A.data() + i * N + kk, packed,
                                C.data() + i * N + jj + j, N, depth, count, kk == 0);
                    }
                }
            }
        }
    }
}

// Simple validation: compute a single element and compare
bool validateResult(const std::vector<double>& A, const std::vector<double>& B,
                   const std::vector<double>& C, const size_t N) {
    // Check a few random positions
    constexpr size_t checkPoints[] = {0, 1, 2, 3, 4};
    
    for (size_t pi = 0; pi < 5; ++pi) {
        for (size_t pj = 0; pj < 5; ++pj) {
            const size_t i = checkPoints[pi] % N;
            const size_t j = checkPoints[pj] % N;
            
            double expected = 0.0;
            for (size_t k = 0; k < N; ++k) {
                expected += A[i * N + k] * B[k * N + j];
            }
            
            const double actual = C[i * N + j];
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

int main(int argc, char** argv) {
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
            printUsage(argv[0]);
            return 0;
        } else {
            printf("Unknown option: %s\n", argv[i]);
            printUsage(argv[0]);
            return 1;
        }
    }
    
    printf("Matrix Multiplication Benchmark\n");
    printf("Matrix size: %zu x %zu\n", N, N);
    printf("Validation: %s\n", validate ? "enabled" : "disabled");
    
    // Allocate matrices
    std::vector<double> A(N * N);
    std::vector<double> B(N * N);
    std::vector<double> C(N * N);
    
    // Initialize matrices
    printf("Initializing matrices...\n");
    initMatrix(A, N);
    initMatrix(B, N);
    
    // Perform matrix multiplication
    printf("Computing matrix multiplication...\n");
    auto start = std::chrono::high_resolution_clock::now();
    
    matrixMultiply(A, B, C, N);
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    
    printf("Computation time: %ld ms\n", duration.count());
    
    // Calculate GFLOPS
    double gflops = (2.0 * N * N * N) / (duration.count() / 1000.0) / 1e9;
    printf("Performance: %.3f GFLOPS\n", gflops);
    
    // Print results for external validation
    if (printResults) {
        print_results(C, "MatrixC");
    }
    
    // Validation
    if (validate) {
        printf("Validating result...\n");
        bool valid = validateResult(A, B, C, N);
        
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
