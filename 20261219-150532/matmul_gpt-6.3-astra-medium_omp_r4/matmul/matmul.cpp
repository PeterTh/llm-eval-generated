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

namespace {
constexpr size_t tileRows = 64;
constexpr size_t tileCols = 64;
constexpr size_t depth = 128;
constexpr size_t width = 8;

int threadCount(size_t N) {
    const size_t tiles = ((N + tileRows - 1) / tileRows) * ((N + tileCols - 1) / tileCols);
    return std::min<size_t>(omp_get_max_threads(), std::max<size_t>(1, tiles));
}

// Accumulate four rows at a time, keeping each dot product in k order.
template<size_t rows>
inline void multiplyPanel(const double* a, const double* packed, double* c,
                          size_t n, size_t count, size_t cols, bool first) {
    alignas(64) double sums[rows][width] = {};
    if (!first) {
        for (size_t r = 0; r < rows; ++r)
            std::copy_n(c + r * n, cols, sums[r]);
    }
    for (size_t k = 0; k < count; ++k) {
        for (size_t r = 0; r < rows; ++r) {
            const double value = a[r * n + k];
            #pragma omp simd
            for (size_t j = 0; j < width; ++j)
                sums[r][j] += value * packed[k * width + j];
        }
    }
    for (size_t r = 0; r < rows; ++r)
        std::copy_n(sums[r], cols, c + r * n);
}

inline void multiplyBlock(const double* a, const double* b, double* c, size_t n,
                          size_t rows, size_t cols, size_t count, bool first) {
    alignas(64) double packed[depth * width];
    // Pack strided B rows once for reuse across the tile.
    for (size_t t = 0; t < count; ++t) {
        double* dst = packed + t * width;
        std::copy_n(b + t * n, cols, dst);
        std::fill(dst + cols, dst + width, 0.0);
    }
    size_t row = 0;
    for (; row + 4 <= rows; row += 4)
        multiplyPanel<4>(a + row * n, packed, c + row * n, n, count, cols, first);
    for (; row < rows; ++row)
        multiplyPanel<1>(a + row * n, packed, c + row * n, n, count, cols, first);
}
}

void initMatrix(std::vector<double>& mat, const size_t N) {
    #pragma omp parallel for schedule(static) num_threads(threadCount(N))
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            mat[i * N + j] = getPseudoRndValue(N, i, j);
        }
    }
}

void matrixMultiply(const std::vector<double>& A, const std::vector<double>& B,
                    std::vector<double>& C, const size_t N) {
    const size_t paired = N - N % 2;

    // Each worker owns a complete output tile across all depth blocks.
    #pragma omp parallel for collapse(2) schedule(static) num_threads(threadCount(N))
    for (size_t i = 0; i < N; i += tileRows) {
        for (size_t j = 0; j < N; j += tileCols) {
            const size_t endRow = std::min(i + tileRows, N);
            const size_t endCol = std::min(j + tileCols, N);
            for (size_t k = 0; k < paired; k += depth) {
                const size_t count = std::min(depth, paired - k);
                for (size_t col = j; col < endCol; col += width) {
                    const size_t cols = std::min(width, endCol - col);
                    const double* a = A.data() + i * N + k;
                    const double* b = B.data() + k * N + col;
                    double* c = C.data() + i * N + col;
                    // Keep the common case at a compile-time constant width.
                    if (cols == width)
                        multiplyBlock(a, b, c, N, endRow - i, width, count, k == 0);
                    else
                        multiplyBlock(a, b, c, N, endRow - i, cols, count, k == 0);
                }
            }
            // Match the original scalar remainder after pairs of products.
            if (N % 2) {
                for (size_t row = i; row < endRow; ++row) {
                    #pragma omp simd
                    for (size_t col = j; col < endCol; ++col) {
                        double& value = C[row * N + col];
                        value = std::fma(A[row * N + paired], B[paired * N + col],
                                         paired ? value : 0.0);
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
    double gflops = (2.0 * N * N * N) / std::chrono::duration<double>(end - start).count() / 1e9;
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
