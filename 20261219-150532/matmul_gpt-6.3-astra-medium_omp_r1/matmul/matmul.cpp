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
constexpr size_t tile = 64;
constexpr size_t depth = 128;
constexpr size_t lanes = 8;

// Avoid starting more workers than there are independent output tiles.
int workerCount(size_t n) {
    const size_t blocks = (n + tile - 1) / tile;
    return std::max<size_t>(1, std::min<size_t>(omp_get_max_threads(), blocks * blocks));
}
} // namespace

void initMatrix(std::vector<double>& mat, const size_t N) {
    #pragma omp parallel for schedule(static) num_threads(workerCount(N))
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            mat[i * N + j] = getPseudoRndValue(N, i, j);
        }
    }
}

namespace {
// Keep four rows of partial sums in registers and reuse each load from B.
template<size_t rows>
inline void multiplyPanel(const double* a, const double* packed, double* c,
                          size_t n, size_t count, size_t width, bool first) {
    for (size_t j = 0; j < width; j += lanes) {
        const size_t valid = std::min(lanes, width - j);
        alignas(64) double sum[rows][lanes] = {};
        if (!first) {
            for (size_t r = 0; r < rows; ++r)
                if (valid == lanes) std::copy_n(c + r * n + j, lanes, sum[r]);
                else std::copy_n(c + r * n + j, valid, sum[r]);
        }

        for (size_t k = 0; k < count; ++k) {
            for (size_t r = 0; r < rows; ++r) {
                const double x = a[r * n + k];
                #pragma omp simd
                for (size_t l = 0; l < lanes; ++l)
                    sum[r][l] += x * packed[k * tile + j + l];
            }
        }
        for (size_t r = 0; r < rows; ++r)
            if (valid == lanes) std::copy_n(sum[r], lanes, c + r * n + j);
            else std::copy_n(sum[r], valid, c + r * n + j);
    }
}
} // namespace

void matrixMultiply(const std::vector<double>& A, const std::vector<double>& B,
                    std::vector<double>& C, const size_t N) {
    // Each worker owns its output tile for the entire reduction.
    #pragma omp parallel for collapse(2) schedule(static) num_threads(workerCount(N))
    for (size_t ii = 0; ii < N; ii += tile) {
        for (size_t jj = 0; jj < N; jj += tile) {
            alignas(64) double packed[depth * tile];
            const size_t width = std::min(tile, N - jj);
            const size_t end = std::min(ii + tile, N);
            const size_t paired = N - N % 2;
            for (size_t kk = 0; kk < paired; kk += depth) {
                const size_t count = std::min(depth, paired - kk);
                // Pack the strided rows once per tile, padding the last vector.
                for (size_t k = 0; k < count; ++k) {
                    double* row = packed + k * tile;
                    std::copy_n(B.data() + (kk + k) * N + jj, width, row);
                    std::fill(row + width, row + tile, 0.0);
                }
                size_t i = ii;
                for (; i + 4 <= end; i += 4)
                    multiplyPanel<4>(A.data() + i * N + kk, packed,
                                     C.data() + i * N + jj, N, count, width, kk == 0);
                for (; i < end; ++i)
                    multiplyPanel<1>(A.data() + i * N + kk, packed,
                                     C.data() + i * N + jj, N, count, width, kk == 0);
            }
            // Match the original vectorized dot product's fused scalar tail.
            if (paired < N) {
                for (size_t i = ii; i < end; ++i) {
                    #pragma omp simd
                    for (size_t j = jj; j < jj + width; ++j) {
                        C[i * N + j] = std::fma(A[i * N + paired], B[paired * N + j],
                                                paired ? C[i * N + j] : 0.0);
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
    const double seconds = std::chrono::duration<double>(end - start).count();
    double gflops = (2.0 * N * N * N) / seconds / 1e9;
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
