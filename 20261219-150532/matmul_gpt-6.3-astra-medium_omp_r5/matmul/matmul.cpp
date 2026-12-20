#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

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

void matrixMultiply(const std::vector<double>& A, const std::vector<double>& B, 
                    std::vector<double>& C, const size_t N) {
    constexpr size_t rows = 64, cols = 32, depth = 128;
    constexpr size_t mr = 4, nr = 8;
    const size_t paired = N - N % 2;

    // Each thread owns its output tiles for the entire reduction.
    #pragma omp parallel for collapse(2) schedule(static)
    for (size_t ii = 0; ii < N; ii += rows) {
        for (size_t jj = 0; jj < N; jj += cols) {
            const size_t iEnd = std::min(ii + rows, N);
            const size_t jEnd = std::min(jj + cols, N);
            for (size_t kk = 0; kk < N; kk += depth) {
                const size_t kEnd = std::min(kk + depth, paired);
                for (size_t j = jj; j < jEnd; j += nr) {
                    const size_t width = std::min(nr, jEnd - j);
                    // Pack a narrow panel once for all rows, avoiding strided reads
                    // in the inner loop. Pad the final panel for full SIMD loads.
                    alignas(64) double panel[depth][nr];
                    for (size_t k = kk; k < kEnd; ++k) {
                        auto* row = panel[k - kk];
                        if (width == nr) {
                            std::copy_n(&B[k * N + j], nr, row);
                        } else {
                            std::copy_n(&B[k * N + j], width, row);
                            std::fill(row + width, row + nr, 0.0);
                        }
                    }

                    for (size_t i = ii; i < iEnd; i += mr) {
                        const size_t height = std::min(mr, iEnd - i);
                        double sum[mr][nr] = {};
                        const double* a[mr];
                        for (size_t r = 0; r < mr; ++r) {
                            // Reuse a valid row for lanes discarded at the bottom edge.
                            a[r] = &A[std::min(i + r, iEnd - 1) * N + kk];
                            if (kk != 0 && r < height)
                                std::copy_n(&C[(i + r) * N + j], width, sum[r]);
                        }

                        // Keep a small block in registers and vectorize across columns.
                        for (size_t k = 0; k < kEnd - kk; ++k) {
                            #pragma omp simd
                            for (size_t c = 0; c < nr; ++c) {
                                for (size_t r = 0; r < mr; ++r)
                                    sum[r][c] += a[r][k] * panel[k][c];
                            }
                        }

                        for (size_t r = 0; r < height; ++r) {
                            // Match the scalar remainder of an odd-length dot product.
                            if (N % 2 && kk + depth >= N) {
                                for (size_t c = 0; c < width; ++c)
                                    sum[r][c] = std::fma(A[(i + r) * N + paired],
                                                        B[paired * N + j + c], sum[r][c]);
                            }
                            std::copy_n(sum[r], width, &C[(i + r) * N + j]);
                        }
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
