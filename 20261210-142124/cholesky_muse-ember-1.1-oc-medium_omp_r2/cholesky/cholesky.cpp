#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <omp.h>

#include "../common/results_output.hpp"

// Cholesky decomposition (OpenMP shared-memory parallel)
// Decomposes positive definite matrix A into L * L^T where L is lower triangular.
//
// Column-oriented reformulation of the original row-wise algorithm: for each
// column j, every entry A[i][j] (i > j) depends only on columns < j, which are
// already final, so all rows i > j in the column are independent and are
// computed in parallel by one persistent OpenMP team (one implicit barrier
// per column).  Each entry's dot product is accumulated over k in the same
// ascending order with a single scalar accumulator as in the original code,
// so results are bitwise identical to the sequential implementation.
// Thread count is capped by the available work so small matrices do not
// drown in barrier overhead on many-core hosts; an OMP_NUM_THREADS setting
// below the cap is honoured.

namespace {

int desiredThreads(const size_t n) {
    const int hw = omp_get_max_threads();
    // ~one thread per 32 rows keeps each column phase well populated
    // without spawning hundreds of threads for modest matrices.
    size_t byWork = n / 32;
    if (byWork == 0) byWork = 1;
    const size_t cap = std::min<size_t>(byWork, static_cast<size_t>(hw > 0 ? hw : 1));
    return static_cast<int>(std::max<size_t>(cap, 1));
}

} // namespace

bool choleskyDecomposition(std::vector<double>& A, const size_t n) {
    if (n == 0) return true;
    double* const a = A.data();
    bool ok = true;
    size_t badIndex = 0;

#pragma omp parallel num_threads(desiredThreads(n)) shared(a, n, ok, badIndex)
    {
        for (size_t j = 0; j < n; ++j) {
            // Diagonal element (single thread; barrier publishes it)
#pragma omp single
            {
                const double* const Aj = a + j * n;
                double sum = 0.0;
                for (size_t k = 0; k < j; ++k) {
                    sum += Aj[k] * Aj[k];
                }
                const double val = Aj[j] - sum;
                if (val <= 0.0) {
                    ok = false;
                    badIndex = j;
                } else {
                    a[j * n + j] = sqrt(val);
                }
            } // implicit barrier
            if (!ok) break;
            if (j + 1 >= n) break;

            // Off-diagonal column entries, parallel over rows i > j
            const double* const Lj = a + j * n;
            const double d = Lj[j];
#pragma omp for schedule(static)
            for (size_t i = j + 1; i < n; ++i) {
                double* const Ai = a + i * n;
                double sum = 0.0;
                for (size_t k = 0; k < j; ++k) {
                    sum += Ai[k] * Lj[k];
                }
                Ai[j] = (Ai[j] - sum) / d;
            } // implicit barrier before next column
        }

        // Zero out upper triangular part
        if (ok) {
#pragma omp for schedule(static)
            for (size_t i = 0; i < n; ++i) {
                double* const Ai = a + i * n;
                for (size_t j = i + 1; j < n; ++j) {
                    Ai[j] = 0.0;
                }
            }
        }
    }

    if (!ok) {
        printf("Error: Matrix is not positive definite at diagonal element %zu\n", badIndex);
        return false;
    }
    return true;
}

// Generate a symmetric positive definite matrix
void generatePositiveDefiniteMatrix(std::vector<double>& A, const size_t n) {
    // Method: Create A = B * B^T where B is random
    // This guarantees A is positive semi-definite
    // Then add identity to make it strictly positive definite
    
    std::vector<double> B(n * n);
    unsigned int seed = 42;
    
    // Generate random matrix B
    for (size_t i = 0; i < n * n; ++i) {
        B[i] = (rand_r(&seed) / (double)RAND_MAX) - 0.5;
    }
    
    // Compute A = B * B^T (parallel over rows; each row is independent and
    // each element keeps the original sequential sum over k)
#pragma omp parallel for schedule(static) num_threads(desiredThreads(n))
    for (size_t i = 0; i < n; ++i) {
        const double* const Bi = &B[i * n];
        double* const Ai = &A[i * n];
        for (size_t j = 0; j < n; ++j) {
            const double* const Bj = &B[j * n];
            double sum = 0.0;
            for (size_t k = 0; k < n; ++k) {
                sum += Bi[k] * Bj[k];
            }
            Ai[j] = sum;
        }
    }
    
    // Add diagonal dominance to ensure positive definiteness
#pragma omp parallel for schedule(static) num_threads(desiredThreads(n))
    for (size_t i = 0; i < n; ++i) {
        A[i * n + i] += static_cast<double>(n);
    }
}

bool validateCholesky(const std::vector<double>& L, const std::vector<double>& A_orig, const size_t n) {
    // Validate by computing L * L^T and comparing with original matrix
    
    std::vector<double> reconstructed(n * n);
    
    // Compute L * L^T (parallel over rows; per-element sum order preserved)
#pragma omp parallel for schedule(static) num_threads(desiredThreads(n))
    for (size_t i = 0; i < n; ++i) {
        const double* const Li = &L[i * n];
        double* const Ri = &reconstructed[i * n];
        for (size_t j = 0; j < n; ++j) {
            const double* const Lj = &L[j * n];
            double sum = 0.0;
            for (size_t k = 0; k < n; ++k) {
                sum += Li[k] * Lj[k];
            }
            Ri[j] = sum;
        }
    }

    // Compare with original (max reductions are order-independent)
    double maxError = 0.0;
    double relError = 0.0;

#pragma omp parallel for schedule(static) reduction(max : maxError, relError) num_threads(desiredThreads(n))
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
    double gflops = ops / (duration.count() / 1000.0) / 1e9;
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
