#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <omp.h>

#include "../common/results_output.hpp"

// Blocked right-looking Cholesky decomposition with OpenMP.
// Decomposes positive definite matrix A into L * L^T where L is lower
// triangular.  A is stored in row-major order and overwritten by L.
//
// For each diagonal block (panel) of width B:
//   1. Factor the diagonal block with the unblocked algorithm (sequential,
//      O(B^2) work per block -- negligible compared with the O(n^3) total).
//   2. Solve the triangular system for the panel below the diagonal block:
//      A21 <- A21 * L11^{-T}                (parallel over rows)
//   3. Update the trailing submatrix (symmetric rank-k update):
//      A22 <- A22 - A21 * A21^T             (parallel over rows of A22)
//      exploiting symmetry, only the lower triangle is updated.
// Steps 2 and 3 expose O(n^2) independent work per block and dominate the
// running time, giving good parallel scalability.  All worksharing is done
// inside a single persistent parallel region, so threads are forked once
// and only pay a barrier per phase per block.
//
// The panel width is chosen so that a panel row segment stays cache
// resident while the trailing update streams contiguous runs of the panel.

namespace {

// Panel (block) width for the blocked algorithm.
constexpr size_t kBlockSize = 128;

// Number of threads to use for a problem of size n.  Always runs the OpenMP
// parallel regions; the count respects the user's OMP_NUM_THREADS setting
// (omp_get_max_threads()) but avoids two performance cliffs measured on
// SMT machines: more threads than the matrix can feed (fewer than ~16 rows
// of work per thread) and SMT-sibling threads beyond the physical core
// count (omp_get_num_procs()/2), whose barrier spinning otherwise steals
// execution resources from their working siblings.
inline int desiredThreadCount(const size_t n) {
    const int maxThreads = std::max(1, omp_get_max_threads());
    const long long bySize = std::max<long long>(1, static_cast<long long>(n) / 16);
    const int procs = std::max(1, omp_get_num_procs());
    const int byHw = (procs >= 32) ? std::max(1, procs / 2) : procs;
    const long long desired = std::min<long long>({maxThreads, bySize, byHw});
    return static_cast<int>(desired);
}

}  // namespace

bool choleskyDecomposition(std::vector<double>& A, const size_t n) {
    if (n == 0) {
        return true;
    }
    double* Ap = A.data();
    const size_t B = std::min(n, kBlockSize);

    bool failed = false;
    size_t failedAt = 0;

#pragma omp parallel shared(Ap, n, B, failed, failedAt) num_threads(desiredThreadCount(n))
    {
        for (size_t kb = 0; kb < n; kb += B) {
            const size_t ke = std::min(kb + B, n);  // end of diagonal block

            // ---- 1. Factor diagonal block A[kb:ke, kb:ke] ----------------
            // Sequential (single thread); the implicit barrier at the end of
            // the single construct publishes the result/failure flag.
#pragma omp single
            {
                for (size_t i = kb; i < ke; ++i) {
                    double* __restrict__ Ai = Ap + i * n;
                    for (size_t j = kb; j <= i; ++j) {
                        const double* __restrict__ Aj = Ap + j * n;
                        double sum = 0.0;
#pragma omp simd reduction(+ : sum)
                        for (size_t k = kb; k < j; ++k) {
                            sum += Ai[k] * Aj[k];
                        }
                        if (i == j) {
                            const double val = Ai[j] - sum;
                            if (val <= 0.0) {
                                failed = true;
                                failedAt = j;
                                break;
                            }
                            Ai[j] = std::sqrt(val);
                        } else {
                            Ai[j] = (Ai[j] - sum) / Aj[j];
                        }
                    }
                    if (failed) break;
                }
            }
            if (failed) break;

            if (ke >= n) break;  // last block: nothing below / trailing

            // ---- 2. Triangular solve for panel below the diagonal block --
            // Row i (>= ke): for j in [kb, ke):
            //   A[i,j] = (A[i,j] - sum_{k=kb}^{j-1} A[i,k]*A[j,k]) / A[j,j]
            // Rows are independent -> parallel over rows.  schedule(static,1)
            // interleaves rows so every thread gets a similar amount of work
            // and the panel rows read by a thread are spread across memory.
#pragma omp for schedule(static, 1)
            for (size_t i = ke; i < n; ++i) {
                double* __restrict__ Ai = Ap + i * n;
                for (size_t j = kb; j < ke; ++j) {
                    const double* __restrict__ Aj = Ap + j * n;
                    double sum = 0.0;
#pragma omp simd reduction(+ : sum)
                    for (size_t k = kb; k < j; ++k) {
                        sum += Ai[k] * Aj[k];
                    }
                    Ai[j] = (Ai[j] - sum) / Aj[j];
                }
            }

            // ---- 3. Trailing symmetric rank-k update ----------------------
            // Lower triangle only: A[i,j] -= sum_{k=kb}^{ke-1} A[i,k]*A[j,k]
            // for ke <= j <= i < n.  Rows are processed in groups of four
            // sharing each panel row A[j, kb:ke] load across the four dot
            // products (four independent vector accumulators).  Parallel
            // over row groups; schedule(static,1) balances the linearly
            // growing row lengths across threads.
            const size_t plen = ke - kb;
            const size_t numGroups = (n - ke + 3) / 4;
#pragma omp for schedule(static, 1)
            for (size_t g = 0; g < numGroups; ++g) {
                const size_t i0 = ke + 4 * g;
                const size_t iend = std::min(i0 + 4, n);
                const size_t nr = iend - i0;
                if (nr == 4) {
                    const double* __restrict__ P0 = Ap + i0 * n + kb;
                    const double* __restrict__ P1 = Ap + (i0 + 1) * n + kb;
                    const double* __restrict__ P2 = Ap + (i0 + 2) * n + kb;
                    const double* __restrict__ P3 = Ap + (i0 + 3) * n + kb;
                    double* __restrict__ R0 = Ap + i0 * n;
                    double* __restrict__ R1 = Ap + (i0 + 1) * n;
                    double* __restrict__ R2 = Ap + (i0 + 2) * n;
                    double* __restrict__ R3 = Ap + (i0 + 3) * n;
                    // j <= i0: valid for all four rows.
                    for (size_t j = ke; j <= i0; ++j) {
                        const double* __restrict__ Pj = Ap + j * n + kb;
                        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
#pragma omp simd reduction(+ : s0, s1, s2, s3)
                        for (size_t k = 0; k < plen; ++k) {
                            const double pj = Pj[k];
                            s0 += P0[k] * pj;
                            s1 += P1[k] * pj;
                            s2 += P2[k] * pj;
                            s3 += P3[k] * pj;
                        }
                        R0[j] -= s0;
                        R1[j] -= s1;
                        R2[j] -= s2;
                        R3[j] -= s3;
                    }
                    // Triangular fringe j = i0+1 .. i0+3: per-row dots.
                    for (size_t j = i0 + 1; j < iend; ++j) {
                        const double* __restrict__ Pj = Ap + j * n + kb;
                        for (size_t i = j; i < iend; ++i) {
                            const double* __restrict__ Pi = Ap + i * n + kb;
                            double sum = 0.0;
#pragma omp simd reduction(+ : sum)
                            for (size_t k = 0; k < plen; ++k) {
                                sum += Pi[k] * Pj[k];
                            }
                            Ap[i * n + j] -= sum;
                        }
                    }
                } else {
                    for (size_t i = i0; i < iend; ++i) {
                        double* __restrict__ Ai = Ap + i * n;
                        const double* __restrict__ Aip = Ai + kb;
                        for (size_t j = ke; j <= i; ++j) {
                            const double* __restrict__ Ajp = Ap + j * n + kb;
                            double sum = 0.0;
#pragma omp simd reduction(+ : sum)
                            for (size_t k = 0; k < plen; ++k) {
                                sum += Aip[k] * Ajp[k];
                            }
                            Ai[j] -= sum;
                        }
                    }
                }
            }
        }
    }

    if (failed) {
        printf("Error: Matrix is not positive definite at diagonal element %zu\n", failedAt);
        return false;
    }

    // Zero out upper triangular part (untouched by the blocked algorithm).
#pragma omp parallel for schedule(static) num_threads(desiredThreadCount(n))
    for (size_t i = 0; i < n; ++i) {
        double* Ai = Ap + i * n;
        std::memset(Ai + i + 1, 0, (n - i - 1) * sizeof(double));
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

    // Generate random matrix B.  The sequential rand_r stream is kept
    // exactly as in the original code so the generated matrix is unchanged.
    for (size_t i = 0; i < n * n; ++i) {
        B[i] = (rand_r(&seed) / (double)RAND_MAX) - 0.5;
    }

    // Compute A = B * B^T.  Each entry is an independent dot product, summed
    // in the same sequential order as the original code; rows are distributed
    // over threads (which also first-touches the pages of A in parallel).
    const double* Bp = B.data();
    double* Ap = A.data();
#pragma omp parallel for schedule(static) num_threads(desiredThreadCount(n))
    for (size_t i = 0; i < n; ++i) {
        const double* __restrict__ Bi = Bp + i * n;
        for (size_t j = 0; j < n; ++j) {
            const double* __restrict__ Bj = Bp + j * n;
            double sum = 0.0;
#pragma omp simd reduction(+ : sum)
            for (size_t k = 0; k < n; ++k) {
                sum += Bi[k] * Bj[k];
            }
            Ap[i * n + j] = sum;
        }
    }

    // Add diagonal dominance to ensure positive definiteness
    for (size_t i = 0; i < n; ++i) {
        A[i * n + i] += n;
    }
}

bool validateCholesky(const std::vector<double>& L, const std::vector<double>& A_orig, const size_t n) {
    // Validate by computing L * L^T and comparing with original matrix

    std::vector<double> reconstructed(n * n);

    // Compute L * L^T; rows are independent and each dot product keeps the
    // original summation order.
    const double* Lp = L.data();
#pragma omp parallel for schedule(static) num_threads(desiredThreadCount(n))
    for (size_t i = 0; i < n; ++i) {
        const double* __restrict__ Li = Lp + i * n;
        double* __restrict__ Ri = reconstructed.data() + i * n;
        for (size_t j = 0; j < n; ++j) {
            const double* __restrict__ Lj = Lp + j * n;
            double sum = 0.0;
#pragma omp simd reduction(+ : sum)
            for (size_t k = 0; k < n; ++k) {
                sum += Li[k] * Lj[k];
            }
            Ri[j] = sum;
        }
    }

    // Compare with original (parallel max-reduction; same values as the
    // sequential scan).
    double maxError = 0.0;
    double relError = 0.0;
#pragma omp parallel for reduction(max : maxError, relError) schedule(static) num_threads(desiredThreadCount(n))
    for (size_t i = 0; i < n * n; ++i) {
        const double error = std::fabs(reconstructed[i] - A_orig[i]);
        maxError = std::max(maxError, error);

        const double rel = error / (std::fabs(A_orig[i]) + 1e-10);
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
