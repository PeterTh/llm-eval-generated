#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <omp.h>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define CHOL_USE_AVX2 1
#endif

#include "../common/results_output.hpp"

// Blocked Cholesky decomposition with OpenMP parallelism
// Decomposes positive definite matrix A into L * L^T where L is lower
// triangular

static constexpr size_t CHOL_BLOCK = 48;
static constexpr size_t SYRK_TILE = 64;

static bool choleskyDecomposition(std::vector<double> &A, const size_t n) {
  double *__restrict__ data = A.data();
  const size_t ptStride = n + 16;
  std::vector<double> panelT(ptStride * CHOL_BLOCK);
  bool failed = false;

#pragma omp parallel
  {
    for (size_t k = 0; k < n; k += CHOL_BLOCK) {
      if (failed) {
        continue;
      }
      const size_t b = std::min(CHOL_BLOCK, n - k);
      const size_t k2 = k + b;

#pragma omp single
      {
        for (size_t i = 0; i < b; ++i) {
          const size_t gi = k + i;
          double *Ai = &data[gi * n];
          for (size_t j = 0; j <= i; ++j) {
            const size_t gj = k + j;
            const double *Aj = &data[gj * n];
            double sum = 0.0;
            for (size_t p = 0; p < j; ++p) {
              sum += Ai[k + p] * Aj[k + p];
            }
            if (i == j) {
              const double val = Ai[gi] - sum;
              if (val <= 0.0) {
                printf("Error: Matrix is not positive definite at diagonal "
                       "element %zu\n",
                       gj);
                failed = true;
                break;
              }
              Ai[gi] = sqrt(val);
            } else {
              Ai[gj] = (Ai[gj] - sum) / Aj[gj];
            }
          }
          if (failed) {
            break;
          }
        }
      }

      if (failed || k2 >= n) {
        continue;
      }

#pragma omp for schedule(static)
      for (size_t i = k2; i < n; ++i) {
        double *Ai = &data[i * n];
        for (size_t j = 0; j < b; ++j) {
          const double *Aj = &data[(k + j) * n];
          double sum = 0.0;
          for (size_t p = 0; p < j; ++p) {
            sum += Ai[k + p] * Aj[k + p];
          }
          Ai[k + j] = (Ai[k + j] - sum) / Aj[k + j];
        }
      }

      // Transpose the panel so that the trailing update can stream contiguous
      // rows.
#pragma omp for schedule(static)
      for (size_t p = 0; p < b; ++p) {
        double *pt = &panelT[p * ptStride];
        for (size_t i = k2; i < n; ++i) {
          pt[i] = data[i * n + k + p];
        }
      }

      // Trailing symmetric rank-b update, parallel over lower-triangular tiles.
#pragma omp for collapse(2) schedule(dynamic, 1)
      for (size_t ti = k2; ti < n; ti += SYRK_TILE) {
        for (size_t tj = k2; tj < n; tj += SYRK_TILE) {
          if (tj > ti) {
            continue;
          }
          const size_t iend = std::min(ti + SYRK_TILE, n);
          const size_t jend = std::min(tj + SYRK_TILE, n);

          size_t j0 = tj;
#ifdef CHOL_USE_AVX2
          for (; j0 + 32 <= jend; j0 += 32) {
            for (size_t i = ti; i < iend; ++i) {
              double *Ai = &data[i * n];
              const double *panel = &Ai[k];
              __m256d c0 = _mm256_loadu_pd(Ai + j0);
              __m256d c1 = _mm256_loadu_pd(Ai + j0 + 4);
              __m256d c2 = _mm256_loadu_pd(Ai + j0 + 8);
              __m256d c3 = _mm256_loadu_pd(Ai + j0 + 12);
              __m256d c4 = _mm256_loadu_pd(Ai + j0 + 16);
              __m256d c5 = _mm256_loadu_pd(Ai + j0 + 20);
              __m256d c6 = _mm256_loadu_pd(Ai + j0 + 24);
              __m256d c7 = _mm256_loadu_pd(Ai + j0 + 28);

              for (size_t p = 0; p < b; ++p) {
                const __m256d a = _mm256_set1_pd(panel[p]);
                const double *__restrict pt = &panelT[p * ptStride + j0];
                c0 = _mm256_fnmadd_pd(a, _mm256_loadu_pd(pt), c0);
                c1 = _mm256_fnmadd_pd(a, _mm256_loadu_pd(pt + 4), c1);
                c2 = _mm256_fnmadd_pd(a, _mm256_loadu_pd(pt + 8), c2);
                c3 = _mm256_fnmadd_pd(a, _mm256_loadu_pd(pt + 12), c3);
                c4 = _mm256_fnmadd_pd(a, _mm256_loadu_pd(pt + 16), c4);
                c5 = _mm256_fnmadd_pd(a, _mm256_loadu_pd(pt + 20), c5);
                c6 = _mm256_fnmadd_pd(a, _mm256_loadu_pd(pt + 24), c6);
                c7 = _mm256_fnmadd_pd(a, _mm256_loadu_pd(pt + 28), c7);
              }

              _mm256_storeu_pd(Ai + j0, c0);
              _mm256_storeu_pd(Ai + j0 + 4, c1);
              _mm256_storeu_pd(Ai + j0 + 8, c2);
              _mm256_storeu_pd(Ai + j0 + 12, c3);
              _mm256_storeu_pd(Ai + j0 + 16, c4);
              _mm256_storeu_pd(Ai + j0 + 20, c5);
              _mm256_storeu_pd(Ai + j0 + 24, c6);
              _mm256_storeu_pd(Ai + j0 + 28, c7);
            }
          }
          for (; j0 + 16 <= jend; j0 += 16) {
            for (size_t i = ti; i < iend; ++i) {
              double *Ai = &data[i * n];
              const double *panel = &Ai[k];
              __m256d c0 = _mm256_loadu_pd(Ai + j0);
              __m256d c1 = _mm256_loadu_pd(Ai + j0 + 4);
              __m256d c2 = _mm256_loadu_pd(Ai + j0 + 8);
              __m256d c3 = _mm256_loadu_pd(Ai + j0 + 12);

              for (size_t p = 0; p < b; ++p) {
                const __m256d a = _mm256_set1_pd(panel[p]);
                const double *pt = &panelT[p * ptStride + j0];
                c0 = _mm256_fnmadd_pd(a, _mm256_loadu_pd(pt), c0);
                c1 = _mm256_fnmadd_pd(a, _mm256_loadu_pd(pt + 4), c1);
                c2 = _mm256_fnmadd_pd(a, _mm256_loadu_pd(pt + 8), c2);
                c3 = _mm256_fnmadd_pd(a, _mm256_loadu_pd(pt + 12), c3);
              }

              _mm256_storeu_pd(Ai + j0, c0);
              _mm256_storeu_pd(Ai + j0 + 4, c1);
              _mm256_storeu_pd(Ai + j0 + 8, c2);
              _mm256_storeu_pd(Ai + j0 + 12, c3);
            }
          }
          for (; j0 + 8 <= jend; j0 += 8) {
            for (size_t i = ti; i < iend; ++i) {
              double *Ai = &data[i * n];
              const double *panel = &Ai[k];
              __m256d c0 = _mm256_loadu_pd(Ai + j0);
              __m256d c1 = _mm256_loadu_pd(Ai + j0 + 4);
              for (size_t p = 0; p < b; ++p) {
                const __m256d a = _mm256_set1_pd(panel[p]);
                const double *pt = &panelT[p * ptStride + j0];
                c0 = _mm256_fnmadd_pd(a, _mm256_loadu_pd(pt), c0);
                c1 = _mm256_fnmadd_pd(a, _mm256_loadu_pd(pt + 4), c1);
              }
              _mm256_storeu_pd(Ai + j0, c0);
              _mm256_storeu_pd(Ai + j0 + 4, c1);
            }
          }
#endif
          for (; j0 < jend; ++j0) {
            for (size_t i = ti; i < iend; ++i) {
              double *Ai = &data[i * n];
              const double *panel = &Ai[k];
              double c = Ai[j0];
              for (size_t p = 0; p < b; ++p) {
                c -= panel[p] * panelT[p * ptStride + j0];
              }
              Ai[j0] = c;
            }
          }
        }
      }
    }

    // Zero out upper triangular part.
#pragma omp for schedule(static)
    for (size_t i = 0; i < n; ++i) {
      double *Ai = &data[i * n];
      for (size_t j = i + 1; j < n; ++j) {
        Ai[j] = 0.0;
      }
    }
  }

  return !failed;
}

// Generate a symmetric positive definite matrix
void generatePositiveDefiniteMatrix(std::vector<double> &A, const size_t n) {
  // Method: Create A = B * B^T where B is random
  // This guarantees A is positive semi-definite
  // Then add identity to make it strictly positive definite

  std::vector<double> B(n * n);
  unsigned int seed = 42;

  // Generate random matrix B
  for (size_t i = 0; i < n * n; ++i) {
    B[i] = (rand_r(&seed) / (double)RAND_MAX) - 0.5;
  }

  // Compute A = B * B^T
#pragma omp parallel for schedule(static)
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = 0; j < n; ++j) {
      double sum = 0.0;
      for (size_t k = 0; k < n; ++k) {
        sum += B[i * n + k] * B[j * n + k];
      }
      A[i * n + j] = sum;
    }
  }

  // Add diagonal dominance to ensure positive definiteness
#pragma omp parallel for schedule(static)
  for (size_t i = 0; i < n; ++i) {
    A[i * n + i] += n;
  }
}

bool validateCholesky(const std::vector<double> &L,
                      const std::vector<double> &A_orig, const size_t n) {
  // Validate by computing L * L^T and comparing with original matrix

  std::vector<double> reconstructed(n * n);

  // Compute L * L^T
#pragma omp parallel for schedule(static)
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = 0; j < n; ++j) {
      double sum = 0.0;
      for (size_t k = 0; k < n; ++k) {
        sum += L[i * n + k] * L[j * n + k];
      }
      reconstructed[i * n + j] = sum;
    }
  }

  // Compare with original
  double maxError = 0.0;
  double relError = 0.0;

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

void printUsage(const char *progName) {
  printf("Usage: %s [options]\n", progName);
  printf("Options:\n");
  printf("  -n <num>     Matrix size (default: 512)\n");
  printf("  -v           Enable validation\n");
  printf("  -r           Print results for external validation\n");
  printf("  -h           Show this help message\n");
}

int main(int argc, char **argv) {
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
  auto duration =
      std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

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
