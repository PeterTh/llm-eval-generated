#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include "../common/results_output.hpp"

// Blocked Cholesky decomposition on the GPU.
//
// The host matrix is row-major lower-triangular (as in the original code).
// The very same buffer, interpreted as column-major, is the transpose of
// the row-major matrix, so a lower Cholesky factorisation in row-major
// layout is an upper Cholesky factorisation U (U = L^T) in the
// column-major view of the buffer.  We therefore run the standard
// right-looking blocked upper Cholesky algorithm directly on the buffer
// with leading dimension n, without any transpose copy:
//
//   for each diagonal panel of width NB:
//     1. factor the diagonal panel in place            (potf2 kernel)
//     2. U12 <- U11^{-T} * M12                          (cuBLAS dtrsm)
//     3. M22 <- M22 - U12^T * U12                       (cuBLAS dsyrk)
//
// Step 1 is a custom single-block CUDA kernel: the NB diagonal steps are
// sequential, but every column update inside a step is done in parallel
// by one thread per element.  Steps 2 and 3 are the bulk of the flops
// (O(n^3)) and are executed by cuBLAS' highly optimised FP64 kernels.
//
// The original code zeroed the upper triangle of the row-major result;
// here that triangle in the column-major view is the (never written)
// lower triangle, and it is zeroed on the host after the copy back,
// exactly reproducing the original semantics.

namespace {

constexpr int kPanelWidth = 32;

cublasHandle_t g_cublas = nullptr;

#define CUDA_CHECK(expr)                                                       \
    do {                                                                       \
        cudaError_t err_ = (expr);                                             \
        if (err_ != cudaSuccess) {                                             \
            printf("CUDA error: %s at %s:%d\n", cudaGetErrorString(err_),     \
                   __FILE__, __LINE__);                                        \
            return false;                                                      \
        }                                                                      \
    } while (0)

#define CUBLAS_CHECK(expr)                                                     \
    do {                                                                       \
        cublasStatus_t st_ = (expr);                                           \
        if (st_ != CUBLAS_STATUS_SUCCESS) {                                    \
            printf("cuBLAS error %d at %s:%d\n", (int)st_, __FILE__,          \
                   __LINE__);                                                  \
            return false;                                                      \
        }                                                                      \
    } while (0)

bool ensureCublas() {
    if (g_cublas != nullptr) return true;
    if (cudaSetDevice(0) != cudaSuccess) return false;
    if (cublasCreate(&g_cublas) != CUBLAS_STATUS_SUCCESS) return false;
    // Use the default (legacy) stream, matching our kernel launches and
    // synchronous memcpy calls, so everything stays ordered.
    cublasSetStream(g_cublas, cudaStreamLegacy);
    return true;
}

// Factor a small upper-triangular panel in place (column-major view,
// leading dimension lda).  Launched with nb threads in a single block;
// *info (device) receives j+1 if a non-positive pivot is found at step j.
__global__ void potf2UpperKernel(double* __restrict__ A, int lda, int nb,
                                 int* __restrict__ info) {
    __shared__ double s_diag;
    __shared__ int s_err;
    const int tid = threadIdx.x;
    if (tid == 0) s_err = 0;
    __syncthreads();

    for (int j = 0; j < nb; ++j) {
        if (tid == 0) {
            double sum = 0.0;
            for (int k = 0; k < j; ++k) {
                const double v = A[k + j * lda];
                sum += v * v;
            }
            const double val = A[j + j * lda] - sum;
            if (val <= 0.0) {
                s_err = j + 1;
                s_diag = 0.0;
            } else {
                s_diag = sqrt(val);
                A[j + j * lda] = s_diag;
            }
        }
        __syncthreads();
        if (s_err != 0) {
            if (tid == 0) *info = s_err;
            return;
        }
        // Parallel column update: thread tid handles i = j+1+tid.
        const int i = j + 1 + tid;
        if (i < nb) {
            double sum = 0.0;
            for (int k = 0; k < j; ++k) {
                sum += A[k + j * lda] * A[k + i * lda];
            }
            A[j + i * lda] = (A[j + i * lda] - sum) / s_diag;
        }
        __syncthreads();
    }
}

// Compute C = B * B^T (in row-major layout) on the GPU and return it as a
// full symmetric row-major host matrix.  Derivation (see header): with
// the buffer interpreted column-major, Bc = B^T, so B*B^T (as a matrix)
// equals Bc^T * Bc, a syrk with trans=T.  cuBLAS fills only the upper
// triangle of the column-major result, which corresponds to the lower
// triangle of the row-major result; the upper row-major triangle is
// filled by symmetry (the matrix is symmetric by construction).
bool gpuSymmetricProduct(const std::vector<double>& B, size_t n,
                         std::vector<double>& C) {
    if (n == 0) {
        C.clear();
        return true;
    }
    if (!ensureCublas()) return false;
    const int ni = (int)n;
    double* dB = nullptr;
    double* dC = nullptr;
    CUDA_CHECK(cudaMalloc(&dB, (size_t)ni * ni * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dC, (size_t)ni * ni * sizeof(double)));
    CUDA_CHECK(cudaMemcpy(dB, B.data(), (size_t)ni * ni * sizeof(double),
                          cudaMemcpyHostToDevice));
    const double alpha = 1.0, beta = 0.0;
    CUBLAS_CHECK(cublasDsyrk(g_cublas, CUBLAS_FILL_MODE_UPPER,
                             CUBLAS_OP_T, ni, ni, &alpha, dB, ni, &beta, dC,
                             ni));
    C.assign((size_t)ni * ni, 0.0);
    CUDA_CHECK(cudaMemcpy(C.data(), dC, (size_t)ni * ni * sizeof(double),
                          cudaMemcpyDeviceToHost));
    cudaFree(dB);
    cudaFree(dC);
    // Fill strict upper triangle (row-major) by symmetry from the lower.
    for (size_t i = 0; i < n; ++i) {
        double* Ci = &C[i * n];
        for (size_t j = i + 1; j < n; ++j) {
            Ci[j] = C[j * n + i];
        }
    }
    return true;
}

bool choleskyOnDevice(double* dA, int n, int* dInfo) {
    const int lda = n;
    const double one = 1.0, minusOne = -1.0;
    for (int k = 0; k < n; k += kPanelWidth) {
        const int nb = std::min(kPanelWidth, n - k);
        double* const panel = dA + k + (size_t)k * lda;

        // 1) Factor the diagonal panel.
        CUDA_CHECK(cudaMemset(dInfo, 0, sizeof(int)));
        potf2UpperKernel<<<1, nb>>>(panel, lda, nb, dInfo);
        int info = 0;
        CUDA_CHECK(cudaMemcpy(&info, dInfo, sizeof(int),
                              cudaMemcpyDeviceToHost));
        if (info != 0) {
            printf("Error: Matrix is not positive definite at diagonal element %d\n",
                   k + info - 1);
            return false;
        }

        const int m = n - (k + nb);
        if (m <= 0) break;
        double* const blk12 = dA + k + (size_t)(k + nb) * lda;  // nb x m

        // 2) Solve U11^T * U12 = M12  (left triangular solve).
        CUBLAS_CHECK(cublasDtrsm(g_cublas, CUBLAS_SIDE_LEFT,
                                 CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T,
                                 CUBLAS_DIAG_NON_UNIT, nb, m, &one, panel,
                                 lda, blk12, lda));

        // 3) M22 -= U12^T * U12  (upper syrk).
        double* const blk22 =
            dA + (k + nb) + (size_t)(k + nb) * lda;  // m x m
        CUBLAS_CHECK(cublasDsyrk(g_cublas, CUBLAS_FILL_MODE_UPPER,
                                 CUBLAS_OP_T, m, nb, &minusOne, blk12, lda,
                                 &one, blk22, lda));
    }
    return true;
}

// Warm up the CUDA runtime / cuBLAS on tiny problems so that module
// loading and kernel selection happen before any timed section.
bool warmUpCuda() {
    if (!ensureCublas()) return false;
    double* d = nullptr;
    int* dInfo = nullptr;
    if (cudaMalloc(&d, 64 * 64 * sizeof(double)) != cudaSuccess)
        return false;
    if (cudaMalloc(&dInfo, sizeof(int)) != cudaSuccess) {
        cudaFree(d);
        return false;
    }
    cudaMemset(d, 0, 64 * 64 * sizeof(double));
    // Set a harmless positive-definite pattern: identity scaled.
    std::vector<double> h(64 * 64, 0.0);
    for (int i = 0; i < 64; ++i) h[i * 64 + i] = 4.0;
    cudaMemcpy(d, h.data(), 64 * 64 * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemset(dInfo, 0, sizeof(int));
    potf2UpperKernel<<<1, 64>>>(d, 64, 64, dInfo);
    const double one = 1.0, minusOne = -1.0;
    cublasDtrsm(g_cublas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER,
                CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, 32, 32, &one, d, 64, d + 32,
                64);
    cublasDsyrk(g_cublas, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T, 32, 32,
                &minusOne, d + 32, 64, &one, d, 64);
    cublasDsyrk(g_cublas, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T, 32, 32, &one,
                d, 64, &one, d + 32, 64);
    cudaDeviceSynchronize();
    cudaFree(d);
    cudaFree(dInfo);
    return true;
}

}  // namespace

bool choleskyDecomposition(std::vector<double>& A, const size_t n) {
    if (n == 0) return true;
    if (!ensureCublas()) {
        printf("Failed to initialise CUDA/cuBLAS\n");
        return false;
    }
    const int ni = (int)n;
    double* dA = nullptr;
    int* dInfo = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, (size_t)ni * ni * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dInfo, sizeof(int)));
    CUDA_CHECK(cudaMemcpy(dA, A.data(), (size_t)ni * ni * sizeof(double),
                          cudaMemcpyHostToDevice));

    const bool ok = choleskyOnDevice(dA, ni, dInfo);

    if (ok) {
        CUDA_CHECK(cudaMemcpy(A.data(), dA,
                              (size_t)ni * ni * sizeof(double),
                              cudaMemcpyDeviceToHost));
        // Zero out upper triangular part (row-major), as in the original.
        for (size_t i = 0; i < n; ++i) {
            double* Ai = &A[i * n];
            for (size_t j = i + 1; j < n; ++j) Ai[j] = 0.0;
        }
    }
    cudaFree(dA);
    cudaFree(dInfo);
    return ok;
}

// Generate a symmetric positive definite matrix
void generatePositiveDefiniteMatrix(std::vector<double>& A, const size_t n) {
    // Method: Create A = B * B^T where B is random
    // This guarantees A is positive semi-definite
    // Then add identity to make it strictly positive definite
    // (computed on the GPU with cuBLAS dsyrk; B itself is generated
    //  on the host with exactly the original rand_r sequence)
    std::vector<double> B(n * n);
    unsigned int seed = 42;

    // Generate random matrix B
    for (size_t i = 0; i < n * n; ++i) {
        B[i] = (rand_r(&seed) / (double)RAND_MAX) - 0.5;
    }

    if (!gpuSymmetricProduct(B, n, A)) {
        printf("Failed to generate matrix on GPU\n");
        exit(1);
    }

    // Add diagonal dominance to ensure positive definiteness
    for (size_t i = 0; i < n; ++i) {
        A[i * n + i] += (double)n;
    }
}

bool validateCholesky(const std::vector<double>& L,
                      const std::vector<double>& A_orig, const size_t n) {
    // Validate by computing L * L^T and comparing with original matrix
    std::vector<double> reconstructed;
    if (!gpuSymmetricProduct(L, n, reconstructed)) {
        printf("Validation failed: GPU reconstruction failed\n");
        return false;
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

    // Initialise CUDA (device, cuBLAS handle, kernel warm-up) up front,
    // before the timed decomposition.
    if (!warmUpCuda()) {
        printf("Failed to initialise CUDA\n");
        return 1;
    }

    // Allocate matrix
    std::vector<double> A(n * n);
    std::vector<double> A_orig;

    // Generate positive definite matrix
    printf("Generating positive definite matrix...\n");
    generatePositiveDefiniteMatrix(A, n);

    if (validate) {
        A_orig = A;  // Save original for validation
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
