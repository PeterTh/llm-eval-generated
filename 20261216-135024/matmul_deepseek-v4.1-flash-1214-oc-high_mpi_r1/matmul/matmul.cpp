#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <mpi.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include "../common/results_output.hpp"

// Generate pseudo-random values for matrix initialization
constexpr double getPseudoRndValue(const size_t N, const size_t i, const size_t j) noexcept {
    return (((i + 1) * (i + j + 1) * 1299709) % (N * N)) / static_cast<double>(N * N);
}

void initMatrixBlock(std::vector<double>& A, std::vector<double>& B,
                     const size_t N, const size_t rowStart, const size_t rows,
                     const size_t colStart, const size_t cols) {
    A.resize(rows * N);
    for (size_t i = 0; i < rows; ++i) {
        const size_t gi = rowStart + i;
        for (size_t k = 0; k < N; ++k) {
            A[i * N + k] = getPseudoRndValue(N, gi, k);
        }
    }

    B.resize(N * cols);
    for (size_t k = 0; k < N; ++k) {
        for (size_t j = 0; j < cols; ++j) {
            B[k * cols + j] = getPseudoRndValue(N, k, colStart + j);
        }
    }
}

static inline void microKernel4x8(const double* __restrict__ A, const size_t lda,
                                  const double* __restrict__ B, const size_t ldb,
                                  double* __restrict__ C, const size_t ldc,
                                  const size_t K) {
#if defined(__AVX2__)
    __m256d c00 = _mm256_setzero_pd();
    __m256d c01 = _mm256_setzero_pd();
    __m256d c10 = _mm256_setzero_pd();
    __m256d c11 = _mm256_setzero_pd();
    __m256d c20 = _mm256_setzero_pd();
    __m256d c21 = _mm256_setzero_pd();
    __m256d c30 = _mm256_setzero_pd();
    __m256d c31 = _mm256_setzero_pd();

    for (size_t k = 0; k < K; ++k) {
        const double* __restrict__ bk = B + k * ldb;
        const __m256d b0 = _mm256_loadu_pd(bk);
        const __m256d b1 = _mm256_loadu_pd(bk + 4);

        const __m256d a0 = _mm256_set1_pd(A[0 * lda + k]);
        c00 = _mm256_add_pd(c00, _mm256_mul_pd(a0, b0));
        c01 = _mm256_add_pd(c01, _mm256_mul_pd(a0, b1));

        const __m256d a1 = _mm256_set1_pd(A[1 * lda + k]);
        c10 = _mm256_add_pd(c10, _mm256_mul_pd(a1, b0));
        c11 = _mm256_add_pd(c11, _mm256_mul_pd(a1, b1));

        const __m256d a2 = _mm256_set1_pd(A[2 * lda + k]);
        c20 = _mm256_add_pd(c20, _mm256_mul_pd(a2, b0));
        c21 = _mm256_add_pd(c21, _mm256_mul_pd(a2, b1));

        const __m256d a3 = _mm256_set1_pd(A[3 * lda + k]);
        c30 = _mm256_add_pd(c30, _mm256_mul_pd(a3, b0));
        c31 = _mm256_add_pd(c31, _mm256_mul_pd(a3, b1));
    }

    _mm256_storeu_pd(C + 0 * ldc, c00);
    _mm256_storeu_pd(C + 0 * ldc + 4, c01);
    _mm256_storeu_pd(C + 1 * ldc, c10);
    _mm256_storeu_pd(C + 1 * ldc + 4, c11);
    _mm256_storeu_pd(C + 2 * ldc, c20);
    _mm256_storeu_pd(C + 2 * ldc + 4, c21);
    _mm256_storeu_pd(C + 3 * ldc, c30);
    _mm256_storeu_pd(C + 3 * ldc + 4, c31);
#else
    double acc[4][8] = {};
    for (size_t k = 0; k < K; ++k) {
        const double* __restrict__ bk = B + k * ldb;
        const double a0 = A[0 * lda + k];
        const double a1 = A[1 * lda + k];
        const double a2 = A[2 * lda + k];
        const double a3 = A[3 * lda + k];
        for (size_t j = 0; j < 8; ++j) {
            const double bv = bk[j];
            acc[0][j] += a0 * bv;
            acc[1][j] += a1 * bv;
            acc[2][j] += a2 * bv;
            acc[3][j] += a3 * bv;
        }
    }
    for (size_t r = 0; r < 4; ++r) {
        double* __restrict__ cr = C + r * ldc;
        for (size_t j = 0; j < 8; ++j) {
            cr[j] = acc[r][j];
        }
    }
#endif
}

static inline void edgeKernel(const double* __restrict__ A, const size_t lda,
                              const double* __restrict__ B, const size_t ldb,
                              double* __restrict__ C, const size_t ldc,
                              const size_t K, const size_t mr, const size_t nr) {
    for (size_t k = 0; k < K; ++k) {
        const double* __restrict__ bk = B + k * ldb;
        for (size_t r = 0; r < mr; ++r) {
            const double av = A[r * lda + k];
            double* __restrict__ cr = C + r * ldc;
            for (size_t j = 0; j < nr; ++j) {
                cr[j] += av * bk[j];
            }
        }
    }
}

void matrixMultiplyBlock(const std::vector<double>& A, const std::vector<double>& B,
                         std::vector<double>& C, const size_t rows,
                         const size_t N, const size_t cols) {
    if (rows == 0 || cols == 0) {
        return;
    }

    std::fill(C.begin(), C.end(), 0.0);

    constexpr size_t MR = 4;
    constexpr size_t NR = 8;
    constexpr size_t ROW_BLOCK = 64;

    for (size_t ib = 0; ib < rows; ib += ROW_BLOCK) {
        const size_t iEnd = std::min(ib + ROW_BLOCK, rows);
        for (size_t j0 = 0; j0 < cols; j0 += NR) {
            const size_t jn = std::min(NR, cols - j0);
            for (size_t r0 = ib; r0 < iEnd; r0 += MR) {
                const size_t im = std::min(MR, iEnd - r0);
                const double* Ap = A.data() + r0 * N;
                const double* Bp = B.data() + j0;
                double* Cp = C.data() + r0 * cols + j0;
                if (im == MR && jn == NR) {
                    microKernel4x8(Ap, N, Bp, cols, Cp, cols, N);
                } else {
                    edgeKernel(Ap, N, Bp, cols, Cp, cols, N, im, jn);
                }
            }
        }
    }
}

// Simple validation: compute a single element and compare
bool validateResult(const std::vector<double>& C, const size_t N) {
    // Check a few random positions
    constexpr size_t checkPoints[] = {0, 1, 2, 3, 4};

    for (size_t pi = 0; pi < 5; ++pi) {
        for (size_t pj = 0; pj < 5; ++pj) {
            const size_t i = checkPoints[pi] % N;
            const size_t j = checkPoints[pj] % N;

            double expected = 0.0;
            for (size_t k = 0; k < N; ++k) {
                const double a = getPseudoRndValue(N, i, k);
                const double b = getPseudoRndValue(N, k, j);
                expected += a * b;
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

static void splitRange(const size_t total, const int parts, const int index,
                       size_t& start, size_t& count) {
    const size_t base = total / static_cast<size_t>(parts);
    const size_t rem = total % static_cast<size_t>(parts);
    const size_t idx = static_cast<size_t>(index);
    start = idx * base + std::min(idx, rem);
    count = base + (idx < rem ? 1 : 0);
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0;
    int worldSize = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &worldSize);
    const bool isRoot = (rank == 0);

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
            if (isRoot) {
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 0;
        } else {
            if (isRoot) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 1;
        }
    }

    // Create a balanced 2D process grid
    int pr = 1;
    for (int d = static_cast<int>(std::sqrt(static_cast<double>(worldSize))); d >= 1; --d) {
        if (worldSize % d == 0) {
            pr = d;
            break;
        }
    }
    const int pc = worldSize / pr;
    const int rowRank = rank / pc;
    const int colRank = rank % pc;

    size_t rowStart = 0, rows = 0;
    size_t colStart = 0, cols = 0;
    splitRange(N, pr, rowRank, rowStart, rows);
    splitRange(N, pc, colRank, colStart, cols);

    if (isRoot) {
        printf("Matrix Multiplication Benchmark\n");
        printf("Matrix size: %zu x %zu\n", N, N);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // Allocate local matrix blocks. Each block is initialized directly from the
    // deterministic generator, avoiding any upfront matrix communication.
    std::vector<double> A;
    std::vector<double> B;
    std::vector<double> C(rows * cols);

    if (isRoot) {
        printf("Initializing matrices...\n");
    }
    initMatrixBlock(A, B, N, rowStart, rows, colStart, cols);

    if (isRoot) {
        printf("Computing matrix multiplication...\n");
    }

    MPI_Barrier(MPI_COMM_WORLD);
    const auto start = std::chrono::high_resolution_clock::now();

    matrixMultiplyBlock(A, B, C, rows, N, cols);

    MPI_Barrier(MPI_COMM_WORLD);
    const auto end = std::chrono::high_resolution_clock::now();
    const auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    const long localTimeMs = duration.count();
    long maxTimeMs = 0;
    MPI_Reduce(&localTimeMs, &maxTimeMs, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

    int exitCode = 0;
    if (isRoot) {
        printf("Computation time: %ld ms\n", maxTimeMs);

        const double gflops = (2.0 * N * N * N) / (maxTimeMs / 1000.0) / 1e9;
        printf("Performance: %.3f GFLOPS\n", gflops);
    }

    if (printResults || validate) {
        // Gather all distributed C blocks onto the root process.
        std::vector<int> recvCounts;
        std::vector<int> displs;
        std::vector<double> recvBuffer;
        if (isRoot) {
            recvCounts.resize(static_cast<size_t>(worldSize));
            displs.resize(static_cast<size_t>(worldSize));
            int offset = 0;
            for (int r = 0; r < worldSize; ++r) {
                const int rr = r / pc;
                const int cc = r % pc;
                size_t rs = 0, rc = 0, cs = 0, ccnt = 0;
                splitRange(N, pr, rr, rs, rc);
                splitRange(N, pc, cc, cs, ccnt);
                const int cnt = static_cast<int>(rc * ccnt);
                recvCounts[static_cast<size_t>(r)] = cnt;
                displs[static_cast<size_t>(r)] = offset;
                offset += cnt;
            }
            recvBuffer.resize(N * N);
        }

        const int localCount = static_cast<int>(rows * cols);
        MPI_Gatherv(C.data(), localCount, MPI_DOUBLE,
                    isRoot ? recvBuffer.data() : nullptr,
                    isRoot ? recvCounts.data() : nullptr,
                    isRoot ? displs.data() : nullptr,
                    MPI_DOUBLE, 0, MPI_COMM_WORLD);

        if (isRoot) {
            std::vector<double> fullC(N * N);
            for (int r = 0; r < worldSize; ++r) {
                const int rr = r / pc;
                const int cc = r % pc;
                size_t rs = 0, rc = 0, cs = 0, ccnt = 0;
                splitRange(N, pr, rr, rs, rc);
                splitRange(N, pc, cc, cs, ccnt);
                const double* block = recvBuffer.data() + displs[static_cast<size_t>(r)];
                for (size_t i = 0; i < rc; ++i) {
                    std::memcpy(&fullC[(rs + i) * N + cs],
                                &block[i * ccnt],
                                ccnt * sizeof(double));
                }
            }

            // Print results for external validation
            if (printResults) {
                print_results(fullC, "MatrixC");
            }

            // Validation
            if (validate) {
                printf("Validating result...\n");
                const bool valid = validateResult(fullC, N);

                if (valid) {
                    printf("Validation: PASSED\n");
                } else {
                    printf("Validation: FAILED\n");
                    exitCode = 1;
                }
            }
        }

        if (validate) {
            MPI_Bcast(&exitCode, 1, MPI_INT, 0, MPI_COMM_WORLD);
        }
    }

    MPI_Finalize();
    return exitCode;
}
