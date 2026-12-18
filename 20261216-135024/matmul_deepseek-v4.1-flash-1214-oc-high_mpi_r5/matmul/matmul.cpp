#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <mpi.h>

#include "../common/results_output.hpp"

// Generate pseudo-random values for matrix initialization
constexpr double getPseudoRndValue(const size_t N, const size_t i, const size_t j) noexcept {
    return (((i + 1) * (i + j + 1) * 1299709) % (N * N)) / static_cast<double>(N * N);
}

void initMatrix(std::vector<double>& mat, const size_t N) {
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            mat[i * N + j] = getPseudoRndValue(N, i, j);
        }
    }
}

void initMatrixRows(std::vector<double>& mat, const size_t N, const size_t rowStart,
                    const size_t numRows) {
    for (size_t i = 0; i < numRows; ++i) {
        const size_t gi = rowStart + i;
        for (size_t j = 0; j < N; ++j) {
            mat[i * N + j] = getPseudoRndValue(N, gi, j);
        }
    }
}

// Each rank owns a contiguous block of rows of A and C. B is replicated.
// The per-element accumulation still proceeds over k in increasing order,
// preserving the semantics (and floating-point result) of the original code.
void matrixMultiply(const std::vector<double>& A, const std::vector<double>& B,
                    std::vector<double>& C, const size_t N, const size_t rows) {
    if (rows == 0 || N == 0) {
        return;
    }

    constexpr size_t BI = 32;
    constexpr size_t BJ = 64;
    constexpr size_t BK = 64;
    constexpr size_t MR = 4;

    const double* __restrict a = A.data();
    const double* __restrict b = B.data();
    double* __restrict c = C.data();

    for (size_t ii = 0; ii < rows; ii += BI) {
        const size_t iEnd = std::min(ii + BI, rows);
        for (size_t jj = 0; jj < N; jj += BJ) {
            const size_t jEnd = std::min(jj + BJ, N);
            for (size_t kk = 0; kk < N; kk += BK) {
                const size_t kEnd = std::min(kk + BK, N);
                for (size_t k = kk; k < kEnd; ++k) {
                    const double* __restrict brow = b + k * N;
                    for (size_t i = ii; i < iEnd; i += MR) {
                        if (i + MR <= iEnd) {
                            const double a0 = a[(i + 0) * N + k];
                            const double a1 = a[(i + 1) * N + k];
                            const double a2 = a[(i + 2) * N + k];
                            const double a3 = a[(i + 3) * N + k];
                            double* __restrict c0 = c + (i + 0) * N;
                            double* __restrict c1 = c + (i + 1) * N;
                            double* __restrict c2 = c + (i + 2) * N;
                            double* __restrict c3 = c + (i + 3) * N;
                            for (size_t j = jj; j < jEnd; ++j) {
                                const double bv = brow[j];
                                c0[j] += a0 * bv;
                                c1[j] += a1 * bv;
                                c2[j] += a2 * bv;
                                c3[j] += a3 * bv;
                            }
                        } else {
                            for (size_t r = i; r < iEnd; ++r) {
                                const double ar = a[r * N + k];
                                double* __restrict cr = c + r * N;
                                for (size_t j = jj; j < jEnd; ++j) {
                                    cr[j] += ar * brow[j];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

// Simple validation: compute a single element and compare
bool validateResult(const std::vector<double>& A, const std::vector<double>& B,
                    const std::vector<double>& C, const size_t N,
                    const size_t rowStart, const size_t localRows) {
    // Check a few random positions
    constexpr size_t checkPoints[] = {0, 1, 2, 3, 4};

    bool localValid = true;
    for (size_t pi = 0; pi < 5; ++pi) {
        for (size_t pj = 0; pj < 5; ++pj) {
            const size_t i = checkPoints[pi] % N;
            const size_t j = checkPoints[pj] % N;

            if (i < rowStart || i >= rowStart + localRows) {
                continue;
            }

            double expected = 0.0;
            for (size_t k = 0; k < N; ++k) {
                expected += A[(i - rowStart) * N + k] * B[k * N + j];
            }

            const double actual = C[(i - rowStart) * N + j];
            const double relError = std::abs((actual - expected) / (expected + 1e-10));

            if (relError > 1e-6) {
                printf("Validation failed at (%zu, %zu): expected %.10f, got %.10f (error: %.10e)\n",
                       i, j, expected, actual, relError);
                localValid = false;
            }
        }
    }

    int localFlag = localValid ? 1 : 0;
    int globalFlag = 0;
    MPI_Allreduce(&localFlag, &globalFlag, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    return globalFlag != 0;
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
    MPI_Init(&argc, &argv);

    int rank = 0;
    int commSize = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &commSize);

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
            if (rank == 0) {
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 0;
        } else {
            if (rank == 0) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 1;
        }
    }

    const size_t baseRows = N / static_cast<size_t>(commSize);
    const size_t remRows = N % static_cast<size_t>(commSize);
    const size_t localRows = baseRows + (static_cast<size_t>(rank) < remRows ? 1 : 0);
    const size_t rowStart = static_cast<size_t>(rank) * baseRows +
                            std::min(static_cast<size_t>(rank), remRows);

    if (rank == 0) {
        printf("Matrix Multiplication Benchmark\n");
        printf("Matrix size: %zu x %zu\n", N, N);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // Allocate matrices: each rank stores its rows of A and C, and all of B.
    std::vector<double> A(localRows * N);
    std::vector<double> B(N * N);
    std::vector<double> C(localRows * N, 0.0);

    // Initialize matrices
    if (rank == 0) {
        printf("Initializing matrices...\n");
    }
    initMatrixRows(A, N, rowStart, localRows);
    initMatrix(B, N);

    // Perform matrix multiplication
    if (rank == 0) {
        printf("Computing matrix multiplication...\n");
    }
    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    matrixMultiply(A, B, C, N, localRows);

    auto end = std::chrono::high_resolution_clock::now();
    long long localDuration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    long long durationMs = 0;
    MPI_Reduce(&localDuration, &durationMs, 1, MPI_LONG_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("Computation time: %ld ms\n", static_cast<long>(durationMs));

        // Calculate GFLOPS
        double gflops = (2.0 * N * N * N) / (durationMs / 1000.0) / 1e9;
        printf("Performance: %.3f GFLOPS\n", gflops);
    }

    // Print results for external validation
    if (printResults) {
        std::vector<int> recvCounts(static_cast<size_t>(commSize), 0);
        std::vector<int> displs(static_cast<size_t>(commSize), 0);
        int offset = 0;
        for (int r = 0; r < commSize; ++r) {
            const size_t rows = baseRows + (static_cast<size_t>(r) < remRows ? 1 : 0);
            recvCounts[static_cast<size_t>(r)] = static_cast<int>(rows * N);
            displs[static_cast<size_t>(r)] = offset;
            offset += recvCounts[static_cast<size_t>(r)];
        }
        std::vector<double> fullC;
        if (rank == 0) {
            fullC.resize(N * N);
        }
        MPI_Gatherv(C.data(), static_cast<int>(localRows * N), MPI_DOUBLE,
                    rank == 0 ? fullC.data() : nullptr,
                    recvCounts.data(), displs.data(), MPI_DOUBLE,
                    0, MPI_COMM_WORLD);
        if (rank == 0) {
            print_results(fullC, "MatrixC");
        }
    }

    // Validation
    if (validate) {
        if (rank == 0) {
            printf("Validating result...\n");
        }
        bool valid = validateResult(A, B, C, N, rowStart, localRows);

        if (rank == 0) {
            if (valid) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
            }
        }
        MPI_Finalize();
        return valid ? 0 : 1;
    }

    MPI_Finalize();
    return 0;
}
