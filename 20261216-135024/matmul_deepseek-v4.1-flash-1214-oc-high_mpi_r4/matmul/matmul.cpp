#include <mpi.h>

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
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            mat[i * N + j] = getPseudoRndValue(N, i, j);
        }
    }
}

void initMatrixRows(std::vector<double>& mat, const size_t N,
                    const size_t rowStart, const size_t numRows) {
    for (size_t li = 0; li < numRows; ++li) {
        const size_t i = rowStart + li;
        for (size_t j = 0; j < N; ++j) {
            mat[li * N + j] = getPseudoRndValue(N, i, j);
        }
    }
}

// Cache-blocked matrix multiplication. The k-loop order is preserved for each
// output element, so the floating-point result is identical to the original.
void matrixMultiply(const double* __restrict__ A, const double* __restrict__ B,
                    double* __restrict__ C, const size_t numRows, const size_t N) {
    constexpr size_t IB = 4;
    constexpr size_t JB = 256;

    for (size_t i0 = 0; i0 < numRows; i0 += IB) {
        const size_t i1 = std::min(i0 + IB, numRows);
        for (size_t j0 = 0; j0 < N; j0 += JB) {
            const size_t j1 = std::min(j0 + JB, N);

            for (size_t i = i0; i < i1; ++i) {
                double* __restrict__ crow = C + i * N;
                for (size_t j = j0; j < j1; ++j) {
                    crow[j] = 0.0;
                }
            }

            for (size_t k = 0; k < N; ++k) {
                const double* __restrict__ brow = B + k * N;
                for (size_t i = i0; i < i1; ++i) {
                    const double a = A[i * N + k];
                    double* __restrict__ crow = C + i * N;
                    for (size_t j = j0; j < j1; ++j) {
                        crow[j] += a * brow[j];
                    }
                }
            }
        }
    }
}

// Simple validation: compute a single element and compare
bool validateResult(const std::vector<double>& B, const std::vector<double>& C, const size_t N) {
    // Check a few random positions
    constexpr size_t checkPoints[] = {0, 1, 2, 3, 4};

    for (size_t pi = 0; pi < 5; ++pi) {
        for (size_t pj = 0; pj < 5; ++pj) {
            const size_t i = checkPoints[pi] % N;
            const size_t j = checkPoints[pj] % N;

            double expected = 0.0;
            for (size_t k = 0; k < N; ++k) {
                expected += getPseudoRndValue(N, i, k) * B[k * N + j];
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
    MPI_Init(&argc, &argv);

    int rank = 0;
    int numProcs = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &numProcs);

    size_t N = 512;
    bool validate = false;
    bool printResults = false;
    int exitCode = 0;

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

    if (rank == 0) {
        printf("Matrix Multiplication Benchmark\n");
        printf("Matrix size: %zu x %zu\n", N, N);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // Distribute rows of A and C across ranks; each rank holds all of B.
    const size_t baseRows = N / static_cast<size_t>(numProcs);
    const size_t remainder = N % static_cast<size_t>(numProcs);
    const size_t localRows = baseRows + (static_cast<size_t>(rank) < remainder ? 1 : 0);
    const size_t rowStart = static_cast<size_t>(rank) * baseRows
                          + std::min(static_cast<size_t>(rank), remainder);

    std::vector<double> A(localRows * N);
    std::vector<double> B(N * N);
    std::vector<double> C(localRows * N);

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

    matrixMultiply(A.data(), B.data(), C.data(), localRows, N);

    auto end = std::chrono::high_resolution_clock::now();
    long localDuration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    long duration = 0;
    MPI_Reduce(&localDuration, &duration, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("Computation time: %ld ms\n", duration);

        // Calculate GFLOPS
        double gflops = (2.0 * N * N * N) / (duration / 1000.0) / 1e9;
        printf("Performance: %.3f GFLOPS\n", gflops);
    }

    std::vector<double> fullC;
    if (printResults || validate) {
        std::vector<int> counts;
        std::vector<int> displs;
        if (rank == 0) {
            counts.resize(numProcs);
            displs.resize(numProcs);
            fullC.resize(N * N);
            for (int p = 0; p < numProcs; ++p) {
                const size_t pRows = baseRows + (static_cast<size_t>(p) < remainder ? 1 : 0);
                const size_t pStart = static_cast<size_t>(p) * baseRows
                                    + std::min(static_cast<size_t>(p), remainder);
                counts[p] = static_cast<int>(pRows * N);
                displs[p] = static_cast<int>(pStart * N);
            }
        }
        MPI_Gatherv(C.data(), static_cast<int>(localRows * N), MPI_DOUBLE,
                    rank == 0 ? fullC.data() : nullptr,
                    rank == 0 ? counts.data() : nullptr,
                    rank == 0 ? displs.data() : nullptr,
                    MPI_DOUBLE, 0, MPI_COMM_WORLD);
    }

    // Print results for external validation
    if (printResults && rank == 0) {
        print_results(fullC, "MatrixC");
    }

    // Validation
    if (validate) {
        if (rank == 0) {
            printf("Validating result...\n");
        }
        bool valid = true;
        if (rank == 0) {
            valid = validateResult(B, fullC, N);
            if (valid) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
            }
        }
        if (!valid) {
            exitCode = 1;
        }
    }

    MPI_Finalize();
    return exitCode;
}
