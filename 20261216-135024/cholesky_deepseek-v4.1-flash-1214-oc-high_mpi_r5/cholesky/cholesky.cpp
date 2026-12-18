#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <mpi.h>

#include "../common/results_output.hpp"

static size_t rowsForRank(size_t n, int rank, int size) {
    const size_t r = static_cast<size_t>(rank);
    const size_t p = static_cast<size_t>(size);
    if (r >= n) return 0;
    return (n - 1 - r) / p + 1;
}

// Generate the lower triangle of A = B * B^T + n * I with cyclic row
// distribution. Each element follows the sequential operation order.
static void generatePositiveDefiniteMatrix(std::vector<double>& A_local,
                                            const size_t n,
                                            const size_t localRows,
                                            const int rank,
                                            const int size) {
    const size_t P = static_cast<size_t>(size);
    const size_t R = static_cast<size_t>(rank);

    std::vector<double> B_local(localRows * n);
    unsigned int seed = 42;

    for (size_t i = 0; i < n; ++i) {
        if (i % P == R) {
            const size_t l = (i - R) / P;
            double* row = &B_local[l * n];
            for (size_t k = 0; k < n; ++k) {
                row[k] = (rand_r(&seed) / (double)RAND_MAX) - 0.5;
            }
        } else {
            for (size_t k = 0; k < n; ++k) {
                (void)rand_r(&seed);
            }
        }
    }

    std::vector<double> bRow(n);
    seed = 42;
    for (size_t j = 0; j < n; ++j) {
        for (size_t k = 0; k < n; ++k) {
            bRow[k] = (rand_r(&seed) / (double)RAND_MAX) - 0.5;
        }

        const size_t l_start = (j <= R) ? 0 : (j - R + P - 1) / P;
        for (size_t l = l_start; l < localRows; ++l) {
            const double* bi = &B_local[l * n];
            double sum = 0.0;
            for (size_t k = 0; k < n; ++k) {
                sum += bi[k] * bRow[k];
            }
            A_local[l * n + j] = sum;
        }
    }

    for (size_t l = 0; l < localRows; ++l) {
        const size_t i = R + l * P;
        A_local[l * n + i] += static_cast<double>(n);
    }
}

// Gather the distributed lower triangle to rank 0 and build the full matrix.
static std::vector<double> gatherMatrix(const std::vector<double>& A_local,
                                        const size_t n,
                                        const size_t localRows,
                                        const int rank,
                                        const int size,
                                        MPI_Comm comm,
                                        bool mirrorUpper) {
    const size_t P = static_cast<size_t>(size);
    const size_t R = static_cast<size_t>(rank);

    size_t lowerCount = 0;
    for (size_t l = 0; l < localRows; ++l) {
        lowerCount += R + l * P + 1;
    }

    std::vector<double> sendBuf(lowerCount);
    size_t pos = 0;
    for (size_t l = 0; l < localRows; ++l) {
        const size_t i = R + l * P;
        const double* row = &A_local[l * n];
        for (size_t j = 0; j <= i; ++j) {
            sendBuf[pos++] = row[j];
        }
    }

    std::vector<int> counts(size, 0);
    std::vector<int> displs(size, 0);
    long long total = 0;
    for (int r = 0; r < size; ++r) {
        const size_t Lr = rowsForRank(n, r, size);
        const long long cnt = static_cast<long long>(Lr) * (r + 1)
                            + static_cast<long long>(P) * static_cast<long long>(Lr)
                              * static_cast<long long>(Lr > 0 ? Lr - 1 : 0) / 2;
        counts[r] = static_cast<int>(cnt);
        displs[r] = static_cast<int>(total);
        total += cnt;
    }

    std::vector<double> recvBuf;
    if (rank == 0) {
        recvBuf.resize(static_cast<size_t>(total));
    }

    double dummy = 0.0;
    const double* sendPtr = sendBuf.empty() ? &dummy : sendBuf.data();
    double* recvPtr = (rank == 0) ? recvBuf.data() : nullptr;
    MPI_Gatherv(sendPtr, static_cast<int>(lowerCount), MPI_DOUBLE,
                recvPtr, counts.data(), displs.data(), MPI_DOUBLE,
                0, comm);

    if (rank != 0) return {};

    std::vector<double> full(n * n, 0.0);
    for (int r = 0; r < size; ++r) {
        const size_t Lr = rowsForRank(n, r, size);
        size_t off = static_cast<size_t>(displs[r]);
        for (size_t l = 0; l < Lr; ++l) {
            const size_t i = static_cast<size_t>(r) + l * P;
            for (size_t j = 0; j <= i; ++j) {
                const double v = recvBuf[off++];
                full[i * n + j] = v;
                if (mirrorUpper) {
                    full[j * n + i] = v;
                }
            }
        }
    }
    return full;
}

// Distributed Cholesky decomposition with cyclic row distribution.
// The column-oriented computation executes the same floating-point operations
// in the same order as the sequential row-oriented implementation.
static bool choleskyDecomposition(std::vector<double>& A,
                                  const size_t n,
                                  const size_t localRows,
                                  const int rank,
                                  const int size,
                                  MPI_Comm comm) {
    const size_t P = static_cast<size_t>(size);
    const size_t R = static_cast<size_t>(rank);

    std::vector<double> rowBuf(n > 0 ? n : 1);

    for (size_t j = 0; j < n; ++j) {
        const size_t root = j % P;
        const size_t lj = j / P;

        if (R == root) {
            double* rowj = &A[lj * n];
            double sum = 0.0;
            for (size_t k = 0; k < j; ++k) {
                sum += rowj[k] * rowj[k];
            }
            const double val = rowj[j] - sum;
            double diag = 0.0;
            if (val > 0.0) {
                diag = sqrt(val);
            }
            rowj[j] = diag;
            for (size_t k = 0; k <= j; ++k) {
                rowBuf[k] = rowj[k];
            }
        }

        MPI_Bcast(rowBuf.data(), static_cast<int>(j + 1), MPI_DOUBLE,
                  static_cast<int>(root), comm);

        if (rowBuf[j] <= 0.0) {
            if (rank == 0) {
                printf("Error: Matrix is not positive definite at diagonal element %zu\n", j);
            }
            return false;
        }

        const double diag = rowBuf[j];
        const size_t l0 = (j < R) ? 0 : (j - R) / P + 1;
        for (size_t l = l0; l < localRows; ++l) {
            double* rowi = &A[l * n];
            double sum = 0.0;
            for (size_t k = 0; k < j; ++k) {
                sum += rowi[k] * rowBuf[k];
            }
            rowi[j] = (rowi[j] - sum) / diag;
        }
    }

    return true;
}

bool validateCholesky(const std::vector<double>& L, const std::vector<double>& A_orig, const size_t n) {
    std::vector<double> reconstructed(n * n);

    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            double sum = 0.0;
            for (size_t k = 0; k < n; ++k) {
                sum += L[i * n + k] * L[j * n + k];
            }
            reconstructed[i * n + j] = sum;
        }
    }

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
    MPI_Init(&argc, &argv);
    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    size_t n = 512;
    bool validate = false;
    bool printResults = false;
    int exitCode = 0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            n = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            printResults = true;
        } else if (strcmp(argv[i], "-h") == 0) {
            if (rank == 0) printUsage(argv[0]);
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
        printf("Cholesky Decomposition Benchmark\n");
        printf("Matrix size: %zu x %zu\n", n, n);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Generating positive definite matrix...\n");
    }

    const size_t localRows = rowsForRank(n, rank, size);
    std::vector<double> A(localRows * n, 0.0);
    generatePositiveDefiniteMatrix(A, n, localRows, rank, size);

    std::vector<double> A_orig;
    if (validate) {
        std::vector<double> gathered = gatherMatrix(A, n, localRows, rank, size, MPI_COMM_WORLD, true);
        if (rank == 0) A_orig = std::move(gathered);
    }

    if (rank == 0) {
        printf("Computing Cholesky decomposition...\n");
    }

    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();
    bool success = choleskyDecomposition(A, n, localRows, rank, size, MPI_COMM_WORLD);
    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    if (!success) {
        if (rank == 0) {
            printf("Cholesky decomposition failed\n");
        }
        MPI_Finalize();
        return 1;
    }

    if (rank == 0) {
        printf("Computation time: %ld ms\n", duration.count());
        double ops = (double)n * n * n / 3.0;
        double gflops = ops / (duration.count() / 1000.0) / 1e9;
        printf("Performance: %.3f GFLOPS\n", gflops);
    }

    if (printResults || validate) {
        std::vector<double> full = gatherMatrix(A, n, localRows, rank, size, MPI_COMM_WORLD, false);
        if (rank == 0) {
            if (printResults) {
                print_results(full, "CholeskyL");
            }
            if (validate) {
                printf("Validating result...\n");
                bool valid = validateCholesky(full, A_orig, n);
                if (valid) {
                    printf("Validation: PASSED\n");
                } else {
                    printf("Validation: FAILED\n");
                    exitCode = 1;
                }
            }
        }
    }

    MPI_Finalize();
    return exitCode;
}
