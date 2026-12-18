#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <mpi.h>

#include "../common/results_output.hpp"

// Distributed Cholesky decomposition using MPI.
// Rows are distributed cyclically across ranks (row i -> rank i % P).
// The column-oriented left-looking formulation preserves the exact
// floating-point operation order of the original sequential code.

static size_t countLocalRows(size_t n, int rank, int size) {
    if ((size_t)rank >= n) return 0;
    return (n - 1 - (size_t)rank) / (size_t)size + 1;
}

static void computeCountsDispls(size_t n, int size,
                                std::vector<int>& counts,
                                std::vector<int>& displs) {
    counts.resize(size);
    displs.resize(size);
    long long offset = 0;
    for (int r = 0; r < size; ++r) {
        const size_t lr = countLocalRows(n, r, size);
        counts[r] = (int)(lr * n);
        displs[r] = (int)offset;
        offset += (long long)lr * n;
    }
}

static void reorderRankMajor(const std::vector<double>& rankMajor,
                             const std::vector<int>& displs,
                             size_t n, int size,
                             std::vector<double>& out) {
    out.resize(n * n);
    for (int r = 0; r < size; ++r) {
        const size_t lr = countLocalRows(n, r, size);
        for (size_t t = 0; t < lr; ++t) {
            const size_t i = (size_t)r + t * (size_t)size;
            memcpy(out.data() + i * n,
                   rankMajor.data() + (size_t)displs[r] + t * n,
                   n * sizeof(double));
        }
    }
}

bool choleskyDecomposition(std::vector<double>& localA,
                           const size_t localRows,
                           const size_t n,
                           const int rank,
                           const int size,
                           MPI_Comm comm) {
    std::vector<double> rowbuf(n);

    for (size_t j = 0; j < n; ++j) {
        const int owner = (int)(j % (size_t)size);

        if (rank == owner) {
            double* rowj = localA.data() + (j / (size_t)size) * n;
            double sum = 0.0;
            for (size_t k = 0; k < j; ++k) {
                sum += rowj[k] * rowj[k];
            }
            const double val = rowj[j] - sum;
            if (val <= 0.0) {
                rowbuf[j] = -1.0;
            } else {
                const double d = sqrt(val);
                rowj[j] = d;
                rowbuf[j] = d;
            }
            if (j > 0) {
                memcpy(rowbuf.data(), rowj, j * sizeof(double));
            }
        }

        MPI_Bcast(rowbuf.data(), (int)(j + 1), MPI_DOUBLE, owner, comm);

        if (rowbuf[j] <= 0.0) {
            if (rank == 0) {
                printf("Error: Matrix is not positive definite at diagonal element %zu\n", j);
            }
            return false;
        }

        const double diag = rowbuf[j];
        const size_t start_t = ((size_t)rank <= j)
                                   ? ((j - (size_t)rank) / (size_t)size + 1)
                                   : 0;

        for (size_t t = start_t; t < localRows; ++t) {
            double* row = localA.data() + t * n;
            double sum = 0.0;
            for (size_t k = 0; k < j; ++k) {
                sum += row[k] * rowbuf[k];
            }
            row[j] = (row[j] - sum) / diag;
        }
    }

    return true;
}

// Generate a symmetric positive definite matrix distributed by cyclic rows.
void generatePositiveDefiniteMatrix(std::vector<double>& localA,
                                    const size_t localRows,
                                    const size_t n,
                                    const int rank,
                                    const int size,
                                    MPI_Comm comm) {
    std::vector<double> B(n * n);
    if (rank == 0) {
        unsigned int seed = 42;
        for (size_t i = 0; i < n * n; ++i) {
            B[i] = (rand_r(&seed) / (double)RAND_MAX) - 0.5;
        }
    }
    MPI_Bcast(B.data(), (int)(n * n), MPI_DOUBLE, 0, comm);

    for (size_t t = 0; t < localRows; ++t) {
        const size_t i = (size_t)rank + t * (size_t)size;
        const double* Bi = B.data() + i * n;
        double* Ai = localA.data() + t * n;
        for (size_t j = 0; j < n; ++j) {
            const double* Bj = B.data() + j * n;
            double sum = 0.0;
            for (size_t k = 0; k < n; ++k) {
                sum += Bi[k] * Bj[k];
            }
            Ai[j] = sum;
        }
        Ai[i] += (double)n;
    }
}

bool validateCholesky(const std::vector<double>& localA,
                      const std::vector<double>& localOrig,
                      const size_t localRows,
                      const size_t n,
                      const int rank,
                      const int size,
                      MPI_Comm comm,
                      const std::vector<double>& fullRankMajor,
                      const std::vector<int>& displs) {
    double maxError = 0.0;
    double relError = 0.0;

    for (size_t t = 0; t < localRows; ++t) {
        const size_t i = (size_t)rank + t * (size_t)size;
        const double* Li = localA.data() + t * n;
        const double* origRow = localOrig.data() + t * n;
        for (size_t j = 0; j < n; ++j) {
            const size_t jr = j % (size_t)size;
            const double* Lj = fullRankMajor.data() + (size_t)displs[jr] + (j / (size_t)size) * n;
            double sum = 0.0;
            for (size_t k = 0; k < n; ++k) {
                sum += Li[k] * Lj[k];
            }
            const double error = fabs(sum - origRow[j]);
            maxError = std::max(maxError, error);
            const double rel = error / (fabs(origRow[j]) + 1e-10);
            relError = std::max(relError, rel);
        }
        (void)i;
    }

    double globalMax = 0.0;
    double globalRel = 0.0;
    MPI_Reduce(&maxError, &globalMax, 1, MPI_DOUBLE, MPI_MAX, 0, comm);
    MPI_Reduce(&relError, &globalRel, 1, MPI_DOUBLE, MPI_MAX, 0, comm);

    int ok = 0;
    if (rank == 0) {
        printf("Max absolute error: %.10e\n", globalMax);
        printf("Max relative error: %.10e\n", globalRel);
        if (globalRel > 1e-6) {
            printf("Validation failed: relative error too large\n");
            ok = 0;
        } else {
            ok = 1;
        }
    }
    MPI_Bcast(&ok, 1, MPI_INT, 0, comm);
    return ok != 0;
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
    }

    const size_t localRows = countLocalRows(n, rank, size);
    std::vector<double> localA(localRows * n);
    std::vector<double> localOrig;

    if (rank == 0) printf("Generating positive definite matrix...\n");
    generatePositiveDefiniteMatrix(localA, localRows, n, rank, size, MPI_COMM_WORLD);

    if (validate) {
        localOrig = localA;
    }

    if (rank == 0) printf("Computing Cholesky decomposition...\n");

    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    bool success = choleskyDecomposition(localA, localRows, n, rank, size, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    if (!success) {
        if (rank == 0) printf("Cholesky decomposition failed\n");
        MPI_Finalize();
        return 1;
    }

    // Zero out upper triangular part.
    for (size_t t = 0; t < localRows; ++t) {
        const size_t i = (size_t)rank + t * (size_t)size;
        double* row = localA.data() + t * n;
        for (size_t j = i + 1; j < n; ++j) {
            row[j] = 0.0;
        }
    }

    if (rank == 0) {
        printf("Computation time: %ld ms\n", duration.count());

        double ops = (double)n * n * n / 3.0;
        double gflops = ops / (duration.count() / 1000.0) / 1e9;
        printf("Performance: %.3f GFLOPS\n", gflops);
    }

    std::vector<int> counts;
    std::vector<int> displs;
    computeCountsDispls(n, size, counts, displs);

    std::vector<double> fullRankMajor;

    if (validate) {
        fullRankMajor.resize(n * n);
        MPI_Allgatherv(localA.data(), (int)(localRows * n), MPI_DOUBLE,
                       fullRankMajor.data(), counts.data(), displs.data(),
                       MPI_DOUBLE, MPI_COMM_WORLD);

        if (printResults && rank == 0) {
            std::vector<double> fullA;
            reorderRankMajor(fullRankMajor, displs, n, size, fullA);
            print_results(fullA, "CholeskyL");
        }

        if (rank == 0) printf("Validating result...\n");
        bool valid = validateCholesky(localA, localOrig, localRows, n, rank, size,
                                      MPI_COMM_WORLD, fullRankMajor, displs);
        if (rank == 0) {
            if (valid) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
            }
        }
        exitCode = valid ? 0 : 1;
    } else if (printResults) {
        if (rank == 0) {
            fullRankMajor.resize(n * n);
        }
        MPI_Gatherv(localA.data(), (int)(localRows * n), MPI_DOUBLE,
                    rank == 0 ? fullRankMajor.data() : nullptr,
                    counts.data(), displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        if (rank == 0) {
            std::vector<double> fullA;
            reorderRankMajor(fullRankMajor, displs, n, size, fullA);
            print_results(fullA, "CholeskyL");
        }
    }

    MPI_Finalize();
    return exitCode;
}
