#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <mpi.h>

#include "../common/results_output.hpp"

// Distributed Cholesky decomposition (MPI, row-cyclic distribution).
// Decomposes positive definite matrix A into L * L^T where L is lower triangular.
// Local rows are stored transposed: column c, local row l -> A[c * nlocal + l].
bool choleskyDecomposition(std::vector<double>& A, const size_t n,
                           const size_t nlocal, const int rank, const int size) {
    const size_t P = static_cast<size_t>(size);
    const size_t R = static_cast<size_t>(rank);
    double* LT = A.data();
    constexpr size_t BS = 8;
    const bool parallel = (size > 1);
    std::vector<double> panelRow(BS * n);
    std::vector<double> sums(BS * nlocal);

    for (size_t j0 = 0; j0 < n; j0 += BS) {
        const size_t Bp = std::min(BS, n - j0);

        // Make the already-completed prefix of each panel row available
        if (parallel && j0 > 0) {
            std::vector<size_t> nb(P, 0);
            for (size_t b = 0; b < Bp; ++b) {
                nb[(j0 + b) % P]++;
            }
            std::vector<int> counts(size);
            std::vector<int> displs(size);
            size_t total = 0;
            for (size_t r = 0; r < P; ++r) {
                counts[r] = static_cast<int>(nb[r] * j0);
                displs[r] = static_cast<int>(total);
                total += nb[r] * j0;
            }
            std::vector<double> sendBuf(nb[R] * j0);
            size_t pos = 0;
            for (size_t b = 0; b < Bp; ++b) {
                const size_t j = j0 + b;
                if (j % P == R) {
                    const size_t l_j = j / P;
                    for (size_t k = 0; k < j0; ++k) {
                        sendBuf[pos++] = LT[k * nlocal + l_j];
                    }
                }
            }
            std::vector<double> recvBuf(total);
            double dummy = 0.0;
            double* sb = sendBuf.empty() ? &dummy : sendBuf.data();
            double* rb = recvBuf.empty() ? &dummy : recvBuf.data();
            MPI_Allgatherv(sb, counts[rank], MPI_DOUBLE,
                           rb, counts.data(), displs.data(), MPI_DOUBLE,
                           MPI_COMM_WORLD);
            std::vector<size_t> cur(P);
            for (size_t r = 0; r < P; ++r) {
                cur[r] = static_cast<size_t>(displs[r]);
            }
            for (size_t b = 0; b < Bp; ++b) {
                const size_t j = j0 + b;
                const size_t owner = j % P;
                const double* src = recvBuf.data() + cur[owner];
                cur[owner] += j0;
                double* pr = panelRow.data() + b * n;
                for (size_t k = 0; k < j0; ++k) {
                    pr[k] = src[k];
                }
            }
        } else {
            for (size_t b = 0; b < Bp; ++b) {
                const size_t j = j0 + b;
                const size_t owner = j % P;
                const size_t l_j = j / P;
                double* pr = panelRow.data() + b * n;
                if (R == owner) {
                    for (size_t k = 0; k < j0; ++k) {
                        pr[k] = LT[k * nlocal + l_j];
                    }
                }
            }
        }

        // Accumulate contribution of all previous columns for the panel
        size_t l_start0;
        if (j0 < R) {
            l_start0 = 0;
        } else {
            l_start0 = (j0 - R) / P + 1;
        }

        if (nlocal > l_start0) {
            const size_t cnt = nlocal - l_start0;
            for (size_t b = 0; b < Bp; ++b) {
                double* __restrict sb = sums.data() + b * nlocal + l_start0;
                for (size_t t = 0; t < cnt; ++t) {
                    sb[t] = 0.0;
                }
            }
            for (size_t k = 0; k < j0; ++k) {
                const double* __restrict ck = LT + k * nlocal + l_start0;
                for (size_t b = 0; b < Bp; ++b) {
                    const double factor = panelRow[b * n + k];
                    double* __restrict sb = sums.data() + b * nlocal + l_start0;
                    for (size_t t = 0; t < cnt; ++t) {
                        sb[t] += ck[t] * factor;
                    }
                }
            }
        }

        // Solve the panel columns sequentially
        for (size_t b = 0; b < Bp; ++b) {
            const size_t j = j0 + b;
            const int owner = static_cast<int>(j % P);
            const size_t l_j = j / P;
            double* pr = panelRow.data() + b * n;

            if (R == static_cast<size_t>(owner)) {
                double sum = 0.0;
                for (size_t k = 0; k < j; ++k) {
                    const double v = LT[k * nlocal + l_j];
                    sum += v * v;
                }
                const double val = LT[j * nlocal + l_j] - sum;
                if (val <= 0.0) {
                    printf("Error: Matrix is not positive definite at diagonal element %zu\n", j);
                    pr[j] = val;
                } else {
                    LT[j * nlocal + l_j] = sqrt(val);
                    for (size_t k = j0; k <= j; ++k) {
                        pr[k] = LT[k * nlocal + l_j];
                    }
                }
            }

            if (parallel) {
                MPI_Bcast(pr + j0, static_cast<int>(b + 1), MPI_DOUBLE, owner, MPI_COMM_WORLD);
            }

            if (pr[j] <= 0.0) {
                return false;
            }

            if (nlocal > 0) {
                double* colj = LT + j * nlocal;
                const double diag = pr[j];

                if (j > R) {
                    size_t l_upper_end = (j - R + P - 1) / P;
                    if (l_upper_end > nlocal) {
                        l_upper_end = nlocal;
                    }
                    for (size_t l = 0; l < l_upper_end; ++l) {
                        colj[l] = 0.0;
                    }
                }

                size_t l_start;
                if (j < R) {
                    l_start = 0;
                } else {
                    l_start = (j - R) / P + 1;
                }

                if (l_start < nlocal) {
                    const size_t cnt = nlocal - l_start;
                    double* __restrict s = sums.data() + b * nlocal + l_start;

                    for (size_t k = j0; k < j; ++k) {
                        const double factor = pr[k];
                        const double* __restrict ck = LT + k * nlocal + l_start;
                        for (size_t t = 0; t < cnt; ++t) {
                            s[t] += ck[t] * factor;
                        }
                    }
                    double* __restrict cj = colj + l_start;
                    for (size_t t = 0; t < cnt; ++t) {
                        cj[t] = (cj[t] - s[t]) / diag;
                    }
                }
            }
        }
    }

    return true;
}

// Generate a symmetric positive definite matrix in distributed transposed layout
void generatePositiveDefiniteMatrix(std::vector<double>& A, const size_t n,
                                    const size_t nlocal, const int rank, const int size) {
    // Method: Create A = B * B^T where B is random
    // This guarantees A is positive semi-definite
    // Then add identity to make it strictly positive definite

    std::vector<double> B(n * n);
    unsigned int seed = 42;

    // Generate random matrix B
    for (size_t i = 0; i < n * n; ++i) {
        B[i] = (rand_r(&seed) / (double)RAND_MAX) - 0.5;
    }

    // Compute owned rows of A = B * B^T
    for (size_t l = 0; l < nlocal; ++l) {
        const size_t i = static_cast<size_t>(rank) + l * static_cast<size_t>(size);
        const double* Bi = B.data() + i * n;
        for (size_t j = 0; j < n; ++j) {
            const double* Bj = B.data() + j * n;
            double sum = 0.0;
            for (size_t k = 0; k < n; ++k) {
                sum += Bi[k] * Bj[k];
            }
            if (i == j) {
                sum += n;
            }
            A[j * nlocal + l] = sum;
        }
    }
}

void gatherMatrix(const std::vector<double>& A_local, const size_t n,
                  const size_t nlocal, const int rank, const int size,
                  std::vector<double>& full) {
    (void)nlocal;
    std::vector<int> counts(size);
    std::vector<int> displs(size);
    size_t total = 0;

    for (int r = 0; r < size; ++r) {
        const size_t rs = static_cast<size_t>(r);
        const size_t nr = (rs < n) ? (n - 1 - rs) / static_cast<size_t>(size) + 1 : 0;
        const size_t c = nr * n;
        counts[r] = static_cast<int>(c);
        displs[r] = static_cast<int>(total);
        total += c;
    }

    double dummy = 0.0;
    double* sendbuf = A_local.empty() ? &dummy : const_cast<double*>(A_local.data());
    std::vector<double> recv;
    double* recvbuf = nullptr;
    if (rank == 0) {
        recv.resize(total);
        recvbuf = recv.empty() ? &dummy : recv.data();
    }

    MPI_Gatherv(sendbuf, counts[rank], MPI_DOUBLE,
                recvbuf, counts.data(), displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        full.assign(n * n, 0.0);
        for (int r = 0; r < size; ++r) {
            const size_t rs = static_cast<size_t>(r);
            const size_t nr = (rs < n) ? (n - 1 - rs) / static_cast<size_t>(size) + 1 : 0;
            if (nr == 0) {
                continue;
            }
            const double* chunk = recv.data() + displs[r];
            for (size_t l = 0; l < nr; ++l) {
                const size_t row = rs + l * static_cast<size_t>(size);
                double* dst = full.data() + row * n;
                for (size_t c = 0; c < n; ++c) {
                    dst[c] = chunk[c * nr + l];
                }
            }
        }
    }
}

bool validateCholesky(const std::vector<double>& L, const std::vector<double>& A_orig, const size_t n) {
    // Validate by computing L * L^T and comparing with original matrix

    std::vector<double> reconstructed(n * n);

    // Compute L * L^T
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

    // Parse command line arguments
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            n = atoi(argv[++i]);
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
        printf("Cholesky Decomposition Benchmark\n");
        printf("Matrix size: %zu x %zu\n", n, n);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    const size_t nlocal = (static_cast<size_t>(rank) < n)
                              ? (n - 1 - static_cast<size_t>(rank)) / static_cast<size_t>(size) + 1
                              : 0;

    // Allocate distributed matrix
    std::vector<double> A(n * nlocal);
    std::vector<double> A_orig_local;

    // Generate positive definite matrix
    if (rank == 0) {
        printf("Generating positive definite matrix...\n");
    }
    generatePositiveDefiniteMatrix(A, n, nlocal, rank, size);

    if (validate) {
        A_orig_local = A; // Save original for validation
    }

    // Perform Cholesky decomposition
    if (rank == 0) {
        printf("Computing Cholesky decomposition...\n");
    }
    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    bool success = choleskyDecomposition(A, n, nlocal, rank, size);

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

        // Calculate GFLOPS (approximately n³/3 operations for Cholesky)
        double ops = (double)n * n * n / 3.0;
        double gflops = ops / (duration.count() / 1000.0) / 1e9;
        printf("Performance: %.3f GFLOPS\n", gflops);
    }

    std::vector<double> fullA;
    if (printResults || validate) {
        gatherMatrix(A, n, nlocal, rank, size, fullA);
    }

    // Print results for external validation
    if (printResults && rank == 0) {
        print_results(fullA, "CholeskyL");
    }

    int exitCode = 0;

    // Validation
    if (validate) {
        std::vector<double> fullOrig;
        gatherMatrix(A_orig_local, n, nlocal, rank, size, fullOrig);

        int valid = 0;
        if (rank == 0) {
            printf("Validating result...\n");
            valid = validateCholesky(fullA, fullOrig, n) ? 1 : 0;
            printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
        }
        MPI_Bcast(&valid, 1, MPI_INT, 0, MPI_COMM_WORLD);
        exitCode = valid ? 0 : 1;
    }

    MPI_Finalize();
    return exitCode;
}
