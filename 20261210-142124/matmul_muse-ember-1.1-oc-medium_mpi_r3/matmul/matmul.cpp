#include <mpi.h>

#include <algorithm>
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

// Local multiplication: C_local (rows_local x N) = A_local (rows_local x N) * B (N x N)
//
// Cache-blocked ikj kernel:
//  - The innermost j loop walks contiguous rows of both B and C_local, so it
//    vectorizes (AVX/FMA) and prefetches well, unlike the original ijk loop
//    which strides through B by columns.
//  - i/k/j blocking keeps the working tiles of A, B and C in L2/L3 instead of
//    re-streaming all of B from memory for every row.
//  - k-blocks are visited in ascending order and k ascends inside a block, so
//    every C element still accumulates its products in k = 0..N-1 order,
//    preserving the original summation order (and semantics) per element.
void localMultiply(const double* __restrict__ A, const double* __restrict__ B,
                   double* __restrict__ C, const size_t rows_local, const size_t N) {
    if (rows_local == 0 || N == 0) return;

    constexpr size_t IB = 32;  // row block
    constexpr size_t JB = 128; // column block
    constexpr size_t KB = 32;  // reduction (k) block

    for (size_t i0 = 0; i0 < rows_local; i0 += IB) {
        const size_t i1 = std::min(i0 + IB, rows_local);
        for (size_t k0 = 0; k0 < N; k0 += KB) {
            const size_t k1 = std::min(k0 + KB, N);
            for (size_t j0 = 0; j0 < N; j0 += JB) {
                const size_t j1 = std::min(j0 + JB, N);
                for (size_t i = i0; i < i1; ++i) {
                    double* __restrict__ Crow = C + i * N;
                    const double* __restrict__ Arow = A + i * N;
                    for (size_t k = k0; k < k1; ++k) {
                        const double a = Arow[k];
                        const double* __restrict__ Brow = B + k * N;
                        for (size_t j = j0; j < j1; ++j) {
                            Crow[j] += a * Brow[j];
                        }
                    }
                }
            }
        }
    }
}

// Simple validation: compute a single element and compare (rank 0 only,
// operates on the gathered full matrices, as in the original code)
bool validateResult(const std::vector<double>& A, const std::vector<double>& B,
                    const std::vector<double>& C, const size_t N) {
    constexpr size_t checkPoints[] = {0, 1, 2, 3, 4};

    for (size_t pi = 0; pi < 5; ++pi) {
        for (size_t pj = 0; pj < 5; ++pj) {
            const size_t i = checkPoints[pi] % N;
            const size_t j = checkPoints[pj] % N;

            double expected = 0.0;
            for (size_t k = 0; k < N; ++k) {
                expected += A[i * N + k] * B[k * N + j];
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

    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    const bool isRoot = (rank == 0);

    size_t N = 512;
    bool validate = false;
    bool printResults = false;

    // Parse command line arguments (identical on every rank)
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            N = static_cast<size_t>(atoi(argv[++i]));
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            printResults = true;
        } else if (strcmp(argv[i], "-h") == 0) {
            if (isRoot) printUsage(argv[0]);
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

    if (isRoot) {
        printf("Matrix Multiplication Benchmark\n");
        printf("Matrix size: %zu x %zu\n", N, N);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        fflush(stdout);
    }

    // ---- Row-block distribution of A and C over all ranks ----
    // Rank r owns the contiguous rows [rowStart, rowStart+rowsLocal) of A/C.
    // Every rank needs all of B. The first (N % size) ranks take one extra
    // row, so load is balanced to within one row for any N and any size.
    const size_t nRanks = static_cast<size_t>(size);
    const size_t baseRows = (nRanks > 0) ? N / nRanks : N;
    const size_t extraRows = (nRanks > 0) ? N % nRanks : 0;
    const size_t rowsLocal = baseRows + (static_cast<size_t>(rank) < extraRows ? 1 : 0);

    std::vector<int> counts(nRanks), displs(nRanks);
    for (size_t r = 0; r < nRanks; ++r) {
        const size_t rowsR = baseRows + (r < extraRows ? 1 : 0);
        const size_t startR = r * baseRows + std::min(r, extraRows);
        counts[r] = static_cast<int>(rowsR * N);
        displs[r] = static_cast<int>(startR * N);
    }

    // Full matrices live on the root only (as in the original program).
    std::vector<double> A, Bfull, Cfull;
    if (isRoot) {
        A.assign(N * N, 0.0);
        Bfull.assign(N * N, 0.0);
        Cfull.assign(N * N, 0.0);
        printf("Initializing matrices...\n");
        fflush(stdout);
        initMatrix(A, N);
        initMatrix(Bfull, N);
    }

    // Every rank holds a full copy of B and its row strip of A / C.
    // (The root already holds B in Bfull, so it needs no second copy.)
    std::vector<double> B;
    if (!isRoot) B.assign(N * N, 0.0);
    std::vector<double> Alocal(rowsLocal * N);
    std::vector<double> Clocal(rowsLocal * N, 0.0); // zero-initialized accumulators

    if (isRoot) {
        printf("Computing matrix multiplication...\n");
        fflush(stdout);
    }

    // Timed region: distribution + local compute + gathering C back to the
    // root, i.e. the full parallel equivalent of the original computation.
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();

    // B: one tree-based broadcast (root -> all ranks).
    // MPI_Bcast takes an int count; N*N fits in int for any matrix that fits
    // in memory in this benchmark (and matches the Scatterv/Gatherv counts).
    if (isRoot) {
        MPI_Bcast(Bfull.data(), static_cast<int>(N * N), MPI_DOUBLE, 0, MPI_COMM_WORLD);
    } else {
        MPI_Bcast(B.data(), static_cast<int>(N * N), MPI_DOUBLE, 0, MPI_COMM_WORLD);
    }
    // The root computes directly from Bfull (its own copy from the broadcast);
    // other ranks use the copy they just received.
    const double* Blocal = isRoot ? Bfull.data() : B.data();

    // A row strips: scatter contiguous row blocks (single collective).
    MPI_Scatterv(isRoot ? A.data() : nullptr, counts.data(), displs.data(),
                 MPI_DOUBLE, Alocal.data(), static_cast<int>(rowsLocal * N),
                 MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // Local cache-blocked ikj multiply.
    localMultiply(Alocal.data(), Blocal, Clocal.data(), rowsLocal, N);

    // Gather C row strips back to the root, restoring the full C there.
    MPI_Gatherv(Clocal.data(), static_cast<int>(rowsLocal * N), MPI_DOUBLE,
                isRoot ? Cfull.data() : nullptr, counts.data(), displs.data(),
                MPI_DOUBLE, 0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    const double end = MPI_Wtime();
    const double seconds = end - start;

    int valid = 1;
    if (isRoot) {
        const long ms = static_cast<long>(seconds * 1000.0);
        printf("Computation time: %ld ms\n", ms);

        double gflops = (seconds > 0.0)
                            ? (2.0 * static_cast<double>(N) * N * N) / seconds / 1e9
                            : 0.0;
        printf("Performance: %.3f GFLOPS\n", gflops);

        // Print results for external validation
        if (printResults) {
            print_results(Cfull, "MatrixC");
        }

        // Validation
        if (validate) {
            printf("Validating result...\n");
            const bool ok = (N > 0) && validateResult(A, Bfull, Cfull, N);
            printf("Validation: %s\n", ok ? "PASSED" : "FAILED");
            valid = ok ? 1 : 0;
        }
        fflush(stdout);
    }

    // Ensure every rank agrees on the exit status if validation failed.
    MPI_Bcast(&valid, 1, MPI_INT, 0, MPI_COMM_WORLD);

    MPI_Finalize();
    return valid ? 0 : 1;
}
