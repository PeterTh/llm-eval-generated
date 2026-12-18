#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <mpi.h>

#include "../common/results_output.hpp"

// Distributed-memory MPI Cholesky decomposition.
// The matrix is distributed in row blocks in a block-cyclic fashion over
// MPI ranks.  The algorithm is a blocked left-looking Cholesky so that every
// element's dot-product summation order is identical to the original
// sequential implementation (bitwise reproducible results).

namespace {

constexpr size_t BLOCK = 32;
constexpr size_t MR = 4;
constexpr size_t NR = 8;

using v4d = double __attribute__((vector_size(32)));

inline v4d vload(const double* p) {
    v4d v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}
inline void vstore(double* p, v4d v) {
    __builtin_memcpy(p, &v, sizeof(v));
}

inline void microGemmV4x8(const double* row0, const double* row1,
                          const double* row2, const double* row3,
                          const double* P, size_t strideP, size_t K,
                          double out[4][8]) {
    const v4d z = {0.0, 0.0, 0.0, 0.0};
    v4d a00 = z, a01 = z, a10 = z, a11 = z;
    v4d a20 = z, a21 = z, a30 = z, a31 = z;
    for (size_t p = 0; p < K; ++p) {
        const double* pp = P + p * strideP;
        const v4d p0 = vload(pp);
        const v4d p1 = vload(pp + 4);
        const double s0 = row0[p];
        const double s1 = row1[p];
        const double s2 = row2[p];
        const double s3 = row3[p];
        const v4d v0 = {s0, s0, s0, s0};
        const v4d v1 = {s1, s1, s1, s1};
        const v4d v2 = {s2, s2, s2, s2};
        const v4d v3 = {s3, s3, s3, s3};
        a00 += v0 * p0; a01 += v0 * p1;
        a10 += v1 * p0; a11 += v1 * p1;
        a20 += v2 * p0; a21 += v2 * p1;
        a30 += v3 * p0; a31 += v3 * p1;
    }
    vstore(out[0], a00); vstore(out[0] + 4, a01);
    vstore(out[1], a10); vstore(out[1] + 4, a11);
    vstore(out[2], a20); vstore(out[2] + 4, a21);
    vstore(out[3], a30); vstore(out[3] + 4, a31);
}

struct Distribution {
    int rank = 0;
    int size = 1;
    size_t n = 0;
    size_t numBlocks = 0;
    std::vector<int> localGlobal;

    size_t localRows() const { return localGlobal.size(); }
};

size_t blockLocalStart(size_t bi, int size) {
    return (bi / (size_t)size) * BLOCK;
}

void buildDistribution(Distribution& d, size_t n) {
    d.n = n;
    d.numBlocks = (n + BLOCK - 1) / BLOCK;
    d.localGlobal.clear();
    d.localGlobal.reserve((n / (size_t)d.size) + BLOCK + 1);
    for (size_t bi = (size_t)d.rank; bi < d.numBlocks; bi += (size_t)d.size) {
        const size_t r0 = bi * BLOCK;
        const size_t rows = std::min(BLOCK, n - r0);
        for (size_t r = 0; r < rows; ++r) {
            d.localGlobal.push_back((int)(r0 + r));
        }
    }
}

// Gather the distributed matrix into a full row-major matrix on rank 0.
void gatherFullMatrix(const std::vector<double>& localA,
                      const Distribution& d,
                      std::vector<double>& fullA,
                      MPI_Comm comm) {
    const int rank = d.rank;
    const size_t n = d.n;
    const int size = d.size;
    if (rank == 0) {
        fullA.resize(n * n);
        for (size_t bi = 0; bi < d.numBlocks; ++bi) {
            const size_t r0 = bi * BLOCK;
            const size_t rows = std::min(BLOCK, n - r0);
            const int owner = (int)(bi % (size_t)size);
            const int count = (int)(rows * n);
            if (owner == 0) {
                const size_t localStart = blockLocalStart(bi, size);
                std::memcpy(fullA.data() + r0 * n,
                            localA.data() + localStart * n,
                            rows * n * sizeof(double));
            } else {
                MPI_Recv(fullA.data() + r0 * n, count, MPI_DOUBLE,
                         owner, 0, comm, MPI_STATUS_IGNORE);
            }
        }
    } else {
        for (size_t bi = (size_t)rank; bi < d.numBlocks; bi += (size_t)size) {
            const size_t r0 = bi * BLOCK;
            const size_t rows = std::min(BLOCK, n - r0);
            const size_t localStart = blockLocalStart(bi, size);
            const int count = (int)(rows * n);
            MPI_Send(localA.data() + localStart * n, count, MPI_DOUBLE,
                     0, 0, comm);
        }
    }
}

// Parallel generation of A = B * B^T + n * I, preserving the exact random
// sequence and per-element summation order of the original code.
void generatePositiveDefiniteMatrixMPI(std::vector<double>& localA,
                                       const Distribution& d,
                                       MPI_Comm comm) {
    const int rank = d.rank;
    const int size = d.size;
    const size_t n = d.n;
    const size_t localN = d.localRows();

    localA.assign(localN * n, 0.0);

    std::vector<double> B;
    if (rank == 0) {
        B.resize(n * n);
        unsigned int seed = 42;
        for (size_t i = 0; i < n * n; ++i) {
            B[i] = (rand_r(&seed) / (double)RAND_MAX) - 0.5;
        }
    }

    // Distribute the rows of B to the rank that owns the corresponding A rows.
    std::vector<double> localB(localN * n);
    if (rank == 0) {
        for (size_t bi = 0; bi < d.numBlocks; ++bi) {
            const size_t r0 = bi * BLOCK;
            const size_t rows = std::min(BLOCK, n - r0);
            const int owner = (int)(bi % (size_t)size);
            const size_t localStart = blockLocalStart(bi, size);
            const int count = (int)(rows * n);
            if (owner == 0) {
                std::memcpy(localB.data() + localStart * n,
                            B.data() + r0 * n,
                            rows * n * sizeof(double));
            } else {
                MPI_Send(B.data() + r0 * n, count, MPI_DOUBLE,
                         owner, 27, comm);
            }
        }
    } else {
        for (size_t bi = (size_t)rank; bi < d.numBlocks; bi += (size_t)size) {
            const size_t r0 = bi * BLOCK;
            const size_t rows = std::min(BLOCK, n - r0);
            const size_t localStart = blockLocalStart(bi, size);
            const int count = (int)(rows * n);
            MPI_Recv(localB.data() + localStart * n, count, MPI_DOUBLE,
                     0, 27, comm, MPI_STATUS_IGNORE);
        }
    }

    // Stream blocks of B rows, transposed for vectorized across-column work.
    std::vector<double> bBlock(BLOCK * n);
    std::vector<double> bBlockT(BLOCK * n);

    for (size_t bi = 0; bi < d.numBlocks; ++bi) {
        const size_t r0 = bi * BLOCK;
        const size_t rows = std::min(BLOCK, n - r0);
        const int count = (int)(rows * n);
        if (rank == 0) {
            std::memcpy(bBlock.data(), B.data() + r0 * n,
                        rows * n * sizeof(double));
        }
        MPI_Bcast(bBlock.data(), count, MPI_DOUBLE, 0, comm);

        for (size_t jj = 0; jj < rows; ++jj) {
            const double* src = bBlock.data() + jj * n;
            for (size_t k = 0; k < n; ++k) {
                bBlockT[k * rows + jj] = src[k];
            }
        }

        const size_t padRows = ((rows + NR - 1) / NR) * NR;
        std::fill(bBlockT.begin(), bBlockT.begin() + (size_t)n * padRows, 0.0);
        for (size_t jj = 0; jj < rows; ++jj) {
            const double* src = bBlock.data() + jj * n;
            for (size_t k = 0; k < n; ++k) {
                bBlockT[k * padRows + jj] = src[k];
            }
        }
        for (size_t jj = rows; jj < padRows; ++jj) {
            for (size_t k = 0; k < n; ++k) {
                bBlockT[k * padRows + jj] = 0.0;
            }
        }

        for (size_t jj0 = 0; jj0 < rows; jj0 += NR) {
            const size_t cCount = std::min(NR, rows - jj0);
            for (size_t li0 = 0; li0 < localN; li0 += MR) {
                const size_t rCount = std::min(MR, localN - li0);
                if (rCount == MR) {
                    const double* row0 = localB.data() + (li0 + 0) * n;
                    const double* row1 = localB.data() + (li0 + 1) * n;
                    const double* row2 = localB.data() + (li0 + 2) * n;
                    const double* row3 = localB.data() + (li0 + 3) * n;
                    double out[4][8];
                    microGemmV4x8(row0, row1, row2, row3,
                                   bBlockT.data() + jj0, padRows, n, out);
                    for (size_t r = 0; r < MR; ++r) {
                        double* dst = localA.data() + (li0 + r) * n + r0 + jj0;
                        for (size_t c = 0; c < cCount; ++c) {
                            dst[c] = out[r][c];
                        }
                    }
                } else {
                    for (size_t r = 0; r < rCount; ++r) {
                        const double* brow = localB.data() + (li0 + r) * n;
                        double* arow = localA.data() + (li0 + r) * n + r0 + jj0;
                        for (size_t c = 0; c < cCount; ++c) {
                            const double* brow2 = bBlock.data() + (jj0 + c) * n;
                            double sum = 0.0;
                            for (size_t k = 0; k < n; ++k) {
                                sum += brow[k] * brow2[k];
                            }
                            arow[c] = sum;
                        }
                    }
                }
            }
        }
    }

    // Add diagonal dominance (n on the diagonal).
    for (size_t li = 0; li < localN; ++li) {
        const size_t g = (size_t)d.localGlobal[li];
        localA[li * n + g] += (double)n;
    }

    if (rank == 0) {
        std::vector<double>().swap(B);
    }
    std::vector<double>().swap(localB);
}

bool choleskyDecompositionMPI(std::vector<double>& localA,
                              const Distribution& d,
                              MPI_Comm comm) {
    const int rank = d.rank;
    const int size = d.size;
    const size_t n = d.n;
    const size_t localN = d.localRows();

    std::vector<double> panelT(n * BLOCK);

    for (size_t k = 0; k < n; k += BLOCK) {
        const size_t bw = std::min(BLOCK, n - k);
        const size_t bi = k / BLOCK;
        const int owner = (int)(bi % (size_t)size);
        const size_t ownerLocalStart = blockLocalStart(bi, size);

        int fail = 0;
        unsigned long long failJ = 0;

        if (rank == owner) {
            for (size_t jj = 0; jj < bw && !fail; ++jj) {
                const size_t j = k + jj;
                const size_t liJ = ownerLocalStart + jj;
                double* rowJ = localA.data() + liJ * n;

                double sum = 0.0;
                for (size_t p = 0; p < j; ++p) {
                    sum += rowJ[p] * rowJ[p];
                }
                const double val = rowJ[j] - sum;
                if (val <= 0.0) {
                    fail = 1;
                    failJ = (unsigned long long)j;
                    break;
                }
                const double diag = std::sqrt(val);
                rowJ[j] = diag;

                for (size_t ii = jj + 1; ii < bw; ++ii) {
                    const size_t liI = ownerLocalStart + ii;
                    double* rowI = localA.data() + liI * n;
                    double s = 0.0;
                    for (size_t p = 0; p < j; ++p) {
                        s += rowI[p] * rowJ[p];
                    }
                    rowI[j] = (rowI[j] - s) / diag;
                }
            }
        }

        MPI_Bcast(&fail, 1, MPI_INT, owner, comm);
        if (fail) {
            MPI_Bcast(&failJ, 1, MPI_UNSIGNED_LONG_LONG, owner, comm);
            if (rank == 0) {
                printf("Error: Matrix is not positive definite at diagonal element %llu\n",
                       failJ);
            }
            return false;
        }

        const int panelCount = (int)((k + bw) * BLOCK);
        if (rank == owner) {
            std::fill(panelT.begin(), panelT.begin() + panelCount, 0.0);
            for (size_t jj = 0; jj < bw; ++jj) {
                const size_t j = k + jj;
                const size_t liJ = ownerLocalStart + jj;
                const double* rowJ = localA.data() + liJ * n;
                for (size_t p = 0; p <= j; ++p) {
                    panelT[p * BLOCK + jj] = rowJ[p];
                }
            }
        }
        MPI_Bcast(panelT.data(), panelCount, MPI_DOUBLE, owner, comm);

        // Trailing update of all local rows with global index >= k + bw.
        const size_t nextK = k + bw;
        size_t trailStart = localN;
        {
            auto it = std::lower_bound(d.localGlobal.begin(),
                                       d.localGlobal.end(),
                                       (int)nextK);
            trailStart = (size_t)(it - d.localGlobal.begin());
        }

        size_t idx0 = trailStart;
        while (idx0 + 8 <= localN) {
            double* rows[8];
            for (size_t r = 0; r < 8; ++r) {
                rows[r] = localA.data() + (idx0 + r) * n;
            }
            for (size_t jj0 = 0; jj0 < bw; jj0 += NR) {
                double outA[4][8];
                double outB[4][8];
                microGemmV4x8(rows[0], rows[1], rows[2], rows[3],
                               panelT.data() + jj0, BLOCK, k, outA);
                microGemmV4x8(rows[4], rows[5], rows[6], rows[7],
                               panelT.data() + jj0, BLOCK, k, outB);
                const size_t cCount = std::min(NR, bw - jj0);
                for (size_t r = 0; r < 8; ++r) {
                    double* row = rows[r];
                    const double* outptr = (r < 4) ? outA[r] : outB[r - 4];
                    for (size_t c = 0; c < cCount; ++c) {
                        const size_t jj = jj0 + c;
                        double sum = outptr[c];
                        for (size_t p = k; p < k + jj; ++p) {
                            sum += row[p] * panelT[p * BLOCK + jj];
                        }
                        const double diag = panelT[(k + jj) * BLOCK + jj];
                        row[k + jj] = (row[k + jj] - sum) / diag;
                    }
                }
            }
            idx0 += 8;
        }
        for (; idx0 < localN; ++idx0) {
            double* row = localA.data() + idx0 * n;
            for (size_t jj0 = 0; jj0 < bw; jj0 += NR) {
                const size_t cCount = std::min(NR, bw - jj0);
                double acc[NR];
                for (size_t c = 0; c < NR; ++c) acc[c] = 0.0;
                for (size_t p = 0; p < k; ++p) {
                    const double a = row[p];
                    const double* pvt = panelT.data() + p * BLOCK + jj0;
                    for (size_t c = 0; c < cCount; ++c) {
                        acc[c] += a * pvt[c];
                    }
                }
                for (size_t c = 0; c < cCount; ++c) {
                    const size_t jj = jj0 + c;
                    double sum = acc[c];
                    for (size_t p = k; p < k + jj; ++p) {
                        sum += row[p] * panelT[p * BLOCK + jj];
                    }
                    const double diag = panelT[(k + jj) * BLOCK + jj];
                    row[k + jj] = (row[k + jj] - sum) / diag;
                }
            }
        }
    }

    // Zero out the upper triangular part.
    for (size_t li = 0; li < localN; ++li) {
        const size_t g = (size_t)d.localGlobal[li];
        double* row = localA.data() + li * n;
        for (size_t c = g + 1; c < n; ++c) {
            row[c] = 0.0;
        }
    }

    return true;
}

} // namespace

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
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    size_t n = 512;
    bool validate = false;
    bool printResults = false;
    int exitCode = 0;

    // Parse command line arguments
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

    Distribution dist;
    dist.rank = rank;
    dist.size = size;
    buildDistribution(dist, n);

    std::vector<double> localA;
    std::vector<double> A_orig;
    std::vector<double> fullA;

    if (rank == 0) printf("Generating positive definite matrix...\n");
    generatePositiveDefiniteMatrixMPI(localA, dist, MPI_COMM_WORLD);

    if (validate) {
        gatherFullMatrix(localA, dist, A_orig, MPI_COMM_WORLD);
    }

    if (rank == 0) printf("Computing Cholesky decomposition...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    bool success = choleskyDecompositionMPI(localA, dist, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    if (!success) {
        if (rank == 0) printf("Cholesky decomposition failed\n");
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

    if (printResults || validate) {
        gatherFullMatrix(localA, dist, fullA, MPI_COMM_WORLD);
    }

    // Print results for external validation
    if (printResults && rank == 0) {
        print_results(fullA, "CholeskyL");
    }

    // Validation
    if (validate && rank == 0) {
        printf("Validating result...\n");
        bool valid = validateCholesky(fullA, A_orig, n);

        if (valid) {
            printf("Validation: PASSED\n");
            exitCode = 0;
        } else {
            printf("Validation: FAILED\n");
            exitCode = 1;
        }
    }

    MPI_Finalize();
    return exitCode;
}
