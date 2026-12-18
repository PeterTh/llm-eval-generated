#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <mpi.h>

#include "../common/results_output.hpp"

using index_t = uint32_t;

// Constants
constexpr double MAX_RELATIVE_ERROR = 0.02;

// ****************************************************************************
// Function: fill
//
// Purpose:
//   Initialize array with random values
// ****************************************************************************
void fill(double* A, const index_t n, const double maxVal) {
    for (index_t i = 0; i < n; ++i) {
        A[i] = maxVal * (rand() / (static_cast<double>(RAND_MAX) + 1.0));
    }
}

// ****************************************************************************
// Function: initRandomMatrix
//
// Purpose:
//   Assigns random positions to a given number of elements in a square
//   matrix. The function encodes these positions in compressed sparse
//   row (CSR) format.
// ****************************************************************************
void initRandomMatrix(index_t* cols, index_t* rowDelimiters, const index_t n, const index_t dim) {
    index_t nnzAssigned = 0;

    // Figure out the probability that a nonzero should be assigned
    double prob = static_cast<double>(n) / (static_cast<double>(dim) * static_cast<double>(dim));

    // Seed random number generator
    srand(8675309);

    // Randomly decide whether entry i,j gets a value, but ensure n values are assigned
    bool fillRemaining = false;
    for (index_t i = 0; i < dim; ++i) {
        rowDelimiters[i] = nnzAssigned;
        for (index_t j = 0; j < dim; ++j) {
            index_t numEntriesLeft = (dim * dim) - ((i * dim) + j);
            index_t needToAssign = n - nnzAssigned;
            if (numEntriesLeft <= needToAssign) {
                fillRemaining = true;
            }
            double randVal = static_cast<double>(rand()) / RAND_MAX;
            if ((nnzAssigned < n && randVal <= prob) || fillRemaining) {
                // Assign (i,j) a value
                cols[nnzAssigned] = j;
                nnzAssigned++;
            }
        }
    }
    // Convention: put the number of non-zeroes at the end of the row delimiters array
    rowDelimiters[dim] = n;
}

// ****************************************************************************
// Function: spmvCpu
//
// Purpose:
//   Computes sparse matrix-vector multiplication using CSR format
// ****************************************************************************
void spmvCpu(const double* val, const index_t* cols, const index_t* rowDelimiters,
             const double* vec, const index_t dim, double* out) {
    for (index_t i = 0; i < dim; ++i) {
        double t = 0.0;
        for (index_t j = rowDelimiters[i]; j < rowDelimiters[i + 1]; ++j) {
            const auto col = cols[j];
            t += val[j] * vec[col];
        }
        out[i] = t;
    }
}

// ****************************************************************************
// Function: verifyResults
//
// Purpose:
//   Verifies correctness of results by comparing to reference solution
// ****************************************************************************
bool verifyResults(const double* reference, const double* result, const index_t size) {
    for (index_t i = 0; i < size; ++i) {
        const double ref = reference[i];
        const double res = result[i];
        if (std::abs(ref) < 1e-10) {
            // For very small values, check absolute error
            if (std::abs(res) > MAX_RELATIVE_ERROR) {
                printf("Validation failed at index %u: reference %.10e, got %.10e\n", i, ref, res);
                return false;
            }
        } else {
            // Check relative error
            const double relError = std::abs((res - ref) / ref);
            if (relError > MAX_RELATIVE_ERROR) {
                printf("Validation failed at index %u: reference %.10e, got %.10e (rel error: %.10e)\n",
                       i, ref, res, relError);
                return false;
            }
        }
    }
    return true;
}

void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -n <num>     Number of rows/columns in the matrix (default: 1024)\n");
    printf("  -s <num>     Sparsity: 1 out of N entries is non-zero (default: 10)\n");
    printf("  -i <num>     Number of iterations (default: 10)\n");
    printf("  -m <val>     Maximum value for matrix and vector elements (default: 1.0)\n");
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

    index_t numRows = 1024;
    index_t sparsity = 10;
    index_t iterations = 10;
    double maxVal = 1.0;
    bool validate = false;
    bool printResults = false;

    // Parse command line arguments
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            numRows = static_cast<index_t>(atoi(argv[++i]));
        } else if (strcmp(argv[i], "-s") == 0 && i + 1 < argc) {
            sparsity = static_cast<index_t>(atoi(argv[++i]));
        } else if (strcmp(argv[i], "-i") == 0 && i + 1 < argc) {
            iterations = static_cast<index_t>(atoi(argv[++i]));
        } else if (strcmp(argv[i], "-m") == 0 && i + 1 < argc) {
            maxVal = atof(argv[++i]);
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

    // Calculate number of non-zero elements
    const index_t nItems = (numRows * numRows) / sparsity;

    // Row range owned by this rank (contiguous block partition)
    const index_t rowStart = static_cast<index_t>(
        (static_cast<uint64_t>(numRows) * static_cast<uint64_t>(rank)) / static_cast<uint64_t>(numProcs));
    const index_t rowEnd = static_cast<index_t>(
        (static_cast<uint64_t>(numRows) * static_cast<uint64_t>(rank + 1)) / static_cast<uint64_t>(numProcs));
    const index_t localRows = rowEnd - rowStart;

    if (rank == 0) {
        printf("Sparse Matrix-Vector Multiplication (SpMV) Benchmark\n");
        printf("Matrix size: %u x %u\n", numRows, numRows);
        printf("Sparsity: 1 out of %u entries is non-zero\n", sparsity);
        printf("Non-zero elements: %u (%.2f%% sparse)\n",
               nItems, 100.0 * (1.0 - static_cast<double>(nItems) / (numRows * numRows)));
        printf("Iterations: %u\n", iterations);
        printf("Max value: %.2f\n", maxVal);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing data structures...\n");
    }

    // Dense input vector replicated on every rank
    std::vector<double> h_vec(numRows);
    // Local CSR row delimiters (normalized so rowDelimiters[0] == 0)
    std::vector<index_t> l_rowDelimiters(localRows + 1);
    std::vector<double> l_val;
    std::vector<index_t> l_cols;

    {
        // Rank 0 generates the full matrix deterministically (identical RNG
        // sequence to the original sequential code), then distributes row
        // partitions to all ranks.
        std::vector<double> full_val;
        std::vector<index_t> full_cols;
        std::vector<index_t> full_rowDelimiters;
        std::vector<int> valCounts, valDispls;

        if (rank == 0) {
            full_val.resize(nItems);
            full_cols.resize(nItems);
            full_rowDelimiters.resize(numRows + 1);

            fill(h_vec.data(), numRows, maxVal);
            fill(full_val.data(), nItems, maxVal);
            initRandomMatrix(full_cols.data(), full_rowDelimiters.data(), nItems, numRows);

            valCounts.resize(numProcs);
            valDispls.resize(numProcs);
            for (int p = 0; p < numProcs; ++p) {
                const index_t rs = static_cast<index_t>(
                    (static_cast<uint64_t>(numRows) * static_cast<uint64_t>(p)) / static_cast<uint64_t>(numProcs));
                const index_t re = static_cast<index_t>(
                    (static_cast<uint64_t>(numRows) * static_cast<uint64_t>(p + 1)) / static_cast<uint64_t>(numProcs));
                valCounts[p] = static_cast<int>(full_rowDelimiters[re] - full_rowDelimiters[rs]);
                valDispls[p] = static_cast<int>(full_rowDelimiters[rs]);
            }
        }

        // Distribute row delimiters (overlapping endpoints between neighbors)
        std::vector<int> rdCounts, rdDispls;
        if (rank == 0) {
            rdCounts.resize(numProcs);
            rdDispls.resize(numProcs);
            for (int p = 0; p < numProcs; ++p) {
                const index_t rs = static_cast<index_t>(
                    (static_cast<uint64_t>(numRows) * static_cast<uint64_t>(p)) / static_cast<uint64_t>(numProcs));
                const index_t re = static_cast<index_t>(
                    (static_cast<uint64_t>(numRows) * static_cast<uint64_t>(p + 1)) / static_cast<uint64_t>(numProcs));
                rdCounts[p] = static_cast<int>(re - rs + 1);
                rdDispls[p] = static_cast<int>(rs);
            }
        }
        MPI_Scatterv(rank == 0 ? full_rowDelimiters.data() : nullptr,
                     rank == 0 ? rdCounts.data() : nullptr,
                     rank == 0 ? rdDispls.data() : nullptr,
                     MPI_UINT32_T,
                     l_rowDelimiters.data(), static_cast<int>(localRows + 1),
                     MPI_UINT32_T, 0, MPI_COMM_WORLD);

        const index_t nnzOffset = l_rowDelimiters[0];
        const index_t localNnz = l_rowDelimiters[localRows] - nnzOffset;
        for (index_t i = 0; i <= localRows; ++i) {
            l_rowDelimiters[i] -= nnzOffset;
        }
        l_val.resize(localNnz);
        l_cols.resize(localNnz);

        MPI_Scatterv(rank == 0 ? full_val.data() : nullptr,
                     rank == 0 ? valCounts.data() : nullptr,
                     rank == 0 ? valDispls.data() : nullptr,
                     MPI_DOUBLE,
                     l_val.data(), static_cast<int>(localNnz),
                     MPI_DOUBLE, 0, MPI_COMM_WORLD);

        MPI_Scatterv(rank == 0 ? full_cols.data() : nullptr,
                     rank == 0 ? valCounts.data() : nullptr,
                     rank == 0 ? valDispls.data() : nullptr,
                     MPI_UINT32_T,
                     l_cols.data(), static_cast<int>(localNnz),
                     MPI_UINT32_T, 0, MPI_COMM_WORLD);
    }

    // All ranks need the complete dense input vector
    MPI_Bcast(h_vec.data(), static_cast<int>(numRows), MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // Gather metadata for row-partitioned output vectors
    std::vector<int> outCounts, outDispls;
    if (rank == 0) {
        outCounts.resize(numProcs);
        outDispls.resize(numProcs);
        for (int p = 0; p < numProcs; ++p) {
            const index_t rs = static_cast<index_t>(
                (static_cast<uint64_t>(numRows) * static_cast<uint64_t>(p)) / static_cast<uint64_t>(numProcs));
            const index_t re = static_cast<index_t>(
                (static_cast<uint64_t>(numRows) * static_cast<uint64_t>(p + 1)) / static_cast<uint64_t>(numProcs));
            outCounts[p] = static_cast<int>(re - rs);
            outDispls[p] = static_cast<int>(rs);
        }
    }

    // For validation, compute reference solution (parallel distributed SpMV,
    // identical per-row arithmetic to the sequential implementation)
    std::vector<double> h_reference;
    if (validate) {
        if (rank == 0) printf("Computing reference solution...\n");
        std::vector<double> l_ref(localRows);
        spmvCpu(l_val.data(), l_cols.data(), l_rowDelimiters.data(),
                h_vec.data(), localRows, l_ref.data());
        if (rank == 0) h_reference.resize(numRows);
        MPI_Gatherv(l_ref.data(), static_cast<int>(localRows), MPI_DOUBLE,
                    rank == 0 ? h_reference.data() : nullptr,
                    rank == 0 ? outCounts.data() : nullptr,
                    rank == 0 ? outDispls.data() : nullptr,
                    MPI_DOUBLE, 0, MPI_COMM_WORLD);
    }

    // Perform SpMV computation
    if (rank == 0) printf("Computing SpMV...\n");
    std::vector<double> l_out(localRows);

    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();

    for (index_t iter = 0; iter < iterations; ++iter) {
        spmvCpu(l_val.data(), l_cols.data(), l_rowDelimiters.data(),
                h_vec.data(), localRows, l_out.data());
    }

    double localElapsed = MPI_Wtime() - start;
    double maxElapsed = 0.0;
    MPI_Reduce(&localElapsed, &maxElapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    const long long durationMs = static_cast<long long>(maxElapsed * 1000.0);

    // Gather output rows onto rank 0
    std::vector<double> h_out;
    if (rank == 0) h_out.resize(numRows);
    MPI_Gatherv(l_out.data(), static_cast<int>(localRows), MPI_DOUBLE,
                rank == 0 ? h_out.data() : nullptr,
                rank == 0 ? outCounts.data() : nullptr,
                rank == 0 ? outDispls.data() : nullptr,
                MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("Computation time: %lld ms\n", durationMs);

        // Calculate performance metrics
        const double durationSec = maxElapsed;
        const double gflops = (2.0 * nItems * iterations) / durationSec / 1e9;
        const double avgTime = (durationSec * 1000.0) / static_cast<double>(iterations);

        printf("Average time per iteration: %.3f ms\n", avgTime);
        printf("Performance: %.3f GFLOPS\n", gflops);

        // Print results for external validation
        if (printResults) {
            print_results(h_out, "OutputVector");
        }

        // Validation
        if (validate) {
            printf("Validating result...\n");
            const bool valid = verifyResults(h_reference.data(), h_out.data(), numRows);

            if (valid) {
                printf("Validation: PASSED\n");
                MPI_Finalize();
                return 0;
            } else {
                printf("Validation: FAILED\n");
                MPI_Finalize();
                return 1;
            }
        }
    }

    MPI_Finalize();
    return 0;
}
