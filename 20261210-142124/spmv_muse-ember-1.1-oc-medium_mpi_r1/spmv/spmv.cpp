#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <limits>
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
//
// Arguments:
//   A: pointer to the array to initialize
//   n: number of elements in the array
//   maxVal: specifies range of random values [0, maxVal]
//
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
//
// Arguments:
//   cols:          array for column indexes of elements (size should be = n)
//   rowDelimiters: array of size dim+1 holding indices to rows;
//                  last element is the index one past the last element
//   n:             number of nonzero elements
//   dim:           number of rows/columns in the matrix
//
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
//
// Arguments:
//   val: array holding the non-zero values for the matrix
//   cols: array of column indices for each element
//   rowDelimiters: array of size dim+1 holding indices to rows;
//                  last element is the index one past the last element
//   vec: dense vector of size dim to be used for multiplication
//   dim: number of rows/columns in the matrix
//   out: output - result from the spmv calculation
//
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

// Local CSR SpMV on a contiguous block of rows.  rowDelimiters is made
// relative to the start of the local val/cols arrays (entry 0 == 0).
// The per-row summation order is identical to spmvCpu(), so each output
// element is bit-identical to the serial computation regardless of how
// rows are partitioned across ranks.
inline void spmvLocal(const double* __restrict__ val, const index_t* __restrict__ cols,
                      const index_t* __restrict__ rowDelimiters,
                      const double* __restrict__ vec, const index_t localRows,
                      double* __restrict__ out) {
    for (index_t i = 0; i < localRows; ++i) {
        const index_t begin = rowDelimiters[i];
        const index_t end = rowDelimiters[i + 1];
        double t = 0.0;
        index_t j = begin;
        // Software-prefetch the vector element needed 8 entries ahead;
        // the vector is randomly accessed while val/cols stream.
        for (; j + 8 < end; ++j) {
            __builtin_prefetch(&vec[cols[j + 8]], 0, 1);
            t += val[j] * vec[cols[j]];
        }
        for (; j < end; ++j) {
            t += val[j] * vec[cols[j]];
        }
        out[i] = t;
    }
}

// ****************************************************************************
// Function: verifyResults
//
// Purpose:
//   Verifies correctness of results by comparing to reference solution
//
// Arguments:
//   reference: array holding the reference result vector
//   result: array holding the result vector to verify
//   size: number of elements per vector
//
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
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    const bool isRoot = (rank == 0);

    index_t numRows = 1024;
    index_t sparsity = 10;
    index_t iterations = 10;
    double maxVal = 1.0;
    bool validate = false;
    bool printResults = false;
    bool showHelp = false;
    bool badOption = false;
    const char* badArg = nullptr;

    // Parse command line arguments (identical on every rank)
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
            showHelp = true;
        } else {
            badOption = true;
            badArg = argv[i];
            break;
        }
    }

    if (showHelp) {
        if (isRoot) printUsage(argv[0]);
        MPI_Finalize();
        return 0;
    }
    if (badOption || sparsity == 0 || numRows == 0) {
        if (isRoot) {
            if (badOption) printf("Unknown option: %s\n", badArg);
            printUsage(argv[0]);
        }
        MPI_Finalize();
        return 1;
    }

    // Calculate number of non-zero elements (64-bit to avoid overflow)
    const uint64_t nItems64 = (static_cast<uint64_t>(numRows) * numRows) / sparsity;
    if (nItems64 > std::numeric_limits<index_t>::max() ||
        numRows > static_cast<index_t>(std::numeric_limits<int>::max())) {
        if (isRoot) printf("Problem size too large\n");
        MPI_Finalize();
        return 1;
    }
    const index_t nItems = static_cast<index_t>(nItems64);

    if (isRoot) {
        printf("Sparse Matrix-Vector Multiplication (SpMV) Benchmark\n");
        printf("Matrix size: %u x %u\n", numRows, numRows);
        printf("Sparsity: 1 out of %u entries is non-zero\n", sparsity);
        printf("Non-zero elements: %u (%.2f%% sparse)\n",
               nItems, 100.0 * (1.0 - static_cast<double>(nItems) / (static_cast<double>(numRows) * numRows)));
        printf("Iterations: %u\n", iterations);
        printf("Max value: %.2f\n", maxVal);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        fflush(stdout);
    }

    // ---- Setup (outside the timed region) ---------------------------------
    // Rank 0 generates the matrix/vector with exactly the same rand()
    // sequence as the serial code, so the distributed problem (and hence
    // every output element) is identical for any number of ranks.
    std::vector<double> fullVal;
    std::vector<index_t> fullCols, fullRowDelimiters;
    std::vector<double> h_reference;
    std::vector<double> vec(static_cast<size_t>(numRows));

    if (isRoot) {
        printf("Initializing data structures...\n");
        fflush(stdout);
        fullVal.resize(nItems);
        fullCols.resize(nItems);
        fullRowDelimiters.resize(static_cast<size_t>(numRows) + 1);
        fill(vec.data(), numRows, maxVal);
        fill(fullVal.data(), nItems, maxVal);
        initRandomMatrix(fullCols.data(), fullRowDelimiters.data(), nItems, numRows);

        if (validate) {
            printf("Computing reference solution...\n");
            fflush(stdout);
            h_reference.resize(numRows);
            spmvCpu(fullVal.data(), fullCols.data(), fullRowDelimiters.data(),
                    vec.data(), numRows, h_reference.data());
        }
    }

    // Row partition balanced by nonzeros: contiguous row blocks whose
    // cumulative nnz targets are as equal as possible across ranks.
    // (Rows are random, so equal row counts would leave nnz imbalance.)
    std::vector<uint64_t> rowBounds(static_cast<size_t>(size) + 1, 0);
    std::vector<uint64_t> nnzBounds(static_cast<size_t>(size) + 1, 0);
    if (isRoot) {
        uint64_t idx = 0;
        for (int r = 0; r + 1 < size; ++r) {
            const uint64_t target =
                static_cast<uint64_t>(nItems64) * static_cast<uint64_t>(r + 1) /
                static_cast<uint64_t>(size);
            while (idx < numRows && fullRowDelimiters[idx] < target) ++idx;
            // Keep at least one row for each remaining rank when possible.
            if (static_cast<uint64_t>(size) <= numRows) {
                const uint64_t maxIdx = static_cast<uint64_t>(numRows) -
                                        static_cast<uint64_t>(size - r - 1);
                if (idx > maxIdx) idx = maxIdx;
            }
            rowBounds[static_cast<size_t>(r) + 1] = idx;
        }
        rowBounds[size] = numRows;
        for (int r = 0; r <= size; ++r) {
            nnzBounds[r] = fullRowDelimiters[rowBounds[r]];
        }
    }
    MPI_Bcast(rowBounds.data(), size + 1, MPI_UINT64_T, 0, MPI_COMM_WORLD);
    MPI_Bcast(nnzBounds.data(), size + 1, MPI_UINT64_T, 0, MPI_COMM_WORLD);

    const index_t rowStart = static_cast<index_t>(rowBounds[rank]);
    const index_t localRows = static_cast<index_t>(rowBounds[rank + 1] - rowBounds[rank]);
    const uint64_t nnzStart64 = nnzBounds[rank];
    const uint64_t localNnz64 = nnzBounds[rank + 1] - nnzBounds[rank];
    const index_t localNnz = static_cast<index_t>(localNnz64);

    std::vector<int> nnzCounts(static_cast<size_t>(size)), nnzDispls(static_cast<size_t>(size));
    std::vector<int> rowCounts(static_cast<size_t>(size)), rowDispls(static_cast<size_t>(size));
    for (int r = 0; r < size; ++r) {
        nnzCounts[r] = static_cast<int>(nnzBounds[r + 1] - nnzBounds[r]);
        nnzDispls[r] = static_cast<int>(nnzBounds[r]);
        rowCounts[r] = static_cast<int>(rowBounds[r + 1] - rowBounds[r]);
        rowDispls[r] = static_cast<int>(rowBounds[r]);
    }

    // The dense vector is needed in full by every rank (random sparsity
    // means any column can appear in any row) and it does not change
    // between iterations, so broadcast it exactly once here.
    MPI_Bcast(vec.data(), static_cast<int>(numRows), MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // Distribute each rank's slice of the CSR data.
    std::vector<double> localVal(localNnz);
    std::vector<index_t> localCols(localNnz);
    MPI_Scatterv(isRoot ? fullVal.data() : nullptr, nnzCounts.data(), nnzDispls.data(),
                 MPI_DOUBLE, localVal.data(), static_cast<int>(localNnz), MPI_DOUBLE,
                 0, MPI_COMM_WORLD);
    MPI_Scatterv(isRoot ? fullCols.data() : nullptr, nnzCounts.data(), nnzDispls.data(),
                 MPI_UINT32_T, localCols.data(), static_cast<int>(localNnz), MPI_UINT32_T,
                 0, MPI_COMM_WORLD);

    // Local row delimiters (relative to the local nnz slice).
    std::vector<index_t> localRowDelimiters(static_cast<size_t>(localRows) + 1, 0);
    if (isRoot) {
        for (index_t i = 0; i <= localRows; ++i) {
            localRowDelimiters[i] = static_cast<index_t>(
                static_cast<uint64_t>(fullRowDelimiters[rowStart + i]) - nnzStart64);
        }
        for (int dest = 1; dest < size; ++dest) {
            const index_t destRows = rowCounts[dest];
            MPI_Send(fullRowDelimiters.data() + rowBounds[dest],
                     static_cast<int>(destRows) + 1, MPI_UINT32_T, dest, 77,
                     MPI_COMM_WORLD);
        }
    } else {
        std::vector<index_t> recvDelim(static_cast<size_t>(localRows) + 1);
        MPI_Recv(recvDelim.data(), static_cast<int>(localRows) + 1, MPI_UINT32_T, 0, 77,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        for (index_t i = 0; i <= localRows; ++i) {
            localRowDelimiters[i] = static_cast<index_t>(
                static_cast<uint64_t>(recvDelim[i]) - nnzStart64);
        }
    }

    // Rank 0 no longer needs the full matrix.
    if (isRoot) {
        std::vector<double>().swap(fullVal);
        std::vector<index_t>().swap(fullCols);
        std::vector<index_t>().swap(fullRowDelimiters);
    }

    std::vector<double> localOut(localRows);

    // ---- Timed computation -------------------------------------------------
    // No communication inside the loop: vector already replicated, each
    // rank owns disjoint rows. Only a barrier (via the timed region
    // bracketing) separates setup from measurement.
    if (isRoot) printf("Computing SpMV...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    for (index_t iter = 0; iter < iterations; ++iter) {
        spmvLocal(localVal.data(), localCols.data(), localRowDelimiters.data(),
                  vec.data(), localRows, localOut.data());
    }
    const double end = MPI_Wtime();
    const double localDuration = end - start;
    double durationSec = 0.0;
    MPI_Reduce(&localDuration, &durationSec, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    int exitCode = 0;
    if (isRoot) {
        const double durationMs = durationSec * 1000.0;
        printf("Computation time: %.3f ms\n", durationMs);

        const double gflops = (durationSec > 0.0)
            ? (2.0 * static_cast<double>(nItems64) * iterations) / durationSec / 1e9
            : 0.0;
        const double avgTime = (iterations > 0)
            ? durationMs / static_cast<double>(iterations) : 0.0;

        printf("Average time per iteration: %.3f ms\n", avgTime);
        printf("Performance: %.3f GFLOPS\n", gflops);
        fflush(stdout);
    }

    // ---- Gather results only when needed (outside the timed region) -------
    if (validate || printResults) {
        std::vector<double> fullOut;
        if (isRoot) fullOut.resize(numRows);
        MPI_Gatherv(localOut.data(), static_cast<int>(localRows), MPI_DOUBLE,
                    isRoot ? fullOut.data() : nullptr, rowCounts.data(), rowDispls.data(),
                    MPI_DOUBLE, 0, MPI_COMM_WORLD);

        if (isRoot && printResults) {
            print_results(fullOut, "OutputVector");
        }
        if (validate) {
            int validLocal = 1;
            if (isRoot) {
                printf("Validating result...\n");
                const bool valid = verifyResults(h_reference.data(), fullOut.data(), numRows);
                validLocal = valid ? 1 : 0;
            }
            MPI_Bcast(&validLocal, 1, MPI_INT, 0, MPI_COMM_WORLD);
            if (isRoot) printf("Validation: %s\n", validLocal ? "PASSED" : "FAILED");
            exitCode = validLocal ? 0 : 1;
        }
    }

    MPI_Finalize();
    return exitCode;
}
