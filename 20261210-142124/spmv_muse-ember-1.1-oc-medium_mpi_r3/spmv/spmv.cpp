#include <mpi.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include "../common/results_output.hpp"

using index_t = uint32_t;
static_assert(sizeof(index_t) == 4, "index_t must be 4 bytes for MPI_UINT32_T");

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
    const uint64_t totalEntries = static_cast<uint64_t>(dim) * static_cast<uint64_t>(dim);
    for (index_t i = 0; i < dim; ++i) {
        rowDelimiters[i] = nnzAssigned;
        for (index_t j = 0; j < dim; ++j) {
            const uint64_t numEntriesLeft =
                totalEntries - ((static_cast<uint64_t>(i) * dim) + j);
            const uint64_t needToAssign = static_cast<uint64_t>(n) - nnzAssigned;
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
// Function: spmvLocal
//
// Purpose:
//   Computes sparse matrix-vector multiplication using CSR format for the
//   rows owned by this rank. rowDelimiters is rebased to start at 0, cols
//   are global column indices into the full dense vector vec.
//
// Arguments:
//   val:             non-zero values of owned rows (local, nnzLocal entries)
//   cols:            global column indices of owned rows
//   rowDelimiters:   size localRows+1, rowDelimiters[0] == 0
//   vec:             full dense vector of size dim (replicated on all ranks)
//   localRows:       number of rows owned by this rank
//   out:             output segment for owned rows (size localRows)
//
// ****************************************************************************
void spmvLocal(const double* __restrict__ val, const index_t* __restrict__ cols,
               const index_t* __restrict__ rowDelimiters,
               const double* __restrict__ vec, const index_t localRows,
               double* __restrict__ out) {
    for (index_t i = 0; i < localRows; ++i) {
        double t = 0.0;
        const index_t begin = rowDelimiters[i];
        const index_t end = rowDelimiters[i + 1];
        for (index_t j = begin; j < end; ++j) {
            t += val[j] * vec[cols[j]];
        }
        out[i] = t;
    }
}

// ****************************************************************************
// Function: verifyResults
//
// Purpose:
//   Verifies correctness of this rank's segment of the result vector.
//   rowOffset is the global index of segment element 0 (for diagnostics).
//
// ****************************************************************************
bool verifyResults(const double* reference, const double* result, const index_t size,
                   const index_t rowOffset) {
    for (index_t i = 0; i < size; ++i) {
        const double ref = reference[i];
        const double res = result[i];
        const index_t globalIdx = rowOffset + i;
        if (std::abs(ref) < 1e-10) {
            if (std::abs(res) > MAX_RELATIVE_ERROR) {
                printf("Validation failed at index %u: reference %.10e, got %.10e\n",
                       globalIdx, ref, res);
                fflush(stdout);
                return false;
            }
        } else {
            const double relError = std::abs((res - ref) / ref);
            if (relError > MAX_RELATIVE_ERROR) {
                printf("Validation failed at index %u: reference %.10e, got %.10e (rel error: %.10e)\n",
                       globalIdx, ref, res, relError);
                fflush(stdout);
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

    int commSize = 1;
    int commRank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &commRank);
    MPI_Comm_size(MPI_COMM_WORLD, &commSize);
    const bool isRoot = (commRank == 0);
    const int P = commSize;

    index_t numRows = 1024;
    index_t sparsity = 10;
    index_t iterations = 10;
    double maxVal = 1.0;
    bool validate = false;
    bool printResults = false;
    bool showHelp = false;
    bool badOption = false;
    const char* badArg = nullptr;

    // Parse command line arguments (identical on all ranks)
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
    if (badOption) {
        if (isRoot) {
            printf("Unknown option: %s\n", badArg);
            printUsage(argv[0]);
        }
        MPI_Finalize();
        return 1;
    }
    if (numRows == 0 || sparsity == 0) {
        if (isRoot) printUsage(argv[0]);
        MPI_Finalize();
        return 1;
    }

    // Calculate number of non-zero elements (64-bit, then range-checked)
    const uint64_t nItems64 =
        (static_cast<uint64_t>(numRows) * static_cast<uint64_t>(numRows)) / sparsity;
    if (nItems64 > std::numeric_limits<index_t>::max()) {
        if (isRoot) {
            printf("Error: number of non-zero elements exceeds supported range\n");
        }
        MPI_Finalize();
        return 1;
    }
    const index_t nItems = static_cast<index_t>(nItems64);
    const uint64_t dim = numRows;

    if (isRoot) {
        printf("Sparse Matrix-Vector Multiplication (SpMV) Benchmark\n");
        printf("Matrix size: %u x %u\n", numRows, numRows);
        printf("Sparsity: 1 out of %u entries is non-zero\n", sparsity);
        printf("Non-zero elements: %u (%.2f%% sparse)\n",
               nItems, 100.0 * (1.0 - static_cast<double>(nItems) / (static_cast<double>(dim) * dim)));
        printf("Iterations: %u\n", iterations);
        printf("Max value: %.2f\n", maxVal);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("MPI ranks: %d\n", P);
        fflush(stdout);
    }

    // ------------------------------------------------------------------
    // NNZ-balanced 1-D row partitioning.
    //
    // Rank r owns rows [rowStart[r], rowStart[r+1]).  Boundaries are chosen
    // so cumulative nonzeros at each boundary are as close as possible to
    // r * nnz / P (binary search in the global row delimiters), which
    // balances both rows and work even for non-uniform row densities.
    // ------------------------------------------------------------------
    std::vector<uint64_t> rowStart(static_cast<size_t>(P) + 1, 0);
    std::vector<uint64_t> nnzStart(static_cast<size_t>(P) + 1, 0);

    // Global data, built only on rank 0 with exactly the original
    // sequential RNG calls, so the generated matrix/vector are identical
    // to the serial program for every rank count.
    std::vector<double> globalVal;
    std::vector<index_t> globalCols;
    std::vector<index_t> globalRowDelimiters;
    std::vector<double> globalVec;

    if (isRoot) {
        globalVal.resize(nItems);
        globalCols.resize(nItems);
        globalRowDelimiters.resize(static_cast<size_t>(numRows) + 1);
        globalVec.resize(numRows);

        printf("Initializing data structures...\n");
        fflush(stdout);
        fill(globalVec.data(), numRows, maxVal);
        fill(globalVal.data(), nItems, maxVal);
        initRandomMatrix(globalCols.data(), globalRowDelimiters.data(), nItems, numRows);

        rowStart[P] = numRows;
        nnzStart[P] = nItems;
        for (int r = 1; r < P; ++r) {
            const uint64_t target =
                (static_cast<uint64_t>(nItems) * static_cast<uint64_t>(r)) /
                static_cast<uint64_t>(P);
            // First row whose delimiter >= target.
            const index_t* begin = globalRowDelimiters.data();
            const index_t* end = begin + numRows + 1;
            const index_t* it = std::lower_bound(
                begin, end, static_cast<index_t>(target),
                [](index_t a, index_t b) { return a < b; });
            rowStart[r] = static_cast<uint64_t>(it - begin);
            nnzStart[r] = static_cast<uint64_t>(*it);
        }
        // Keep the last boundary exact regardless of rounding above.
        rowStart[P] = numRows;
        nnzStart[P] = nItems;
        for (int r = 1; r < P; ++r) {
            if (rowStart[r] < rowStart[r - 1]) rowStart[r] = rowStart[r - 1];
            if (nnzStart[r] < nnzStart[r - 1]) nnzStart[r] = nnzStart[r - 1];
        }
    }

    // Every rank needs the partition to size its receive buffers.
    MPI_Bcast(rowStart.data(), P + 1, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
    MPI_Bcast(nnzStart.data(), P + 1, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);

    const uint64_t myRow0 = rowStart[commRank];
    const uint64_t myRow1 = rowStart[commRank + 1];
    const uint64_t myNnz0 = nnzStart[commRank];
    const uint64_t myNnz1 = nnzStart[commRank + 1];
    const index_t localRows = static_cast<index_t>(myRow1 - myRow0);
    const uint64_t localNnz64 = myNnz1 - myNnz0;

    // Per-rank counts/displacements for MPI_Scatterv / MPI_Gatherv (int API).
    std::vector<int> nnzCounts(static_cast<size_t>(P), 0);
    std::vector<int> nnzDispls(static_cast<size_t>(P), 0);
    std::vector<int> rowCounts(static_cast<size_t>(P), 0);
    std::vector<int> rowDispls(static_cast<size_t>(P), 0);
    std::vector<int> delimCounts(static_cast<size_t>(P), 0);
    std::vector<int> delimDispls(static_cast<size_t>(P), 0);
    bool countsFit = true;
    for (int r = 0; r < P; ++r) {
        const uint64_t cn = nnzStart[r + 1] - nnzStart[r];
        const uint64_t cr = rowStart[r + 1] - rowStart[r];
        if (cn > static_cast<uint64_t>(std::numeric_limits<int>::max()) ||
            rowStart[r] > static_cast<uint64_t>(std::numeric_limits<int>::max()) ||
            nnzStart[r] > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
            countsFit = false;
        }
        nnzCounts[r] = static_cast<int>(cn);
        nnzDispls[r] = static_cast<int>(nnzStart[r]);
        rowCounts[r] = static_cast<int>(cr);
        rowDispls[r] = static_cast<int>(rowStart[r]);
        delimCounts[r] = static_cast<int>(cr + 1);
    }
    {
        int offset = 0;
        for (int r = 0; r < P; ++r) {
            delimDispls[r] = offset;
            offset += delimCounts[r];
        }
    }
    if (!countsFit) {
        if (isRoot) printf("Error: per-rank segment exceeds MPI count range\n");
        MPI_Finalize();
        return 1;
    }

    // Local (owned) data.
    std::vector<double> localVal(static_cast<size_t>(localNnz64));
    std::vector<index_t> localCols(static_cast<size_t>(localNnz64));
    std::vector<index_t> localRowDelimiters(static_cast<size_t>(localRows) + 1, 0);
    std::vector<double> localVec(numRows);
    std::vector<double> localOut(localRows);

    // Rebased local row delimiters, assembled on rank 0 for Scatterv.
    std::vector<index_t> allLocalDelimiters;
    if (isRoot) {
        allLocalDelimiters.reserve(static_cast<size_t>(numRows) + static_cast<size_t>(P));
        for (int r = 0; r < P; ++r) {
            const uint64_t base = nnzStart[r];
            for (uint64_t row = rowStart[r]; row <= rowStart[r + 1]; ++row) {
                allLocalDelimiters.push_back(
                    static_cast<index_t>(globalRowDelimiters[static_cast<size_t>(row)] - base));
            }
        }
    }

    // Distribute matrix rows (values, column indices, delimiters) once.
    MPI_Scatterv(isRoot ? globalVal.data() : nullptr, nnzCounts.data(), nnzDispls.data(),
                 MPI_DOUBLE, localVal.data(),
                 static_cast<int>(localNnz64), MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Scatterv(isRoot ? globalCols.data() : nullptr, nnzCounts.data(), nnzDispls.data(),
                 MPI_UINT32_T, localCols.data(),
                 static_cast<int>(localNnz64), MPI_UINT32_T, 0, MPI_COMM_WORLD);
    MPI_Scatterv(isRoot ? allLocalDelimiters.data() : nullptr, delimCounts.data(),
                 delimDispls.data(), MPI_UINT32_T, localRowDelimiters.data(),
                 static_cast<int>(localRows) + 1, MPI_UINT32_T, 0, MPI_COMM_WORLD);

    // The dense vector is read by every rank (global column indices) and is
    // constant across iterations, so broadcast it once here; the timed
    // iterations then need no communication at all.
    if (isRoot) std::copy(globalVec.begin(), globalVec.end(), localVec.begin());
    MPI_Bcast(localVec.data(), static_cast<int>(numRows), MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // Free the global matrix on rank 0; only local segments are retained.
    if (isRoot) {
        std::vector<double>().swap(globalVal);
        std::vector<index_t>().swap(globalCols);
        std::vector<index_t>().swap(globalRowDelimiters);
        std::vector<double>().swap(globalVec);
        std::vector<index_t>().swap(allLocalDelimiters);
    }

    // For validation, compute this rank's reference segment.
    std::vector<double> localReference;
    if (validate) {
        if (isRoot) {
            printf("Computing reference solution...\n");
            fflush(stdout);
        }
        localReference.assign(localRows, 0.0);
        spmvLocal(localVal.data(), localCols.data(), localRowDelimiters.data(),
                  localVec.data(), localRows, localReference.data());
    }

    // ------------------------------------------------------------------
    // Timed SpMV iterations: purely local work, perfectly overlapped.
    // ------------------------------------------------------------------
    if (isRoot) {
        printf("Computing SpMV...\n");
        fflush(stdout);
    }
    MPI_Barrier(MPI_COMM_WORLD);
    const double startTime = MPI_Wtime();
    for (index_t iter = 0; iter < iterations; ++iter) {
        spmvLocal(localVal.data(), localCols.data(), localRowDelimiters.data(),
                  localVec.data(), localRows, localOut.data());
    }
    const double endTime = MPI_Wtime();
    MPI_Barrier(MPI_COMM_WORLD);

    // Wall time of the parallel loop = max over ranks.
    double myElapsed = endTime - startTime;
    double maxElapsed = myElapsed;
    MPI_Reduce(&myElapsed, &maxElapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    int exitCode = 0;
    if (isRoot) {
        const long durationMs = static_cast<long>(maxElapsed * 1000.0);
        printf("Computation time: %ld ms\n", durationMs);

        const double gflops =
            (maxElapsed > 0.0 && iterations > 0)
                ? (2.0 * static_cast<double>(nItems) * iterations) / maxElapsed / 1e9
                : 0.0;
        const double avgTime =
            (iterations > 0) ? (maxElapsed * 1000.0) / static_cast<double>(iterations) : 0.0;

        printf("Average time per iteration: %.3f ms\n", avgTime);
        printf("Performance: %.3f GFLOPS\n", gflops);
        fflush(stdout);
    }

    // Gather the full output vector on rank 0 only if it will be printed.
    if (printResults) {
        std::vector<double> fullOut;
        if (isRoot) fullOut.resize(numRows);
        MPI_Gatherv(localOut.data(), static_cast<int>(localRows), MPI_DOUBLE,
                    isRoot ? fullOut.data() : nullptr, rowCounts.data(), rowDispls.data(),
                    MPI_DOUBLE, 0, MPI_COMM_WORLD);
        if (isRoot) {
            print_results(fullOut, "OutputVector");
            fflush(stdout);
        }
    }

    // Validation: each rank checks its segment; combine with AND-reduction.
    if (validate) {
        if (isRoot) {
            printf("Validating result...\n");
            fflush(stdout);
        }
        const bool localValid =
            verifyResults(localReference.data(), localOut.data(), localRows,
                          static_cast<index_t>(myRow0));
        int localFail = localValid ? 0 : 1;
        int globalFail = 0;
        MPI_Allreduce(&localFail, &globalFail, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        if (isRoot) {
            if (globalFail == 0) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
            }
            fflush(stdout);
        }
        exitCode = (globalFail == 0) ? 0 : 1;
    }

    MPI_Finalize();
    return exitCode;
}
