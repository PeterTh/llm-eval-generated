#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>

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
//   Computes sparse matrix-vector multiplication using CSR format.
//   In the MPI version this is applied to the rows owned by the calling
//   rank: rowDelimiters is rebased to 0, dim is the local row count and
//   vec is the full (replicated) input vector. The per-row summation
//   order is identical to the serial code, so results are bit-identical.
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
void spmvCpu(const double* __restrict__ val, const index_t* __restrict__ cols,
             const index_t* __restrict__ rowDelimiters,
             const double* __restrict__ vec, const index_t dim,
             double* __restrict__ out) {
    for (index_t i = 0; i < dim; ++i) {
        double t = 0.0;
        const index_t start = rowDelimiters[i];
        const index_t end = rowDelimiters[i + 1];
        for (index_t j = start; j < end; ++j) {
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
    // ---- MPI setup (unconditional: this is the distributed-memory version) ----
    int commSize = 1, commRank = 0;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &commRank);
    MPI_Comm_size(MPI_COMM_WORLD, &commSize);
    const int P = commSize;
    const int rank = commRank;
    const bool isRoot = (rank == 0);

    index_t numRows = 1024;
    index_t sparsity = 10;
    index_t iterations = 10;
    double maxVal = 1.0;
    bool validate = false;
    bool printResults = false;

    // Parse command line arguments (identical semantics on every rank)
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

    if (sparsity == 0) sparsity = 1;
    const index_t N = numRows;
    // Use a 64-bit intermediate for the element count to avoid 32-bit overflow.
    const index_t nItems = static_cast<index_t>(
        (static_cast<uint64_t>(numRows) * numRows) / sparsity);

    if (isRoot) {
        printf("Sparse Matrix-Vector Multiplication (SpMV) Benchmark\n");
        printf("Matrix size: %u x %u\n", numRows, numRows);
        printf("Sparsity: 1 out of %u entries is non-zero\n", sparsity);
        printf("Non-zero elements: %u (%.2f%% sparse)\n",
               nItems, 100.0 * (1.0 - static_cast<double>(nItems) / (static_cast<double>(numRows) * numRows)));
        printf("Iterations: %u\n", iterations);
        printf("Max value: %.2f\n", maxVal);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("MPI ranks: %d\n", P);
    }

    // ---- Generate the matrix/vector exactly as the serial code does ----
    // Rank 0 runs the original (seeded) generation, so every value is
    // bit-identical to the serial program; the rowDelimiters are then
    // broadcast and the CSR arrays are scattered by rows. Only rank 0
    // ever holds the full matrix.
    std::vector<double> fullVal, fullVec;
    std::vector<index_t> fullCols;
    std::vector<index_t> globalRowDelimiters(static_cast<size_t>(N) + 1);

    if (isRoot) {
        printf("Initializing data structures...\n");
        fullVal.resize(nItems);
        fullCols.resize(nItems);
        fullVec.resize(N);
        fill(fullVec.data(), N, maxVal);
        fill(fullVal.data(), nItems, maxVal);
        initRandomMatrix(fullCols.data(), globalRowDelimiters.data(), nItems, N);
    }
    MPI_Bcast(globalRowDelimiters.data(), static_cast<int>(N) + 1,
              MPI_UINT32_T, 0, MPI_COMM_WORLD);
    const index_t nnzGlobal = globalRowDelimiters[N];

    // ---- nnz-balanced contiguous row partition (identical on all ranks) ----
    // Rank boundaries are chosen from the cumulative nnz so that each rank
    // owns a contiguous block of rows with (nearly) equal nnz, hence equal
    // work, regardless of the random row-length distribution.
    std::vector<index_t> rowStart(static_cast<size_t>(P) + 1, 0);
    for (int r = 0; r <= P; ++r) {
        if (r == P) { rowStart[r] = N; break; }
        const uint64_t target = static_cast<uint64_t>(nnzGlobal) * static_cast<uint64_t>(r) / static_cast<uint64_t>(P);
        index_t lo = rowStart[r];  // monotonic: never go backwards
        index_t hi = N;
        // first row with rowDelimiters[row] >= target  (lower_bound)
        while (lo < hi) {
            index_t mid = lo + (hi - lo) / 2;
            if (static_cast<uint64_t>(globalRowDelimiters[mid]) < target) lo = mid + 1;
            else hi = mid;
        }
        rowStart[r] = lo;
    }
    rowStart[P] = N;

    std::vector<int> rowCounts(P), rowDispls(P), nnzCounts(P), nnzDispls(P);
    int64_t rowDisp64 = 0, nnzDisp64 = 0;
    for (int r = 0; r < P; ++r) {
        rowCounts[r] = static_cast<int>(rowStart[r + 1] - rowStart[r]);
        nnzCounts[r] = static_cast<int>(globalRowDelimiters[rowStart[r + 1]] - globalRowDelimiters[rowStart[r]]);
        rowDispls[r] = static_cast<int>(rowDisp64);
        nnzDispls[r] = static_cast<int>(nnzDisp64);
        rowDisp64 += rowCounts[r];
        nnzDisp64 += nnzCounts[r];
    }

    const index_t localRowBegin = rowStart[rank];
    const index_t localRows = rowStart[rank + 1] - localRowBegin;
    const index_t localNnz = static_cast<index_t>(nnzCounts[rank]);

    // Local CSR: rows [localRowBegin, localRowBegin+localRows),
    // rowDelimiters rebased so nnz indices start at 0 locally.
    std::vector<index_t> localRowDelimiters(static_cast<size_t>(localRows) + 1);
    for (index_t i = 0; i <= localRows; ++i) {
        localRowDelimiters[i] = globalRowDelimiters[localRowBegin + i] - globalRowDelimiters[localRowBegin];
    }

    // Scatter the local slice of the input vector, then allgather it to
    // obtain the full replicated vector. The matrix is randomly sparse,
    // so (essentially) every local row references columns owned by every
    // rank: the full vector is required locally. Crucially the input
    // vector is invariant across all iterations of this benchmark (it is
    // never modified by the SpMV loop), so the allgather is performed
    // exactly once and reused for every iteration -- no per-iteration
    // communication at all, which is both optimal and semantics-preserving.
    std::vector<double> localVecSlice(localRows);
    MPI_Scatterv(isRoot ? fullVec.data() : nullptr, rowCounts.data(), rowDispls.data(),
                 MPI_DOUBLE, localVecSlice.data(), static_cast<int>(localRows),
                 MPI_DOUBLE, 0, MPI_COMM_WORLD);

    std::vector<double> localVec(N);
    MPI_Allgatherv(localVecSlice.data(), static_cast<int>(localRows), MPI_DOUBLE,
                   localVec.data(), rowCounts.data(), rowDispls.data(),
                   MPI_DOUBLE, MPI_COMM_WORLD);
    localVecSlice.clear();
    localVecSlice.shrink_to_fit();

    // Scatter this rank's CSR values/columns.
    std::vector<double> localVal(localNnz);
    std::vector<index_t> localCols(localNnz);
    if (localNnz > 0) {
        MPI_Scatterv(isRoot ? fullVal.data() : nullptr, nnzCounts.data(), nnzDispls.data(),
                     MPI_DOUBLE, localVal.data(), static_cast<int>(localNnz),
                     MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Scatterv(isRoot ? fullCols.data() : nullptr, nnzCounts.data(), nnzDispls.data(),
                     MPI_UINT32_T, localCols.data(), static_cast<int>(localNnz),
                     MPI_UINT32_T, 0, MPI_COMM_WORLD);
    } else {
        MPI_Scatterv(isRoot ? fullVal.data() : nullptr, nnzCounts.data(), nnzDispls.data(),
                     MPI_DOUBLE, nullptr, 0, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Scatterv(isRoot ? fullCols.data() : nullptr, nnzCounts.data(), nnzDispls.data(),
                     MPI_UINT32_T, nullptr, 0, MPI_UINT32_T, 0, MPI_COMM_WORLD);
    }

    // Free the full copies on the root; non-roots never held them.
    fullVal.clear(); fullVal.shrink_to_fit();
    fullCols.clear(); fullCols.shrink_to_fit();
    fullVec.clear(); fullVec.shrink_to_fit();

    std::vector<double> localOut(localRows);

    // For validation, compute the reference over the local rows (identical
    // arithmetic to the timed kernel); gathered and checked on the root.
    std::vector<double> localReference;
    if (validate) {
        if (isRoot) printf("Computing reference solution...\n");
        localReference.resize(localRows);
        if (localRows > 0) {
            spmvCpu(localVal.data(), localCols.data(), localRowDelimiters.data(),
                    localVec.data(), localRows, localReference.data());
        }
    }

    // ---- Timed SpMV loop: purely local, zero communication ----
    if (isRoot) printf("Computing SpMV...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    const double tStart = MPI_Wtime();
    for (index_t iter = 0; iter < iterations; ++iter) {
        if (localRows > 0) {
            spmvCpu(localVal.data(), localCols.data(), localRowDelimiters.data(),
                    localVec.data(), localRows, localOut.data());
        }
    }
    const double tEnd = MPI_Wtime();
    const double localElapsed = tEnd - tStart;

    double maxElapsed = localElapsed;
    MPI_Reduce(&localElapsed, &maxElapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (isRoot) {
        const long msCount = static_cast<long>(maxElapsed * 1000.0);
        // Keep the original output format. Report the wall time as the
        // maximum rank time (ranks were barrier-synchronised at start).
        const double seconds = maxElapsed;
        const double gflops = (seconds > 0.0 && iterations > 0)
            ? (2.0 * static_cast<double>(nnzGlobal) * iterations) / seconds / 1e9 : 0.0;
        const double avgTime = iterations > 0 ? (seconds * 1000.0) / static_cast<double>(iterations) : 0.0;
        printf("Computation time: %ld ms\n", msCount);
        printf("Average time per iteration: %.3f ms\n", avgTime);
        printf("Performance: %.3f GFLOPS\n", gflops);
    }

    int exitCode = 0;

    // ---- Gather results on the root for printing / validation ----
    if (printResults || validate) {
        std::vector<double> fullOut;
        if (isRoot) fullOut.resize(N);
        if (N > 0) {
            MPI_Gatherv(localOut.data(), static_cast<int>(localRows), MPI_DOUBLE,
                        isRoot ? fullOut.data() : nullptr,
                        rowCounts.data(), rowDispls.data(), MPI_DOUBLE,
                        0, MPI_COMM_WORLD);
        }

        if (printResults && isRoot) {
            print_results(fullOut, "OutputVector");
        }

        if (validate) {
            std::vector<double> fullReference;
            if (isRoot) fullReference.resize(N);
            if (N > 0) {
                MPI_Gatherv(localReference.data(), static_cast<int>(localRows), MPI_DOUBLE,
                            isRoot ? fullReference.data() : nullptr,
                            rowCounts.data(), rowDispls.data(), MPI_DOUBLE,
                            0, MPI_COMM_WORLD);
            }
            bool valid = true;
            if (isRoot) {
                printf("Validating result...\n");
                valid = verifyResults(fullReference.data(), fullOut.data(), N);
                printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
            }
            // Every rank must exit with the same status.
            int validInt = valid ? 1 : 0;
            MPI_Bcast(&validInt, 1, MPI_INT, 0, MPI_COMM_WORLD);
            exitCode = validInt ? 0 : 1;
        }
    }

    MPI_Finalize();
    return exitCode;
}
