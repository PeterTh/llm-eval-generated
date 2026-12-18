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
// Function: initRandomMatrixDistributed
//
// Purpose:
//   Assigns random positions to a given number of elements in a square
//   matrix, generating only the rows owned by this MPI rank. The random
//   number sequence matches initRandomMatrix applied to the full matrix.
//
// Arguments:
//   cols:          local array for column indexes of owned elements
//   rowDelimiters: local array of size (localRows+1) holding local row starts
//   n:             total number of nonzero elements in the matrix
//   dim:           total number of rows/columns in the matrix
//   rowStart:      first global row owned by this rank
//   rowEnd:        one past the last global row owned by this rank
//   localOffset:   global nnz offset of this rank's first owned element
//   localNnz:      number of nonzero elements owned by this rank
//
// ****************************************************************************
void initRandomMatrixDistributed(std::vector<index_t>& cols,
                                 std::vector<index_t>& rowDelimiters,
                                 const index_t n, const index_t dim,
                                 const index_t rowStart, const index_t rowEnd,
                                 index_t& localOffset, index_t& localNnz) {
    const index_t localRows = rowEnd - rowStart;
    rowDelimiters.assign(localRows + 1, 0);
    localOffset = 0;
    localNnz = 0;

    if (localRows == 0) {
        return;
    }

    // Figure out the probability that a nonzero should be assigned
    const double prob = static_cast<double>(n) / (static_cast<double>(dim) * static_cast<double>(dim));

    // Seed random number generator (identical to the serial implementation)
    srand(8675309);

    index_t nnzAssigned = 0;
    bool fillRemaining = false;
    bool done = false;
    for (index_t i = 0; i < dim && !done; ++i) {
        if (i == rowStart) {
            localOffset = nnzAssigned;
            rowDelimiters[0] = 0;
        }
        if (i >= rowStart && i < rowEnd) {
            rowDelimiters[i - rowStart] = nnzAssigned - localOffset;
        }
        for (index_t j = 0; j < dim; ++j) {
            index_t numEntriesLeft = (dim * dim) - ((i * dim) + j);
            index_t needToAssign = n - nnzAssigned;
            if (numEntriesLeft <= needToAssign) {
                fillRemaining = true;
            }
            double randVal = static_cast<double>(rand()) / RAND_MAX;
            if ((nnzAssigned < n && randVal <= prob) || fillRemaining) {
                if (i >= rowStart && i < rowEnd) {
                    cols.push_back(j);
                }
                nnzAssigned++;
            }
        }
        if (i + 1 == rowEnd) {
            localNnz = nnzAssigned - localOffset;
            rowDelimiters[localRows] = localNnz;
            done = true;
        }
    }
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
        const index_t rowBegin = rowDelimiters[i];
        const index_t rowEnd = rowDelimiters[i + 1];
        for (index_t j = rowBegin; j < rowEnd; ++j) {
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

    // Calculate number of non-zero elements
    const index_t nItems = (numRows * numRows) / sparsity;

    if (rank == 0) {
        printf("Sparse Matrix-Vector Multiplication (SpMV) Benchmark\n");
        printf("Matrix size: %u x %u\n", numRows, numRows);
        printf("Sparsity: 1 out of %u entries is non-zero\n", sparsity);
        printf("Non-zero elements: %u (%.2f%% sparse)\n",
               nItems, 100.0 * (1.0 - static_cast<double>(nItems) / (numRows * numRows)));
        printf("Iterations: %u\n", iterations);
        printf("Max value: %.2f\n", maxVal);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // Partition rows across ranks in contiguous blocks
    const index_t baseRows = numRows / static_cast<index_t>(numProcs);
    const index_t extraRows = numRows % static_cast<index_t>(numProcs);
    index_t rowStart = 0;
    index_t localRows = 0;
    if (static_cast<index_t>(rank) < extraRows) {
        rowStart = static_cast<index_t>(rank) * (baseRows + 1);
        localRows = baseRows + 1;
    } else {
        rowStart = extraRows * (baseRows + 1) +
                   static_cast<index_t>(rank - static_cast<int>(extraRows)) * baseRows;
        localRows = baseRows;
    }
    const index_t rowEnd = rowStart + localRows;

    // Allocate and initialize data structures
    std::vector<index_t> h_cols;                        // Local column indices
    std::vector<index_t> h_rowDelimiters(localRows + 1); // Local row delimiters
    std::vector<double> h_vec(numRows);                 // Dense vector
    std::vector<double> h_out(localRows);               // Local output vector

    if (rank == 0) {
        printf("Initializing data structures...\n");
    }

    // Generate local portion of the random sparse matrix
    index_t localOffset = 0;
    index_t localNnz = 0;
    h_cols.reserve((nItems / static_cast<index_t>(numProcs)) + 16);
    initRandomMatrixDistributed(h_cols, h_rowDelimiters, nItems, numRows,
                                rowStart, rowEnd, localOffset, localNnz);

    // Generate the dense vector and local non-zero values using the exact
    // same random sequence as the original serial program
    srand(1);
    fill(h_vec.data(), numRows, maxVal);

    std::vector<double> h_val;
    h_val.reserve(localNnz);
    const index_t valEnd = localOffset + localNnz;
    for (index_t k = 0; k < valEnd; ++k) {
        const double v = maxVal * (rand() / (static_cast<double>(RAND_MAX) + 1.0));
        if (k >= localOffset) {
            h_val.push_back(v);
        }
    }

    // For validation, compute reference solution locally
    std::vector<double> h_reference;
    if (validate) {
        if (rank == 0) {
            printf("Computing reference solution...\n");
        }
        h_reference.resize(localRows);
        spmvCpu(h_val.data(), h_cols.data(), h_rowDelimiters.data(),
                h_vec.data(), localRows, h_reference.data());
    }

    // Perform SpMV computation
    if (rank == 0) {
        printf("Computing SpMV...\n");
    }
    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    for (index_t iter = 0; iter < iterations; ++iter) {
        spmvCpu(h_val.data(), h_cols.data(), h_rowDelimiters.data(),
                h_vec.data(), localRows, h_out.data());
    }

    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();
    long localDuration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    long maxDuration = 0;
    MPI_Reduce(&localDuration, &maxDuration, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    auto duration = std::chrono::milliseconds(maxDuration);

    if (rank == 0) {
        printf("Computation time: %ld ms\n", duration.count());
    }

    // Prepare gather metadata
    std::vector<int> rowCounts(numProcs);
    std::vector<int> rowDispls(numProcs);
    for (int p = 0; p < numProcs; ++p) {
        const index_t pRows = (static_cast<index_t>(p) < extraRows)
                                  ? (baseRows + 1)
                                  : baseRows;
        const index_t pStart = (static_cast<index_t>(p) < extraRows)
                                   ? static_cast<index_t>(p) * (baseRows + 1)
                                   : extraRows * (baseRows + 1) +
                                         static_cast<index_t>(p - static_cast<int>(extraRows)) * baseRows;
        rowCounts[p] = static_cast<int>(pRows);
        rowDispls[p] = static_cast<int>(pStart);
    }

    std::vector<double> h_fullOut;
    std::vector<double> h_fullReference;
    if (rank == 0) {
        h_fullOut.resize(numRows);
    }
    MPI_Gatherv(h_out.data(), static_cast<int>(localRows), MPI_DOUBLE,
                (rank == 0) ? h_fullOut.data() : nullptr,
                rowCounts.data(), rowDispls.data(), MPI_DOUBLE,
                0, MPI_COMM_WORLD);

    if (validate) {
        if (rank == 0) {
            h_fullReference.resize(numRows);
        }
        MPI_Gatherv(h_reference.data(), static_cast<int>(localRows), MPI_DOUBLE,
                    (rank == 0) ? h_fullReference.data() : nullptr,
                    rowCounts.data(), rowDispls.data(), MPI_DOUBLE,
                    0, MPI_COMM_WORLD);
    }

    // Calculate performance metrics
    if (rank == 0) {
        const double gflops = (2.0 * nItems * iterations) / (duration.count() / 1000.0) / 1e9;
        const double avgTime = duration.count() / static_cast<double>(iterations);

        printf("Average time per iteration: %.3f ms\n", avgTime);
        printf("Performance: %.3f GFLOPS\n", gflops);

        // Print results for external validation
        if (printResults) {
            print_results(h_fullOut, "OutputVector");
        }
    }

    // Validation
    int valid = 1;
    if (validate) {
        if (rank == 0) {
            printf("Validating result...\n");
            valid = verifyResults(h_fullReference.data(), h_fullOut.data(), numRows) ? 1 : 0;
            if (valid) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
            }
        }
        MPI_Bcast(&valid, 1, MPI_INT, 0, MPI_COMM_WORLD);
    }

    MPI_Finalize();
    return valid ? 0 : 1;
}
