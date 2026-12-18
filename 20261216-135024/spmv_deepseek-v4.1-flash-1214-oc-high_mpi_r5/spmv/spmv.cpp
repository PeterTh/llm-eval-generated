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
// Function: initRandomMatrix
//
// Purpose:
//   Assigns random positions to a given number of elements in a square
//   matrix. The function encodes these positions in compressed sparse
//   row (CSR) format. Only the rows owned by this rank are stored locally,
//   while the random number stream is advanced identically to the serial
//   version so that every rank produces the exact same global matrix.
//
// Arguments:
//   localCols:          local column index array (local non-zero count)
//   localRowDelimiters: local row delimiters (localRows + 1)
//   rowStart:           first global row owned by this rank
//   rowEnd:             one past last global row owned by this rank
//   n:                  total number of nonzero elements
//   dim:                number of rows/columns in the matrix
//   localBase:          global nonzero index of the first local element
//   localEnd:           global nonzero index one past the last local element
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

void initRandomMatrixLocal(std::vector<index_t>& localCols,
                           std::vector<index_t>& localRowDelimiters,
                           const index_t rowStart, const index_t rowEnd,
                           const index_t n, const index_t dim,
                           index_t& localBase, index_t& localEnd) {
    const index_t localRows = rowEnd - rowStart;
    localCols.clear();
    localCols.reserve(static_cast<size_t>((static_cast<uint64_t>(n) * localRows) / (dim ? dim : 1)) + 16);
    localRowDelimiters.assign(static_cast<size_t>(localRows) + 1, 0);

    if (localRows == 0) {
        // Still advance the RNG so the global stream is identical on all ranks.
        srand(8675309);
        index_t dummy = 0;
        double prob = static_cast<double>(n) / (static_cast<double>(dim) * static_cast<double>(dim));
        bool fillRemaining = false;
        for (index_t i = 0; i < dim; ++i) {
            for (index_t j = 0; j < dim; ++j) {
                index_t numEntriesLeft = (dim * dim) - ((i * dim) + j);
                index_t needToAssign = n - dummy;
                if (numEntriesLeft <= needToAssign) {
                    fillRemaining = true;
                }
                double randVal = static_cast<double>(rand()) / RAND_MAX;
                if ((dummy < n && randVal <= prob) || fillRemaining) {
                    dummy++;
                }
            }
        }
        localRowDelimiters[0] = 0;
        localBase = 0;
        localEnd = 0;
        return;
    }

    index_t nnzAssigned = 0;
    double prob = static_cast<double>(n) / (static_cast<double>(dim) * static_cast<double>(dim));
    srand(8675309);

    bool fillRemaining = false;
    bool baseSet = false;
    bool endSet = false;
    localBase = 0;
    localEnd = 0;

    for (index_t i = 0; i < dim; ++i) {
        const index_t rowStartNnz = nnzAssigned;
        if (i == rowStart) {
            localBase = nnzAssigned;
            baseSet = true;
        }
        if (i == rowEnd) {
            localEnd = nnzAssigned;
            endSet = true;
        }
        const bool inLocal = (i >= rowStart && i < rowEnd);
        if (inLocal) {
            localRowDelimiters[i - rowStart] = rowStartNnz;
        }
        for (index_t j = 0; j < dim; ++j) {
            index_t numEntriesLeft = (dim * dim) - ((i * dim) + j);
            index_t needToAssign = n - nnzAssigned;
            if (numEntriesLeft <= needToAssign) {
                fillRemaining = true;
            }
            double randVal = static_cast<double>(rand()) / RAND_MAX;
            if ((nnzAssigned < n && randVal <= prob) || fillRemaining) {
                if (inLocal) {
                    localCols.push_back(j);
                }
                nnzAssigned++;
            }
        }
    }
    if (!baseSet) {
        localBase = 0;
    }
    if (rowEnd == dim) {
        localEnd = n;
        endSet = true;
    }
    if (!endSet) {
        localEnd = nnzAssigned;
    }

    for (index_t i = 0; i < localRows; ++i) {
        localRowDelimiters[i] -= localBase;
    }
    localRowDelimiters[localRows] = localEnd - localBase;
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
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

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

    // Partition rows across MPI ranks (contiguous, balanced blocks)
    const index_t rowStart = static_cast<index_t>((static_cast<uint64_t>(numRows) * rank) / size);
    const index_t rowEnd = static_cast<index_t>((static_cast<uint64_t>(numRows) * (rank + 1)) / size);
    const index_t localRows = rowEnd - rowStart;

    // Dense input vector (replicated on every rank, as required for row-local SpMV)
    std::vector<double> h_vec(numRows);
    srand(1);
    fill(h_vec.data(), numRows, maxVal);

    // Generate the local slice of the global CSR matrix deterministically
    std::vector<index_t> localCols;
    std::vector<index_t> localRowDelimiters;
    index_t localBase = 0;
    index_t localEnd = 0;
    if (rank == 0) {
        printf("Initializing data structures...\n");
    }
    initRandomMatrixLocal(localCols, localRowDelimiters, rowStart, rowEnd,
                          nItems, numRows, localBase, localEnd);

    // Generate the local slice of the nonzero values using the same RNG stream
    // as the serial version (default seed, after the vector values).
    const index_t localNnz = localEnd - localBase;
    std::vector<double> localVal(localNnz);
    srand(1);
    for (index_t i = 0; i < numRows; ++i) {
        (void)rand();
    }
    for (index_t idx = 0; idx < nItems; ++idx) {
        const double value = maxVal * (rand() / (static_cast<double>(RAND_MAX) + 1.0));
        if (idx >= localBase && idx < localEnd) {
            localVal[idx - localBase] = value;
        }
    }

    std::vector<double> localOut(localRows);

    // For validation, compute reference solution (local rows)
    std::vector<double> localReference;
    if (validate) {
        if (rank == 0) {
            printf("Computing reference solution...\n");
        }
        localReference.resize(localRows);
        spmvCpu(localVal.data(), localCols.data(), localRowDelimiters.data(),
                h_vec.data(), localRows, localReference.data());
    }

    // Perform SpMV computation
    if (rank == 0) {
        printf("Computing SpMV...\n");
    }
    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    for (index_t iter = 0; iter < iterations; ++iter) {
        spmvCpu(localVal.data(), localCols.data(), localRowDelimiters.data(),
                h_vec.data(), localRows, localOut.data());
    }

    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    long durationMs = duration.count();
    MPI_Allreduce(MPI_IN_PLACE, &durationMs, 1, MPI_LONG, MPI_MAX, MPI_COMM_WORLD);
    duration = std::chrono::milliseconds(durationMs);

    // Prepare gather metadata for assembling the global output vector on rank 0
    std::vector<int> counts(size);
    std::vector<int> displs(size);
    for (int r = 0; r < size; ++r) {
        const index_t rs = static_cast<index_t>((static_cast<uint64_t>(numRows) * r) / size);
        const index_t re = static_cast<index_t>((static_cast<uint64_t>(numRows) * (r + 1)) / size);
        counts[r] = static_cast<int>(re - rs);
        displs[r] = static_cast<int>(rs);
    }

    std::vector<double> h_out;
    std::vector<double> h_reference;
    if (printResults || validate) {
        if (rank == 0) {
            h_out.resize(numRows);
        }
        MPI_Gatherv(localOut.data(), static_cast<int>(localRows), MPI_DOUBLE,
                    h_out.data(), counts.data(), displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        if (validate) {
            if (rank == 0) {
                h_reference.resize(numRows);
            }
            MPI_Gatherv(localReference.data(), static_cast<int>(localRows), MPI_DOUBLE,
                        h_reference.data(), counts.data(), displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        }
    }

    if (rank == 0) {
        printf("Computation time: %ld ms\n", duration.count());

        // Calculate performance metrics
        const double gflops = (2.0 * nItems * iterations) / (duration.count() / 1000.0) / 1e9;
        const double avgTime = duration.count() / static_cast<double>(iterations);

        printf("Average time per iteration: %.3f ms\n", avgTime);
        printf("Performance: %.3f GFLOPS\n", gflops);

        // Print results for external validation
        if (printResults) {
            print_results(h_out, "OutputVector");
        }
    }

    // Validation
    int exitCode = 0;
    if (validate) {
        if (rank == 0) {
            printf("Validating result...\n");
            const bool valid = verifyResults(h_reference.data(), h_out.data(), numRows);

            if (valid) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
                exitCode = 1;
            }
        }
        MPI_Bcast(&exitCode, 1, MPI_INT, 0, MPI_COMM_WORLD);
    }

    MPI_Finalize();
    return exitCode;
}
