#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <omp.h>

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
// Compute a contiguous row range [rowBegin, rowEnd) with an nnz-balanced
// partition. Each row is computed by exactly one thread, in the original
// element order, so results are bitwise identical to the serial kernel.
inline void spmvRowRange(const double* __restrict__ val,
                         const index_t* __restrict__ cols,
                         const index_t* __restrict__ rowDelimiters,
                         const double* __restrict__ vec,
                         double* __restrict__ out,
                         const index_t rowBegin, const index_t rowEnd) {
    for (index_t i = rowBegin; i < rowEnd; ++i) {
        double t = 0.0;
        const index_t jBegin = rowDelimiters[i];
        const index_t jEnd = rowDelimiters[i + 1];
        for (index_t j = jBegin; j < jEnd; ++j) {
            t += val[j] * vec[cols[j]];
        }
        out[i] = t;
    }
}

// Partition rows into numThreads contiguous ranges containing roughly equal
// numbers of non-zero elements (found by binary search on rowDelimiters).
// Contiguous ranges preserve streaming locality for val/cols and avoid
// false sharing on out except at range boundaries.
inline std::vector<index_t> computeBalancedBounds(const index_t* rowDelimiters,
                                                  const index_t dim,
                                                  const int numThreads) {
    std::vector<index_t> bounds(static_cast<size_t>(numThreads) + 1, 0);
    bounds[0] = 0;
    bounds[static_cast<size_t>(numThreads)] = dim;
    if (numThreads <= 1 || dim == 0) {
        return bounds;
    }
    const uint64_t totalNnz = static_cast<uint64_t>(rowDelimiters[dim]);
    for (int t = 1; t < numThreads; ++t) {
        const uint64_t threshold =
            (totalNnz * static_cast<uint64_t>(t)) / static_cast<uint64_t>(numThreads);
        const index_t* it = std::lower_bound(rowDelimiters, rowDelimiters + dim + 1,
                                             static_cast<index_t>(threshold));
        bounds[static_cast<size_t>(t)] = static_cast<index_t>(it - rowDelimiters);
    }
    // Enforce monotonicity (lower_bound thresholds are non-decreasing, but
    // guard against any boundary exceeding dim).
    for (int t = 1; t <= numThreads; ++t) {
        if (bounds[static_cast<size_t>(t)] < bounds[static_cast<size_t>(t - 1)]) {
            bounds[static_cast<size_t>(t)] = bounds[static_cast<size_t>(t - 1)];
        }
        if (bounds[static_cast<size_t>(t)] > dim) {
            bounds[static_cast<size_t>(t)] = dim;
        }
    }
    bounds[static_cast<size_t>(numThreads)] = dim;
    return bounds;
}

// Number of threads to use: the OpenMP-configured team size (honouring
// OMP_NUM_THREADS etc.), capped so no chunk is empty and so each thread
// receives enough work (at least ~32K nnz operations) to amortize the
// cost of waking the team. The parallel regions are always executed;
// this only sizes the team for very small workloads on many-core hosts.
inline int threadCountFor(const index_t dim, const uint64_t totalWork) {
    constexpr uint64_t kMinWorkPerThread = 32768;
    int nt = omp_get_max_threads();
    if (nt < 1) {
        nt = 1;
    }
    const uint64_t byWork = totalWork / kMinWorkPerThread;
    const int workCap =
        byWork < 1 ? 1
        : byWork > 0x7fffffffULL ? 0x7fffffff
                                 : static_cast<int>(byWork);
    if (nt > workCap) {
        nt = workCap;
    }
    if (dim > 0 && nt > static_cast<int>(dim)) {
        nt = static_cast<int>(dim);
    }
    return nt;
}

void spmvCpu(const double* val, const index_t* cols, const index_t* rowDelimiters,
             const double* vec, const index_t dim, double* out) {
    if (dim == 0) {
        return;
    }
    const int numThreads =
        threadCountFor(dim, static_cast<uint64_t>(rowDelimiters[dim]));
    const std::vector<index_t> bounds =
        computeBalancedBounds(rowDelimiters, dim, numThreads);

    // One iteration per nnz-balanced chunk; schedule(static,1) assigns each
    // chunk to a distinct thread. Rows are never split across threads.
#pragma omp parallel for num_threads(numThreads) schedule(static, 1)
    for (int chunk = 0; chunk < numThreads; ++chunk) {
        spmvRowRange(val, cols, rowDelimiters, vec, out,
                     bounds[static_cast<size_t>(chunk)],
                     bounds[static_cast<size_t>(chunk + 1)]);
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
            printUsage(argv[0]);
            return 0;
        } else {
            printf("Unknown option: %s\n", argv[i]);
            printUsage(argv[0]);
            return 1;
        }
    }

    // Calculate number of non-zero elements
    const index_t nItems = (numRows * numRows) / sparsity;

    printf("Sparse Matrix-Vector Multiplication (SpMV) Benchmark\n");
    printf("Matrix size: %u x %u\n", numRows, numRows);
    printf("Sparsity: 1 out of %u entries is non-zero\n", sparsity);
    printf("Non-zero elements: %u (%.2f%% sparse)\n", 
           nItems, 100.0 * (1.0 - static_cast<double>(nItems) / (numRows * numRows)));
    printf("Iterations: %u\n", iterations);
    printf("Max value: %.2f\n", maxVal);
    printf("Validation: %s\n", validate ? "enabled" : "disabled");

    // Allocate and initialize data structures
    std::vector<double> h_val(nItems);                  // Non-zero values
    std::vector<index_t> h_cols(nItems);                // Column indices
    std::vector<index_t> h_rowDelimiters(numRows + 1);  // Row delimiters
    std::vector<double> h_vec(numRows);                 // Dense vector
    std::vector<double> h_out(numRows);                 // Output vector

    printf("Initializing data structures...\n");
    fill(h_vec.data(), numRows, maxVal);
    fill(h_val.data(), nItems, maxVal);
    initRandomMatrix(h_cols.data(), h_rowDelimiters.data(), nItems, numRows);

    // For validation, compute reference solution
    std::vector<double> h_reference;
    if (validate) {
        printf("Computing reference solution...\n");
        h_reference.resize(numRows);
        spmvCpu(h_val.data(), h_cols.data(), h_rowDelimiters.data(), 
                h_vec.data(), numRows, h_reference.data());
    }

    // Perform SpMV computation.
    // A single persistent parallel region covers all iterations: each thread
    // repeatedly computes its own nnz-balanced row range. Iterations are
    // independent (h_out rows are overwritten, never read across iterations
    // and never written by two threads), so no barrier between iterations is
    // needed, eliminating per-iteration fork/join overhead.
    printf("Computing SpMV...\n");
    const uint64_t totalWork =
        iterations > 0 && nItems > 0 &&
                static_cast<uint64_t>(iterations) >
                    UINT64_MAX / static_cast<uint64_t>(nItems)
            ? UINT64_MAX
            : static_cast<uint64_t>(nItems) * static_cast<uint64_t>(iterations);
    const int numThreads = threadCountFor(numRows, totalWork);
    const std::vector<index_t> bounds =
        computeBalancedBounds(h_rowDelimiters.data(), numRows, numThreads);
    auto start = std::chrono::high_resolution_clock::now();

#pragma omp parallel num_threads(numThreads)
    {
        const int tid = omp_get_thread_num();
        const index_t rowBegin = bounds[static_cast<size_t>(tid)];
        const index_t rowEnd = bounds[static_cast<size_t>(tid + 1)];
        for (index_t iter = 0; iter < iterations; ++iter) {
            spmvRowRange(h_val.data(), h_cols.data(), h_rowDelimiters.data(),
                         h_vec.data(), h_out.data(), rowBegin, rowEnd);
        }
    }

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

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

    // Validation
    if (validate) {
        printf("Validating result...\n");
        const bool valid = verifyResults(h_reference.data(), h_out.data(), numRows);

        if (valid) {
            printf("Validation: PASSED\n");
            return 0;
        } else {
            printf("Validation: FAILED\n");
            return 1;
        }
    }

    return 0;
}
