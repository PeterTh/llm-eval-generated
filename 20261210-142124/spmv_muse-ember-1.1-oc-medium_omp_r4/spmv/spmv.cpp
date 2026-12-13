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
// Number of OpenMP threads worth using for a given amount of work.
// At least ~8192 nonzeros per thread keeps thread-team/barrier overhead
// amortized (and never exceeds the row count or the available team size),
// while still using the full team the runtime/harness provides on any
// problem large enough to benefit.
inline int desiredNumThreads(const index_t nnz, const index_t dim) {
    int n = omp_get_max_threads();
    const index_t byWork = nnz / 8192;
    if (byWork >= 1 && byWork < static_cast<index_t>(n)) {
        n = static_cast<int>(byWork);
    }
    if (dim >= 1 && dim < static_cast<index_t>(n)) {
        n = static_cast<int>(dim);
    }
    return n < 1 ? 1 : n;
}

// Sequential kernel over rows [rowBegin, rowEnd). The per-row summation
// order is identical to the original code, so results are bit-identical.
inline void spmvRows(const double* __restrict__ val, const index_t* __restrict__ cols,
                     const index_t* __restrict__ rowDelimiters,
                     const double* __restrict__ vec, double* __restrict__ out,
                     const index_t rowBegin, const index_t rowEnd) {
    for (index_t i = rowBegin; i < rowEnd; ++i) {
        const index_t jBegin = rowDelimiters[i];
        const index_t jEnd = rowDelimiters[i + 1];
        double t = 0.0;
        for (index_t j = jBegin; j < jEnd; ++j) {
            t += val[j] * vec[cols[j]];
        }
        out[i] = t;
    }
}

void spmvCpu(const double* val, const index_t* cols, const index_t* rowDelimiters,
             const double* vec, const index_t dim, double* out) {
    const int numThreads = desiredNumThreads(rowDelimiters[dim], dim);
#pragma omp parallel for schedule(static) num_threads(numThreads)
    for (index_t i = 0; i < dim; ++i) {
        const index_t jBegin = rowDelimiters[i];
        const index_t jEnd = rowDelimiters[i + 1];
        double t = 0.0;
        for (index_t j = jBegin; j < jEnd; ++j) {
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
    // Pin threads to cores (unless the environment already chose a policy)
    // so the team does not migrate between sockets/cores between iterations.
    setenv("OMP_PLACES", "cores", 0);
    // "spread" puts threads on distinct cores before SMT siblings, which
    // scales far better than "close" on SMT/NUMA machines.
    setenv("OMP_PROC_BIND", "spread", 0);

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
    // Warm up the OpenMP team once (untimed) so thread creation/spin-up is
    // not charged to the first timed iteration.
    spmvCpu(h_val.data(), h_cols.data(), h_rowDelimiters.data(),
            h_vec.data(), numRows, h_out.data());

    printf("Computing SpMV...\n");
    auto start = std::chrono::high_resolution_clock::now();

    // One persistent parallel team for all iterations: entering/leaving the
    // parallel region once avoids repeated team-creation cost.  Each thread
    // owns a contiguous, work-balanced row range (equal nonzero counts,
    // found by binary search in the row delimiters).  Contiguous ranges
    // stream disjoint parts of val/cols, avoid false sharing on out, and
    // need no barrier between iterations (rows are independent, inputs are
    // read-only, and each thread rewrites only its own rows).
    const int numThreads = desiredNumThreads(nItems, numRows);
    const double* __restrict__ val = h_val.data();
    const index_t* __restrict__ cols = h_cols.data();
    const index_t* __restrict__ rowDelimiters = h_rowDelimiters.data();
    const double* __restrict__ vec = h_vec.data();
    double* __restrict__ out = h_out.data();
#pragma omp parallel num_threads(numThreads)
    {
        const int tid = omp_get_thread_num();
        const int nthr = omp_get_num_threads();
        // Row range whose nonzero count is nearest tid/nthr of the total.
        auto rowForTarget = [&](const std::uint64_t target) -> index_t {
            if (target == 0) return 0;
            if (target >= nItems) return numRows;
            const index_t* it = std::lower_bound(
                rowDelimiters, rowDelimiters + numRows, static_cast<index_t>(target));
            return static_cast<index_t>(it - rowDelimiters);
        };
        const index_t rowBegin =
            rowForTarget(static_cast<std::uint64_t>(nItems) * tid / nthr);
        const index_t rowEnd =
            (tid + 1 == nthr)
                ? numRows
                : rowForTarget(static_cast<std::uint64_t>(nItems) * (tid + 1) / nthr);

        for (index_t iter = 0; iter < iterations; ++iter) {
            spmvRows(val, cols, rowDelimiters, vec, out, rowBegin, rowEnd);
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
