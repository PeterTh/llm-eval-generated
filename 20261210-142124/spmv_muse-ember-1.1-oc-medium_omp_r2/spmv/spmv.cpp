#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <utility>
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
// Row range [begin, end) assigned to thread `tid` of `nthreads`, balanced by
// nonzeros (not by row count) so load stays even when rows have very
// different lengths. Boundaries are monotonic and partition [0, dim).
inline std::pair<index_t, index_t> rowRangeForThread(const index_t* rowDelimiters,
                                                     const index_t dim,
                                                     const index_t nnz,
                                                     const int tid,
                                                     const int nthreads) {
    auto boundary = [&](const int t) -> index_t {
        if (t <= 0) return 0;
        if (t >= nthreads) return dim;
        const index_t target =
            static_cast<index_t>((static_cast<uint64_t>(nnz) * static_cast<uint64_t>(t)) /
                                 static_cast<uint64_t>(nthreads));
        // First row whose cumulative count exceeds `target`.
        const index_t* it =
            std::upper_bound(rowDelimiters + 1, rowDelimiters + dim + 1, target);
        return static_cast<index_t>(it - rowDelimiters - 1);
    };
    return {boundary(tid), boundary(tid + 1)};
}

inline int effectiveThreads(const index_t dim) {
    const int maxThreads = omp_get_max_threads();
    if (dim == 0 || maxThreads <= 1) return 1;
    const int dimInt = dim > static_cast<index_t>(maxThreads)
                           ? maxThreads
                           : static_cast<int>(dim);
    return std::min(maxThreads, dimInt);
}

// Rows in [begin, end). Each output element is written by exactly one
// thread and each row's accumulation order is unchanged, so results are
// bitwise identical to the serial kernel for any thread count.
inline void spmvRows(const double* val, const index_t* cols,
                     const index_t* rowDelimiters, const double* vec,
                     const index_t begin, const index_t end, double* out) {
    for (index_t i = begin; i < end; ++i) {
        double t = 0.0;
        for (index_t j = rowDelimiters[i]; j < rowDelimiters[i + 1]; ++j) {
            const auto col = cols[j];
            t += val[j] * vec[col];
        }
        out[i] = t;
    }
}

void spmvCpu(const double* val, const index_t* cols, const index_t* rowDelimiters,
             const double* vec, const index_t dim, double* out) {
    const index_t nnz = rowDelimiters[dim];
    const int teamSize = effectiveThreads(dim);
#pragma omp parallel num_threads(teamSize) proc_bind(spread)
    {
        const int tid = omp_get_thread_num();
        const int nthr = omp_get_num_threads();
        const auto range = rowRangeForThread(rowDelimiters, dim, nnz, tid, nthr);
        spmvRows(val, cols, rowDelimiters, vec, range.first, range.second, out);
    }
}

// Repeated SpMV on the same matrix: one persistent team handles all
// iterations. Each thread always owns the same disjoint rows, so there is
// no fork/join or barrier between iterations and its slice of val/cols
// stays on its NUMA node / in cache.
void spmvCpuRepeated(const double* val, const index_t* cols,
                     const index_t* rowDelimiters, const double* vec,
                     const index_t dim, const index_t iterations, double* out) {
    const index_t nnz = rowDelimiters[dim];
    const int teamSize = effectiveThreads(dim);
#pragma omp parallel num_threads(teamSize) proc_bind(spread)
    {
        const int tid = omp_get_thread_num();
        const int nthr = omp_get_num_threads();
        const auto range = rowRangeForThread(rowDelimiters, dim, nnz, tid, nthr);
        for (index_t iter = 0; iter < iterations; ++iter) {
            spmvRows(val, cols, rowDelimiters, vec, range.first, range.second, out);
        }
    }
}

// Touch one element per page in parallel (contiguous static chunks) so the
// OS places each page on the NUMA node of the thread that will stream it
// during SpMV (first-touch policy). Serial fills below overwrite these
// values, preserving the exact generated data.
template <typename T>
void firstTouchPages(T* data, const index_t n) {
    if (n == 0) return;
    constexpr index_t elemsPerPage = 4096 / sizeof(T);
    const index_t pages = (n + elemsPerPage - 1) / elemsPerPage;
#pragma omp parallel for schedule(static) proc_bind(spread)
    for (index_t p = 0; p < pages; ++p) {
        reinterpret_cast<volatile T*>(data)[p * elemsPerPage] = T(0);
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

    // Allocate and initialize data structures. Plain new[] leaves the
    // elements uninitialized so the parallel first-touch below (rather
    // than serial value-initialization) decides page placement.
    std::unique_ptr<double[]> h_val(new double[nItems]);                  // Non-zero values
    std::unique_ptr<index_t[]> h_cols(new index_t[nItems]);               // Column indices
    std::unique_ptr<index_t[]> h_rowDelimiters(new index_t[numRows + 1]); // Row delimiters
    std::unique_ptr<double[]> h_vec(new double[numRows]);                 // Dense vector
    std::vector<double> h_out(numRows);                                   // Output vector

    printf("Initializing data structures...\n");
    firstTouchPages(h_val.get(), nItems);
    firstTouchPages(h_cols.get(), nItems);
    firstTouchPages(h_vec.get(), numRows);
    firstTouchPages(h_rowDelimiters.get(), numRows + 1);
    // Serial fills keep the original rand() sequence (hence identical data).
    fill(h_vec.get(), numRows, maxVal);
    fill(h_val.get(), nItems, maxVal);
    initRandomMatrix(h_cols.get(), h_rowDelimiters.get(), nItems, numRows);

    // For validation, compute reference solution
    std::unique_ptr<double[]> h_reference;
    if (validate) {
        printf("Computing reference solution...\n");
        h_reference.reset(new double[numRows]);
        spmvCpu(h_val.get(), h_cols.get(), h_rowDelimiters.get(),
                h_vec.get(), numRows, h_reference.get());
    }

    // Perform SpMV computation (single persistent OpenMP team, all iterations)
    printf("Computing SpMV...\n");
    auto start = std::chrono::high_resolution_clock::now();

    spmvCpuRepeated(h_val.get(), h_cols.get(), h_rowDelimiters.get(),
                    h_vec.get(), numRows, iterations, h_out.data());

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
        const bool valid = verifyResults(h_reference.get(), h_out.data(), numRows);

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
