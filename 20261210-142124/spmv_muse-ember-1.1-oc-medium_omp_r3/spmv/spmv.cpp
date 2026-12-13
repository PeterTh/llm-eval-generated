#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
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
// ****************************************************************************
// Helpers for the OpenMP-parallel SpMV
//
// Rows are independent, but a random matrix has a variable number of
// nonzeros per row, so an equal split of rows would load-imbalance the
// threads.  Instead the row range is chosen so that every thread owns
// (approximately) the same number of nonzeros.  rowDelimiters is monotone,
// so a thread's boundaries are found with two binary searches (O(log dim)).
// Each thread then streams a contiguous range of val/cols and writes a
// contiguous range of out: good locality, and (because a row is never split
// across threads and its inner loop keeps the original summation order)
// results are bit-identical to the serial code.
// ****************************************************************************
inline void rowRangeForThread(const int tid, const int numThreads,
                              const index_t* __restrict__ rowDelimiters,
                              const index_t dim, index_t& startRow, index_t& endRow) {
    if (tid == 0) {
        startRow = 0;
    } else {
        const index_t total = rowDelimiters[dim];
        const index_t target =
            static_cast<index_t>((static_cast<uint64_t>(total) * static_cast<uint64_t>(tid)) /
                                 static_cast<uint64_t>(numThreads));
        const index_t* it = std::lower_bound(rowDelimiters, rowDelimiters + dim + 1, target);
        startRow = static_cast<index_t>(it - rowDelimiters);
        if (startRow > dim) startRow = dim;
    }
    if (tid == numThreads - 1) {
        endRow = dim;
    } else {
        const index_t total = rowDelimiters[dim];
        const index_t target =
            static_cast<index_t>((static_cast<uint64_t>(total) * static_cast<uint64_t>(tid + 1)) /
                                 static_cast<uint64_t>(numThreads));
        const index_t* it = std::lower_bound(rowDelimiters, rowDelimiters + dim + 1, target);
        endRow = static_cast<index_t>(it - rowDelimiters);
        if (endRow > dim) endRow = dim;
    }
    if (endRow < startRow) endRow = startRow;
}

// Compute out[startRow:endRow] with the original serial inner loop.
inline void spmvRowRange(const double* __restrict__ val, const index_t* __restrict__ cols,
                         const index_t* __restrict__ rowDelimiters,
                         const double* __restrict__ vec,
                         const index_t startRow, const index_t endRow,
                         double* __restrict__ out) {
    for (index_t i = startRow; i < endRow; ++i) {
        double t = 0.0;
        const index_t begin = rowDelimiters[i];
        const index_t end = rowDelimiters[i + 1];
        for (index_t j = begin; j < end; ++j) {
            t += val[j] * vec[cols[j]];
        }
        out[i] = t;
    }
}

// Fault in the pages of a freshly (uninitialised) allocated array in
// parallel, one element per page, in equal chunks per thread.  This applies
// the first-touch policy so that pages are placed on the NUMA node of the
// thread that will mostly use them, instead of all pages landing on the
// node of the single thread that later fills the array serially.  The
// touched values are placeholders only; the serial fill/init that follows
// overwrites every element with exactly the original values.
template <typename T>
void parallelFirstTouch(T* ptr, const size_t n) {
    constexpr size_t kElemsPerPage = 4096 / sizeof(T) > 0 ? 4096 / sizeof(T) : 1;
#pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        const int numThreads = omp_get_num_threads();
        const size_t begin = (n * static_cast<size_t>(tid)) / static_cast<size_t>(numThreads);
        const size_t end = (n * static_cast<size_t>(tid + 1)) / static_cast<size_t>(numThreads);
        for (size_t i = begin; i < end; i += kElemsPerPage) {
            ptr[i] = static_cast<T>(0);
        }
    }
}

void spmvCpu(const double* val, const index_t* cols, const index_t* rowDelimiters,
             const double* vec, const index_t dim, double* out) {
#pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        const int numThreads = omp_get_num_threads();
        index_t startRow = 0, endRow = 0;
        rowRangeForThread(tid, numThreads, rowDelimiters, dim, startRow, endRow);
        spmvRowRange(val, cols, rowDelimiters, vec, startRow, endRow, out);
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

    // Allocate and initialize data structures.  The buffers are allocated
    // uninitialised (new T[n] default-initialises primitives, i.e. leaves
    // them untouched) so that parallelFirstTouch() can place their pages on
    // the NUMA node of the thread that will use them; the serial fills below
    // then write exactly the original values.
    std::unique_ptr<double[]> h_val(new double[nItems]);                  // Non-zero values
    std::unique_ptr<index_t[]> h_cols(new index_t[nItems]);               // Column indices
    std::unique_ptr<index_t[]> h_rowDelimiters(new index_t[numRows + 1]); // Row delimiters
    std::unique_ptr<double[]> h_vec(new double[numRows]);                 // Dense vector
    std::unique_ptr<double[]> h_out(new double[numRows]);                 // Output vector

    printf("Initializing data structures...\n");
    parallelFirstTouch(h_val.get(), nItems);
    parallelFirstTouch(h_cols.get(), nItems);
    parallelFirstTouch(h_rowDelimiters.get(), static_cast<size_t>(numRows) + 1);
    parallelFirstTouch(h_vec.get(), numRows);
    parallelFirstTouch(h_out.get(), numRows);
    fill(h_vec.get(), numRows, maxVal);
    fill(h_val.get(), nItems, maxVal);
    initRandomMatrix(h_cols.get(), h_rowDelimiters.get(), nItems, numRows);

    // For validation, compute reference solution
    std::vector<double> h_reference;
    if (validate) {
        printf("Computing reference solution...\n");
        h_reference.resize(numRows);
        spmvCpu(h_val.get(), h_cols.get(), h_rowDelimiters.get(),
                h_vec.get(), numRows, h_reference.data());
    }

    // Perform SpMV computation
    printf("Computing SpMV...\n");
    auto start = std::chrono::high_resolution_clock::now();

    // One persistent parallel region spans all iterations: threads are
    // created once, each keeps the same nnz-balanced row range for every
    // iteration, and no barrier is needed between iterations because the
    // row ranges (and hence the out[] elements each thread writes) are
    // disjoint and the inputs do not change.
#pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        const int numThreads = omp_get_num_threads();
        index_t startRow = 0, endRow = 0;
        rowRangeForThread(tid, numThreads, h_rowDelimiters.get(), numRows, startRow, endRow);
        for (index_t iter = 0; iter < iterations; ++iter) {
            spmvRowRange(h_val.get(), h_cols.get(), h_rowDelimiters.get(), h_vec.get(),
                         startRow, endRow, h_out.get());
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
        const std::vector<double> outCopy(h_out.get(), h_out.get() + numRows);
        print_results(outCopy, "OutputVector");
    }

    // Validation
    if (validate) {
        printf("Validating result...\n");
        const bool valid = verifyResults(h_reference.data(), h_out.get(), numRows);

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
