#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <omp.h>
#include <utility>
#include <vector>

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
// Compute a contiguous range of rows for a single thread.
//
// Rows are partitioned by accumulated nonzeros (rowDelimiters are
// nondecreasing), not by row count, so threads receive equal work even
// when row lengths vary.  Adjacent thread ranges are disjoint and cover
// all rows, and each thread streams a contiguous span of val/cols,
// which matches the parallel first-touch layout below.
inline std::pair<index_t, index_t> rowRangeForThread(const index_t* __restrict rowDelimiters,
                                                     const index_t dim, const uint64_t nnz,
                                                     const int tid, const int numThreads) {
    const uint64_t target0 = static_cast<uint64_t>(tid) * nnz / static_cast<uint64_t>(numThreads);
    const uint64_t target1 = static_cast<uint64_t>(tid + 1) * nnz / static_cast<uint64_t>(numThreads);
    const index_t* begin = rowDelimiters;
    const index_t* end = rowDelimiters + dim + 1;
    index_t r0 = dim;
    index_t r1 = dim;
    if (nnz == 0) {
        // No nonzeros to balance by; split rows evenly.
        r0 = static_cast<index_t>(static_cast<uint64_t>(tid) * dim / static_cast<uint64_t>(numThreads));
        r1 = static_cast<index_t>(static_cast<uint64_t>(tid + 1) * dim / static_cast<uint64_t>(numThreads));
        return {r0, r1};
    }
    if (target0 < nnz) {
        r0 = static_cast<index_t>(std::lower_bound(begin, end, static_cast<index_t>(target0)) - begin);
    }
    if (target1 < nnz) {
        r1 = static_cast<index_t>(std::lower_bound(begin, end, static_cast<index_t>(target1)) - begin);
    } else {
        r1 = dim;
    }
    if (r0 > dim) r0 = dim;
    if (r1 > dim) r1 = dim;
    if (r1 < r0) r1 = r0;
    return {r0, r1};
}

// Serial SpMV over a disjoint row range.  The per-row summation order is
// identical to the original code (single accumulator, in-order), so the
// floating-point result for each row is unchanged.
inline void spmvRows(const double* __restrict val, const index_t* __restrict cols,
                     const index_t* __restrict rowDelimiters, const double* __restrict vec,
                     const index_t r0, const index_t r1, double* __restrict out) {
    for (index_t i = r0; i < r1; ++i) {
        const index_t begin = rowDelimiters[i];
        const index_t end = rowDelimiters[i + 1];
        double t = 0.0;
        for (index_t j = begin; j < end; ++j) {
            t += val[j] * vec[cols[j]];
        }
        out[i] = t;
    }
}

// Number of threads worth using for the given amount of work: never
// more than requested / available, never more than one per row, and at
// least ~1024 nonzeros (or rows, for dense vectors) per thread so tiny
// inputs do not drown in parallel overhead.
inline int desiredThreads(const uint64_t workUnits, const uint64_t maxUnits) {
    int threads = omp_get_max_threads();
    if (threads < 1) threads = 1;
    const uint64_t byWork = workUnits / 1024;
    const uint64_t want = byWork > 0 ? byWork : 1;
    if (static_cast<uint64_t>(threads) > want) threads = static_cast<int>(want);
    if (maxUnits > 0 && static_cast<uint64_t>(threads) > maxUnits) {
        threads = static_cast<int>(maxUnits);
    }
    return threads < 1 ? 1 : threads;
}

// Run `iterations` SpMV sweeps inside a single persistent parallel region.
// Threads own fixed, nnz-balanced row ranges and every iteration reads
// only the (read-only) inputs and writes its own disjoint rows of out,
// so no barrier or fork/join is needed between iterations.
void spmvRepeated(const double* val, const index_t* cols, const index_t* rowDelimiters,
                  const double* vec, const index_t dim, double* out, const index_t iterations) {
    if (dim == 0 || iterations == 0) return;
    const uint64_t nnz = rowDelimiters[dim];
    const int threads = desiredThreads(nnz, dim);

#pragma omp parallel num_threads(threads) proc_bind(spread)
    {
        const int tid = omp_get_thread_num();
        const int numThreads = omp_get_num_threads();
        const auto range = rowRangeForThread(rowDelimiters, dim, nnz, tid, numThreads);
        for (index_t iter = 0; iter < iterations; ++iter) {
            spmvRows(val, cols, rowDelimiters, vec, range.first, range.second, out);
        }
    }
}

void spmvCpu(const double* val, const index_t* cols, const index_t* rowDelimiters,
             const double* vec, const index_t dim, double* out) {
    spmvRepeated(val, cols, rowDelimiters, vec, dim, out, 1);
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

// Fault in the pages of val/cols/vec in parallel, one store per cache
// line, so each contiguous chunk is first-touched (and thus placed) by
// the thread that will later stream it.  The arrays are allocated with
// new T[n] (no initialization, no sequential zero-fill) for this to
// work.  Values written here are overwritten by the original
// sequential initialization, preserving the exact data generated.
void parallelFirstTouch(double* __restrict val, index_t* __restrict cols, const index_t nItems,
                        double* __restrict vec, const index_t dim) {
    const uint64_t work = std::max<uint64_t>(nItems, dim);
    const int threads = desiredThreads(work, work);

#pragma omp parallel num_threads(threads) proc_bind(spread)
    {
        const int tid = omp_get_thread_num();
        const int numThreads = omp_get_num_threads();
        const uint64_t b = static_cast<uint64_t>(tid) * nItems / static_cast<uint64_t>(numThreads);
        const uint64_t e = static_cast<uint64_t>(tid + 1) * nItems / static_cast<uint64_t>(numThreads);
        for (uint64_t k = b; k < e; k += 8) val[k] = 0.0;    // one store per 64B line
        for (uint64_t k = b; k < e; k += 16) cols[k] = 0;   // one store per 64B line
        const uint64_t vb = static_cast<uint64_t>(tid) * dim / static_cast<uint64_t>(numThreads);
        const uint64_t ve = static_cast<uint64_t>(tid + 1) * dim / static_cast<uint64_t>(numThreads);
        for (uint64_t k = vb; k < ve; k += 8) vec[k] = 0.0;
    }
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

    // Allocate and initialize data structures.  val/cols/vec use
    // uninitialized allocation so parallelFirstTouch can place their
    // pages on the NUMA node of the thread that will stream them.
    std::unique_ptr<double[]> h_val(new double[nItems]);           // Non-zero values
    std::unique_ptr<index_t[]> h_cols(new index_t[nItems]);        // Column indices
    std::vector<index_t> h_rowDelimiters(numRows + 1);             // Row delimiters
    std::unique_ptr<double[]> h_vec(new double[numRows]);          // Dense vector
    std::vector<double> h_out(numRows);                            // Output vector

    printf("Initializing data structures...\n");
    parallelFirstTouch(h_val.get(), h_cols.get(), nItems, h_vec.get(), numRows);
    fill(h_vec.get(), numRows, maxVal);
    fill(h_val.get(), nItems, maxVal);
    initRandomMatrix(h_cols.get(), h_rowDelimiters.data(), nItems, numRows);

    // For validation, compute reference solution
    std::vector<double> h_reference;
    if (validate) {
        printf("Computing reference solution...\n");
        h_reference.resize(numRows);
        spmvCpu(h_val.get(), h_cols.get(), h_rowDelimiters.data(),
                h_vec.get(), numRows, h_reference.data());
    }

    // Perform SpMV computation (all iterations in one parallel region)
    printf("Computing SpMV...\n");
    auto start = std::chrono::high_resolution_clock::now();

    spmvRepeated(h_val.get(), h_cols.get(), h_rowDelimiters.data(),
                 h_vec.get(), numRows, h_out.data(), iterations);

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
