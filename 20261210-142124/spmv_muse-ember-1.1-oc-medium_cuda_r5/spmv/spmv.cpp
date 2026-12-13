#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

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
            const uint64_t numEntriesLeft =
                static_cast<uint64_t>(dim) * dim - (static_cast<uint64_t>(i) * dim + j);
            const uint64_t needToAssign = static_cast<uint64_t>(n - nnzAssigned);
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

// ****************************************************************************
// CUDA SpMV kernels
//
// CSR SpMV is memory-bandwidth bound: each nonzero streams an 8-byte value
// and a 4-byte column index (12 B for 2 FLOPs).  The strategy therefore is
// to keep loads fully coalesced, issue several independent loads per thread
// (memory-level parallelism hides latency), route read-only data through
// the read-only cache (__ldg), and reduce with warp shuffles / shared
// memory instead of atomics.
//
// Row length varies with the problem size, so the number of threads per
// row (TPR) is chosen adaptively:
//   * average row length < 24: one thread per row (avoids idle lanes and
//     reduction overhead for very short rows),
//   * otherwise: TPR in {32, 64, 128, 256}, grown (while rows are long
//     enough to keep the extra threads busy) until dim*TPR reaches
//     ~128K threads, enough to saturate the GPU even for small matrices
//     with long rows.  For large dim, TPR=32 (one warp per row) is used.
// All data transfers happen once before the timed loop; the timed loop
// only launches kernels on resident device data.
// ****************************************************************************

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err_ = (call);                                              \
        if (err_ != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__,    \
                    __LINE__, cudaGetErrorString(err_));                        \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

__device__ __forceinline__ double warpReduceSum(double v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

// One thread per row: best for very short average rows.
__global__ void spmvThreadPerRow(const double* __restrict__ val,
                                 const index_t* __restrict__ cols,
                                 const index_t* __restrict__ rowDelimiters,
                                 const double* __restrict__ vec,
                                 const index_t dim,
                                 double* __restrict__ out) {
    const index_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= dim) return;
    const index_t start = __ldg(rowDelimiters + row);
    const index_t end = __ldg(rowDelimiters + row + 1);
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    index_t j = start;
    if (end - start >= 4) {
        const index_t mainEnd = start + ((end - start) & ~index_t(3));
        for (; j < mainEnd; j += 4) {
            s0 += __ldg(val + j)     * __ldg(vec + __ldg(cols + j));
            s1 += __ldg(val + j + 1) * __ldg(vec + __ldg(cols + j + 1));
            s2 += __ldg(val + j + 2) * __ldg(vec + __ldg(cols + j + 2));
            s3 += __ldg(val + j + 3) * __ldg(vec + __ldg(cols + j + 3));
        }
    }
    for (; j < end; ++j) {
        s0 += __ldg(val + j) * __ldg(vec + __ldg(cols + j));
    }
    out[row] = (s0 + s2) + (s1 + s3);
}

// TPR threads per row (TPR is a multiple of 32, up to the 256-thread block).
// Consecutive threads read consecutive nonzeros (coalesced), four
// independent accumulators provide memory-level parallelism, and the
// per-row sum is formed by warp shuffles plus, for TPR > 32, a second
// reduction across the warps cooperating on a row via shared memory.
template <int TPR>
__global__ void __launch_bounds__(256) spmvThreadsPerRow(
        const double* __restrict__ val,
        const index_t* __restrict__ cols,
        const index_t* __restrict__ rowDelimiters,
        const double* __restrict__ vec,
        const index_t dim,
        double* __restrict__ out) {
    constexpr int WARPS_PER_ROW = TPR / 32;
    constexpr int ROWS_PER_BLOCK = 256 / TPR;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warpInBlock = tid >> 5;
    const int rowInBlock = warpInBlock / WARPS_PER_ROW;
    const int warpInRow = warpInBlock % WARPS_PER_ROW;
    const int tidInRow = warpInRow * 32 + lane;

    const index_t row = blockIdx.x * ROWS_PER_BLOCK + rowInBlock;
    const bool valid = row < dim;
    // Invalid rows (last block) still participate in barriers/reductions
    // with an empty range; their result is simply not stored.
    const index_t start = valid ? __ldg(rowDelimiters + row) : 0;
    const index_t end = valid ? __ldg(rowDelimiters + row + 1) : 0;

    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    index_t j = start + tidInRow;
    if (end - start > 3 * TPR) {
        const index_t step = 4 * TPR;
        for (; j + 3 * TPR < end; j += step) {
            s0 += __ldg(val + j)             * __ldg(vec + __ldg(cols + j));
            s1 += __ldg(val + j + TPR)       * __ldg(vec + __ldg(cols + j + TPR));
            s2 += __ldg(val + j + 2 * TPR)   * __ldg(vec + __ldg(cols + j + 2 * TPR));
            s3 += __ldg(val + j + 3 * TPR)   * __ldg(vec + __ldg(cols + j + 3 * TPR));
        }
    }
    for (; j < end; j += TPR) {
        s0 += __ldg(val + j) * __ldg(vec + __ldg(cols + j));
    }

    double sum = warpReduceSum((s0 + s2) + (s1 + s3));
    if (WARPS_PER_ROW == 1) {
        if (valid && lane == 0) out[row] = sum;
        return;
    }
    __shared__ double warpSums[ROWS_PER_BLOCK][WARPS_PER_ROW];
    if (lane == 0) warpSums[rowInBlock][warpInRow] = sum;
    __syncthreads();
    if (warpInRow == 0) {
        const double v = (lane < WARPS_PER_ROW) ? warpSums[rowInBlock][lane] : 0.0;
        const double total = warpReduceSum(v);
        if (valid && lane == 0) out[row] = total;
    }
}

void launchSpmvKernel(const double* d_val, const index_t* d_cols,
                      const index_t* d_rowDelimiters, const double* d_vec,
                      const index_t dim, const index_t nnz, double* d_out) {
    const double avg = (dim > 0) ? static_cast<double>(nnz) / dim : 0.0;
    if (avg < 24.0) {
        const unsigned blocks = static_cast<unsigned>((dim + 255) / 256);
        if (blocks > 0) {
            spmvThreadPerRow<<<blocks, 256>>>(d_val, d_cols, d_rowDelimiters,
                                              d_vec, dim, d_out);
        }
        return;
    }
    // Grow threads-per-row until the launch exposes ~128K threads or the
    // rows are too short to keep more threads busy.
    int tpr = 32;
    while (tpr < 256 && static_cast<double>(dim) * tpr < 131072.0 &&
           avg >= 2.0 * tpr) {
        tpr *= 2;
    }
    switch (tpr) {
        case 256: {
            const unsigned blocks = dim;
            if (blocks > 0)
                spmvThreadsPerRow<256><<<blocks, 256>>>(d_val, d_cols, d_rowDelimiters, d_vec, dim, d_out);
            break;
        }
        case 128: {
            const unsigned blocks = static_cast<unsigned>((dim + 1) / 2);
            if (blocks > 0)
                spmvThreadsPerRow<128><<<blocks, 256>>>(d_val, d_cols, d_rowDelimiters, d_vec, dim, d_out);
            break;
        }
        case 64: {
            const unsigned blocks = static_cast<unsigned>((dim + 3) / 4);
            if (blocks > 0)
                spmvThreadsPerRow<64><<<blocks, 256>>>(d_val, d_cols, d_rowDelimiters, d_vec, dim, d_out);
            break;
        }
        default: {
            const unsigned blocks = static_cast<unsigned>((dim + 7) / 8);
            if (blocks > 0)
                spmvThreadsPerRow<32><<<blocks, 256>>>(d_val, d_cols, d_rowDelimiters, d_vec, dim, d_out);
            break;
        }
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
    const index_t nItems =
        static_cast<index_t>((static_cast<uint64_t>(numRows) * numRows) / sparsity);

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

    // Move data to the GPU once; all timed iterations run on-device.
    double* d_val = nullptr;
    double* d_vec = nullptr;
    double* d_out = nullptr;
    index_t* d_cols = nullptr;
    index_t* d_rowDelimiters = nullptr;
    {
        const size_t nnzAlloc = nItems > 0 ? nItems : 1;
        const size_t dimAlloc = numRows > 0 ? numRows : 1;
        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaMalloc(&d_val, nnzAlloc * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_cols, nnzAlloc * sizeof(index_t)));
        CUDA_CHECK(cudaMalloc(&d_rowDelimiters, (numRows + 1) * sizeof(index_t)));
        CUDA_CHECK(cudaMalloc(&d_vec, dimAlloc * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_out, dimAlloc * sizeof(double)));
        if (nItems > 0) {
            CUDA_CHECK(cudaMemcpy(d_val, h_val.data(), nItems * sizeof(double), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_cols, h_cols.data(), nItems * sizeof(index_t), cudaMemcpyHostToDevice));
        }
        CUDA_CHECK(cudaMemcpy(d_rowDelimiters, h_rowDelimiters.data(),
                              (numRows + 1) * sizeof(index_t), cudaMemcpyHostToDevice));
        if (numRows > 0) {
            CUDA_CHECK(cudaMemcpy(d_vec, h_vec.data(), numRows * sizeof(double), cudaMemcpyHostToDevice));
        }
    }

    // Perform SpMV computation on the GPU.  One untimed warmup launch
    // forces lazy module loading / first-use initialization off the clock.
    printf("Computing SpMV...\n");
    if (iterations > 0) {
        launchSpmvKernel(d_val, d_cols, d_rowDelimiters, d_vec, numRows, nItems, d_out);
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    auto start = std::chrono::high_resolution_clock::now();

    for (index_t iter = 0; iter < iterations; ++iter) {
        launchSpmvKernel(d_val, d_cols, d_rowDelimiters, d_vec, numRows, nItems, d_out);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    auto end = std::chrono::high_resolution_clock::now();
    const double durationMs =
        std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / 1000.0;

    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, numRows * sizeof(double), cudaMemcpyDeviceToHost));
    cudaFree(d_val);
    cudaFree(d_cols);
    cudaFree(d_rowDelimiters);
    cudaFree(d_vec);
    cudaFree(d_out);

    printf("Computation time: %.3f ms\n", durationMs);

    // Calculate performance metrics
    const double gflops = (2.0 * nItems * iterations) / (durationMs / 1000.0) / 1e9;
    const double avgTime = iterations > 0 ? durationMs / static_cast<double>(iterations) : 0.0;
    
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
