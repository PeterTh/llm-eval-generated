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

#define CUDA_CHECK(expr)                                                          \
    do {                                                                          \
        cudaError_t err_ = (expr);                                                \
        if (err_ != cudaSuccess) {                                                \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #expr, __FILE__, \
                         __LINE__, cudaGetErrorString(err_));                    \
            std::exit(1);                                                         \
        }                                                                         \
    } while (0)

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
//   Retained only as the reference implementation for -v validation;
//   the timed computation is performed unconditionally on the GPU.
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
// CUDA SpMV kernels (CSR)
//
// The matrix produced by initRandomMatrix has statistically uniform row
// lengths (mean = nnz/dim, relative variation ~ 1/sqrt(mean)), so a
// row-parallel decomposition is load balanced.  Three kernels cover the
// rows-per-thread regimes without any per-iteration host work or
// transfers; the best one is selected once from the average row length:
//
//   * thread per row  (avg < 32)   : minimal overhead for very short rows
//   * warp   per row  (32..512)    : lanes stride coalesced over the row,
//                                    warp-shuffle reduction, no shared mem
//   * block  per row  (avg >= 512) : 256 threads cooperate on a long row,
//                                    warp-shuffle + shared-memory reduction
//
// All loads of val/cols/vec go through the read-only path (__ldg): val and
// cols are streamed coalesced by consecutive lanes, and vec gathers are
// served from L1/L2 (vec is small and reused every iteration).
// ****************************************************************************

__device__ __forceinline__ double warpReduceSum(double v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

// One thread per row.
__global__ void spmvThreadPerRow(const double* __restrict__ val,
                                 const index_t* __restrict__ cols,
                                 const index_t* __restrict__ rowDelimiters,
                                 const double* __restrict__ vec,
                                 const index_t dim,
                                 double* __restrict__ out) {
    const index_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= dim) return;
    double t = 0.0;
    for (index_t j = rowDelimiters[row]; j < rowDelimiters[row + 1]; ++j) {
        t += __ldg(val + j) * __ldg(vec + __ldg(cols + j));
    }
    out[row] = t;
}

// One warp per row.  Warp index is uniform across lanes, so every lane
// takes part in the shuffle reduction (full mask is valid).
__global__ void spmvWarpPerRow(const double* __restrict__ val,
                               const index_t* __restrict__ cols,
                               const index_t* __restrict__ rowDelimiters,
                               const double* __restrict__ vec,
                               const index_t dim,
                               double* __restrict__ out) {
    const int lane = threadIdx.x & 31;
    const index_t row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (row >= dim) return;
    index_t j = rowDelimiters[row] + lane;
    const index_t end = rowDelimiters[row + 1];
    double t = 0.0;
    for (; j < end; j += 32) {
        t += __ldg(val + j) * __ldg(vec + __ldg(cols + j));
    }
    t = warpReduceSum(t);
    if (lane == 0) out[row] = t;
}

// One 256-thread block per row.  Warp reductions are staged through
// shared memory by the first warp.
__global__ void spmvBlockPerRow(const double* __restrict__ val,
                                const index_t* __restrict__ cols,
                                const index_t* __restrict__ rowDelimiters,
                                const double* __restrict__ vec,
                                const index_t dim,
                                double* __restrict__ out) {
    __shared__ double warpSums[8];  // 256 threads = 8 warps
    const index_t row = blockIdx.x;
    if (row >= dim) return;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    index_t j = rowDelimiters[row] + threadIdx.x;
    const index_t end = rowDelimiters[row + 1];
    double t = 0.0;
    for (; j < end; j += blockDim.x) {
        t += __ldg(val + j) * __ldg(vec + __ldg(cols + j));
    }
    t = warpReduceSum(t);
    if (lane == 0) warpSums[warp] = t;
    __syncthreads();
    if (warp == 0) {
        double v = (lane < 8) ? warpSums[lane] : 0.0;
        v = warpReduceSum(v);
        if (lane == 0) out[row] = v;
    }
}

enum class SpmvKernel { ThreadPerRow, WarpPerRow, BlockPerRow };

SpmvKernel selectKernel(index_t nnz, index_t dim) {
    const double avg = dim ? static_cast<double>(nnz) / static_cast<double>(dim) : 0.0;
    if (avg < 32.0) return SpmvKernel::ThreadPerRow;
    if (avg < 512.0) return SpmvKernel::WarpPerRow;
    return SpmvKernel::BlockPerRow;
}

void launchSpmv(SpmvKernel kernel, const double* val, const index_t* cols,
                const index_t* rowDelimiters, const double* vec, const index_t dim,
                double* out) {
    if (dim == 0) return;
    switch (kernel) {
        case SpmvKernel::ThreadPerRow: {
            const unsigned blocks = (dim + 255u) / 256u;
            spmvThreadPerRow<<<blocks, 256>>>(val, cols, rowDelimiters, vec, dim, out);
            break;
        }
        case SpmvKernel::WarpPerRow: {
            const unsigned blocks = (dim + 7u) / 8u;  // 8 warps per block
            spmvWarpPerRow<<<blocks, 256>>>(val, cols, rowDelimiters, vec, dim, out);
            break;
        }
        case SpmvKernel::BlockPerRow: {
            spmvBlockPerRow<<<dim, 256>>>(val, cols, rowDelimiters, vec, dim, out);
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

    if (sparsity == 0) sparsity = 1;

    // Calculate number of non-zero elements (64-bit intermediate to avoid
    // overflow for large sizes; identical result for in-range inputs)
    const index_t nItems = static_cast<index_t>(
        (static_cast<uint64_t>(numRows) * static_cast<uint64_t>(numRows)) / sparsity);

    printf("Sparse Matrix-Vector Multiplication (SpMV) Benchmark\n");
    printf("Matrix size: %u x %u\n", numRows, numRows);
    printf("Sparsity: 1 out of %u entries is non-zero\n", sparsity);
    printf("Non-zero elements: %u (%.2f%% sparse)\n",
           nItems, 100.0 * (1.0 - static_cast<double>(nItems) / (static_cast<double>(numRows) * numRows)));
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

    // ---- GPU setup: one-time allocation and transfer (untimed) ----
    CUDA_CHECK(cudaSetDevice(0));
    // Warm the driver/module path before any timing.
    CUDA_CHECK(cudaFree(nullptr));

    double*  d_val = nullptr;
    double*  d_vec = nullptr;
    double*  d_out = nullptr;
    index_t* d_cols = nullptr;
    index_t* d_rowDelimiters = nullptr;
    const size_t nnzAlloc  = nItems ? nItems : 1;
    const size_t dimAlloc  = numRows ? numRows : 1;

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

    const SpmvKernel kernel = selectKernel(nItems, numRows);

    // Warm-up launches (untimed): first launches absorb module load / JIT
    // and bring vec into L2, so the timed region measures steady-state work.
    for (int w = 0; w < 3; ++w) {
        launchSpmv(kernel, d_val, d_cols, d_rowDelimiters, d_vec, numRows, d_out);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    // ---- Timed GPU computation (data already resident on the device) ----
    printf("Computing SpMV...\n");
    cudaEvent_t evStart = nullptr, evStop = nullptr;
    CUDA_CHECK(cudaEventCreate(&evStart));
    CUDA_CHECK(cudaEventCreate(&evStop));
    const auto hostStart = std::chrono::high_resolution_clock::now();

    CUDA_CHECK(cudaEventRecord(evStart));
    for (index_t iter = 0; iter < iterations; ++iter) {
        launchSpmv(kernel, d_val, d_cols, d_rowDelimiters, d_vec, numRows, d_out);
    }
    CUDA_CHECK(cudaEventRecord(evStop));
    CUDA_CHECK(cudaEventSynchronize(evStop));
    const auto hostEnd = std::chrono::high_resolution_clock::now();

    float elapsedMs = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsedMs, evStart, evStop));
    double durationMs = static_cast<double>(elapsedMs);
    if (!(durationMs > 0.0)) {  // fall back to host wall clock (e.g. 0 iterations)
        durationMs = static_cast<double>(
            std::chrono::duration_cast<std::chrono::microseconds>(hostEnd - hostStart).count()) / 1000.0;
    }
    CUDA_CHECK(cudaGetLastError());

    // Bring the final result back (untimed)
    if (numRows > 0) {
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, numRows * sizeof(double), cudaMemcpyDeviceToHost));
    }
    CUDA_CHECK(cudaFree(d_val));
    CUDA_CHECK(cudaFree(d_cols));
    CUDA_CHECK(cudaFree(d_rowDelimiters));
    CUDA_CHECK(cudaFree(d_vec));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaEventDestroy(evStart));
    CUDA_CHECK(cudaEventDestroy(evStop));

    printf("Computation time: %.3f ms\n", durationMs);

    // Calculate performance metrics
    const double gflops = (durationMs > 0.0 && iterations > 0)
        ? (2.0 * nItems * iterations) / (durationMs / 1000.0) / 1e9
        : 0.0;
    const double avgTime = iterations ? durationMs / static_cast<double>(iterations) : 0.0;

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
