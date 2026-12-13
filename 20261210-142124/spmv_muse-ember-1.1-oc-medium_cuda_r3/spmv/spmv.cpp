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
//   Retained only to compute the reference solution for validation.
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
// ****************************************************************************
bool verifyResults(const double* reference, const double* result, const index_t size) {
    for (index_t i = 0; i < size; ++i) {
        const double ref = reference[i];
        const double res = result[i];
        if (std::abs(ref) < 1e-10) {
            if (std::abs(res) > MAX_RELATIVE_ERROR) {
                printf("Validation failed at index %u: reference %.10e, got %.10e\n", i, ref, res);
                return false;
            }
        } else {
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

// ==========================================================================
// CUDA SpMV kernels (CSR)
//
// Three complementary mappings are provided and selected once (before the
// timed loop) from the average row length, so every benchmark size gets a
// mapping suited to it:
//   * thread-per-row : short rows; exact per-row summation order.
//   * warp-per-row   : medium rows; fully coalesced streaming loads
//                      (vectorised double2/int2 in the main loop) plus a
//                      warp-shuffle reduction.
//   * block-per-row  : long rows / few rows; 256 threads cooperate on a
//                      row with a shared-memory reduction, giving enough
//                      warps to saturate the device.
// Data (matrix, vector) is transferred to the device once, before timing;
// only kernels run inside the timed loop and the result is copied back
// once afterwards, mirroring the original CPU benchmark structure.
// ==========================================================================

#define CUDA_CHECK(expr)                                                            \
    do {                                                                            \
        cudaError_t err_ = (expr);                                                  \
        if (err_ != cudaSuccess) {                                                  \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #expr, __FILE__,   \
                         __LINE__, cudaGetErrorString(err_));                       \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

__device__ __forceinline__ double warpReduceSum(double v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

// Thread-per-row: best for very short rows (avg nnz/row < ~4).
__global__ void __launch_bounds__(256)
spmv_thread_per_row(const double* __restrict__ val, const index_t* __restrict__ cols,
                    const index_t* __restrict__ rowDelimiters,
                    const double* __restrict__ vec, const index_t dim,
                    double* __restrict__ out) {
    const index_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= dim) return;
    double t = 0.0;
    for (index_t j = rowDelimiters[row]; j < rowDelimiters[row + 1]; ++j) {
        t += __ldg(val + j) * __ldg(vec + __ldg(cols + j));
    }
    out[row] = t;
}

// Warp-per-row: 4 warps (128 threads) per block, one row per warp.
// Main loop processes 64 consecutive non-zeros per warp iteration with
// double2/int2 loads (halves the number of load instructions); a scalar
// prologue aligns to an even index and a coalesced scalar tail handles
// the remainder.
__global__ void __launch_bounds__(128)
spmv_warp_per_row(const double* __restrict__ val, const index_t* __restrict__ cols,
                  const index_t* __restrict__ rowDelimiters,
                  const double* __restrict__ vec, const index_t dim,
                  double* __restrict__ out) {
    const int lane = threadIdx.x & 31;
    const index_t row = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (row >= dim) return;

    const index_t rowEnd = rowDelimiters[row + 1];
    index_t j = rowDelimiters[row];
    double t = 0.0;

    if ((j & 1u) && j < rowEnd) {
        if (lane == 0) {
            t += __ldg(val + j) * __ldg(vec + __ldg(cols + j));
        }
        ++j;
    }
    const double2* __restrict__ val2 = reinterpret_cast<const double2*>(val);
    const int2* __restrict__ cols2 = reinterpret_cast<const int2*>(cols);
    for (; j + 64 <= rowEnd; j += 64) {
        const index_t k = (j >> 1) + lane;
        const double2 v = __ldg(val2 + k);
        const int2 c = __ldg(cols2 + k);
        t += v.x * __ldg(vec + static_cast<index_t>(c.x));
        t += v.y * __ldg(vec + static_cast<index_t>(c.y));
    }
    for (; j < rowEnd; j += 32) {
        const index_t idx = j + lane;
        if (idx < rowEnd) {
            t += __ldg(val + idx) * __ldg(vec + __ldg(cols + idx));
        }
    }
    t = warpReduceSum(t);
    if (lane == 0) out[row] = t;
}

// Block-per-row: 256 threads cooperate on one row. Best for long rows
// (and when there are too few rows to saturate the GPU warp-per-row).
__global__ void __launch_bounds__(256)
spmv_block_per_row(const double* __restrict__ val, const index_t* __restrict__ cols,
                   const index_t* __restrict__ rowDelimiters,
                   const double* __restrict__ vec, const index_t dim,
                   double* __restrict__ out) {
    __shared__ double warpSums[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warpId = tid >> 5;
    const index_t row = blockIdx.x;
    if (row >= dim) return;

    const index_t rowEnd = rowDelimiters[row + 1];
    index_t j = rowDelimiters[row];
    double t = 0.0;

    if ((j & 1u) && j < rowEnd) {
        if (tid == 0) {
            t += __ldg(val + j) * __ldg(vec + __ldg(cols + j));
        }
        ++j;
    }
    const double2* __restrict__ val2 = reinterpret_cast<const double2*>(val);
    const int2* __restrict__ cols2 = reinterpret_cast<const int2*>(cols);
    for (; j + 512 <= rowEnd; j += 512) {
        const index_t k = (j >> 1) + tid;
        const double2 v = __ldg(val2 + k);
        const int2 c = __ldg(cols2 + k);
        t += v.x * __ldg(vec + static_cast<index_t>(c.x));
        t += v.y * __ldg(vec + static_cast<index_t>(c.y));
    }
    for (index_t idx = j + tid; idx < rowEnd; idx += 256) {
        t += __ldg(val + idx) * __ldg(vec + __ldg(cols + idx));
    }

    t = warpReduceSum(t);
    if (lane == 0) warpSums[warpId] = t;
    __syncthreads();
    if (warpId == 0) {
        double v = (lane < 8) ? warpSums[lane] : 0.0;
        v = warpReduceSum(v);
        if (lane == 0) out[row] = v;
    }
}

enum class KernelKind { kThreadPerRow, kWarpPerRow, kBlockPerRow };

inline KernelKind selectKernel(const index_t dim, const index_t nnz) {
    if (dim == 0 || nnz == 0) return KernelKind::kThreadPerRow;
    const double avg = static_cast<double>(nnz) / static_cast<double>(dim);
    // Tuned on RTX 3090 (and a sound rule generally): long rows benefit
    // from a full block per row; medium rows from warp-per-row; extremely
    // short rows (under ~4 non-zeros/row) from thread-per-row.
    if (avg >= 768.0) return KernelKind::kBlockPerRow;
    if (avg >= 4.0) return KernelKind::kWarpPerRow;
    return KernelKind::kThreadPerRow;
}

inline void launchKernel(KernelKind kind, const double* val, const index_t* cols,
                         const index_t* rowDelimiters, const double* vec,
                         const index_t dim, double* out) {
    switch (kind) {
        case KernelKind::kThreadPerRow: {
            const unsigned blocks = (dim + 255) / 256;
            spmv_thread_per_row<<<blocks, 256>>>(val, cols, rowDelimiters, vec, dim, out);
            break;
        }
        case KernelKind::kWarpPerRow: {
            const unsigned blocks = (dim + 3) / 4;
            spmv_warp_per_row<<<blocks, 128>>>(val, cols, rowDelimiters, vec, dim, out);
            break;
        }
        case KernelKind::kBlockPerRow: {
            spmv_block_per_row<<<dim, 256>>>(val, cols, rowDelimiters, vec, dim, out);
            break;
        }
    }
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

    // Calculate number of non-zero elements (64-bit intermediate for safety)
    const index_t nItems = static_cast<index_t>(
        (static_cast<uint64_t>(numRows) * static_cast<uint64_t>(numRows)) / sparsity);

    printf("Sparse Matrix-Vector Multiplication (SpMV) Benchmark\n");
    printf("Matrix size: %u x %u\n", numRows, numRows);
    printf("Sparsity: 1 out of %u entries is non-zero\n", sparsity);
    printf("Non-zero elements: %u (%.2f%% sparse)\n",
           nItems,
           numRows ? 100.0 * (1.0 - static_cast<double>(nItems) /
                                        (static_cast<double>(numRows) * numRows))
                   : 0.0);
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
    if (numRows > 0) {
        initRandomMatrix(h_cols.data(), h_rowDelimiters.data(), nItems, numRows);
    } else {
        h_rowDelimiters[0] = 0;
    }

    // For validation, compute reference solution
    std::vector<double> h_reference;
    if (validate) {
        printf("Computing reference solution...\n");
        h_reference.resize(numRows);
        spmvCpu(h_val.data(), h_cols.data(), h_rowDelimiters.data(),
                h_vec.data(), numRows, h_reference.data());
    }

    // ----- CUDA setup (once, before timing) -----
    int device = 0;
    CUDA_CHECK(cudaSetDevice(device));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    printf("GPU: %s (SM %d.%d)\n", prop.name, prop.major, prop.minor);

    double* d_val = nullptr;
    index_t* d_cols = nullptr;
    index_t* d_rowDelimiters = nullptr;
    double* d_vec = nullptr;
    double* d_out = nullptr;

    const size_t valBytes = std::max<size_t>(nItems, 1) * sizeof(double);
    const size_t colBytes = std::max<size_t>(nItems, 1) * sizeof(index_t);
    const size_t rowBytes = static_cast<size_t>(numRows + 1) * sizeof(index_t);
    const size_t vecBytes = std::max<size_t>(numRows, 1) * sizeof(double);
    const size_t outBytes = std::max<size_t>(numRows, 1) * sizeof(double);

    CUDA_CHECK(cudaMalloc(&d_val, valBytes));
    CUDA_CHECK(cudaMalloc(&d_cols, colBytes));
    CUDA_CHECK(cudaMalloc(&d_rowDelimiters, rowBytes));
    CUDA_CHECK(cudaMalloc(&d_vec, vecBytes));
    CUDA_CHECK(cudaMalloc(&d_out, outBytes));

    if (nItems > 0) {
        CUDA_CHECK(cudaMemcpy(d_val, h_val.data(), nItems * sizeof(double),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cols, h_cols.data(), nItems * sizeof(index_t),
                              cudaMemcpyHostToDevice));
    }
    if (numRows > 0) {
        CUDA_CHECK(cudaMemcpy(d_rowDelimiters, h_rowDelimiters.data(), rowBytes,
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vec, h_vec.data(), numRows * sizeof(double),
                              cudaMemcpyHostToDevice));
    }

    const KernelKind kind = selectKernel(numRows, nItems);
    if (numRows > 0 && iterations > 0) {
        // Warm-up (untimed): initialises the CUDA context / kernel images.
        launchKernel(kind, d_val, d_cols, d_rowDelimiters, d_vec, numRows, d_out);
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    // Perform SpMV computation on the GPU
    printf("Computing SpMV...\n");
    auto start = std::chrono::high_resolution_clock::now();

    for (index_t iter = 0; iter < iterations; ++iter) {
        if (numRows > 0) {
            launchKernel(kind, d_val, d_cols, d_rowDelimiters, d_vec, numRows, d_out);
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    auto end = std::chrono::high_resolution_clock::now();
    const double durationMs =
        std::chrono::duration<double, std::milli>(end - start).count();

    if (numRows > 0) {
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, numRows * sizeof(double),
                              cudaMemcpyDeviceToHost));
    }
    CUDA_CHECK(cudaFree(d_val));
    CUDA_CHECK(cudaFree(d_cols));
    CUDA_CHECK(cudaFree(d_rowDelimiters));
    CUDA_CHECK(cudaFree(d_vec));
    CUDA_CHECK(cudaFree(d_out));

    printf("Computation time: %.3f ms\n", durationMs);

    // Calculate performance metrics
    const double gflops = (durationMs > 0.0)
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
