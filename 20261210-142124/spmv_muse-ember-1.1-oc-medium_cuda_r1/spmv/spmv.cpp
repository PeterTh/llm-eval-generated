#include <algorithm>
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

#define CUDA_CHECK(expr)                                                       \
    do {                                                                       \
        cudaError_t _err = (expr);                                             \
        if (_err != cudaSuccess) {                                             \
            std::fprintf(stderr, "CUDA error at %s:%d: %s (%s)\n", __FILE__,    \
                         __LINE__, #expr, cudaGetErrorString(_err));           \
            std::exit(1);                                                      \
        }                                                                      \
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
//   Computes sparse matrix-vector multiplication using CSR format
//   (retained only to compute the reference solution for validation)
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
// CUDA kernels
//
// CSR-vector mapping: one warp per row (or per row segment for the
// load-balanced variant). Lanes stride contiguously over the row's
// nonzeros, so accesses to val[]/cols[] are coalesced within the warp;
// vec[] gathers go through the read-only cache (__ldg). The per-lane
// partial sums are combined with a butterfly-free shuffle reduction.
// ****************************************************************************

__device__ __forceinline__ double warpReduceSum(double sum) {
    sum += __shfl_down_sync(0xffffffffu, sum, 16);
    sum += __shfl_down_sync(0xffffffffu, sum, 8);
    sum += __shfl_down_sync(0xffffffffu, sum, 4);
    sum += __shfl_down_sync(0xffffffffu, sum, 2);
    sum += __shfl_down_sync(0xffffffffu, sum, 1);
    return sum;
}

__global__ void __launch_bounds__(256) spmvWarpPerRowKernel(
    const double* __restrict__ val,
    const index_t* __restrict__ cols,
    const index_t* __restrict__ rowDelimiters,
    const double* __restrict__ vec,
    const index_t dim,
    double* __restrict__ out)
{
    const index_t warpId = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (warpId >= dim) return;

    const index_t start = __ldg(rowDelimiters + warpId);
    const index_t end = __ldg(rowDelimiters + warpId + 1);

    double sum = 0.0;
    for (index_t j = start + lane; j < end; j += 32) {
        sum += __ldg(val + j) * __ldg(vec + __ldg(cols + j));
    }
    sum = warpReduceSum(sum);
    if (lane == 0) out[warpId] = sum;
}

// Warp per row-segment: splits long rows into fixed-size chunks so that
// problems with few, long rows still present enough warps to saturate the
// GPU and so row-length variance cannot strand a warp on a very long row.
// Rows covered by a single segment are written directly; rows covered by
// several segments are accumulated with atomicAdd (out is zeroed first).
__global__ void __launch_bounds__(256) spmvSegmentedKernel(
    const double* __restrict__ val,
    const index_t* __restrict__ cols,
    const index_t* __restrict__ segRows,
    const index_t* __restrict__ segStarts,
    const index_t* __restrict__ segEnds,
    const index_t nSegs,
    const double* __restrict__ vec,
    double* __restrict__ out)
{
    const index_t segId = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (segId >= nSegs) return;

    const index_t start = segStarts[segId];
    const index_t end = segEnds[segId];

    double sum = 0.0;
    for (index_t j = start + lane; j < end; j += 32) {
        sum += __ldg(val + j) * __ldg(vec + __ldg(cols + j));
    }
    sum = warpReduceSum(sum);
    if (lane == 0) {
        const index_t row = segRows[segId];
        const bool single =
            (segId == 0 || segRows[segId - 1] != row) &&
            (segId + 1 >= nSegs || segRows[segId + 1] != row);
        if (single) {
            out[row] = sum;
        } else {
            atomicAdd(out + row, sum);
        }
    }
}

// Upload host data through a pinned staging buffer (async copy on the
// default stream); the copy itself is synchronous w.r.t. the caller.
template <typename T>
void uploadToDevice(T*& d_ptr, const T* h_ptr, size_t count) {
    if (count == 0) {
        CUDA_CHECK(cudaMalloc(&d_ptr, sizeof(T)));
        return;
    }
    CUDA_CHECK(cudaMalloc(&d_ptr, count * sizeof(T)));
    T* pinned = nullptr;
    CUDA_CHECK(cudaMallocHost(&pinned, count * sizeof(T)));
    std::memcpy(pinned, h_ptr, count * sizeof(T));
    CUDA_CHECK(cudaMemcpyAsync(d_ptr, pinned, count * sizeof(T),
                               cudaMemcpyHostToDevice, 0));
    CUDA_CHECK(cudaFreeHost(pinned));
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
    const index_t nItems = sparsity ? (numRows * numRows) / sparsity : 0;

    printf("Sparse Matrix-Vector Multiplication (SpMV) Benchmark\n");
    printf("Matrix size: %u x %u\n", numRows, numRows);
    printf("Sparsity: 1 out of %u entries is non-zero\n", sparsity);
    printf("Non-zero elements: %u (%.2f%% sparse)\n",
           nItems, numRows ? 100.0 * (1.0 - static_cast<double>(nItems) / (static_cast<double>(numRows) * numRows)) : 100.0);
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

    // ---- CUDA setup: unconditional GPU execution ----
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaFree(0));  // initialize runtime / context

    // Choose kernel strategy. Split rows into segments only when the
    // one-warp-per-row mapping would not expose enough warps to fill the
    // device (few/long rows); otherwise warp-per-row avoids atomics and
    // segment metadata entirely.
    int multiProcessors = 1;
    {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
            multiProcessors = std::max(1, prop.multiProcessorCount);
        }
    }
    const uint64_t targetWarps = static_cast<uint64_t>(multiProcessors) * 64ull;

    index_t maxRowLen = 0;
    for (index_t i = 0; i < numRows; ++i) {
        maxRowLen = std::max(maxRowLen, h_rowDelimiters[i + 1] - h_rowDelimiters[i]);
    }

    // Segment size: aim for ~targetWarps segments, clamped to [32, 128]
    // and rounded up to a multiple of the warp size.
    uint64_t chunk = 128;
    if (nItems > 0 && numRows > 0 && static_cast<uint64_t>(numRows) < targetWarps) {
        const uint64_t byTarget = (static_cast<uint64_t>(nItems) + targetWarps - 1) / targetWarps;
        chunk = std::min<uint64_t>(128, std::max<uint64_t>(32, byTarget));
        chunk = ((chunk + 31) / 32) * 32;
    }
    const bool useSegmented = numRows > 0 && maxRowLen > chunk &&
                              static_cast<uint64_t>(numRows) < targetWarps;

    std::vector<index_t> h_segRows, h_segStarts, h_segEnds;
    if (useSegmented) {
        h_segRows.reserve(static_cast<size_t>(nItems / chunk + numRows + 1));
        h_segStarts.reserve(static_cast<size_t>(nItems / chunk + numRows + 1));
        h_segEnds.reserve(static_cast<size_t>(nItems / chunk + numRows + 1));
        for (index_t i = 0; i < numRows; ++i) {
            const index_t start = h_rowDelimiters[i];
            const index_t end = h_rowDelimiters[i + 1];
            if (end <= start) {
                h_segRows.push_back(i);
                h_segStarts.push_back(start);
                h_segEnds.push_back(start);
            } else {
                for (index_t s = start; s < end; s += static_cast<index_t>(chunk)) {
                    h_segRows.push_back(i);
                    h_segStarts.push_back(s);
                    h_segEnds.push_back(std::min(end, s + static_cast<index_t>(chunk)));
                }
            }
        }
    }

    double* d_val = nullptr;
    index_t* d_cols = nullptr;
    index_t* d_rowDelimiters = nullptr;
    double* d_vec = nullptr;
    double* d_out = nullptr;
    index_t* d_segRows = nullptr;
    index_t* d_segStarts = nullptr;
    index_t* d_segEnds = nullptr;

    uploadToDevice(d_val, h_val.data(), nItems);
    uploadToDevice(d_cols, h_cols.data(), nItems);
    uploadToDevice(d_rowDelimiters, h_rowDelimiters.data(), static_cast<size_t>(numRows) + 1);
    uploadToDevice(d_vec, h_vec.data(), numRows);
    CUDA_CHECK(cudaMalloc(&d_out, std::max<size_t>(1, numRows) * sizeof(double)));
    if (useSegmented) {
        uploadToDevice(d_segRows, h_segRows.data(), h_segRows.size());
        uploadToDevice(d_segStarts, h_segStarts.data(), h_segStarts.size());
        uploadToDevice(d_segEnds, h_segEnds.data(), h_segEnds.size());
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    const int threadsPerBlock = 256;  // 8 warps per block
    const auto launchSpmv = [&]() {
        if (numRows == 0) return;
        if (useSegmented) {
            CUDA_CHECK(cudaMemsetAsync(d_out, 0, numRows * sizeof(double), 0));
            const index_t nSegs = static_cast<index_t>(h_segRows.size());
            const unsigned blocks = (nSegs + 7) / 8;
            spmvSegmentedKernel<<<blocks, threadsPerBlock>>>(
                d_val, d_cols, d_segRows, d_segStarts, d_segEnds, nSegs, d_vec, d_out);
        } else {
            const unsigned blocks = (numRows + 7) / 8;
            spmvWarpPerRowKernel<<<blocks, threadsPerBlock>>>(
                d_val, d_cols, d_rowDelimiters, d_vec, numRows, d_out);
        }
    };

    // Warm-up (kernel launch, clocks, caches) outside the timed region.
    if (iterations > 0 && numRows > 0) {
        launchSpmv();
        launchSpmv();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaGetLastError());
    }

    // Perform SpMV computation
    printf("Computing SpMV...\n");
    auto start = std::chrono::high_resolution_clock::now();

    for (index_t iter = 0; iter < iterations; ++iter) {
        launchSpmv();
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    auto end = std::chrono::high_resolution_clock::now();
    auto durationUs = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
    auto durationMs = durationUs / 1000;

    printf("Computation time: %ld ms\n", static_cast<long>(durationMs));

    // Calculate performance metrics (from microsecond-resolution timing so
    // sub-millisecond GPU runs do not divide by zero)
    const double seconds = durationUs / 1e6;
    const double gflops = seconds > 0.0 ? (2.0 * nItems * iterations) / seconds / 1e9 : 0.0;
    const double avgTime = iterations ? (durationUs / 1000.0) / iterations : 0.0;

    printf("Average time per iteration: %.3f ms\n", avgTime);
    printf("Performance: %.3f GFLOPS\n", gflops);

    // Copy result back to host
    if (numRows > 0) {
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, numRows * sizeof(double),
                              cudaMemcpyDeviceToHost));
    }

    CUDA_CHECK(cudaFree(d_val));
    CUDA_CHECK(cudaFree(d_cols));
    CUDA_CHECK(cudaFree(d_rowDelimiters));
    CUDA_CHECK(cudaFree(d_vec));
    CUDA_CHECK(cudaFree(d_out));
    if (d_segRows) CUDA_CHECK(cudaFree(d_segRows));
    if (d_segStarts) CUDA_CHECK(cudaFree(d_segStarts));
    if (d_segEnds) CUDA_CHECK(cudaFree(d_segEnds));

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
