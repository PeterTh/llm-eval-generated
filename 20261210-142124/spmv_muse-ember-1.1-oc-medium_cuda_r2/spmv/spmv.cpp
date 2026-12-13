#include <chrono>
#include <cmath>
#include <cstdint>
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
        cudaError_t err_ = (expr);                                             \
        if (err_ != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                        \
                    cudaGetErrorString(err_), __FILE__, __LINE__);             \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

// ****************************************************************************
// Function: fill
// Purpose: Initialize array with random values (host setup, unchanged)
// ****************************************************************************
void fill(double* A, const index_t n, const double maxVal) {
    for (index_t i = 0; i < n; ++i) {
        A[i] = maxVal * (rand() / (static_cast<double>(RAND_MAX) + 1.0));
    }
}

// ****************************************************************************
// Function: initRandomMatrix (host setup, unchanged semantics)
// ****************************************************************************
void initRandomMatrix(index_t* cols, index_t* rowDelimiters, const index_t n, const index_t dim) {
    index_t nnzAssigned = 0;
    double prob = static_cast<double>(n) / (static_cast<double>(dim) * static_cast<double>(dim));
    srand(8675309);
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
                cols[nnzAssigned] = j;
                nnzAssigned++;
            }
        }
    }
    rowDelimiters[dim] = n;
}

// ****************************************************************************
// Function: spmvCpu (host reference, used only for -v validation)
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

// ---------------------------------------------------------------------------
// CUDA kernels
//
// Two strategies, chosen once (host side) from the average row length:
//
//  * Warp-per-row: one warp per row, lanes stride over the row and combine
//    the partial sums with warp shuffles. Best for short rows, where
//    splitting a row would add a second kernel launch for little gain.
//
//  * Segmented warp-per-chunk: every row is split (once, during setup) into
//    chunks of a fixed number of nonzeros; one warp processes one chunk.
//    This load-balances perfectly regardless of row-length variance, splits
//    long rows across many warps/SMs (crucial when there are few rows), and
//    exposes far more warps than rows when the matrix is small but dense.
//    Phase 1 writes one partial sum per chunk; phase 2 (one thread per row)
//    reduces the chunks of each row in order -- fully deterministic, no
//    atomics, no zeroing pass.
//
// val/cols/vec are read through __ldg (read-only path): val and cols stream,
// vec is gathered randomly and benefits from the texture/L1 path.
// ---------------------------------------------------------------------------

__device__ __forceinline__ double warpReduceSum(double v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__global__ void __launch_bounds__(256)
spmvWarpPerRowKernel(const double* __restrict__ val,
                     const index_t* __restrict__ cols,
                     const index_t* __restrict__ rowDelimiters,
                     const double* __restrict__ vec,
                     const index_t dim,
                     double* __restrict__ out) {
    const int lane = threadIdx.x & 31;
    const int warpId = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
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

__global__ void __launch_bounds__(256)
spmvSegmentedKernel1(const double* __restrict__ val,
                     const index_t* __restrict__ cols,
                     const double* __restrict__ vec,
                     const index_t* __restrict__ segStart,
                     const index_t* __restrict__ segEnd,
                     const index_t numSegs,
                     double* __restrict__ partials) {
    const int lane = threadIdx.x & 31;
    const int seg = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (seg >= numSegs) return;

    // Segment bounds are uniform across the warp: lane 0 loads, then broadcast.
    index_t start = 0, end = 0;
    if (lane == 0) {
        start = __ldg(segStart + seg);
        end = __ldg(segEnd + seg);
    }
    start = __shfl_sync(0xffffffffu, start, 0);
    end = __shfl_sync(0xffffffffu, end, 0);

    double sum = 0.0;
    for (index_t j = start + lane; j < end; j += 32) {
        sum += __ldg(val + j) * __ldg(vec + __ldg(cols + j));
    }
    sum = warpReduceSum(sum);
    if (lane == 0) partials[seg] = sum;
}

__global__ void __launch_bounds__(256)
spmvSegmentedKernel2(const double* __restrict__ partials,
                     const index_t* __restrict__ rowSegStart,
                     const index_t dim,
                     double* __restrict__ out) {
    const index_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= dim) return;
    const index_t s = __ldg(rowSegStart + row);
    const index_t e = __ldg(rowSegStart + row + 1);
    double sum = 0.0;
    for (index_t k = s; k < e; ++k) {
        sum += __ldg(partials + k);
    }
    out[row] = sum;
}

// ****************************************************************************
// Function: verifyResults (unchanged)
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

int main(int argc, char** argv) {
    index_t numRows = 1024;
    index_t sparsity = 10;
    index_t iterations = 10;
    double maxVal = 1.0;
    bool validate = false;
    bool printResults = false;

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

    const index_t nItems = (numRows * numRows) / sparsity;

    printf("Sparse Matrix-Vector Multiplication (SpMV) Benchmark\n");
    printf("Matrix size: %u x %u\n", numRows, numRows);
    printf("Sparsity: 1 out of %u entries is non-zero\n", sparsity);
    printf("Non-zero elements: %u (%.2f%% sparse)\n",
           nItems, 100.0 * (1.0 - static_cast<double>(nItems) / (numRows * numRows)));
    printf("Iterations: %u\n", iterations);
    printf("Max value: %.2f\n", maxVal);
    printf("Validation: %s\n", validate ? "enabled" : "disabled");

    // Allocate and initialize data structures (host, unchanged)
    std::vector<double> h_val(nItems);
    std::vector<index_t> h_cols(nItems);
    std::vector<index_t> h_rowDelimiters(numRows + 1);
    std::vector<double> h_vec(numRows);
    std::vector<double> h_out(numRows);

    printf("Initializing data structures...\n");
    fill(h_vec.data(), numRows, maxVal);
    fill(h_val.data(), nItems, maxVal);
    initRandomMatrix(h_cols.data(), h_rowDelimiters.data(), nItems, numRows);

    // For validation, compute reference solution on the host
    std::vector<double> h_reference;
    if (validate) {
        printf("Computing reference solution...\n");
        h_reference.resize(numRows);
        spmvCpu(h_val.data(), h_cols.data(), h_rowDelimiters.data(),
                h_vec.data(), numRows, h_reference.data());
    }

    if (numRows == 0 || nItems == 0 || iterations == 0) {
        // Degenerate case: nothing to compute (out is already zero-sized/zero).
        printf("Computation time: 0.000 ms\n");
        printf("Average time per iteration: 0.000 ms\n");
        printf("Performance: 0.000 GFLOPS\n");
        if (printResults) print_results(h_out, "OutputVector");
        return 0;
    }

    // ---- Strategy selection ---------------------------------------------
    const index_t nnzActual = h_rowDelimiters[numRows];
    const double avgRowLen = static_cast<double>(nnzActual) / numRows;
    // Segmented path pays off for large (DRAM-bound) problems where the
    // extra parallelism/load balance outweighs the second kernel and the
    // per-chunk reduction; for smaller/L2-resident problems the single
    // warp-per-row kernel is faster. (Measured crossover is ~10^6 nnz.)
    const bool useSegmented = avgRowLen >= 32.0 && nnzActual >= 1000000;

    // Chunk (nonzeros per warp segment) for the segmented path: grow the
    // chunk until the segment count is in the ~10^4 range, so there are
    // several waves of warps for load balancing without making the
    // per-segment reduction/instruction overhead dominate.
    index_t chunk = 32;
    while (chunk < 1024 && nnzActual / chunk > 16384) chunk <<= 1;

    std::vector<index_t> h_segStart, h_segEnd, h_rowSeg;
    index_t numSegs = 0;
    if (useSegmented) {
        h_segStart.reserve(nnzActual / chunk + numRows);
        h_segEnd.reserve(nnzActual / chunk + numRows);
        h_rowSeg.assign(numRows + 1, 0);
        for (index_t r = 0; r < numRows; ++r) {
            h_rowSeg[r] = static_cast<index_t>(h_segStart.size());
            const index_t s = h_rowDelimiters[r];
            const index_t e = h_rowDelimiters[r + 1];
            for (index_t pos = s; pos < e; pos += chunk) {
                h_segStart.push_back(pos);
                index_t segEndPos = pos + chunk;
                if (segEndPos > e) segEndPos = e;
                h_segEnd.push_back(segEndPos);
            }
        }
        h_rowSeg[numRows] = static_cast<index_t>(h_segStart.size());
        numSegs = static_cast<index_t>(h_segStart.size());
    }

    // ---- Device setup -----------------------------------------------------
    CUDA_CHECK(cudaSetDevice(0));

    double* d_val = nullptr;
    index_t* d_cols = nullptr;
    index_t* d_rowDelimiters = nullptr;
    double* d_vec = nullptr;
    double* d_out = nullptr;
    double* d_partials = nullptr;
    index_t* d_segStart = nullptr;
    index_t* d_segEnd = nullptr;
    index_t* d_rowSeg = nullptr;

    CUDA_CHECK(cudaMalloc(&d_val, static_cast<size_t>(nItems) * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_cols, static_cast<size_t>(nItems) * sizeof(index_t)));
    CUDA_CHECK(cudaMalloc(&d_rowDelimiters, static_cast<size_t>(numRows + 1) * sizeof(index_t)));
    CUDA_CHECK(cudaMalloc(&d_vec, static_cast<size_t>(numRows) * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(numRows) * sizeof(double)));
    if (useSegmented) {
        CUDA_CHECK(cudaMalloc(&d_partials, static_cast<size_t>(numSegs) * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_segStart, static_cast<size_t>(numSegs) * sizeof(index_t)));
        CUDA_CHECK(cudaMalloc(&d_segEnd, static_cast<size_t>(numSegs) * sizeof(index_t)));
        CUDA_CHECK(cudaMalloc(&d_rowSeg, static_cast<size_t>(numRows + 1) * sizeof(index_t)));
    }

    CUDA_CHECK(cudaMemcpy(d_val, h_val.data(), static_cast<size_t>(nItems) * sizeof(double),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cols, h_cols.data(), static_cast<size_t>(nItems) * sizeof(index_t),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rowDelimiters, h_rowDelimiters.data(),
                          static_cast<size_t>(numRows + 1) * sizeof(index_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vec, h_vec.data(), static_cast<size_t>(numRows) * sizeof(double),
                          cudaMemcpyHostToDevice));
    if (useSegmented) {
        CUDA_CHECK(cudaMemcpy(d_segStart, h_segStart.data(),
                              static_cast<size_t>(numSegs) * sizeof(index_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_segEnd, h_segEnd.data(),
                              static_cast<size_t>(numSegs) * sizeof(index_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rowSeg, h_rowSeg.data(),
                              static_cast<size_t>(numRows + 1) * sizeof(index_t), cudaMemcpyHostToDevice));
    }

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    const int warpsPerBlock = 8;               // 256 threads
    const int threadsPerBlock = 256;
    const unsigned gridWarpPerRow = (numRows + warpsPerBlock - 1) / warpsPerBlock;
    const unsigned gridSeg1 = useSegmented
        ? static_cast<unsigned>((numSegs + warpsPerBlock - 1) / warpsPerBlock) : 0;
    const unsigned gridSeg2 = (numRows + threadsPerBlock - 1) / threadsPerBlock;

    auto launchIteration = [&]() {
        if (useSegmented) {
            spmvSegmentedKernel1<<<gridSeg1, threadsPerBlock, 0, stream>>>(
                d_val, d_cols, d_vec, d_segStart, d_segEnd,
                static_cast<index_t>(numSegs), d_partials);
            spmvSegmentedKernel2<<<gridSeg2, threadsPerBlock, 0, stream>>>(
                d_partials, d_rowSeg, numRows, d_out);
        } else {
            spmvWarpPerRowKernel<<<gridWarpPerRow, threadsPerBlock, 0, stream>>>(
                d_val, d_cols, d_rowDelimiters, d_vec, numRows, d_out);
        }
    };

    // Warm up (module load, clock ramp-up, cache state) before timing.
    launchIteration();
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // Capture the whole iteration loop in a CUDA graph when the iteration
    // count is moderate. For small kernels the CPU launch rate would
    // otherwise starve the GPU; the graph still executes every iteration
    // on the GPU and is timed by the events below.
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graphExec = nullptr;
    bool useGraph = false;
    if (iterations <= 10000) {
        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) == cudaSuccess) {
            for (index_t iter = 0; iter < iterations; ++iter) {
                launchIteration();
            }
            if (cudaStreamEndCapture(stream, &graph) == cudaSuccess &&
                graph != nullptr &&
                cudaGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0) == cudaSuccess) {
                useGraph = true;
            }
        }
    }

    // ---- Timed computation (GPU events surround exactly the iterations) --
    printf("Computing SpMV...\n");
    cudaEvent_t startEvent, endEvent;
    CUDA_CHECK(cudaEventCreate(&startEvent));
    CUDA_CHECK(cudaEventCreate(&endEvent));

    CUDA_CHECK(cudaEventRecord(startEvent, stream));
    if (useGraph) {
        CUDA_CHECK(cudaGraphLaunch(graphExec, stream));
    } else {
        for (index_t iter = 0; iter < iterations; ++iter) {
            launchIteration();
        }
    }
    CUDA_CHECK(cudaEventRecord(endEvent, stream));
    CUDA_CHECK(cudaEventSynchronize(endEvent));
    if (useGraph) {
        cudaGraphExecDestroy(graphExec);
        cudaGraphDestroy(graph);
    }

    float elapsedMs = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsedMs, startEvent, endEvent));

    // Copy the (last) result back for validation / reporting.
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, static_cast<size_t>(numRows) * sizeof(double),
                          cudaMemcpyDeviceToHost));

    const double durationMs = static_cast<double>(elapsedMs);
    const double gflops = durationMs > 0.0
        ? (2.0 * nItems * iterations) / (durationMs / 1000.0) / 1e9 : 0.0;
    const double avgTime = durationMs / static_cast<double>(iterations);

    printf("Computation time: %.3f ms\n", durationMs);
    printf("Average time per iteration: %.3f ms\n", avgTime);
    printf("Performance: %.3f GFLOPS\n", gflops);

    if (printResults) {
        print_results(h_out, "OutputVector");
    }

    // Cleanup
    cudaEventDestroy(startEvent);
    cudaEventDestroy(endEvent);
    cudaStreamDestroy(stream);
    cudaFree(d_val);
    cudaFree(d_cols);
    cudaFree(d_rowDelimiters);
    cudaFree(d_vec);
    cudaFree(d_out);
    cudaFree(d_partials);
    cudaFree(d_segStart);
    cudaFree(d_segEnd);
    cudaFree(d_rowSeg);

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
