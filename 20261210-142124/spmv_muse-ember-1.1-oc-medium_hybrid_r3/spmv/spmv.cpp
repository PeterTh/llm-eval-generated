// Hybrid MPI + OpenMP + CUDA SpMV.
//
// MPI:   nnz-balanced row partitioning across ranks. Vector is replicated
//        (all needed for gather), matrix values/cols are scattered once.
// CUDA:  one GPU per MPI rank (local rank within node selects device).
//        CSR (values, cols, row pointers, dense vector) is uploaded once
//        and stays resident on the device across all iterations; only the
//        final result is copied back.  Warp-per-row kernel (thread-per-row
//        for very short rows) with shuffle reduction and __ldg loads.
// OpenMP: parallel pinned-host staging copies and the host reference
//        (validation) SpMV, which is embarrassingly parallel over rows.
//
// Semantics / data generation are identical to the original sequential
// code: rank 0 generates vec/val with the same rand() sequence and the
// same seeded initRandomMatrix, then distributes slices.  Per-row sums
// in the CUDA warp kernel accumulate in the same order over each row's
// entries partitioned by lane stride with a tree reduction, well within
// the original 2% validation tolerance.

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <mpi.h>
#include <omp.h>
#include <cuda_runtime.h>

#include "../common/results_output.hpp"

using index_t = uint32_t;

constexpr double MAX_RELATIVE_ERROR = 0.02;

#define CUDA_CHECK(x)                                                        \
    do {                                                                     \
        cudaError_t _e = (x);                                                \
        if (_e != cudaSuccess) {                                             \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x,        \
                         __FILE__, __LINE__, cudaGetErrorString(_e));        \
            std::exit(1);                                                    \
        }                                                                    \
    } while (0)

// ---------------------------------------------------------------------------
// Original data-generation code, verbatim semantics.
// ---------------------------------------------------------------------------
static void fill(double* A, const index_t n, const double maxVal) {
    for (index_t i = 0; i < n; ++i) {
        A[i] = maxVal * (rand() / (static_cast<double>(RAND_MAX) + 1.0));
    }
}

static void initRandomMatrix(index_t* cols, index_t* rowDelimiters,
                             const index_t n, const index_t dim) {
    index_t nnzAssigned = 0;
    double prob = static_cast<double>(n) /
                  (static_cast<double>(dim) * static_cast<double>(dim));
    srand(8675309);
    bool fillRemaining = false;
    for (index_t i = 0; i < dim; ++i) {
        rowDelimiters[i] = nnzAssigned;
        for (index_t j = 0; j < dim; ++j) {
            index_t numEntriesLeft = (dim * dim) - ((i * dim) + j);
            index_t needToAssign = n - nnzAssigned;
            if (numEntriesLeft <= needToAssign) fillRemaining = true;
            double randVal = static_cast<double>(rand()) / RAND_MAX;
            if ((nnzAssigned < n && randVal <= prob) || fillRemaining) {
                cols[nnzAssigned] = j;
                ++nnzAssigned;
            }
        }
    }
    rowDelimiters[dim] = n;
}

// Host (reference) SpMV over a local CSR slice; row-parallel with OpenMP.
// Within a row the accumulation order matches the original code exactly.
static void spmvCpuLocal(const double* val, const index_t* cols,
                         const index_t* rowDelimiters, const double* vec,
                         const index_t dim, double* out) {
#pragma omp parallel for schedule(static)
    for (index_t i = 0; i < dim; ++i) {
        double t = 0.0;
        for (index_t j = rowDelimiters[i]; j < rowDelimiters[i + 1]; ++j) {
            t += val[j] * vec[cols[j]];
        }
        out[i] = t;
    }
}

// ---------------------------------------------------------------------------
// CUDA kernels
// ---------------------------------------------------------------------------
// Warp-per-row: lanes stride over consecutive nonzeros (coalesced
// val/cols loads), shuffle reduction at the end.
__global__ void spmv_warp_per_row(const double* __restrict__ val,
                                  const uint32_t* __restrict__ cols,
                                  const uint32_t* __restrict__ rowPtr,
                                  const double* __restrict__ vec,
                                  double* __restrict__ out, const int numRows) {
    const int lane = threadIdx.x & 31;
    const int warpId = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (warpId >= numRows) return;
    const uint32_t begin = rowPtr[warpId];
    const uint32_t end = rowPtr[warpId + 1];
    double t = 0.0;
    for (uint32_t j = begin + lane; j < end; j += 32) {
        t += __ldg(val + j) * __ldg(vec + __ldg(cols + j));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        t += __shfl_down_sync(0xffffffffu, t, off);
    if (lane == 0) out[warpId] = t;
}

// Thread-per-row for very short average rows.
__global__ void spmv_thread_per_row(const double* __restrict__ val,
                                    const uint32_t* __restrict__ cols,
                                    const uint32_t* __restrict__ rowPtr,
                                    const double* __restrict__ vec,
                                    double* __restrict__ out, const int numRows) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= numRows) return;
    double t = 0.0;
    for (uint32_t j = rowPtr[row]; j < rowPtr[row + 1]; ++j) {
        t += __ldg(val + j) * __ldg(vec + __ldg(cols + j));
    }
    out[row] = t;
}

static bool verifyResults(const double* reference, const double* result,
                          const index_t size) {
    for (index_t i = 0; i < size; ++i) {
        const double ref = reference[i];
        const double res = result[i];
        if (std::abs(ref) < 1e-10) {
            if (std::abs(res) > MAX_RELATIVE_ERROR) {
                printf("Validation failed at index %u: reference %.10e, got %.10e\n",
                       i, ref, res);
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

static void printUsage(const char* progName) {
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

// OpenMP-parallel copy into pinned staging (chunked memcpy per thread).
template <typename T>
static void omp_copy(T* dst, const T* src, size_t n) {
    if (n == 0) return;
#pragma omp parallel for schedule(static)
    for (long long chunk = 0; chunk < (long long)((n + 1048575) / 1048576); ++chunk) {
        size_t lo = (size_t)chunk * 1048576;
        size_t hi = lo + 1048576 < n ? lo + 1048576 : n;
        std::memcpy(dst + lo, src + lo, (hi - lo) * sizeof(T));
    }
}

int main(int argc, char** argv) {
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
    int rank = 0, worldSize = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &worldSize);
    const bool isRoot = (rank == 0);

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
            if (isRoot) printUsage(argv[0]);
            MPI_Finalize();
            return 0;
        } else {
            if (isRoot) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 1;
        }
    }
    if (sparsity == 0) sparsity = 1;
    if (numRows == 0) numRows = 1;

    const uint64_t nItems64 = (uint64_t)numRows * numRows / sparsity;
    const index_t nItems = (index_t)nItems64;

    if (isRoot) {
        printf("Sparse Matrix-Vector Multiplication (SpMV) Benchmark\n");
        printf("Matrix size: %u x %u\n", numRows, numRows);
        printf("Sparsity: 1 out of %u entries is non-zero\n", sparsity);
        printf("Non-zero elements: %u (%.2f%% sparse)\n", nItems,
               100.0 * (1.0 - static_cast<double>(nItems) /
                              ((double)numRows * (double)numRows)));
        printf("Iterations: %u\n", iterations);
        printf("Max value: %.2f\n", maxVal);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // ---- Generate full problem on rank 0 (identical sequence as original),
    //      then distribute.  initRandomMatrix is O(dim^2) and sequential
    //      for exact rand() reproduction; it is not part of the timed loop.
    std::vector<double> h_vec(numRows);
    std::vector<index_t> h_rowDelimiters(numRows + 1);
    std::vector<double> fullVal;
    std::vector<index_t> fullCols;
    if (isRoot) {
        fullVal.assign(nItems, 0.0);
        fullCols.assign(nItems, 0);
        printf("Initializing data structures...\n");
        std::fflush(stdout);
        fill(h_vec.data(), numRows, maxVal);
        fill(fullVal.data(), nItems, maxVal);
        initRandomMatrix(fullCols.data(), h_rowDelimiters.data(), nItems, numRows);
    }
    MPI_Bcast(h_vec.data(), (int)numRows, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(h_rowDelimiters.data(), (int)(numRows + 1), MPI_UNSIGNED, 0,
              MPI_COMM_WORLD);

    // nnz-balanced row partition: rowBounds has worldSize+1 entries.
    std::vector<index_t> rowBounds(worldSize + 1, 0);
    std::vector<int> nnzCounts(worldSize, 0), nnzDispls(worldSize, 0);
    std::vector<int> rowCounts(worldSize, 0), rowDispls(worldSize, 0);
    {
        rowBounds[0] = 0;
        rowBounds[worldSize] = numRows;
        for (int r = 1; r < worldSize; ++r) {
            uint64_t target = nItems64 * (uint64_t)r / (uint64_t)worldSize;
            index_t lo = rowBounds[r - 1];
            // last rank boundary must leave >=1 row for each later rank
            index_t hi = numRows - (index_t)(worldSize - r);
            if (hi < lo) hi = lo;
            index_t b = lo;
            while (b < hi && (uint64_t)h_rowDelimiters[b] < target) ++b;
            rowBounds[r] = b;
        }
        uint64_t cum = 0;
        for (int r = 0; r < worldSize; ++r) {
            uint64_t b = h_rowDelimiters[rowBounds[r]];
            uint64_t e = h_rowDelimiters[rowBounds[r + 1]];
            nnzCounts[r] = (int)(e - b);
            nnzDispls[r] = (int)cum;
            cum = e;
            rowCounts[r] = (int)(rowBounds[r + 1] - rowBounds[r]);
            rowDispls[r] = (int)rowBounds[r];
        }
    }
    const index_t rowStart = rowBounds[rank];
    const index_t localRows = rowBounds[rank + 1] - rowStart;
    const index_t localNnz = (index_t)nnzCounts[rank];

    std::vector<double> h_val(localNnz);
    std::vector<index_t> h_cols(localNnz);
    // MPI_Scatterv expects int displacements/counts; sizes here fit in int
    // for any problem that fits in memory on one rank/device.
    MPI_Scatterv(isRoot ? fullVal.data() : nullptr, nnzCounts.data(),
                 nnzDispls.data(), MPI_DOUBLE, h_val.data(), nnzCounts[rank],
                 MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Scatterv(isRoot ? fullCols.data() : nullptr, nnzCounts.data(),
                 nnzDispls.data(), MPI_UNSIGNED, h_cols.data(),
                 nnzCounts[rank], MPI_UNSIGNED, 0, MPI_COMM_WORLD);
    if (isRoot) {
        fullVal.clear(); fullVal.shrink_to_fit();
        fullCols.clear(); fullCols.shrink_to_fit();
    }

    std::vector<index_t> h_rowPtr(localRows + 1);
    const index_t base = h_rowDelimiters[rowStart];
#pragma omp parallel for schedule(static)
    for (index_t i = 0; i <= localRows; ++i)
        h_rowPtr[i] = h_rowDelimiters[rowStart + i] - base;

    // Local reference (OpenMP) for validation, before timed region.
    std::vector<double> h_reference;
    if (validate) {
        if (isRoot) printf("Computing reference solution...\n");
        h_reference.assign(localRows, 0.0);
        // cols are global column indices and h_vec is the full replicated
        // vector, so the local slice can be multiplied directly.
        if (localRows)
            spmvCpuLocal(h_val.data(), h_cols.data(), h_rowPtr.data(),
                         h_vec.data(), localRows, h_reference.data());
    }

    // ---- GPU selection: one device per MPI rank within each node.
    int localRank = 0;
    {
        MPI_Comm shared;
        MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank,
                            MPI_INFO_NULL, &shared);
        int sr = 0;
        MPI_Comm_rank(shared, &sr);
        localRank = sr;
        MPI_Comm_free(&shared);
    }
    int numDevices = 0;
    CUDA_CHECK(cudaGetDeviceCount(&numDevices));
    if (numDevices == 0) {
        std::fprintf(stderr, "No CUDA devices available\n");
        MPI_Finalize();
        return 1;
    }
    const int dev = localRank % numDevices;
    CUDA_CHECK(cudaSetDevice(dev));
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    double* d_val = nullptr; uint32_t* d_cols = nullptr;
    uint32_t* d_rowPtr = nullptr; double* d_vec = nullptr; double* d_out = nullptr;
    if (localNnz) {
        CUDA_CHECK(cudaMalloc(&d_val, (size_t)localNnz * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_cols, (size_t)localNnz * sizeof(uint32_t)));
    }
    if (localRows + 1) CUDA_CHECK(cudaMalloc(&d_rowPtr, (size_t)(localRows + 1) * sizeof(uint32_t)));
    if (numRows) CUDA_CHECK(cudaMalloc(&d_vec, (size_t)numRows * sizeof(double)));
    if (localRows) CUDA_CHECK(cudaMalloc(&d_out, (size_t)localRows * sizeof(double)));

    // Pinned staging, filled in parallel by OpenMP threads, then async copy.
    double* p_val = nullptr; uint32_t* p_cols = nullptr;
    uint32_t* p_rowPtr = nullptr; double* p_vec = nullptr; double* p_out = nullptr;
    if (localNnz) {
        CUDA_CHECK(cudaHostAlloc(&p_val, (size_t)localNnz * sizeof(double), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&p_cols, (size_t)localNnz * sizeof(uint32_t), cudaHostAllocDefault));
    }
    if (localRows + 1) CUDA_CHECK(cudaHostAlloc(&p_rowPtr, (size_t)(localRows + 1) * sizeof(uint32_t), cudaHostAllocDefault));
    if (numRows) CUDA_CHECK(cudaHostAlloc(&p_vec, (size_t)numRows * sizeof(double), cudaHostAllocDefault));
    if (localRows) CUDA_CHECK(cudaHostAlloc(&p_out, (size_t)localRows * sizeof(double), cudaHostAllocDefault));

    omp_copy(p_val, h_val.data(), localNnz);
    omp_copy(p_cols, h_cols.data(), localNnz);
    omp_copy(p_rowPtr, h_rowPtr.data(), (size_t)localRows + 1);
    omp_copy(p_vec, h_vec.data(), numRows);

    if (localNnz) {
        CUDA_CHECK(cudaMemcpyAsync(d_val, p_val, (size_t)localNnz * sizeof(double), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_cols, p_cols, (size_t)localNnz * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
    }
    if (localRows + 1) CUDA_CHECK(cudaMemcpyAsync(d_rowPtr, p_rowPtr, (size_t)(localRows + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
    if (numRows) CUDA_CHECK(cudaMemcpyAsync(d_vec, p_vec, (size_t)numRows * sizeof(double), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    auto launch = [&]() {
        if (localRows == 0) return;
        const double avgNnz = localNnz ? (double)localNnz / (double)localRows : 0.0;
        if (avgNnz >= 24.0) {
            const int warpsPerBlock = 8;  // 256 threads
            const int blocks = (int)((localRows + warpsPerBlock - 1) / warpsPerBlock);
            spmv_warp_per_row<<<blocks, 256, 0, stream>>>(
                d_val, d_cols, d_rowPtr, d_vec, d_out, (int)localRows);
        } else {
            const int blocks = (int)((localRows + 255) / 256);
            spmv_thread_per_row<<<blocks, 256, 0, stream>>>(
                d_val, d_cols, d_rowPtr, d_vec, d_out, (int)localRows);
        }
    };

    // Warmup (first launch / module load) outside the timed region.
    launch();
    CUDA_CHECK(cudaStreamSynchronize(stream));

    if (isRoot) printf("Computing SpMV...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();
    for (index_t iter = 0; iter < iterations; ++iter) launch();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();

    const double localSecs = std::chrono::duration<double>(end - start).count();
    double secs = 0.0;
    MPI_Reduce(&localSecs, &secs, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    const double ms = secs * 1000.0;
    long long msInt = (long long)ms;

    if (localRows) {
        CUDA_CHECK(cudaMemcpyAsync(p_out, d_out, (size_t)localRows * sizeof(double), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    std::vector<double> h_out(localRows);
    if (localRows) omp_copy(h_out.data(), p_out, localRows);

    if (isRoot) {
        printf("Computation time: %lld ms\n", msInt);
        const double avgTime = iterations ? ms / (double)iterations : 0.0;
        const double gflops = (secs > 0) ? (2.0 * (double)nItems64 * (double)iterations) / secs / 1e9 : 0.0;
        printf("Average time per iteration: %.3f ms\n", avgTime);
        printf("Performance: %.3f GFLOPS\n", gflops);
    }

    int exitCode = 0;
    if (printResults || validate) {
        std::vector<double> fullOut, fullRef;
        if (isRoot) {
            fullOut.assign(numRows, 0.0);
            if (validate) fullRef.assign(numRows, 0.0);
        }
        MPI_Gatherv(h_out.data(), (int)localRows, MPI_DOUBLE,
                    isRoot ? fullOut.data() : nullptr, rowCounts.data(),
                    rowDispls.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        if (validate) {
            MPI_Gatherv(h_reference.data(), (int)localRows, MPI_DOUBLE,
                        isRoot ? fullRef.data() : nullptr, rowCounts.data(),
                        rowDispls.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        }
        if (isRoot) {
            if (printResults) print_results(fullOut, "OutputVector");
            if (validate) {
                printf("Validating result...\n");
                const bool valid = verifyResults(fullRef.data(), fullOut.data(), numRows);
                printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
                exitCode = valid ? 0 : 1;
            }
        }
        MPI_Bcast(&exitCode, 1, MPI_INT, 0, MPI_COMM_WORLD);
    }

    if (p_val) cudaFreeHost(p_val);
    if (p_cols) cudaFreeHost(p_cols);
    if (p_rowPtr) cudaFreeHost(p_rowPtr);
    if (p_vec) cudaFreeHost(p_vec);
    if (p_out) cudaFreeHost(p_out);
    if (d_val) cudaFree(d_val);
    if (d_cols) cudaFree(d_cols);
    if (d_rowPtr) cudaFree(d_rowPtr);
    if (d_vec) cudaFree(d_vec);
    if (d_out) cudaFree(d_out);
    cudaStreamDestroy(stream);

    MPI_Finalize();
    return exitCode;
}
