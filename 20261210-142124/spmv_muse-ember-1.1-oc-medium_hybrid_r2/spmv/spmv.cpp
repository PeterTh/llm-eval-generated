// Hybrid MPI + OpenMP + CUDA SpMV benchmark.
//
// Parallelization strategy
// ------------------------
// MPI:     The CSR matrix is partitioned by rows across ranks, balanced by
//          nonzero count (not merely by row count). Rank 0 builds the
//          matrix exactly as the serial code did (same rand() sequence),
//          broadcasts the row delimiters and the dense vector, and
//          scatters each rank's slice of values/column indices. The dense
//          vector is replicated on every rank (it is read-only and reused
//          by every iteration), so the timed loop needs no halo exchange.
//          Only the final result (and, for validation, the reference) is
//          gathered back to rank 0.
// OpenMP:  Host-side bulk work is parallelized with a per-rank thread team
//          sized to avoid oversubscribing the node: rebasing the local
//          row pointers, staging pinned host buffers for asynchronous
//          device copies, and computing the local slice of the serial
//          reference solution used for validation.
// CUDA:    Each rank owns one GPU (rank % deviceCount). The matrix slice,
//          vector and output live on the device for the whole run; the
//          timed iterations are pure kernel launches on a stream.
//          Two kernels are provided and selected by the average row
//          length: a warp-per-row kernel (coalesced val/cols loads plus a
//          shuffle reduction) for long rows, and a row-per-thread kernel
//          for short rows where a whole warp per row would waste lanes.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include <mpi.h>
#include <omp.h>
#include <cuda_runtime.h>

#include "../common/results_output.hpp"

using index_t = uint32_t;

// Constants
constexpr double MAX_RELATIVE_ERROR = 0.02;

#define CUDA_CHECK(expr)                                                          \
    do {                                                                          \
        cudaError_t err_ = (expr);                                                \
        if (err_ != cudaSuccess) {                                                \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #expr, __FILE__,      \
                    __LINE__, cudaGetErrorString(err_));                         \
            MPI_Abort(MPI_COMM_WORLD, 1);                                         \
        }                                                                         \
    } while (0)

// ****************************************************************************
// Function: fill
// (unchanged from the serial version: same rand() sequence, same values)
// ****************************************************************************
void fill(double* A, const index_t n, const double maxVal) {
    for (index_t i = 0; i < n; ++i) {
        A[i] = maxVal * (rand() / (static_cast<double>(RAND_MAX) + 1.0));
    }
}

// ****************************************************************************
// Function: initRandomMatrix
// (unchanged from the serial version; called only on rank 0 so the matrix
//  it builds is bit-identical to the serial one)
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
// CUDA kernels
// ****************************************************************************

// Warp-per-row: lanes read consecutive nonzeros (coalesced), then a shuffle
// reduction produces the row sum. Best for moderate/long rows.
__global__ void spmvWarpPerRow(const double* __restrict__ val,
                               const index_t* __restrict__ cols,
                               const index_t* __restrict__ rowPtr,
                               const double* __restrict__ vec,
                               double* __restrict__ out,
                               const index_t numRows) {
    const int lane = threadIdx.x & 31;
    const index_t row = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (row >= numRows) return;

    const index_t start = rowPtr[row];
    const index_t end = rowPtr[row + 1];
    double sum = 0.0;
    for (index_t j = start + lane; j < end; j += 32) {
        sum += __ldg(&val[j]) * __ldg(&vec[__ldg(&cols[j])]);
    }
    // Warp reduction (order differs negligibly from serial summation).
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    }
    if (lane == 0) out[row] = sum;
}

// Row-per-thread: each thread accumulates its row in the original serial
// order. Best for short rows.
__global__ void spmvRowPerThread(const double* __restrict__ val,
                                 const index_t* __restrict__ cols,
                                 const index_t* __restrict__ rowPtr,
                                 const double* __restrict__ vec,
                                 double* __restrict__ out,
                                 const index_t numRows) {
    const index_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= numRows) return;

    double t = 0.0;
    for (index_t j = rowPtr[row]; j < rowPtr[row + 1]; ++j) {
        t += __ldg(&val[j]) * __ldg(&vec[__ldg(&cols[j])]);
    }
    out[row] = t;
}

// Launch whichever kernel suits this slice's average row length.
void launchSpmv(const double* d_val, const index_t* d_cols, const index_t* d_rowPtr,
                const double* d_vec, double* d_out, index_t localRows,
                uint64_t localNnz, cudaStream_t stream) {
    if (localRows == 0) return;
    if (localNnz == 0) {
        CUDA_CHECK(cudaMemsetAsync(d_out, 0, static_cast<size_t>(localRows) * sizeof(double), stream));
        return;
    }
    const double avgRowLen = static_cast<double>(localNnz) / static_cast<double>(localRows);
    if (avgRowLen >= 64.0) {
        const int warpsPerBlock = 8;  // 256 threads
        const index_t rowsPerBlock = warpsPerBlock;
        const unsigned blocks = static_cast<unsigned>((localRows + rowsPerBlock - 1) / rowsPerBlock);
        spmvWarpPerRow<<<blocks, warpsPerBlock * 32, 0, stream>>>(
            d_val, d_cols, d_rowPtr, d_vec, d_out, localRows);
    } else {
        const unsigned blockSize = 256;
        const unsigned blocks = static_cast<unsigned>((localRows + blockSize - 1) / blockSize);
        spmvRowPerThread<<<blocks, blockSize, 0, stream>>>(
            d_val, d_cols, d_rowPtr, d_vec, d_out, localRows);
    }
}

// Scatter one rank's slice of a contiguous array from rank 0. Uses
// MPI_Scatterv when counts fit in int, otherwise chunked send/receive.
template <typename T>
void scatterSlice(const T* full, T* local, uint64_t localCount,
                  const std::vector<int>& counts, const std::vector<int>& displs,
                  const std::vector<uint64_t>& nnzStarts, MPI_Datatype dtype, int rank, int size) {
    bool fitsInt = !nnzStarts.empty() &&
                   nnzStarts.back() <= static_cast<uint64_t>(std::numeric_limits<int>::max());
    for (int c : counts) fitsInt = fitsInt && (c >= 0);
    if (fitsInt && localCount <= static_cast<uint64_t>(std::numeric_limits<int>::max())) {
        MPI_Scatterv(const_cast<T*>(full),
                     counts.data(), displs.data(), dtype,
                     local, static_cast<int>(localCount), dtype, 0, MPI_COMM_WORLD);
        return;
    }
    // Chunked fallback (only reachable for >2^31 nonzeros on one rank).
    const uint64_t kChunk = uint64_t{1} << 28;
    if (rank == 0) {
        std::memcpy(local, full + nnzStarts[0], static_cast<size_t>(localCount) * sizeof(T));
        for (int dest = 1; dest < size; ++dest) {
            const uint64_t total = nnzStarts[dest + 1] - nnzStarts[dest];
            for (uint64_t off = 0; off < total; off += kChunk) {
                const uint64_t n = std::min(kChunk, total - off);
                MPI_Send(full + nnzStarts[dest] + off, static_cast<int>(n), dtype, dest, 77, MPI_COMM_WORLD);
            }
        }
    } else {
        uint64_t received = 0;
        while (received < localCount) {
            const uint64_t n = std::min(kChunk, localCount - received);
            MPI_Recv(local + received, static_cast<int>(n), dtype, 0, 77, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            received += n;
        }
    }
}

// ****************************************************************************
// Function: verifyResults (unchanged semantics; called on rank 0)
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
    // FUNNELED: only the main thread calls MPI; OpenMP teams do host work
    // outside MPI calls.
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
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
    if (numRows == 0 || sparsity == 0) {
        if (isRoot) printf("Invalid matrix size or sparsity\n");
        MPI_Finalize();
        return 1;
    }

    // OpenMP team size: split the node's cores evenly among local ranks.
    // (MPI_THREAD_FUNNELED keeps MPI calls on the main thread regardless.)
    const int procs = omp_get_num_procs();
    int ompThreads = std::min(64, std::max(1, procs / std::max(1, size)));
    omp_set_num_threads(ompThreads);

    // --- CUDA device selection: one GPU per rank, round-robin. ---
    int devCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&devCount));
    if (devCount == 0) {
        fprintf(stderr, "Rank %d: no CUDA device available\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    const int dev = rank % devCount;
    CUDA_CHECK(cudaSetDevice(dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    const uint64_t nItems64 = (static_cast<uint64_t>(numRows) * numRows) / sparsity;
    const index_t nItems = static_cast<index_t>(nItems64);  // offsets are 32-bit, as in the original

    if (isRoot) {
        printf("Sparse Matrix-Vector Multiplication (SpMV) Benchmark\n");
        printf("Matrix size: %u x %u\n", numRows, numRows);
        printf("Sparsity: 1 out of %u entries is non-zero\n", sparsity);
        printf("Non-zero elements: %u (%.2f%% sparse)\n",
               nItems, 100.0 * (1.0 - static_cast<double>(nItems64) / (static_cast<double>(numRows) * numRows)));
        printf("Iterations: %u\n", iterations);
        printf("Max value: %.2f\n", maxVal);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("MPI processes: %d\n", size);
        printf("OpenMP threads per process: %d\n", omp_get_max_threads());
        printf("CUDA devices: %d (using device %d: %s)\n", devCount, dev, prop.name);
        printf("Initializing data structures...\n");
    }

    // --- Build the matrix exactly as the serial code does (rank 0), then
    //     distribute row slices balanced by nonzero count. ---
    std::vector<double> h_vec(static_cast<size_t>(numRows));
    std::vector<index_t> h_rowDelimiters(static_cast<size_t>(numRows) + 1);
    std::vector<double> h_val;
    std::vector<index_t> h_cols;
    if (isRoot) {
        h_val.resize(static_cast<size_t>(nItems));
        h_cols.resize(static_cast<size_t>(nItems));
        fill(h_vec.data(), numRows, maxVal);
        fill(h_val.data(), nItems, maxVal);
        initRandomMatrix(h_cols.data(), h_rowDelimiters.data(), nItems, numRows);
    }
    MPI_Bcast(h_rowDelimiters.data(), static_cast<int>(numRows) + 1, MPI_UINT32_T, 0, MPI_COMM_WORLD);
    MPI_Bcast(h_vec.data(), static_cast<int>(numRows), MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // Row boundaries with (nearly) equal nonzero counts per rank.
    std::vector<index_t> rowStarts(static_cast<size_t>(size) + 1, 0);
    std::vector<uint64_t> nnzStarts(static_cast<size_t>(size) + 1, 0);
    for (int r = 0; r <= size; ++r) {
        if (r == 0) { rowStarts[0] = 0; continue; }
        if (r == size) { rowStarts[r] = numRows; }
        else {
            const uint64_t target = nItems64 * static_cast<uint64_t>(r) / static_cast<uint64_t>(size);
            const index_t* begin = h_rowDelimiters.data();
            const index_t* it = std::lower_bound(begin, begin + numRows + 1, static_cast<index_t>(target),
                                                 [](index_t a, index_t b) { return a < b; });
            rowStarts[r] = static_cast<index_t>(std::min<ptrdiff_t>(it - begin, numRows));
            if (rowStarts[r] < rowStarts[r - 1]) rowStarts[r] = rowStarts[r - 1];
        }
    }
    for (int r = 0; r <= size; ++r) nnzStarts[r] = h_rowDelimiters[rowStarts[r]];
    nnzStarts[size] = nItems64;

    const index_t rowBegin = rowStarts[rank];
    const index_t localRows = rowStarts[rank + 1] - rowBegin;
    const uint64_t nnzBegin = nnzStarts[rank];
    const uint64_t localNnz = nnzStarts[rank + 1] - nnzBegin;

    std::vector<int> counts(static_cast<size_t>(size)), displs(static_cast<size_t>(size));
    for (int r = 0; r < size; ++r) {
        const uint64_t c = nnzStarts[r + 1] - nnzStarts[r];
        counts[r] = (c > static_cast<uint64_t>(std::numeric_limits<int>::max()))
                        ? std::numeric_limits<int>::max() : static_cast<int>(c);
        displs[r] = static_cast<int>(nnzStarts[r]);  // valid on the Scatterv path (fits-int check inside)
    }

    std::vector<double> localVal(static_cast<size_t>(localNnz));
    std::vector<index_t> localCols(static_cast<size_t>(localNnz));
    scatterSlice<double>(h_val.data(), localVal.data(), localNnz, counts, displs, nnzStarts,
                         MPI_DOUBLE, rank, size);
    scatterSlice<index_t>(h_cols.data(), localCols.data(), localNnz, counts, displs, nnzStarts,
                          MPI_UINT32_T, rank, size);
    if (isRoot) {  // free the full copies; only rank 0's slice is retained above
        h_val.clear(); h_val.shrink_to_fit();
        h_cols.clear(); h_cols.shrink_to_fit();
    }

    // Local row pointers rebased to 0 (OpenMP-parallel; sizes are small).
    std::vector<index_t> localRowPtr(static_cast<size_t>(localRows) + 1, 0);
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i <= static_cast<int64_t>(localRows); ++i) {
        localRowPtr[static_cast<size_t>(i)] =
            static_cast<index_t>(h_rowDelimiters[rowBegin + static_cast<index_t>(i)] - nnzBegin);
    }
    h_rowDelimiters.clear(); h_rowDelimiters.shrink_to_fit();

    // --- Reference solution for validation (OpenMP over local rows). ---
    std::vector<double> localRef;
    if (validate) {
        if (isRoot) printf("Computing reference solution...\n");
        localRef.assign(static_cast<size_t>(localRows), 0.0);
#pragma omp parallel for schedule(dynamic, 64)
        for (int64_t i = 0; i < static_cast<int64_t>(localRows); ++i) {
            double* outPtr = localRef.data() + i;
            const index_t r = static_cast<index_t>(i);
            double t = 0.0;
            for (index_t j = localRowPtr[r]; j < localRowPtr[r + 1]; ++j) {
                t += localVal[j] * h_vec[localCols[j]];
            }
            *outPtr = t;
        }
    }

    // --- Stage slice + vector into pinned host buffers (OpenMP copies),
    //     then upload once; data stays resident on the GPU afterwards. ---
    double* d_val = nullptr; index_t* d_cols = nullptr; index_t* d_rowPtr = nullptr;
    double* d_vec = nullptr; double* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_val, std::max<size_t>(1, static_cast<size_t>(localNnz)) * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_cols, std::max<size_t>(1, static_cast<size_t>(localNnz)) * sizeof(index_t)));
    CUDA_CHECK(cudaMalloc(&d_rowPtr, (static_cast<size_t>(localRows) + 1) * sizeof(index_t)));
    CUDA_CHECK(cudaMalloc(&d_vec, static_cast<size_t>(numRows) * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_out, std::max<size_t>(1, static_cast<size_t>(localRows)) * sizeof(double)));

    if (localNnz > 0) {
        double* pinVal = nullptr; index_t* pinCols = nullptr;
        CUDA_CHECK(cudaHostAlloc(&pinVal, static_cast<size_t>(localNnz) * sizeof(double), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&pinCols, static_cast<size_t>(localNnz) * sizeof(index_t), cudaHostAllocDefault));
#pragma omp parallel for schedule(static)
        for (int64_t j = 0; j < static_cast<int64_t>(localNnz); ++j) {
            pinVal[j] = localVal[static_cast<size_t>(j)];
            pinCols[j] = localCols[static_cast<size_t>(j)];
        }
        CUDA_CHECK(cudaMemcpyAsync(d_val, pinVal, static_cast<size_t>(localNnz) * sizeof(double),
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_cols, pinCols, static_cast<size_t>(localNnz) * sizeof(index_t),
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaFreeHost(pinVal));
        CUDA_CHECK(cudaFreeHost(pinCols));
    }
    {
        double* pinVec = nullptr;
        CUDA_CHECK(cudaHostAlloc(&pinVec, static_cast<size_t>(numRows) * sizeof(double), cudaHostAllocDefault));
#pragma omp parallel for schedule(static)
        for (int64_t j = 0; j < static_cast<int64_t>(numRows); ++j) pinVec[j] = h_vec[static_cast<size_t>(j)];
        CUDA_CHECK(cudaMemcpyAsync(d_vec, pinVec, static_cast<size_t>(numRows) * sizeof(double),
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaFreeHost(pinVec));
    }
    CUDA_CHECK(cudaMemcpyAsync(d_rowPtr, localRowPtr.data(),
                               (static_cast<size_t>(localRows) + 1) * sizeof(index_t),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // Warm-up (untimed): first launch pays module-load / clock ramp costs.
    launchSpmv(d_val, d_cols, d_rowPtr, d_vec, d_out, localRows, localNnz, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // --- Timed iterations: pure kernel launches (no communication, the
    //     vector never changes). Barrier so all ranks time the same span. ---
    MPI_Barrier(MPI_COMM_WORLD);
    if (isRoot) printf("Computing SpMV...\n");
    const auto start = std::chrono::high_resolution_clock::now();
    for (index_t iter = 0; iter < iterations; ++iter) {
        launchSpmv(d_val, d_cols, d_rowPtr, d_vec, d_out, localRows, localNnz, stream);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto end = std::chrono::high_resolution_clock::now();
    const double localDurationMs =
        std::chrono::duration<double, std::milli>(end - start).count();
    double durationMs = 0.0;
    MPI_Reduce(&localDurationMs, &durationMs, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    // --- Gather the result (and reference) to rank 0. ---
    std::vector<double> localOut(static_cast<size_t>(localRows), 0.0);
    if (localRows > 0) {
        CUDA_CHECK(cudaMemcpy(localOut.data(), d_out,
                              static_cast<size_t>(localRows) * sizeof(double), cudaMemcpyDeviceToHost));
    }
    std::vector<int> rowCounts(static_cast<size_t>(size)), rowDispls(static_cast<size_t>(size));
    for (int r = 0; r < size; ++r) {
        rowCounts[r] = static_cast<int>(rowStarts[r + 1] - rowStarts[r]);
        rowDispls[r] = static_cast<int>(rowStarts[r]);
    }
    std::vector<double> h_out;
    std::vector<double> h_reference;
    if (isRoot) {
        h_out.assign(static_cast<size_t>(numRows), 0.0);
        if (validate) h_reference.assign(static_cast<size_t>(numRows), 0.0);
    }
    MPI_Gatherv(localOut.data(), static_cast<int>(localRows), MPI_DOUBLE,
                isRoot ? h_out.data() : nullptr, rowCounts.data(), rowDispls.data(), MPI_DOUBLE,
                0, MPI_COMM_WORLD);
    if (validate) {
        MPI_Gatherv(localRef.data(), static_cast<int>(localRows), MPI_DOUBLE,
                    isRoot ? h_reference.data() : nullptr, rowCounts.data(), rowDispls.data(),
                    MPI_DOUBLE, 0, MPI_COMM_WORLD);
    }

    if (isRoot) {
        const double secs = durationMs / 1000.0;
        const double gflops = secs > 0.0
            ? (2.0 * static_cast<double>(nItems64) * iterations) / secs / 1e9 : 0.0;
        const double avgTime = iterations > 0 ? durationMs / iterations : 0.0;
        printf("Computation time: %.3f ms\n", durationMs);
        printf("Average time per iteration: %.3f ms\n", avgTime);
        printf("Performance: %.3f GFLOPS\n", gflops);
    }

    if (printResults && isRoot) {
        print_results(h_out, "OutputVector");
    }

    int exitCode = 0;
    if (validate && isRoot) {
        printf("Validating result...\n");
        const bool valid = verifyResults(h_reference.data(), h_out.data(), numRows);
        printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
        exitCode = valid ? 0 : 1;
    }
    if (validate) MPI_Bcast(&exitCode, 1, MPI_INT, 0, MPI_COMM_WORLD);

    CUDA_CHECK(cudaFree(d_val));
    CUDA_CHECK(cudaFree(d_cols));
    CUDA_CHECK(cudaFree(d_rowPtr));
    CUDA_CHECK(cudaFree(d_vec));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaStreamDestroy(stream));
    MPI_Finalize();
    return exitCode;
}
