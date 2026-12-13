// Hybrid MPI + OpenMP + CUDA SpMV (CSR, double precision).
//
// Parallelisation strategy (unconditional):
//   * MPI:   the matrix rows are partitioned (contiguous, near-equal row
//            counts) over ranks.  Each rank owns one GPU and the CSR slice
//            for its rows only.  The dense vector is invariant across
//            iterations (exactly as in the original code), so it is
//            generated identically on every rank and uploaded once; no
//            per-iteration halo exchange is required.  Results are
//            gathered once at the end (only for printing/validation).
//   * CUDA:  one GPU per MPI rank (rank % deviceCount).  The local CSR
//            slice is uploaded once and every iteration is a single
//            device kernel launch.  Kernel shape is chosen from the
//            average row length: thread-per-row (short rows),
//            warp-per-row with shuffle reduction (medium rows), or
//            block-per-row (long rows).  Vec/cols/vals are read via
//            __ldg (texture path), which suits the read-only, reused
//            data and the random gather into the dense vector.
//   * OpenMP: host-side work -- the CPU reference SpMV and result
//            verification used for validation, and initialisation of
//            host buffers -- runs on all cores of the rank's node.
//            (The timed loop itself is GPU-resident; host threads are
//            not on the critical path.)
//
// Semantics / data generation are bit-for-bit identical to the original
// serial program: the original used glibc rand() with the default seed
// (1) for the vector/values and srand(8675309) for the matrix pattern.
// GlibcRand below reproduces that exact sequence (verified against
// rand()) with O(1) cheap steps, so each rank can fast-forward the
// sequence to its slice and generate *only its own rows* without any
// communication, while producing exactly the same global matrix,
// vector and values as the serial code.
#include <algorithm>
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

// ---------------------------------------------------------------------------
// Exact, fast replica of glibc rand() (TYPE_3 additive feedback generator).
// Sequence: s[n] = s[n-31] + s[n-3] (mod 2^32), output = s[n] >> 1,
// with the standard 310-output warm-up.  Verified identical to rand()
// for the seeds used by the original program.
// ---------------------------------------------------------------------------
struct GlibcRand {
    uint32_t ring[31];
    uint32_t pos;  // slot of s[n-31] / store slot for next s[n]
    explicit GlibcRand(uint32_t seed) {
        if (seed == 0) seed = 1;
        uint32_t s[344];
        s[0] = seed;
        for (int i = 1; i < 31; ++i) {
            const int32_t prev = static_cast<int32_t>(s[i - 1]);
            int32_t w = 16807 * (prev % 127773) - 2836 * (prev / 127773);
            if (w < 0) w += 2147483647;
            s[i] = static_cast<uint32_t>(w);
        }
        s[31] = s[0];
        s[32] = s[1];
        s[33] = s[2];
        for (int i = 34; i < 344; ++i) s[i] = s[i - 31] + s[i - 3];
        for (int i = 313; i < 344; ++i) ring[i % 31] = s[i];
        pos = 344 % 31;  // next index n = 344 -> slot n % 31 = 3
    }
    uint32_t next() {
        const uint32_t slotM3 = (pos >= 3) ? (pos - 3) : (pos + 28);
        const uint32_t v = ring[pos] + ring[slotM3];
        ring[pos] = v;
        pos = (pos == 30) ? 0 : (pos + 1);
        return v >> 1;
    }
    void skip(uint64_t k) {
        while (k--) (void)next();
    }
};

// ---------------------------------------------------------------------------
// CUDA kernels (compiled by nvcc via the LANGUAGE CUDA source property).
// ---------------------------------------------------------------------------
__global__ void spmvThreadPerRow(const double* __restrict__ val,
                                 const uint32_t* __restrict__ cols,
                                 const uint32_t* __restrict__ rowPtr,
                                 const double* __restrict__ vec,
                                 double* __restrict__ out,
                                 const uint32_t rows) {
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    double t = 0.0;
    for (uint32_t j = rowPtr[row]; j < rowPtr[row + 1]; ++j) {
        t += __ldg(val + j) * __ldg(vec + __ldg(cols + j));
    }
    out[row] = t;
}

__global__ void spmvWarpPerRow(const double* __restrict__ val,
                               const uint32_t* __restrict__ cols,
                               const uint32_t* __restrict__ rowPtr,
                               const double* __restrict__ vec,
                               double* __restrict__ out,
                               const uint32_t rows) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (row >= rows) return;
    const uint32_t start = rowPtr[row];
    const uint32_t end = rowPtr[row + 1];
    double t = 0.0;
    for (uint32_t j = start + lane; j < end; j += 32u) {
        t += __ldg(val + j) * __ldg(vec + __ldg(cols + j));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        t += __shfl_down_sync(0xffffffffu, t, off);
    }
    if (lane == 0) out[row] = t;
}

__global__ void spmvBlockPerRow(const double* __restrict__ val,
                                const uint32_t* __restrict__ cols,
                                const uint32_t* __restrict__ rowPtr,
                                const double* __restrict__ vec,
                                double* __restrict__ out,
                                const uint32_t rows) {
    __shared__ double warpSums[8];
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t start = rowPtr[row];
    const uint32_t end = rowPtr[row + 1];
    double t = 0.0;
    for (uint32_t j = start + threadIdx.x; j < end; j += blockDim.x) {
        t += __ldg(val + j) * __ldg(vec + __ldg(cols + j));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        t += __shfl_down_sync(0xffffffffu, t, off);
    }
    if (lane == 0) warpSums[warp] = t;
    __syncthreads();
    if (warp == 0) {
        t = (lane < 8u) ? warpSums[lane] : 0.0;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            t += __shfl_down_sync(0xffffffffu, t, off);
        }
        if (lane == 0) out[row] = t;
    }
}

// ---------------------------------------------------------------------------
// CPU reference SpMV for validation (OpenMP-parallel over rows; each row
// summed sequentially exactly as in the original code).
// ---------------------------------------------------------------------------
void spmvCpuLocal(const double* val, const index_t* cols, const index_t* rowDelimiters,
                  const double* vec, const index_t localRows, double* out) {
#pragma omp parallel for schedule(static)
    for (index_t i = 0; i < localRows; ++i) {
        double t = 0.0;
        for (index_t j = rowDelimiters[i]; j < rowDelimiters[i + 1]; ++j) {
            t += val[j] * vec[cols[j]];
        }
        out[i] = t;
    }
}

// Parallel local verification; returns number of violating rows (0 = ok).
int verifyLocal(const double* reference, const double* result, const index_t size) {
    int bad = 0;
#pragma omp parallel for reduction(+ : bad) schedule(static)
    for (index_t i = 0; i < size; ++i) {
        const double ref = reference[i];
        const double res = result[i];
        bool fail;
        if (std::abs(ref) < 1e-10) {
            fail = std::abs(res) > MAX_RELATIVE_ERROR;
        } else {
            fail = std::abs((res - ref) / ref) > MAX_RELATIVE_ERROR;
        }
        if (fail) bad += 1;
    }
    return bad;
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
    if (numRows == 0 || sparsity == 0) {
        printf("Invalid matrix size / sparsity\n");
        return 1;
    }

    MPI_Init(&argc, &argv);
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    const bool isRoot = (rank == 0);

    const uint64_t dim = numRows;
    const uint64_t totalCells = dim * dim;
    const uint64_t nItems64 = totalCells / sparsity;
    const index_t nItems = static_cast<index_t>(nItems64);

    // Balanced contiguous row partition across MPI ranks.
    const index_t base = numRows / static_cast<index_t>(size);
    const index_t rem = numRows % static_cast<index_t>(size);
    const index_t rowStart = static_cast<index_t>(rank) * base +
                             std::min<index_t>(static_cast<index_t>(rank), rem);
    const index_t localRows = base + (static_cast<index_t>(rank) < rem ? 1 : 0);

    if (isRoot) {
        printf("Sparse Matrix-Vector Multiplication (SpMV) Benchmark\n");
        printf("Matrix size: %u x %u\n", numRows, numRows);
        printf("Sparsity: 1 out of %u entries is non-zero\n", sparsity);
        printf("Non-zero elements: %u (%.2f%% sparse)\n",
               nItems, 100.0 * (1.0 - static_cast<double>(nItems64) / static_cast<double>(totalCells)));
        printf("Iterations: %u\n", iterations);
        printf("Max value: %.2f\n", maxVal);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("MPI ranks: %d, OpenMP threads/rank: %d\n", size, omp_get_max_threads());
        fflush(stdout);
    }

    // ---- Generate the dense vector identically on every rank -------------
    // Original: fill() with rand() under the default seed (1).
    std::vector<double> h_vec(numRows);
    {
        GlibcRand rng(1);
        for (index_t i = 0; i < numRows; ++i) {
            h_vec[i] = maxVal * (rng.next() / (static_cast<double>(RAND_MAX) + 1.0));
        }
    }

    // ---- Generate this rank's CSR rows -----------------------------------
    // Replay the pattern generator (seed 8675309) over preceding rows
    // (counting only), then generate/store only the local rows.  This
    // yields exactly the corresponding slice of the serial matrix.
    std::vector<index_t> h_cols;
    std::vector<index_t> h_rowDelimiters;
    h_rowDelimiters.assign(static_cast<size_t>(localRows) + 1, 0);
    uint64_t globalNnzStart = 0;
    {
        GlibcRand rng(8675309);
        const double prob =
            static_cast<double>(nItems64) / static_cast<double>(totalCells);
        // Exact integer equivalent of the original double predicate
        // (rand()/RAND_MAX <= prob): largest rand() output satisfying it,
        // found by binary search using the identical FP operations.
        uint32_t randThr = 0;
        {
            uint32_t lo = 0, hi = static_cast<uint32_t>(RAND_MAX);
            while (lo < hi) {
                const uint32_t mid = lo + (hi - lo + 1) / 2;
                if (static_cast<double>(mid) / RAND_MAX <= prob) lo = mid;
                else hi = mid - 1;
            }
            randThr = lo;
        }
        uint64_t nnzAssigned = 0;
        bool fillRemaining = false;
        uint64_t pos = 0;  // global cell index

        const uint64_t approx = (localRows > 0)
            ? (nItems64 * localRows) / dim + 1024
            : 0;
        h_cols.reserve(static_cast<size_t>(std::min<uint64_t>(approx, nItems64)));

        // Replay preceding rows (counting only, no storage).
        const uint64_t startCell = static_cast<uint64_t>(rowStart) * dim;
        while (pos < startCell) {
            if (!fillRemaining &&
                (totalCells - pos) <= (nItems64 - nnzAssigned)) {
                fillRemaining = true;
            }
            if (fillRemaining) {
                nnzAssigned += (startCell - pos);
                pos = startCell;
                break;
            }
            const uint32_t r = rng.next();
            if (nnzAssigned < nItems64 && r <= randThr) ++nnzAssigned;
            ++pos;
        }
        globalNnzStart = nnzAssigned;

        // Generate and store local rows.
        for (index_t li = 0; li < localRows; ++li) {
            h_rowDelimiters[li] = static_cast<index_t>(h_cols.size());
            for (index_t j = 0; j < numRows; ++j, ++pos) {
                if (!fillRemaining &&
                    (totalCells - pos) <= (nItems64 - nnzAssigned)) {
                    fillRemaining = true;
                }
                const uint32_t r = rng.next();
                if (fillRemaining ||
                    (nnzAssigned < nItems64 && r <= randThr)) {
                    h_cols.push_back(j);
                    ++nnzAssigned;
                }
            }
        }
        if (localRows > 0) {
            h_rowDelimiters[localRows] = static_cast<index_t>(h_cols.size());
        }
    }
    const index_t localNnz = static_cast<index_t>(h_cols.size());

    // ---- Generate this rank's nonzero values ------------------------------
    // Original: fill(h_val) continues the seed-1 sequence after h_vec.
    std::vector<double> h_val(h_cols.size());
    {
        GlibcRand rng(1);
        rng.skip(static_cast<uint64_t>(numRows) + globalNnzStart);
        for (size_t i = 0; i < h_val.size(); ++i) {
            h_val[i] = maxVal * (rng.next() / (static_cast<double>(RAND_MAX) + 1.0));
        }
    }

    // ---- GPU setup: one device per rank -----------------------------------
    int deviceCount = 0;
    cudaGetDeviceCount(&deviceCount);
    if (deviceCount <= 0) {
        if (isRoot) printf("Validation: FAILED (no CUDA device visible)\n");
        MPI_Finalize();
        return 1;
    }
    const int device = rank % deviceCount;
    cudaSetDevice(device);

    double* d_val = nullptr;
    uint32_t* d_cols = nullptr;
    uint32_t* d_rowPtr = nullptr;
    double* d_vec = nullptr;
    double* d_out = nullptr;
    const size_t nnzAlloc = std::max<size_t>(h_val.size(), 1);
    const size_t rowsAlloc = std::max<size_t>(localRows, 1);
    cudaMalloc(&d_val, nnzAlloc * sizeof(double));
    cudaMalloc(&d_cols, nnzAlloc * sizeof(uint32_t));
    cudaMalloc(&d_rowPtr, (rowsAlloc + 1) * sizeof(uint32_t));
    cudaMalloc(&d_vec, static_cast<size_t>(numRows) * sizeof(double));
    cudaMalloc(&d_out, rowsAlloc * sizeof(double));
    if (!h_val.empty())
        cudaMemcpy(d_val, h_val.data(), h_val.size() * sizeof(double), cudaMemcpyHostToDevice);
    if (!h_cols.empty())
        cudaMemcpy(d_cols, h_cols.data(), h_cols.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_rowPtr, h_rowDelimiters.data(),
               (static_cast<size_t>(localRows) + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_vec, h_vec.data(), static_cast<size_t>(numRows) * sizeof(double),
               cudaMemcpyHostToDevice);

    // Kernel selection from average row length.
    const double avgNnz = (localRows > 0)
        ? static_cast<double>(localNnz) / static_cast<double>(localRows) : 0.0;
    enum KernelKind { THREAD_ROW, WARP_ROW, BLOCK_ROW } kind;
    if (avgNnz < 32.0) kind = THREAD_ROW;
    else if (avgNnz <= 1024.0) kind = WARP_ROW;
    else kind = BLOCK_ROW;

    auto launch = [&]() {
        if (localRows == 0) return;
        if (kind == THREAD_ROW) {
            const uint32_t threads = 256;
            const uint32_t blocks = (localRows + threads - 1) / threads;
            spmvThreadPerRow<<<blocks, threads>>>(d_val, d_cols, d_rowPtr, d_vec, d_out, localRows);
        } else if (kind == WARP_ROW) {
            const uint32_t threads = 256;  // 8 warps per block
            const uint32_t blocks = (localRows + 7) / 8;
            spmvWarpPerRow<<<blocks, threads>>>(d_val, d_cols, d_rowPtr, d_vec, d_out, localRows);
        } else {
            spmvBlockPerRow<<<localRows, 256>>>(d_val, d_cols, d_rowPtr, d_vec, d_out, localRows);
        }
    };

    // Warm-up (kernel module load etc.) outside the timed region.
    if (iterations > 0 && localRows > 0) {
        launch();
        cudaDeviceSynchronize();
    }

    if (isRoot) printf("Computing SpMV...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    const auto t0 = std::chrono::high_resolution_clock::now();
    for (index_t iter = 0; iter < iterations; ++iter) launch();
    cudaDeviceSynchronize();
    MPI_Barrier(MPI_COMM_WORLD);
    const auto t1 = std::chrono::high_resolution_clock::now();
    const double localElapsedMs =
        std::chrono::duration<double, std::milli>(t1 - t0).count();
    double elapsedMs = 0.0;
    MPI_Reduce(&localElapsedMs, &elapsedMs, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    // Copy local result back once (pinned staging for the gather).
    double* h_outPinned = nullptr;
    cudaHostAlloc(&h_outPinned, rowsAlloc * sizeof(double), cudaHostAllocDefault);
    std::vector<double> h_outLocal(localRows);
    if (localRows > 0) {
        cudaMemcpy(h_outPinned, d_out, static_cast<size_t>(localRows) * sizeof(double),
                   cudaMemcpyDeviceToHost);
        h_outLocal.assign(h_outPinned, h_outPinned + localRows);
    }
    cudaFree(d_val);
    cudaFree(d_cols);
    cudaFree(d_rowPtr);
    cudaFree(d_vec);
    cudaFree(d_out);
    cudaFreeHost(h_outPinned);

    // Gather full output on rank 0 (only needed for -r / reporting).
    std::vector<double> h_outGlobal;
    std::vector<int> recvCounts(size), displs(size);
    for (int r = 0; r < size; ++r) {
        const index_t rs = static_cast<index_t>(r) * base +
                           std::min<index_t>(static_cast<index_t>(r), rem);
        const index_t rc = base + (r < static_cast<int>(rem) ? 1 : 0);
        recvCounts[r] = static_cast<int>(rc);
        displs[r] = static_cast<int>(rs);
    }
    if (isRoot) h_outGlobal.assign(numRows, 0.0);
    MPI_Gatherv(h_outLocal.data(), static_cast<int>(localRows), MPI_DOUBLE,
                h_outGlobal.data(), recvCounts.data(), displs.data(), MPI_DOUBLE, 0,
                MPI_COMM_WORLD);

    if (isRoot) {
        const double secs = std::max(elapsedMs / 1000.0, 1e-12);
        const double gflops = iterations > 0
            ? (2.0 * static_cast<double>(nItems64) * iterations) / secs / 1e9 : 0.0;
        const double avgTime = iterations > 0
            ? elapsedMs / static_cast<double>(iterations) : 0.0;
        printf("Computation time: %.3f ms\n", elapsedMs);
        printf("Average time per iteration: %.3f ms\n", avgTime);
        printf("Performance: %.3f GFLOPS\n", gflops);
        fflush(stdout);
    }

    if (printResults && isRoot) {
        print_results(h_outGlobal, "OutputVector");
    }

    int exitCode = 0;
    if (validate) {
        // Local OpenMP reference + verification, reduced across ranks.
        std::vector<double> h_reference(localRows);
        spmvCpuLocal(h_val.data(), h_cols.data(), h_rowDelimiters.data(),
                     h_vec.data(), localRows, h_reference.data());
        const int localBad = verifyLocal(h_reference.data(), h_outLocal.data(), localRows);
        int totalBad = 0;
        MPI_Allreduce(&localBad, &totalBad, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        const bool valid = (totalBad == 0);
        if (isRoot) {
            if (valid) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED (%d rows)\n", totalBad);
            }
            fflush(stdout);
        }
        exitCode = valid ? 0 : 1;
    }

    MPI_Finalize();
    return exitCode;
}
