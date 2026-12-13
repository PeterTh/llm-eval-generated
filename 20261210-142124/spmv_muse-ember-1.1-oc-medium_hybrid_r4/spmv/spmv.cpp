// Hybrid MPI + OpenMP + CUDA SpMV benchmark.
//
// Parallel strategy (unconditional):
//   * MPI: 1D row partitioning across ranks. Row bounds are chosen so each
//     rank receives approximately nnz/num_ranks nonzeros (nnz-balanced,
//     which also isolates the dense trailing rows the generator may
//     produce). The matrix is generated exactly once, with the exact
//     original rand() call sequence, on rank 0, then distributed with
//     MPI_Bcast (row delimiters, dense vector) and MPI_Scatterv
//     (values, column indices). Results are returned with MPI_Gatherv.
//   * CUDA: one GPU per MPI rank (rank % deviceCount). The local CSR
//     slice and a full copy of the dense vector are resident on the GPU
//     for all iterations (the vector never changes between iterations in
//     the original code, so no per-iteration MPI communication or H2D
//     traffic is needed). The kernel is a warp-per-row CSR-vector scheme
//     with __ldg loads and warp-shuffle reduction; when rows are long
//     and too few to fill the GPU, several warps cooperate on each row
//     (partial sums reduced by a second kernel).
//   * OpenMP: host-side parallel preprocessing (rebasing local row
//     pointers, row-length statistics used to pick warps-per-row) and
//     the parallel CPU reference SpMV used for validation (per-row
//     summation order identical to the original serial code).
//
// This file is compiled as a CUDA source (see CMakeLists.txt) so the
// kernels live alongside the MPI/OpenMP host code; no new files.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include <mpi.h>
#include <omp.h>
#include <cuda_runtime.h>

#include "../common/results_output.hpp"

using index_t = uint32_t;

// Constants
constexpr double MAX_RELATIVE_ERROR = 0.02;

static void cudaCheck(cudaError_t err, const char* what, MPI_Comm comm) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(err));
        MPI_Abort(comm, 1);
    }
}

// ****************************************************************************
// Function: fill
// (unchanged from the original serial code: same rand() sequence)
// ****************************************************************************
void fill(double* A, const index_t n, const double maxVal) {
    for (index_t i = 0; i < n; ++i) {
        A[i] = maxVal * (rand() / (static_cast<double>(RAND_MAX) + 1.0));
    }
}

// ****************************************************************************
// Function: initRandomMatrix
// (unchanged from the original serial code: same rand() sequence, same
//  srand(8675309) seeding, so the generated matrix is bit-identical)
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
// CPU reference SpMV (original serial semantics per row, parallel over rows)
// ****************************************************************************
void spmvCpuRef(const double* __restrict__ val, const index_t* __restrict__ cols,
                const int64_t* __restrict__ rowDelimitersLocal,
                const double* __restrict__ vec, const int64_t dim, double* __restrict__ out) {
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < dim; ++i) {
        double t = 0.0;
        const int64_t begin = rowDelimitersLocal[i];
        const int64_t end = rowDelimitersLocal[i + 1];
        for (int64_t j = begin; j < end; ++j) {
            t += val[j] * vec[cols[j]];
        }
        out[i] = t;
    }
}

// ****************************************************************************
// CUDA kernels: warp-per-row CSR-vector SpMV.
// warpsPerRow warps cooperate on a row when > 1 (each handles a contiguous
// chunk of the row, warp-shuffle reduced into partials[row*WPR+sub]);
// the reduction kernel then combines the partials in order.
// ****************************************************************************
__global__ void spmvWarpPerRowKernel(const double* __restrict__ val,
                                     const index_t* __restrict__ cols,
                                     const int64_t* __restrict__ rowPtr,
                                     const double* __restrict__ vec,
                                     double* __restrict__ outOrPartials,
                                     const int numRows, const int warpsPerRow) {
    const int warpId = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warpId >= numRows * warpsPerRow) return;

    const int row = warpId / warpsPerRow;
    const int sub = warpId % warpsPerRow;

    const int64_t begin = rowPtr[row];
    const int64_t end = rowPtr[row + 1];
    const int64_t chunk = (end - begin + warpsPerRow - 1) / warpsPerRow;
    const int64_t s = begin + static_cast<int64_t>(sub) * chunk;
    const int64_t e = min(s + chunk, end);

    double sum = 0.0;
    for (int64_t j = s + lane; j < e; j += 32) {
        sum += __ldg(val + j) * __ldg(vec + __ldg(cols + j));
    }
    // Warp reduction (all lanes converge here).
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    }
    if (lane == 0) {
        outOrPartials[(warpsPerRow == 1) ? row : row * warpsPerRow + sub] = sum;
    }
}

__global__ void reducePartialsKernel(const double* __restrict__ partials,
                                     double* __restrict__ out,
                                     const int numRows, const int warpsPerRow) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= numRows) return;
    double sum = 0.0;
    const double* p = partials + static_cast<size_t>(row) * warpsPerRow;
    for (int k = 0; k < warpsPerRow; ++k) sum += p[k];
    out[row] = sum;
}

static void launchSpmv(const double* val, const index_t* cols, const int64_t* rowPtr,
                       const double* vec, double* out, double* partials,
                       const int numRows, const int warpsPerRow, MPI_Comm comm) {
    if (numRows <= 0) return;
    const int threads = 256;
    const int totalWarps = numRows * warpsPerRow;
    const int blocks = (totalWarps * 32 + threads - 1) / threads;
    double* dst = (warpsPerRow == 1) ? out : partials;
    spmvWarpPerRowKernel<<<blocks, threads>>>(val, cols, rowPtr, vec, dst, numRows, warpsPerRow);
    cudaCheck(cudaGetLastError(), "spmvWarpPerRowKernel launch", comm);
    if (warpsPerRow > 1) {
        const int rblocks = (numRows + threads - 1) / threads;
        reducePartialsKernel<<<rblocks, threads>>>(partials, out, numRows, warpsPerRow);
        cudaCheck(cudaGetLastError(), "reducePartialsKernel launch", comm);
    }
}

// ****************************************************************************
// Function: verifyResults
// (unchanged)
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
    MPI_Init(&argc, &argv);
    int rank = 0, numRanks = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &numRanks);
    const MPI_Comm comm = MPI_COMM_WORLD;
    const bool isRoot = (rank == 0);

    // One OpenMP team per rank sized to its share of the node.
    {
        int cores = static_cast<int>(std::thread::hardware_concurrency());
        if (cores <= 0) cores = omp_get_num_procs();
        const int perRank = std::max(1, cores / std::max(1, numRanks));
        omp_set_num_threads(perRank);
    }

    index_t numRows = 1024;
    index_t sparsity = 10;
    index_t iterations = 10;
    double maxVal = 1.0;
    bool validate = false;
    bool printResults = false;
    bool help = false;
    bool badOpt = false;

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
            help = true;
        } else {
            badOpt = true;
        }
    }
    if (help) {
        if (isRoot) printUsage(argv[0]);
        MPI_Finalize();
        return 0;
    }
    if (badOpt) {
        if (isRoot) {
            printUsage(argv[0]);
        }
        MPI_Finalize();
        return 1;
    }

    // Root is authoritative for scalar parameters.
    {
        index_t scalars[4] = {numRows, sparsity, iterations,
                              static_cast<index_t>(validate ? 1 : 0) | (printResults ? 2u : 0u)};
        MPI_Bcast(scalars, 4, MPI_UINT32_T, 0, comm);
        numRows = scalars[0];
        sparsity = scalars[1];
        iterations = scalars[2];
        validate = (scalars[3] & 1u) != 0;
        printResults = (scalars[3] & 2u) != 0;
        MPI_Bcast(&maxVal, 1, MPI_DOUBLE, 0, comm);
    }

    const index_t nItems = (numRows * numRows) / sparsity;

    if (isRoot) {
        printf("Sparse Matrix-Vector Multiplication (SpMV) Benchmark\n");
        printf("Matrix size: %u x %u\n", numRows, numRows);
        printf("Sparsity: 1 out of %u entries is non-zero\n", sparsity);
        printf("Non-zero elements: %u (%.2f%% sparse)\n",
               nItems, 100.0 * (1.0 - static_cast<double>(nItems) / (numRows * numRows)));
        printf("Iterations: %u\n", iterations);
        printf("Max value: %.2f\n", maxVal);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        fflush(stdout);
    }

    // ---- Generate matrix exactly as the serial code (rank 0 only) ----
    std::vector<double> h_val_full;
    std::vector<index_t> h_cols_full;
    std::vector<index_t> h_rowDelimitersFull(numRows + 1);
    std::vector<double> h_vec(numRows);

    if (isRoot) {
        h_val_full.resize(nItems);
        h_cols_full.resize(nItems);
        printf("Initializing data structures...\n");
        fflush(stdout);
        fill(h_vec.data(), numRows, maxVal);
        fill(h_val_full.data(), nItems, maxVal);
        initRandomMatrix(h_cols_full.data(), h_rowDelimitersFull.data(), nItems, numRows);
    }
    MPI_Bcast(h_rowDelimitersFull.data(), static_cast<int>(numRows + 1), MPI_UINT32_T, 0, comm);
    MPI_Bcast(h_vec.data(), static_cast<int>(numRows), MPI_DOUBLE, 0, comm);

    // ---- nnz-balanced row partition (computed identically everywhere) ----
    std::vector<index_t> rowBounds(numRanks + 1), nnzBounds(numRanks + 1);
    rowBounds[0] = 0;
    nnzBounds[0] = 0;
    for (int p = 1; p < numRanks; ++p) {
        const uint64_t target = (static_cast<uint64_t>(nItems) * static_cast<uint64_t>(p)) /
                                static_cast<uint64_t>(numRanks);
        const index_t* begin = h_rowDelimitersFull.data() + rowBounds[p - 1];
        const index_t* end = h_rowDelimitersFull.data() + numRows + 1;
        const index_t* it = std::lower_bound(begin, end, static_cast<index_t>(target));
        rowBounds[p] = static_cast<index_t>(it - h_rowDelimitersFull.data());
        nnzBounds[p] = h_rowDelimitersFull[rowBounds[p]];
    }
    rowBounds[numRanks] = numRows;
    nnzBounds[numRanks] = nItems;

    const int64_t localRows = static_cast<int64_t>(rowBounds[rank + 1] - rowBounds[rank]);
    const int64_t localNnz = static_cast<int64_t>(nnzBounds[rank + 1] - nnzBounds[rank]);
    const int64_t nnzStart = nnzBounds[rank];

    // ---- Distribute CSR values/columns ----
    std::vector<int> sendCounts(numRanks), sendDispls(numRanks);
    for (int p = 0; p < numRanks; ++p) {
        sendCounts[p] = static_cast<int>(nnzBounds[p + 1] - nnzBounds[p]);
        sendDispls[p] = static_cast<int>(nnzBounds[p]);
    }
    std::vector<double> localVal(std::max<int64_t>(1, localNnz));
    std::vector<index_t> localCols(std::max<int64_t>(1, localNnz));
    MPI_Scatterv(isRoot ? h_val_full.data() : nullptr, sendCounts.data(), sendDispls.data(),
                 MPI_DOUBLE, localVal.data(), static_cast<int>(localNnz), MPI_DOUBLE, 0, comm);
    MPI_Scatterv(isRoot ? h_cols_full.data() : nullptr, sendCounts.data(), sendDispls.data(),
                 MPI_UINT32_T, localCols.data(), static_cast<int>(localNnz), MPI_UINT32_T, 0, comm);

    if (isRoot) {
        std::vector<double>().swap(h_val_full);
        std::vector<index_t>().swap(h_cols_full);
    }

    // ---- OpenMP preprocessing: local (rebased) row pointers + stats ----
    std::vector<int64_t> localRowPtr(static_cast<size_t>(localRows) + 1);
    int64_t maxRowLen = 0;
#pragma omp parallel for reduction(max : maxRowLen) schedule(static)
    for (int64_t i = 0; i <= localRows; ++i) {
        localRowPtr[static_cast<size_t>(i)] =
            static_cast<int64_t>(h_rowDelimitersFull[rowBounds[rank] + static_cast<index_t>(i)]) - nnzStart;
        if (i < localRows) {
            maxRowLen = std::max(maxRowLen, localRowPtr[static_cast<size_t>(i + 1)] -
                                                 localRowPtr[static_cast<size_t>(i)]);
        }
    }
    std::vector<index_t>().swap(h_rowDelimitersFull);

    // ---- CUDA setup: one GPU per rank, round-robin ----
    int numGpus = 0;
    cudaCheck(cudaGetDeviceCount(&numGpus), "cudaGetDeviceCount", comm);
    if (numGpus <= 0) {
        fprintf(stderr, "No CUDA devices available\n");
        MPI_Abort(comm, 1);
    }
    const int gpuId = rank % numGpus;
    cudaCheck(cudaSetDevice(gpuId), "cudaSetDevice", comm);
    int smCount = 1;
    cudaCheck(cudaDeviceGetAttribute(&smCount, cudaDevAttrMultiProcessorCount, gpuId),
              "cudaDeviceGetAttribute", comm);

    // Pick warps-per-row: enough warps to fill the GPU, but each warp
    // should still process at least ~128 nonzeros.
    int warpsPerRow = 1;
    if (localRows > 0 && localNnz > 0) {
        const int64_t avgLen = localNnz / localRows;
        const int64_t targetWarps = static_cast<int64_t>(smCount) * 32;
        const int64_t desired = (targetWarps + localRows - 1) / localRows;
        int64_t maxByLen = 1;
        while (maxByLen * 2 <= 8 && avgLen / (maxByLen * 2) >= 128) maxByLen *= 2;
        int64_t pick = 1;
        while (pick * 2 <= std::min<int64_t>({desired, maxByLen, 8})) pick *= 2;
        warpsPerRow = static_cast<int>(pick);
    }
    (void)maxRowLen;

    double* d_val = nullptr;
    index_t* d_cols = nullptr;
    int64_t* d_rowPtr = nullptr;
    double* d_vec = nullptr;
    double* d_out = nullptr;
    double* d_partials = nullptr;

    if (localNnz > 0) {
        cudaCheck(cudaMalloc(&d_val, localNnz * sizeof(double)), "cudaMalloc val", comm);
        cudaCheck(cudaMalloc(&d_cols, localNnz * sizeof(index_t)), "cudaMalloc cols", comm);
        cudaCheck(cudaMemcpy(d_val, localVal.data(), localNnz * sizeof(double),
                             cudaMemcpyHostToDevice), "H2D val", comm);
        cudaCheck(cudaMemcpy(d_cols, localCols.data(), localNnz * sizeof(index_t),
                             cudaMemcpyHostToDevice), "H2D cols", comm);
    }
    if (localRows > 0) {
        cudaCheck(cudaMalloc(&d_rowPtr, (localRows + 1) * sizeof(int64_t)), "cudaMalloc rowPtr", comm);
        cudaCheck(cudaMemcpy(d_rowPtr, localRowPtr.data(), (localRows + 1) * sizeof(int64_t),
                             cudaMemcpyHostToDevice), "H2D rowPtr", comm);
        cudaCheck(cudaMalloc(&d_out, localRows * sizeof(double)), "cudaMalloc out", comm);
        if (warpsPerRow > 1) {
            cudaCheck(cudaMalloc(&d_partials, localRows * warpsPerRow * sizeof(double)),
                      "cudaMalloc partials", comm);
        }
    }
    if (numRows > 0) {
        cudaCheck(cudaMalloc(&d_vec, numRows * sizeof(double)), "cudaMalloc vec", comm);
        cudaCheck(cudaMemcpy(d_vec, h_vec.data(), numRows * sizeof(double),
                             cudaMemcpyHostToDevice), "H2D vec", comm);
    }
    cudaCheck(cudaDeviceSynchronize(), "setup synchronize", comm);

    // Warm-up (untimed): module load, first-touch, clocks.
    if (localRows > 0) {
        launchSpmv(d_val, d_cols, d_rowPtr, d_vec, d_out, d_partials,
                   static_cast<int>(localRows), warpsPerRow, comm);
        cudaCheck(cudaDeviceSynchronize(), "warmup synchronize", comm);
    }

    // ---- Timed iterations: pure local GPU work, no communication ----
    if (isRoot) {
        printf("Computing SpMV...\n");
        fflush(stdout);
    }
    MPI_Barrier(comm);
    const auto start = std::chrono::high_resolution_clock::now();
    for (index_t iter = 0; iter < iterations; ++iter) {
        launchSpmv(d_val, d_cols, d_rowPtr, d_vec, d_out, d_partials,
                   static_cast<int>(localRows), warpsPerRow, comm);
    }
    cudaCheck(cudaDeviceSynchronize(), "timed synchronize", comm);
    const auto end = std::chrono::high_resolution_clock::now();
    const double localMs = std::chrono::duration<double, std::milli>(end - start).count();

    double globalMs = localMs;
    MPI_Reduce(&localMs, &globalMs, 1, MPI_DOUBLE, MPI_MAX, 0, comm);

    if (isRoot) {
        const double seconds = globalMs / 1000.0;
        const double gflops = (seconds > 0.0)
            ? (2.0 * static_cast<double>(nItems) * iterations) / seconds / 1e9
            : 0.0;
        const double avgTime = (iterations > 0)
            ? globalMs / static_cast<double>(iterations) : 0.0;
        printf("Computation time: %.3f ms\n", globalMs);
        printf("Average time per iteration: %.3f ms\n", avgTime);
        printf("Performance: %.3f GFLOPS\n", gflops);
        fflush(stdout);
    }

    // ---- Gather results back to rank 0 (untimed, as in the original) ----
    std::vector<double> localOut(std::max<int64_t>(1, localRows), 0.0);
    if (localRows > 0) {
        cudaCheck(cudaMemcpy(localOut.data(), d_out, localRows * sizeof(double),
                             cudaMemcpyDeviceToHost), "D2H out", comm);
    }

    std::vector<double> localRef;
    if (validate) {
        localRef.assign(static_cast<size_t>(std::max<int64_t>(1, localRows)), 0.0);
        spmvCpuRef(localVal.data(), localCols.data(), localRowPtr.data(),
                   h_vec.data(), localRows, localRef.data());
    }

    std::vector<double> fullOut;
    std::vector<double> fullRef;
    if ((printResults || validate) && isRoot) {
        fullOut.assign(numRows, 0.0);
        if (validate) fullRef.assign(numRows, 0.0);
    }
    if (printResults || validate) {
        std::vector<int> recvCounts(numRanks), recvDispls(numRanks);
        for (int p = 0; p < numRanks; ++p) {
            recvCounts[p] = static_cast<int>(rowBounds[p + 1] - rowBounds[p]);
            recvDispls[p] = static_cast<int>(rowBounds[p]);
        }
        MPI_Gatherv(isRoot ? localOut.data() : localOut.data(),
                    static_cast<int>(localRows), MPI_DOUBLE,
                    isRoot ? fullOut.data() : nullptr, recvCounts.data(), recvDispls.data(),
                    MPI_DOUBLE, 0, comm);
        if (validate) {
            MPI_Gatherv(localRef.data(), static_cast<int>(localRows), MPI_DOUBLE,
                        isRoot ? fullRef.data() : nullptr, recvCounts.data(), recvDispls.data(),
                        MPI_DOUBLE, 0, comm);
        }
    }

    if (isRoot && printResults) {
        print_results(fullOut, "OutputVector");
    }

    int validInt = 1;
    if (validate) {
        bool valid = true;
        if (isRoot) {
            printf("Validating result...\n");
            valid = verifyResults(fullRef.data(), fullOut.data(), numRows);
            if (valid) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
            }
            fflush(stdout);
        }
        validInt = valid ? 1 : 0;
        MPI_Bcast(&validInt, 1, MPI_INT, 0, comm);
    }

    // ---- Cleanup ----
    if (d_val) cudaFree(d_val);
    if (d_cols) cudaFree(d_cols);
    if (d_rowPtr) cudaFree(d_rowPtr);
    if (d_vec) cudaFree(d_vec);
    if (d_out) cudaFree(d_out);
    if (d_partials) cudaFree(d_partials);

    MPI_Finalize();
    return validate ? (validInt ? 0 : 1) : 0;
}
