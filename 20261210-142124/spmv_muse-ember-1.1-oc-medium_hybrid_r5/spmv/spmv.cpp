// Hybrid MPI + OpenMP + CUDA SpMV (CSR, double precision).
//
//  * MPI: one rank per GPU. Rows are partitioned contiguously balancing
//    nonzeros (not rows). The dense vector x is broadcast once, each rank
//    receives only its CSR slice (MPI_Scatterv), and y is gathered once
//    (MPI_Gatherv) -- SpMV iterations therefore need no communication.
//  * OpenMP: host threads build the GPU segment decomposition in parallel
//    and compute the (host) reference solution for validation in parallel.
//  * CUDA: each warp processes one CSR segment (rows split into <=256-nnz
//    segments), giving coalesced val/col loads and balanced work even for
//    long/irregular rows; multi-segment rows are reduced by a second kernel.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>
#include <mpi.h>
#include <omp.h>

#include "../common/results_output.hpp"

using index_t = uint32_t;
constexpr double MAX_RELATIVE_ERROR = 0.02;
constexpr index_t SEG_TARGET = 256;  // max nnz per warp segment

struct Segment {
    index_t row;    // local row
    index_t start;  // first nnz (local offset)
    index_t end;    // one past last nnz
};

__global__ void spmvSegmentKernel(const double* __restrict__ val,
                                  const index_t* __restrict__ cols,
                                  const double* __restrict__ x,
                                  const Segment* __restrict__ segs,
                                  const index_t* __restrict__ segRowPtr,
                                  index_t nSeg, double* __restrict__ partials,
                                  double* __restrict__ out) {
    const int lane = threadIdx.x & 31;
    const index_t segId = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (segId >= nSeg) return;
    const Segment s = segs[segId];
    double t = 0.0;
    for (index_t j = s.start + lane; j < s.end; j += 32) {
        t += val[j] * __ldg(&x[cols[j]]);
    }
    // Deterministic warp reduction.
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        t += __shfl_down_sync(0xffffffffu, t, off);
    if (lane == 0) {
        if (segRowPtr[s.row + 1] - segRowPtr[s.row] <= 1)
            out[s.row] = t;        // single segment: final result
        else
            partials[segId] = t;   // consumed by reduction kernel
    }
}

__global__ void reduceSegmentsKernel(const index_t* __restrict__ segRowPtr,
                                     const double* __restrict__ partials,
                                     index_t nRows, double* __restrict__ out) {
    const index_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= nRows) return;
    const index_t b = segRowPtr[row], e = segRowPtr[row + 1];
    if (e - b <= 1) return;
    double t = 0.0;
    for (index_t s = b; s < e; ++s) t += partials[s];
    out[row] = t;
}

void fill(double* A, const index_t n, const double maxVal) {
    for (index_t i = 0; i < n; ++i)
        A[i] = maxVal * (rand() / (static_cast<double>(RAND_MAX) + 1.0));
}

// Exact original matrix generation (same seed/call order => identical matrix).
void initRandomMatrix(index_t* cols, index_t* rowDelimiters, const index_t n,
                      const index_t dim) {
    index_t nnzAssigned = 0;
    double prob = static_cast<double>(n) / (static_cast<double>(dim) * static_cast<double>(dim));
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

bool verifyResults(const double* reference, const double* result, const index_t size) {
    for (index_t i = 0; i < size; ++i) {
        const double ref = reference[i], res = result[i];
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

#define CUDACHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    if (rank == 0) fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); \
    MPI_Abort(MPI_COMM_WORLD, 1); } } while (0)

int main(int argc, char** argv) {
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    index_t numRows = 1024, sparsity = 10, iterations = 10;
    double maxVal = 1.0;
    bool validate = false, printResults = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) numRows = (index_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "-s") == 0 && i + 1 < argc) sparsity = (index_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "-i") == 0 && i + 1 < argc) iterations = (index_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "-m") == 0 && i + 1 < argc) maxVal = atof(argv[++i]);
        else if (strcmp(argv[i], "-v") == 0) validate = true;
        else if (strcmp(argv[i], "-r") == 0) printResults = true;
        else if (strcmp(argv[i], "-h") == 0) { if (rank == 0) printUsage(argv[0]); MPI_Finalize(); return 0; }
        else { if (rank == 0) { printf("Unknown option: %s\n", argv[i]); printUsage(argv[0]); } MPI_Finalize(); return 1; }
    }
    if (sparsity == 0) sparsity = 1;
    const index_t nItems = (index_t)(((uint64_t)numRows * numRows) / sparsity);

    int nDev = 0;
    CUDACHECK(cudaGetDeviceCount(&nDev));
    if (nDev == 0) { if (rank == 0) fprintf(stderr, "No CUDA device available\n"); MPI_Abort(MPI_COMM_WORLD, 1); }
    const int dev = rank % nDev;
    CUDACHECK(cudaSetDevice(dev));

    if (rank == 0) {
        printf("Sparse Matrix-Vector Multiplication (SpMV) Benchmark\n");
        printf("Matrix size: %u x %u\n", numRows, numRows);
        printf("Sparsity: 1 out of %u entries is non-zero\n", sparsity);
        printf("Non-zero elements: %u (%.2f%% sparse)\n", nItems,
               100.0 * (1.0 - (double)nItems / ((double)numRows * numRows)));
        printf("Iterations: %u\n", iterations);
        printf("Max value: %.2f\n", maxVal);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("MPI ranks: %d, OpenMP threads/rank: %d, GPUs: %d (rank%%GPUs)\n",
               size, omp_get_max_threads(), nDev);
        printf("Initializing data structures...\n");
        fflush(stdout);
    }

    // Rank 0 builds the full problem with the exact original RNG sequence;
    // every rank then receives only what it needs.
    std::vector<double> h_vec(numRows);
    std::vector<index_t> h_rowDelim((size_t)numRows + 1);
    std::vector<double> full_val;
    std::vector<index_t> full_cols;
    if (rank == 0) {
        full_val.resize(nItems);
        full_cols.resize(nItems);
        fill(h_vec.data(), numRows, maxVal);
        fill(full_val.data(), nItems, maxVal);
        initRandomMatrix(full_cols.data(), h_rowDelim.data(), nItems, numRows);
    }
    MPI_Bcast(h_vec.data(), (int)numRows, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(h_rowDelim.data(), (int)numRows + 1, MPI_UNSIGNED, 0, MPI_COMM_WORLD);

    // Balanced-by-nnz contiguous row partition.
    std::vector<index_t> rowOfRank((size_t)size + 1, 0);
    {
        const double target = size ? (double)nItems / size : 0.0;
        index_t r = 0;
        for (int p = 0; p < size; ++p) {
            rowOfRank[p] = r;
            if (p == size - 1) { r = numRows; break; }
            const double thresh = h_rowDelim[r] + target * (p + 1) - (double)h_rowDelim[0];
            // Advance while next row still leaves us below the ideal split.
            while (r < numRows && (double)h_rowDelim[r] < thresh) ++r;
            if (r < rowOfRank[p]) r = rowOfRank[p];
        }
        rowOfRank[size] = numRows;
        // Fix potential overshoot of the last interior boundary.
        for (int p = 1; p < size; ++p)
            if (rowOfRank[p] > numRows) rowOfRank[p] = numRows;
    }
    const index_t r0 = rowOfRank[rank], r1 = rowOfRank[rank + 1];
    const index_t localRows = r1 - r0;
    const index_t nnz0 = localRows ? h_rowDelim[r0] : (r0 <= numRows ? h_rowDelim[r0] : nItems);
    const index_t nnz1 = h_rowDelim[r1];
    const index_t localNnz = nnz1 - nnz0;

    std::vector<int> nnzCnt(size), nnzDisp(size), rowCnt(size), rowDisp(size);
    for (int p = 0; p < size; ++p) {
        nnzCnt[p] = (int)(h_rowDelim[rowOfRank[p + 1]] - h_rowDelim[rowOfRank[p]]);
        nnzDisp[p] = p ? nnzDisp[p-1] + nnzCnt[p-1] : 0;
        rowCnt[p] = (int)(rowOfRank[p + 1] - rowOfRank[p]);
        rowDisp[p] = (int)rowOfRank[p];
    }

    std::vector<double> h_val(localNnz);
    std::vector<index_t> h_cols(localNnz);
    MPI_Scatterv(rank == 0 ? full_val.data() : nullptr, nnzCnt.data(), nnzDisp.data(), MPI_DOUBLE,
                 h_val.data(), (int)localNnz, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Scatterv(rank == 0 ? full_cols.data() : nullptr, nnzCnt.data(), nnzDisp.data(), MPI_UNSIGNED,
                 h_cols.data(), (int)localNnz, MPI_UNSIGNED, 0, MPI_COMM_WORLD);
    full_val.clear(); full_val.shrink_to_fit();
    full_cols.clear(); full_cols.shrink_to_fit();

    // Segment decomposition (OpenMP): count, prefix-sum, fill in parallel.
    std::vector<index_t> segRowPtr((size_t)localRows + 1, 0);
    #pragma omp parallel for schedule(static)
    for (index_t i = 0; i < localRows; ++i) {
        index_t len = h_rowDelim[r0 + i + 1] - h_rowDelim[r0 + i];
        segRowPtr[i + 1] = len ? (len + SEG_TARGET - 1) / SEG_TARGET : 1;
    }
    for (index_t i = 0; i < localRows; ++i) segRowPtr[i + 1] += segRowPtr[i];
    const index_t nSeg = segRowPtr[localRows];
    std::vector<Segment> h_segs(nSeg);
    #pragma omp parallel for schedule(static)
    for (index_t i = 0; i < localRows; ++i) {
        index_t base = h_rowDelim[r0 + i] - nnz0;
        index_t len = h_rowDelim[r0 + i + 1] - h_rowDelim[r0 + i];
        index_t s = segRowPtr[i];
        index_t pos = 0;
        if (len == 0) {
            h_segs[s] = {i, base, base};
        } else {
            while (pos < len) {
                index_t take = len - pos < SEG_TARGET ? len - pos : SEG_TARGET;
                h_segs[s++] = {i, base + pos, base + pos + take};
                pos += take;
            }
        }
    }

    // Host reference for validation (OpenMP over local rows, sequential per row).
    std::vector<double> h_ref_local(localRows, 0.0);
    if (validate) {
        if (rank == 0) printf("Computing reference solution...\n");
        #pragma omp parallel for schedule(dynamic, 512)
        for (index_t i = 0; i < localRows; ++i) {
            double t = 0.0;
            for (index_t j = h_rowDelim[r0+i]-nnz0; j < h_rowDelim[r0+i+1]-nnz0; ++j)
                t += h_val[j] * h_vec[h_cols[j]];
            h_ref_local[i] = t;
        }
    }

    // Device buffers (at least 1 element to allow zero-sized partitions).
    double *d_val=nullptr, *d_x=nullptr, *d_out=nullptr, *d_part=nullptr;
    index_t *d_cols=nullptr, *d_segRowPtr=nullptr;
    Segment *d_segs=nullptr;
    CUDACHECK(cudaMalloc(&d_val, sizeof(double) * (localNnz ? localNnz : 1)));
    CUDACHECK(cudaMalloc(&d_cols, sizeof(index_t) * (localNnz ? localNnz : 1)));
    CUDACHECK(cudaMalloc(&d_x, sizeof(double) * (numRows ? numRows : 1)));
    CUDACHECK(cudaMalloc(&d_out, sizeof(double) * (localRows ? localRows : 1)));
    CUDACHECK(cudaMalloc(&d_part, sizeof(double) * (nSeg ? nSeg : 1)));
    CUDACHECK(cudaMalloc(&d_segs, sizeof(Segment) * (nSeg ? nSeg : 1)));
    CUDACHECK(cudaMalloc(&d_segRowPtr, sizeof(index_t) * ((size_t)localRows + 1)));
    if (localNnz) {
        CUDACHECK(cudaMemcpy(d_val, h_val.data(), sizeof(double)*localNnz, cudaMemcpyHostToDevice));
        CUDACHECK(cudaMemcpy(d_cols, h_cols.data(), sizeof(index_t)*localNnz, cudaMemcpyHostToDevice));
    }
    CUDACHECK(cudaMemcpy(d_x, h_vec.data(), sizeof(double)*numRows, cudaMemcpyHostToDevice));
    CUDACHECK(cudaMemcpy(d_segs, h_segs.data(), sizeof(Segment)*nSeg, cudaMemcpyHostToDevice));
    CUDACHECK(cudaMemcpy(d_segRowPtr, segRowPtr.data(), sizeof(index_t)*((size_t)localRows+1), cudaMemcpyHostToDevice));

    auto runOnce = [&]() {
        if (nSeg == 0) return;
        const int warpsPerBlock = 8, threads = warpsPerBlock * 32;
        unsigned blocks = (unsigned)((nSeg + warpsPerBlock - 1) / warpsPerBlock);
        spmvSegmentKernel<<<blocks, threads>>>(d_val, d_cols, d_x, d_segs, d_segRowPtr,
                                               nSeg, d_part, d_out);
        unsigned rblocks = (unsigned)((localRows + 255) / 256);
        if (rblocks) reduceSegmentsKernel<<<rblocks, 256>>>(d_segRowPtr, d_part, localRows, d_out);
    };

    runOnce();  // warmup (also produces valid output if iterations==0)
    CUDACHECK(cudaDeviceSynchronize());

    if (rank == 0) printf("Computing SpMV...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();
    for (index_t it = 0; it < iterations; ++it) runOnce();
    CUDACHECK(cudaDeviceSynchronize());
    auto end = std::chrono::high_resolution_clock::now();
    double elapsed = std::chrono::duration<double>(end - start).count();
    double maxElapsed = elapsed;
    MPI_Reduce(&elapsed, &maxElapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    std::vector<double> h_out_local(localRows, 0.0);
    if (localRows) CUDACHECK(cudaMemcpy(h_out_local.data(), d_out, sizeof(double)*localRows, cudaMemcpyDeviceToHost));

    std::vector<double> h_out, h_reference;
    if (rank == 0) { h_out.resize(numRows); h_reference.resize(validate ? numRows : 0); }
    MPI_Gatherv(h_out_local.data(), (int)localRows, MPI_DOUBLE,
                rank == 0 ? h_out.data() : nullptr, rowCnt.data(), rowDisp.data(), MPI_DOUBLE,
                0, MPI_COMM_WORLD);
    if (validate)
        MPI_Gatherv(h_ref_local.data(), (int)localRows, MPI_DOUBLE,
                    rank == 0 ? h_reference.data() : nullptr, rowCnt.data(), rowDisp.data(), MPI_DOUBLE,
                    0, MPI_COMM_WORLD);

    int valid = 1;
    if (rank == 0) {
        double secs = maxElapsed > 0 ? maxElapsed : 1e-12;
        long long ms = llround(secs * 1000.0);
        double gflops = (2.0 * (double)nItems * (double)iterations) / secs / 1e9;
        double avgTime = iterations ? secs * 1000.0 / iterations : 0.0;
        printf("Computation time: %lld ms\n", ms);
        printf("Average time per iteration: %.3f ms\n", avgTime);
        printf("Performance: %.3f GFLOPS\n", gflops);
        if (printResults) print_results(h_out, "OutputVector");
        if (validate) {
            printf("Validating result...\n");
            valid = verifyResults(h_reference.data(), h_out.data(), numRows) ? 1 : 0;
            printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
        }
    }
    MPI_Bcast(&valid, 1, MPI_INT, 0, MPI_COMM_WORLD);

    cudaFree(d_val); cudaFree(d_cols); cudaFree(d_x); cudaFree(d_out);
    cudaFree(d_part); cudaFree(d_segs); cudaFree(d_segRowPtr);
    MPI_Finalize();
    return valid ? 0 : 1;
}
