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

// Constants
constexpr double MAX_RELATIVE_ERROR = 0.02;

#define CUDA_CHECK(call)                                                                 \
    do {                                                                                 \
        cudaError_t err__ = (call);                                                      \
        if (err__ != cudaSuccess) {                                                      \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,             \
                    cudaGetErrorString(err__));                                          \
            MPI_Abort(MPI_COMM_WORLD, 1);                                                \
        }                                                                                \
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
// CUDA SpMV kernel: one warp per matrix row.
// ****************************************************************************
__global__ void spmvCudaKernel(const double* __restrict__ val,
                               const index_t* __restrict__ cols,
                               const index_t* __restrict__ rowDelimiters,
                               const double* __restrict__ vec,
                               const index_t rowBegin,
                               const index_t rowEnd,
                               double* __restrict__ out) {
    const int lane = threadIdx.x & 31;
    const int warpsPerBlock = blockDim.x >> 5;
    const index_t row = rowBegin + static_cast<index_t>(blockIdx.x) * warpsPerBlock +
                        static_cast<index_t>(threadIdx.x >> 5);
    if (row >= rowEnd) {
        return;
    }

    const index_t start = rowDelimiters[row];
    const index_t end = rowDelimiters[row + 1];
    double sum = 0.0;
    for (index_t j = start + static_cast<index_t>(lane); j < end; j += 32) {
        sum += val[j] * vec[cols[j]];
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    }
    if (lane == 0) {
        out[row] = sum;
    }
}

// ****************************************************************************
// Hybrid OpenMP + CUDA SpMV: each OpenMP thread drives its own CUDA stream
// over a disjoint slice of the locally owned rows.
// ****************************************************************************
void spmvGpuHybrid(const double* d_val, const index_t* d_cols,
                   const index_t* d_rowDelimiters, const double* d_vec,
                   const index_t localRows, const index_t iterations,
                   double* d_out, cudaStream_t* streams,
                   const int numStreams, const int deviceId) {
#pragma omp parallel num_threads(numStreams)
    {
        const int tid = omp_get_thread_num();
        const int nthreads = omp_get_num_threads();
        CUDA_CHECK(cudaSetDevice(deviceId));

        const index_t rowBegin =
            static_cast<index_t>((static_cast<uint64_t>(localRows) * tid) / nthreads);
        const index_t rowEnd =
            static_cast<index_t>((static_cast<uint64_t>(localRows) * (tid + 1)) / nthreads);
        const index_t numRows = rowEnd - rowBegin;
        cudaStream_t stream = streams[tid];

        constexpr int threadsPerBlock = 256;
        constexpr int warpsPerBlock = threadsPerBlock / 32;
        const int blocks =
            static_cast<int>((numRows + warpsPerBlock - 1) / warpsPerBlock);

        for (index_t iter = 0; iter < iterations; ++iter) {
            if (numRows > 0) {
                spmvCudaKernel<<<blocks, threadsPerBlock, 0, stream>>>(
                    d_val, d_cols, d_rowDelimiters, d_vec, rowBegin, rowEnd, d_out);
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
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
    MPI_Init(&argc, &argv);
    int rank = 0;
    int worldSize = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &worldSize);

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
            if (rank == 0) {
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 0;
        } else {
            if (rank == 0) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 1;
        }
    }

    // Calculate number of non-zero elements
    const index_t nItems = (numRows * numRows) / sparsity;

    if (rank == 0) {
        printf("Sparse Matrix-Vector Multiplication (SpMV) Benchmark\n");
        printf("Matrix size: %u x %u\n", numRows, numRows);
        printf("Sparsity: 1 out of %u entries is non-zero\n", sparsity);
        printf("Non-zero elements: %u (%.2f%% sparse)\n",
               nItems, 100.0 * (1.0 - static_cast<double>(nItems) / (numRows * numRows)));
        printf("Iterations: %u\n", iterations);
        printf("Max value: %.2f\n", maxVal);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // Row partition for this MPI rank
    auto rowPartitionStart = [numRows](int r, int np) -> index_t {
        return static_cast<index_t>((static_cast<uint64_t>(numRows) * r) / np);
    };
    const index_t rowStart = rowPartitionStart(rank, worldSize);
    const index_t rowEnd = rowPartitionStart(rank + 1, worldSize);
    const index_t localRows = rowEnd - rowStart;

    // Root initializes the complete problem exactly as the serial version
    std::vector<double> h_val;
    std::vector<index_t> h_cols;
    std::vector<index_t> h_rowDelimiters;
    std::vector<double> h_vec(numRows);
    std::vector<int> nnzCounts(worldSize, 0);
    std::vector<int> nnzDispls(worldSize, 0);
    std::vector<int> delimCounts(worldSize, 0);
    std::vector<int> delimDispls(worldSize, 0);
    std::vector<double> h_reference;
    std::vector<index_t> delimitersToScatter;

    if (rank == 0) {
        h_val.resize(nItems);
        h_cols.resize(nItems);
        h_rowDelimiters.resize(numRows + 1);

        printf("Initializing data structures...\n");
        fill(h_vec.data(), numRows, maxVal);
        fill(h_val.data(), nItems, maxVal);
        initRandomMatrix(h_cols.data(), h_rowDelimiters.data(), nItems, numRows);

        // For validation, compute reference solution
        if (validate) {
            printf("Computing reference solution...\n");
            h_reference.resize(numRows);
            spmvCpu(h_val.data(), h_cols.data(), h_rowDelimiters.data(),
                    h_vec.data(), numRows, h_reference.data());
        }

        delimitersToScatter.resize(numRows + worldSize);
        for (int r = 0; r < worldSize; ++r) {
            const index_t rStart = rowPartitionStart(r, worldSize);
            const index_t rEnd = rowPartitionStart(r + 1, worldSize);
            const int count = static_cast<int>(rEnd - rStart) + 1;
            delimCounts[r] = count;
            delimDispls[r] = static_cast<int>(rStart) + r;
            const index_t base = h_rowDelimiters[rStart];
            for (index_t k = 0; k <= rEnd - rStart; ++k) {
                delimitersToScatter[delimDispls[r] + static_cast<int>(k)] =
                    h_rowDelimiters[rStart + k] - base;
            }
            nnzCounts[r] = static_cast<int>(h_rowDelimiters[rEnd] - h_rowDelimiters[rStart]);
            nnzDispls[r] = static_cast<int>(h_rowDelimiters[rStart]);
        }
    }

    MPI_Bcast(h_vec.data(), static_cast<int>(numRows), MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(nnzCounts.data(), worldSize, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(nnzDispls.data(), worldSize, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(delimCounts.data(), worldSize, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(delimDispls.data(), worldSize, MPI_INT, 0, MPI_COMM_WORLD);

    const index_t localNnz = static_cast<index_t>(nnzCounts[rank]);
    std::vector<double> l_val(std::max<index_t>(localNnz, 1));
    std::vector<index_t> l_cols(std::max<index_t>(localNnz, 1));
    std::vector<index_t> l_rowDelimiters(localRows + 1);
    std::vector<double> h_out(localRows);

    MPI_Scatterv(rank == 0 ? h_val.data() : nullptr, nnzCounts.data(), nnzDispls.data(),
                 MPI_DOUBLE, l_val.data(), static_cast<int>(localNnz), MPI_DOUBLE, 0,
                 MPI_COMM_WORLD);
    MPI_Scatterv(rank == 0 ? h_cols.data() : nullptr, nnzCounts.data(), nnzDispls.data(),
                 MPI_UINT32_T, l_cols.data(), static_cast<int>(localNnz), MPI_UINT32_T, 0,
                 MPI_COMM_WORLD);
    MPI_Scatterv(rank == 0 ? delimitersToScatter.data() : nullptr,
                 delimCounts.data(), delimDispls.data(), MPI_UINT32_T,
                 l_rowDelimiters.data(), static_cast<int>(localRows + 1), MPI_UINT32_T,
                 0, MPI_COMM_WORLD);

    if (rank == 0) {
        // Full matrix arrays are no longer needed after distribution
        std::vector<double>().swap(h_val);
        std::vector<index_t>().swap(h_cols);
        std::vector<index_t>().swap(h_rowDelimiters);
        std::vector<index_t>().swap(delimitersToScatter);
    }

    // Select CUDA device for this rank
    int deviceCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    if (deviceCount <= 0) {
        fprintf(stderr, "No CUDA-capable device available on rank %d\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    const int deviceId = rank % deviceCount;
    CUDA_CHECK(cudaSetDevice(deviceId));

    // Allocate device buffers
    double* d_val = nullptr;
    index_t* d_cols = nullptr;
    index_t* d_rowDelimiters = nullptr;
    double* d_vec = nullptr;
    double* d_out = nullptr;

    CUDA_CHECK(cudaMalloc(&d_val, std::max<index_t>(localNnz, 1) * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_cols, std::max<index_t>(localNnz, 1) * sizeof(index_t)));
    CUDA_CHECK(cudaMalloc(&d_rowDelimiters, (localRows + 1) * sizeof(index_t)));
    CUDA_CHECK(cudaMalloc(&d_vec, std::max<index_t>(numRows, 1) * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_out, std::max<index_t>(localRows, 1) * sizeof(double)));

    CUDA_CHECK(cudaMemcpy(d_val, l_val.data(), localNnz * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cols, l_cols.data(), localNnz * sizeof(index_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rowDelimiters, l_rowDelimiters.data(),
                          (localRows + 1) * sizeof(index_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vec, h_vec.data(), numRows * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());

    // OpenMP threads each drive a CUDA stream on this rank's GPU
    int maxThreads = omp_get_max_threads();
    int numStreams = std::min(4, std::max(1, maxThreads));
    if (localRows > 0) {
        numStreams = std::min<int>(numStreams, static_cast<int>(localRows));
    } else {
        numStreams = 1;
    }
    std::vector<cudaStream_t> streams(numStreams);
    for (int i = 0; i < numStreams; ++i) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking));
    }

    // Perform SpMV computation
    if (rank == 0) {
        printf("Computing SpMV...\n");
    }

    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    spmvGpuHybrid(d_val, d_cols, d_rowDelimiters, d_vec, localRows, iterations,
                  d_out, streams.data(), numStreams, deviceId);

    CUDA_CHECK(cudaDeviceSynchronize());
    if (localRows > 0) {
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, localRows * sizeof(double),
                              cudaMemcpyDeviceToHost));
    }

    auto end = std::chrono::high_resolution_clock::now();
    const double localMs =
        std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(end - start).count();
    double maxMs = 0.0;
    MPI_Reduce(&localMs, &maxMs, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    // Gather full output vector on root
    std::vector<double> h_outFull;
    std::vector<int> outCounts(worldSize, 0), outDispls(worldSize, 0);
    for (int r = 0; r < worldSize; ++r) {
        const index_t rs = rowPartitionStart(r, worldSize);
        const index_t re = rowPartitionStart(r + 1, worldSize);
        outCounts[r] = static_cast<int>(re - rs);
        outDispls[r] = static_cast<int>(rs);
    }
    if (rank == 0) {
        h_outFull.resize(numRows);
    }
    MPI_Gatherv(localRows > 0 ? h_out.data() : nullptr, static_cast<int>(localRows), MPI_DOUBLE,
                rank == 0 ? h_outFull.data() : nullptr, outCounts.data(), outDispls.data(),
                MPI_DOUBLE, 0, MPI_COMM_WORLD);

    bool valid = true;
    if (rank == 0) {
        const double elapsedMs = maxMs > 0.0 ? maxMs : 1e-9;
        printf("Computation time: %.3f ms\n", elapsedMs);

        // Calculate performance metrics
        const double gflops = (2.0 * nItems * iterations) / (elapsedMs / 1000.0) / 1e9;
        const double avgTime = elapsedMs / static_cast<double>(iterations);

        printf("Average time per iteration: %.3f ms\n", avgTime);
        printf("Performance: %.3f GFLOPS\n", gflops);

        // Print results for external validation
        if (printResults) {
            print_results(h_outFull, "OutputVector");
        }

        // Validation
        if (validate) {
            printf("Validating result...\n");
            valid = verifyResults(h_reference.data(), h_outFull.data(), numRows);
            if (valid) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
            }
        }
    }

    int validFlag = valid ? 1 : 0;
    int globalValid = 1;
    MPI_Allreduce(&validFlag, &globalValid, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);

    for (int i = 0; i < numStreams; ++i) {
        CUDA_CHECK(cudaStreamDestroy(streams[i]));
    }
    CUDA_CHECK(cudaFree(d_val));
    CUDA_CHECK(cudaFree(d_cols));
    CUDA_CHECK(cudaFree(d_rowDelimiters));
    CUDA_CHECK(cudaFree(d_vec));
    CUDA_CHECK(cudaFree(d_out));

    MPI_Finalize();
    return (validate && !globalValid) ? 1 : 0;
}
