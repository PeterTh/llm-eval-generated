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

__global__ void spmvCsrKernel(const double* __restrict__ val,
                              const index_t* __restrict__ cols,
                              const index_t* __restrict__ rowDelimiters,
                              const double* __restrict__ vec,
                              double* __restrict__ out,
                              const index_t rowBegin,
                              const index_t rowEnd) {
    const unsigned int warpsPerBlock = blockDim.x >> 5;
    const unsigned int warpInBlock = threadIdx.x >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    const index_t row = rowBegin + blockIdx.x * warpsPerBlock + warpInBlock;

    if (row >= rowEnd) {
        return;
    }

    const index_t start = rowDelimiters[row];
    const index_t end = rowDelimiters[row + 1];

    double sum = 0.0;
    for (index_t j = start + lane; j < end; j += 32) {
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

static void partitionRows(const index_t numRows, const int rank, const int size,
                          index_t& rowStart, index_t& localRows) {
    const index_t base = numRows / static_cast<index_t>(size);
    const index_t rem = numRows % static_cast<index_t>(size);
    const index_t r = static_cast<index_t>(rank);
    rowStart = r * base + std::min(r, rem);
    localRows = base + (r < rem ? 1 : 0);
}

int main(int argc, char** argv) {
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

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

    std::vector<double> h_vec(numRows);
    std::vector<index_t> h_rowDelimiters(numRows + 1);
    std::vector<double> h_val;
    std::vector<index_t> h_cols;
    std::vector<double> h_reference;

    if (rank == 0) {
        h_val.resize(nItems);
        h_cols.resize(nItems);

        printf("Initializing data structures...\n");
        fill(h_vec.data(), numRows, maxVal);
        fill(h_val.data(), nItems, maxVal);
        initRandomMatrix(h_cols.data(), h_rowDelimiters.data(), nItems, numRows);

        if (validate) {
            printf("Computing reference solution...\n");
            h_reference.resize(numRows);
            spmvCpu(h_val.data(), h_cols.data(), h_rowDelimiters.data(),
                    h_vec.data(), numRows, h_reference.data());
        }
    }

    MPI_Bcast(h_vec.data(), static_cast<int>(numRows), MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(h_rowDelimiters.data(), static_cast<int>(numRows + 1), MPI_UINT32_T, 0, MPI_COMM_WORLD);

    index_t rowStart = 0;
    index_t localRows = 0;
    partitionRows(numRows, rank, size, rowStart, localRows);

    std::vector<int> nnzCounts(size);
    std::vector<int> nnzDispls(size);
    for (int r = 0; r < size; ++r) {
        index_t rs = 0;
        index_t lr = 0;
        partitionRows(numRows, r, size, rs, lr);
        nnzDispls[r] = static_cast<int>(h_rowDelimiters[rs]);
        nnzCounts[r] = static_cast<int>(h_rowDelimiters[rs + lr] - h_rowDelimiters[rs]);
    }

    const index_t nnzStart = h_rowDelimiters[rowStart];
    const index_t nnzEnd = h_rowDelimiters[rowStart + localRows];
    const index_t localNnz = nnzEnd - nnzStart;

    std::vector<double> localVal(localNnz);
    std::vector<index_t> localCols(localNnz);
    std::vector<index_t> localRowDelimiters(localRows + 1);

    MPI_Scatterv(rank == 0 ? h_val.data() : nullptr, nnzCounts.data(), nnzDispls.data(),
                 MPI_DOUBLE, localVal.data(), static_cast<int>(localNnz), MPI_DOUBLE,
                 0, MPI_COMM_WORLD);
    MPI_Scatterv(rank == 0 ? h_cols.data() : nullptr, nnzCounts.data(), nnzDispls.data(),
                 MPI_UINT32_T, localCols.data(), static_cast<int>(localNnz), MPI_UINT32_T,
                 0, MPI_COMM_WORLD);

    for (index_t i = 0; i <= localRows; ++i) {
        localRowDelimiters[i] = h_rowDelimiters[rowStart + i] - nnzStart;
    }

    if (rank == 0) {
        std::vector<double>().swap(h_val);
        std::vector<index_t>().swap(h_cols);
        std::vector<index_t>().swap(h_rowDelimiters);
    }

    int deviceCount = 0;
    cudaError_t err = cudaGetDeviceCount(&deviceCount);
    if (err != cudaSuccess || deviceCount == 0) {
        if (rank == 0) {
            printf("CUDA error: no usable device (%s)\n", cudaGetErrorString(err));
        }
        MPI_Finalize();
        return 1;
    }

    MPI_Comm nodeComm = MPI_COMM_NULL;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &nodeComm);
    int localRank = 0;
    MPI_Comm_rank(nodeComm, &localRank);
    const int deviceId = localRank % deviceCount;
    err = cudaSetDevice(deviceId);
    if (err != cudaSuccess) {
        if (rank == 0) {
            printf("CUDA error: cudaSetDevice failed (%s)\n", cudaGetErrorString(err));
        }
        MPI_Finalize();
        return 1;
    }

    double* d_vec = nullptr;
    double* d_val = nullptr;
    double* d_out = nullptr;
    index_t* d_cols = nullptr;
    index_t* d_rowDelimiters = nullptr;

    cudaMalloc(&d_vec, std::max<index_t>(numRows, 1) * sizeof(double));
    cudaMalloc(&d_rowDelimiters, std::max<index_t>(localRows + 1, 1) * sizeof(index_t));
    if (localNnz > 0) {
        cudaMalloc(&d_val, localNnz * sizeof(double));
        cudaMalloc(&d_cols, localNnz * sizeof(index_t));
    }
    if (localRows > 0) {
        cudaMalloc(&d_out, localRows * sizeof(double));
    }

    if (numRows > 0) {
        cudaMemcpy(d_vec, h_vec.data(), numRows * sizeof(double), cudaMemcpyHostToDevice);
    }
    cudaMemcpy(d_rowDelimiters, localRowDelimiters.data(),
               (localRows + 1) * sizeof(index_t), cudaMemcpyHostToDevice);
    if (localNnz > 0) {
        cudaMemcpy(d_val, localVal.data(), localNnz * sizeof(double), cudaMemcpyHostToDevice);
        cudaMemcpy(d_cols, localCols.data(), localNnz * sizeof(index_t), cudaMemcpyHostToDevice);
    }

    int maxThreads = omp_get_max_threads();
    int nStreams = 1;
    if (localRows > 0) {
        nStreams = std::min(4, std::min(maxThreads, static_cast<int>(localRows)));
        nStreams = std::max(nStreams, 1);
    }

    std::vector<cudaStream_t> streams(nStreams, nullptr);
    for (int s = 0; s < nStreams; ++s) {
        cudaStreamCreateWithFlags(&streams[s], cudaStreamNonBlocking);
    }

    if (rank == 0) {
        printf("Computing SpMV...\n");
    }

    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    const int threadsPerBlock = 256;
    const unsigned int warpsPerBlock = threadsPerBlock / 32;

#pragma omp parallel num_threads(nStreams)
    {
        cudaSetDevice(deviceId);
        const int tid = omp_get_thread_num();
        const int teamSize = omp_get_num_threads();

        for (int s = tid; s < nStreams; s += teamSize) {
            const index_t r0 = static_cast<index_t>(
                (static_cast<uint64_t>(localRows) * static_cast<uint64_t>(s)) / static_cast<uint64_t>(nStreams));
            const index_t r1 = static_cast<index_t>(
                (static_cast<uint64_t>(localRows) * static_cast<uint64_t>(s + 1)) / static_cast<uint64_t>(nStreams));
            const index_t chunkRows = r1 - r0;
            const unsigned int blocks = static_cast<unsigned int>((chunkRows + warpsPerBlock - 1) / warpsPerBlock);

            for (index_t iter = 0; iter < iterations; ++iter) {
                if (chunkRows > 0) {
                    spmvCsrKernel<<<blocks, threadsPerBlock, 0, streams[s]>>>(
                        d_val, d_cols, d_rowDelimiters, d_vec, d_out, r0, r1);
                }
            }
        }
    }

    err = cudaDeviceSynchronize();
    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();

    if (err != cudaSuccess) {
        if (rank == 0) {
            printf("CUDA kernel error: %s\n", cudaGetErrorString(err));
        }
        MPI_Finalize();
        return 1;
    }

    std::vector<double> localOut(localRows);
    if (localRows > 0) {
        cudaMemcpy(localOut.data(), d_out, localRows * sizeof(double), cudaMemcpyDeviceToHost);
    }

    std::vector<int> rowCounts(size);
    std::vector<int> rowDispls(size);
    for (int r = 0; r < size; ++r) {
        index_t rs = 0;
        index_t lr = 0;
        partitionRows(numRows, r, size, rs, lr);
        rowDispls[r] = static_cast<int>(rs);
        rowCounts[r] = static_cast<int>(lr);
    }

    std::vector<double> h_out(rank == 0 ? numRows : 0);
    MPI_Gatherv(localOut.data(), static_cast<int>(localRows), MPI_DOUBLE,
                rank == 0 ? h_out.data() : nullptr, rowCounts.data(), rowDispls.data(),
                MPI_DOUBLE, 0, MPI_COMM_WORLD);

    for (int s = 0; s < nStreams; ++s) {
        cudaStreamDestroy(streams[s]);
    }
    cudaFree(d_vec);
    cudaFree(d_val);
    cudaFree(d_cols);
    cudaFree(d_rowDelimiters);
    cudaFree(d_out);
    MPI_Comm_free(&nodeComm);

    double localDurationMs = std::chrono::duration<double, std::milli>(end - start).count();
    double durationMs = 0.0;
    MPI_Reduce(&localDurationMs, &durationMs, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        double durationSec = durationMs / 1000.0;
        if (durationSec <= 0.0) {
            durationSec = 1e-9;
        }

        printf("Computation time: %ld ms\n", static_cast<long>(durationMs));
        const double gflops = (2.0 * nItems * iterations) / durationSec / 1e9;
        const double avgTime = durationMs / static_cast<double>(iterations);
        printf("Average time per iteration: %.3f ms\n", avgTime);
        printf("Performance: %.3f GFLOPS\n", gflops);

        if (printResults) {
            print_results(h_out, "OutputVector");
        }
    }

    int ret = 0;
    if (validate) {
        if (rank == 0) {
            printf("Validating result...\n");
            const bool valid = verifyResults(h_reference.data(), h_out.data(), numRows);
            if (valid) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
                ret = 1;
            }
        }
        MPI_Bcast(&ret, 1, MPI_INT, 0, MPI_COMM_WORLD);
    }

    MPI_Finalize();
    return ret;
}
