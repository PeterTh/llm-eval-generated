#include <chrono>
#include <cmath>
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
    #pragma omp parallel for schedule(static)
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
// CUDA kernel: warp-per-row CSR SpMV
// ****************************************************************************
constexpr int WARPS_PER_BLOCK = 8;
constexpr int BLOCK_SIZE = WARPS_PER_BLOCK * 32;

__global__ void spmvCudaKernel(const double* __restrict__ val,
                               const index_t* __restrict__ cols,
                               const index_t* __restrict__ rowDelimiters,
                               const double* __restrict__ vec,
                               const index_t numRows,
                               double* __restrict__ out) {
    const int warpId = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warpId >= static_cast<int>(numRows)) {
        return;
    }

    const index_t row = static_cast<index_t>(warpId);
    const index_t start = rowDelimiters[row];
    const index_t end = rowDelimiters[row + 1];

    double sum = 0.0;
    for (index_t j = start + static_cast<index_t>(lane); j < end; j += 32) {
        sum += val[j] * vec[cols[j]];
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    }

    if (lane == 0) {
        out[row] = sum;
    }
}

static void checkCuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error during %s: %s\n", what, cudaGetErrorString(err));
        MPI_Abort(MPI_COMM_WORLD, 1);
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

    // Balance OpenMP threads across MPI ranks on the node
    const int maxThreads = omp_get_max_threads();
    omp_set_num_threads(maxThreads / worldSize > 0 ? maxThreads / worldSize : 1);

    // Assign one GPU per MPI rank (round-robin if more ranks than GPUs)
    int deviceCount = 0;
    checkCuda(cudaGetDeviceCount(&deviceCount), "cudaGetDeviceCount");
    if (deviceCount <= 0) {
        fprintf(stderr, "No CUDA-capable device found (CUDA is required)\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    const int deviceId = rank % deviceCount;
    checkCuda(cudaSetDevice(deviceId), "cudaSetDevice");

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

    // Row partition across MPI ranks (contiguous block distribution)
    const index_t baseRows = numRows / static_cast<index_t>(worldSize);
    const index_t remRows = numRows % static_cast<index_t>(worldSize);
    std::vector<index_t> rowCounts(worldSize);
    std::vector<index_t> rowDispls(worldSize);
    std::vector<int> recvCounts(worldSize);
    std::vector<int> recvDispls(worldSize);
    std::vector<int> rowPtrCounts(worldSize);
    std::vector<int> rowPtrDispls(worldSize);
    index_t localRows = 0;
    index_t runningRows = 0;
    for (int r = 0; r < worldSize; ++r) {
        const index_t rc = baseRows + (static_cast<index_t>(r) < remRows ? 1u : 0u);
        rowCounts[r] = rc;
        rowDispls[r] = runningRows;
        rowPtrCounts[r] = static_cast<int>(rc + 1);
        rowPtrDispls[r] = static_cast<int>(runningRows);
        if (r == rank) {
            localRows = rc;
        }
        runningRows += rc;
    }

    // All ranks hold the input vector; only rank 0 holds the full matrix buffers
    std::vector<double> h_vec(numRows);
    std::vector<double> h_val;
    std::vector<index_t> h_cols;
    std::vector<index_t> h_rowDelimiters;
    std::vector<double> h_reference;
    std::vector<double> h_out(numRows);

    if (rank == 0) {
        h_val.resize(nItems);
        h_cols.resize(nItems);
        h_rowDelimiters.resize(numRows + 1);

        printf("Initializing data structures...\n");
        fill(h_vec.data(), numRows, maxVal);
        fill(h_val.data(), nItems, maxVal);
        initRandomMatrix(h_cols.data(), h_rowDelimiters.data(), nItems, numRows);

        // Precompute per-rank nonzero counts and offsets
        for (int r = 0; r < worldSize; ++r) {
            const index_t rs = rowDispls[r];
            const index_t re = rs + rowCounts[r];
            const index_t nnz = (rowCounts[r] > 0)
                                    ? (h_rowDelimiters[re] - h_rowDelimiters[rs])
                                    : 0u;
            recvCounts[r] = static_cast<int>(nnz);
            recvDispls[r] = static_cast<int>(h_rowDelimiters[rs]);
        }

        // For validation, compute reference solution
        if (validate) {
            printf("Computing reference solution...\n");
            h_reference.resize(numRows);
            spmvCpu(h_val.data(), h_cols.data(), h_rowDelimiters.data(),
                    h_vec.data(), numRows, h_reference.data());
        }
    }

    // Distribute row counts and NNZ per rank
    int localNnzInt = 0;
    MPI_Scatter(rank == 0 ? recvCounts.data() : nullptr, 1, MPI_INT,
                &localNnzInt, 1, MPI_INT, 0, MPI_COMM_WORLD);
    const index_t localNnz = static_cast<index_t>(localNnzInt);

    // Allocate local CSR row structure
    std::vector<index_t> local_rowPtr(localRows > 0 ? localRows + 1 : 1);
    std::vector<double> local_val(localNnz);
    std::vector<index_t> local_cols(localNnz);
    std::vector<double> local_out(localRows);

    // Scatter row delimiters
    MPI_Scatterv(rank == 0 ? h_rowDelimiters.data() : nullptr,
                 rank == 0 ? rowPtrCounts.data() : nullptr,
                 rank == 0 ? rowPtrDispls.data() : nullptr,
                 MPI_UINT32_T, local_rowPtr.data(), static_cast<int>(localRows + 1),
                 MPI_UINT32_T, 0, MPI_COMM_WORLD);

    // Scatter non-zero values and column indices
    MPI_Scatterv(rank == 0 ? h_val.data() : nullptr,
                 rank == 0 ? recvCounts.data() : nullptr,
                 rank == 0 ? recvDispls.data() : nullptr,
                 MPI_DOUBLE, local_val.data(), localNnzInt, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Scatterv(rank == 0 ? h_cols.data() : nullptr,
                 rank == 0 ? recvCounts.data() : nullptr,
                 rank == 0 ? recvDispls.data() : nullptr,
                 MPI_UINT32_T, local_cols.data(), localNnzInt, MPI_UINT32_T, 0, MPI_COMM_WORLD);

    // Convert row delimiters to local (zero-based) offsets using OpenMP
    const index_t rowBase = local_rowPtr[0];
    #pragma omp parallel for schedule(static)
    for (index_t i = 0; i <= localRows; ++i) {
        local_rowPtr[i] -= rowBase;
    }

    // Broadcast dense input vector to all ranks
    MPI_Bcast(h_vec.data(), static_cast<int>(numRows), MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // Upload data to GPU
    double* d_val = nullptr;
    index_t* d_cols = nullptr;
    index_t* d_rowPtr = nullptr;
    double* d_vec = nullptr;
    double* d_out = nullptr;

    const size_t valBytes = (localNnz > 0 ? localNnz : 1) * sizeof(double);
    const size_t colBytes = (localNnz > 0 ? localNnz : 1) * sizeof(index_t);
    const size_t rowPtrBytes = local_rowPtr.size() * sizeof(index_t);
    const size_t vecBytes = (numRows > 0 ? numRows : 1) * sizeof(double);
    const size_t outBytes = (localRows > 0 ? localRows : 1) * sizeof(double);

    checkCuda(cudaMalloc(&d_val, valBytes), "cudaMalloc val");
    checkCuda(cudaMalloc(&d_cols, colBytes), "cudaMalloc cols");
    checkCuda(cudaMalloc(&d_rowPtr, rowPtrBytes), "cudaMalloc rowPtr");
    checkCuda(cudaMalloc(&d_vec, vecBytes), "cudaMalloc vec");
    checkCuda(cudaMalloc(&d_out, outBytes), "cudaMalloc out");

    if (localNnz > 0) {
        checkCuda(cudaMemcpy(d_val, local_val.data(), localNnz * sizeof(double), cudaMemcpyHostToDevice),
                  "cudaMemcpy val");
        checkCuda(cudaMemcpy(d_cols, local_cols.data(), localNnz * sizeof(index_t), cudaMemcpyHostToDevice),
                  "cudaMemcpy cols");
    }
    checkCuda(cudaMemcpy(d_rowPtr, local_rowPtr.data(), rowPtrBytes, cudaMemcpyHostToDevice),
              "cudaMemcpy rowPtr");
    if (numRows > 0) {
        checkCuda(cudaMemcpy(d_vec, h_vec.data(), numRows * sizeof(double), cudaMemcpyHostToDevice),
                  "cudaMemcpy vec");
    }
    checkCuda(cudaDeviceSynchronize(), "setup sync");

    // Perform SpMV computation
    if (rank == 0) {
        printf("Computing SpMV...\n");
    }
    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    if (localRows > 0) {
        const unsigned int grid =
            (static_cast<unsigned int>(localRows) + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
        for (index_t iter = 0; iter < iterations; ++iter) {
            spmvCudaKernel<<<grid, BLOCK_SIZE>>>(d_val, d_cols, d_rowPtr, d_vec,
                                                 localRows, d_out);
        }
        checkCuda(cudaGetLastError(), "spmvCudaKernel launch");
    }
    checkCuda(cudaDeviceSynchronize(), "spmvCudaKernel execution");
    MPI_Barrier(MPI_COMM_WORLD);

    auto end = std::chrono::high_resolution_clock::now();
    auto durationUs = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    auto durationMs = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    double durationMsDouble = static_cast<double>(durationUs.count()) / 1000.0;
    MPI_Allreduce(MPI_IN_PLACE, &durationMsDouble, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

    // Copy local results back and gather on rank 0
    if (localRows > 0) {
        checkCuda(cudaMemcpy(local_out.data(), d_out, localRows * sizeof(double),
                             cudaMemcpyDeviceToHost),
                  "cudaMemcpy out");
    }

    std::vector<int> outCounts(worldSize);
    std::vector<int> outDispls(worldSize);
    for (int r = 0; r < worldSize; ++r) {
        outCounts[r] = static_cast<int>(rowCounts[r]);
        outDispls[r] = static_cast<int>(rowDispls[r]);
    }
    MPI_Gatherv(local_out.data(), static_cast<int>(localRows), MPI_DOUBLE,
                rank == 0 ? h_out.data() : nullptr,
                rank == 0 ? outCounts.data() : nullptr,
                rank == 0 ? outDispls.data() : nullptr,
                MPI_DOUBLE, 0, MPI_COMM_WORLD);

    checkCuda(cudaFree(d_val), "cudaFree val");
    checkCuda(cudaFree(d_cols), "cudaFree cols");
    checkCuda(cudaFree(d_rowPtr), "cudaFree rowPtr");
    checkCuda(cudaFree(d_vec), "cudaFree vec");
    checkCuda(cudaFree(d_out), "cudaFree out");

    int exitCode = 0;
    if (rank == 0) {
        printf("Computation time: %ld ms\n", static_cast<long>(durationMsDouble));

        // Calculate performance metrics
        const double gflops =
            (2.0 * nItems * iterations) / (durationMsDouble / 1000.0) / 1e9;
        const double avgTime = durationMsDouble / static_cast<double>(iterations);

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
            } else {
                printf("Validation: FAILED\n");
                exitCode = 1;
            }
        }
    }

    MPI_Finalize();
    return exitCode;
}
