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
//   Computes sparse matrix-vector multiplication using CSR format.
//   Parallelized with OpenMP across rows; each row's summation order is
//   preserved so results are identical to the serial reference.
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
// Function: spmvKernel
//
// Purpose:
//   CUDA kernel for CSR sparse matrix-vector multiplication. Each thread
//   computes one row, reading the dense input vector through the read-only
//   texture cache (__ldg).
//
// ****************************************************************************
__global__ void spmvKernel(const double* __restrict__ val,
                           const index_t* __restrict__ cols,
                           const index_t* __restrict__ rowDelimiters,
                           const double* __restrict__ vec,
                           const index_t numRows,
                           double* __restrict__ out) {
    const index_t i = static_cast<index_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < numRows) {
        double t = 0.0;
        const index_t start = rowDelimiters[i];
        const index_t end = rowDelimiters[i + 1];
        for (index_t j = start; j < end; ++j) {
            const index_t col = __ldg(&cols[j]);
            t += __ldg(&val[j]) * __ldg(&vec[col]);
        }
        out[i] = t;
    }
}

// ****************************************************************************
// Function: spmvGpuStreams
//
// Purpose:
//   Hybrid OpenMP + CUDA driver: within each MPI rank, OpenMP threads each
//   own a CUDA stream and launch kernels concurrently over disjoint row
//   slices for all iterations.
//
// ****************************************************************************
void spmvGpuStreams(const double* d_val, const index_t* d_cols,
                    const index_t* d_rowDelimiters, const double* d_vec,
                    const index_t localRows, double* d_out,
                    const index_t iterations, int numThreads, int device) {
    const index_t chunk = (localRows + static_cast<index_t>(numThreads) - 1) /
                          static_cast<index_t>(numThreads);
    const int blockSize = 256;

    #pragma omp parallel num_threads(numThreads)
    {
        cudaSetDevice(device);
        const int tid = omp_get_thread_num();
        const index_t rowBegin = static_cast<index_t>(tid) * chunk;
        index_t rowEnd = rowBegin + chunk;
        if (rowEnd > localRows) rowEnd = localRows;

        cudaStream_t stream = nullptr;
        cudaStreamCreate(&stream);
        if (rowBegin < rowEnd && iterations > 0) {
            const index_t count = rowEnd - rowBegin;
            const int gridSize = static_cast<int>((count + blockSize - 1) / blockSize);
            // Kernel uses local row offsets: shift pointers/length by rowBegin.
            const index_t* rowPtr = d_rowDelimiters + rowBegin;
            for (index_t iter = 0; iter < iterations; ++iter) {
                spmvKernel<<<gridSize, blockSize, 0, stream>>>(
                    d_val, d_cols, rowPtr, d_vec, count, d_out + rowBegin);
            }
        }
        cudaStreamSynchronize(stream);
        cudaStreamDestroy(stream);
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
    bool valid = true;
    #pragma omp parallel for schedule(static) reduction(&&:valid)
    for (index_t i = 0; i < size; ++i) {
        const double ref = reference[i];
        const double res = result[i];
        if (std::abs(ref) < 1e-10) {
            // For very small values, check absolute error
            if (std::abs(res) > MAX_RELATIVE_ERROR) {
                #pragma omp critical
                printf("Validation failed at index %u: reference %.10e, got %.10e\n", i, ref, res);
                valid = false;
            }
        } else {
            // Check relative error
            const double relError = std::abs((res - ref) / ref);
            if (relError > MAX_RELATIVE_ERROR) {
                #pragma omp critical
                printf("Validation failed at index %u: reference %.10e, got %.10e (rel error: %.10e)\n",
                       i, ref, res, relError);
                valid = false;
            }
        }
    }
    return valid;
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

    // Determine the number of GPUs visible to this process and select one per
    // rank using a shared-memory communicator (node-local rank).
    int deviceCount = 0;
    cudaGetDeviceCount(&deviceCount);

    int localRank = 0;
    MPI_Comm shmComm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &shmComm);
    MPI_Comm_rank(shmComm, &localRank);
    MPI_Comm_free(&shmComm);

    if (deviceCount > 0) {
        cudaSetDevice(localRank % deviceCount);
    }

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
            if (rank == 0) printUsage(argv[0]);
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

    // Partition rows contiguously across MPI ranks.
    std::vector<index_t> rowStart(worldSize + 1);
    for (int r = 0; r <= worldSize; ++r) {
        rowStart[r] = static_cast<index_t>(
            (static_cast<uint64_t>(numRows) * static_cast<uint64_t>(r)) /
            static_cast<uint64_t>(worldSize));
    }
    const index_t localRowStart = rowStart[rank];
    const index_t localRows = rowStart[rank + 1] - rowStart[rank];

    // Root generates the full problem exactly as the serial reference.
    std::vector<double> fullVal, fullVec;
    std::vector<index_t> fullCols, fullRowDelim;
    std::vector<int> nnzCounts(worldSize), nnzDispls(worldSize);
    std::vector<int> rowDelimCounts(worldSize), rowDelimDispls(worldSize);

    if (rank == 0) {
        printf("Initializing data structures...\n");
        fullVal.resize(nItems);
        fullCols.resize(nItems);
        fullRowDelim.resize(numRows + 1);
        fullVec.resize(numRows);

        fill(fullVec.data(), numRows, maxVal);
        fill(fullVal.data(), nItems, maxVal);
        initRandomMatrix(fullCols.data(), fullRowDelim.data(), nItems, numRows);

        for (int r = 0; r < worldSize; ++r) {
            nnzDispls[r] = static_cast<int>(fullRowDelim[rowStart[r]]);
            nnzCounts[r] = static_cast<int>(fullRowDelim[rowStart[r + 1]] - fullRowDelim[rowStart[r]]);
            rowDelimDispls[r] = static_cast<int>(rowStart[r]);
            rowDelimCounts[r] = static_cast<int>(rowStart[r + 1] - rowStart[r] + 1);
        }
    }

    // Local storage per rank.
    std::vector<double> h_val(0), h_vec(numRows), h_out(localRows);
    std::vector<index_t> h_cols(0), h_rowDelimiters(localRows + 1);

    // Broadcast the scatter metadata so all ranks participate in MPI_Scatterv.
    MPI_Bcast(nnzCounts.data(), worldSize, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(nnzDispls.data(), worldSize, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(rowDelimCounts.data(), worldSize, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(rowDelimDispls.data(), worldSize, MPI_INT, 0, MPI_COMM_WORLD);

    const int localNnz = nnzCounts[rank];
    h_val.resize(localNnz);
    h_cols.resize(localNnz);

    MPI_Scatterv(rank == 0 ? fullVal.data() : nullptr, nnzCounts.data(), nnzDispls.data(),
                 MPI_DOUBLE, h_val.data(), localNnz, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Scatterv(rank == 0 ? fullCols.data() : nullptr, nnzCounts.data(), nnzDispls.data(),
                 MPI_UINT32_T, h_cols.data(), localNnz, MPI_UINT32_T, 0, MPI_COMM_WORLD);
    MPI_Scatterv(rank == 0 ? fullRowDelim.data() : nullptr, rowDelimCounts.data(),
                 rowDelimDispls.data(), MPI_UINT32_T, h_rowDelimiters.data(),
                 static_cast<int>(localRows + 1), MPI_UINT32_T, 0, MPI_COMM_WORLD);

    // Rebase local row delimiters to start at zero.
    const index_t localNnzStart = (localRows + 1 > 0) ? h_rowDelimiters[0] : 0;
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i <= static_cast<int64_t>(localRows); ++i) {
        h_rowDelimiters[i] -= localNnzStart;
    }

    // Everyone needs the full dense input vector.
    if (rank == 0) {
        h_vec = fullVec;
    }
    MPI_Bcast(h_vec.data(), static_cast<int>(numRows), MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // Reference solution computed locally (distributed across MPI ranks, with
    // OpenMP across rows) using identical summation order to the original.
    std::vector<double> h_reference;
    if (validate) {
        if (rank == 0) printf("Computing reference solution...\n");
        h_reference.resize(localRows);
        spmvCpu(h_val.data(), h_cols.data(), h_rowDelimiters.data(),
                h_vec.data(), localRows, h_reference.data());
    }

    // Upload local problem to the GPU.
    double* d_val = nullptr;
    index_t* d_cols = nullptr;
    index_t* d_rowDelimiters = nullptr;
    double* d_vec = nullptr;
    double* d_out = nullptr;

    cudaMalloc(&d_val, sizeof(double) * static_cast<size_t>(localNnz));
    cudaMalloc(&d_cols, sizeof(index_t) * static_cast<size_t>(localNnz));
    cudaMalloc(&d_rowDelimiters, sizeof(index_t) * static_cast<size_t>(localRows + 1));
    cudaMalloc(&d_vec, sizeof(double) * static_cast<size_t>(numRows));
    cudaMalloc(&d_out, sizeof(double) * static_cast<size_t>(localRows));

    cudaMemcpy(d_val, h_val.data(), sizeof(double) * static_cast<size_t>(localNnz), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cols, h_cols.data(), sizeof(index_t) * static_cast<size_t>(localNnz), cudaMemcpyHostToDevice);
    cudaMemcpy(d_rowDelimiters, h_rowDelimiters.data(), sizeof(index_t) * static_cast<size_t>(localRows + 1), cudaMemcpyHostToDevice);
    cudaMemcpy(d_vec, h_vec.data(), sizeof(double) * static_cast<size_t>(numRows), cudaMemcpyHostToDevice);

    // OpenMP + CUDA: partition local rows across OpenMP threads, each of
    // which drives its own CUDA stream on this rank's GPU.
    int numThreads = omp_get_max_threads();
    if (numThreads < 1) numThreads = 1;
    if (numThreads > 8) numThreads = 8;
    if (numRows < 128 && numThreads > 1) numThreads = 1;
    const int device = (deviceCount > 0) ? (localRank % deviceCount) : 0;

    if (rank == 0) printf("Computing SpMV...\n");

    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    spmvGpuStreams(d_val, d_cols, d_rowDelimiters, d_vec, localRows,
                   d_out, iterations, numThreads, device);

    MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    long long localMs = static_cast<long long>(duration.count());
    long long maxMs = 0;
    MPI_Reduce(&localMs, &maxMs, 1, MPI_LONG_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

    // Retrieve results from the GPU.
    cudaMemcpy(h_out.data(), d_out, sizeof(double) * static_cast<size_t>(localRows),
               cudaMemcpyDeviceToHost);

    if (rank == 0) {
        printf("Computation time: %ld ms\n", static_cast<long>(maxMs));

        // Calculate performance metrics
        const double gflops = (2.0 * nItems * iterations) / (maxMs / 1000.0) / 1e9;
        const double avgTime = maxMs / static_cast<double>(iterations);

        printf("Average time per iteration: %.3f ms\n", avgTime);
        printf("Performance: %.3f GFLOPS\n", gflops);
    }

    // Print results for external validation (gather to rank 0).
    if (printResults) {
        std::vector<int> outCounts(worldSize), outDispls(worldSize);
        for (int r = 0; r < worldSize; ++r) {
            outCounts[r] = static_cast<int>(rowStart[r + 1] - rowStart[r]);
            outDispls[r] = static_cast<int>(rowStart[r]);
        }
        std::vector<double> gathered;
        if (rank == 0) gathered.resize(numRows);
        MPI_Gatherv(h_out.data(), static_cast<int>(localRows), MPI_DOUBLE,
                    rank == 0 ? gathered.data() : nullptr, outCounts.data(), outDispls.data(),
                    MPI_DOUBLE, 0, MPI_COMM_WORLD);
        if (rank == 0) {
            print_results(gathered, "OutputVector");
        }
    }

    // Validation
    int globalValid = 1;
    if (validate) {
        if (rank == 0) printf("Validating result...\n");
        bool localValid = verifyResults(h_reference.data(), h_out.data(), localRows);
        int localInt = localValid ? 1 : 0;
        MPI_Allreduce(&localInt, &globalValid, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        if (rank == 0) {
            if (globalValid) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
            }
        }
    }

    cudaFree(d_val);
    cudaFree(d_cols);
    cudaFree(d_rowDelimiters);
    cudaFree(d_vec);
    cudaFree(d_out);

    MPI_Finalize();

    if (validate && !globalValid) {
        return 1;
    }
    return 0;
}
