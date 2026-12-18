#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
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
// CUDA kernel: warp-per-row sparse matrix-vector multiplication
// ****************************************************************************
__global__ void spmvKernel(const double* __restrict__ val,
                           const index_t* __restrict__ cols,
                           const index_t* __restrict__ rowDelimiters,
                           const double* __restrict__ vec,
                           const index_t numRows,
                           double* __restrict__ out) {
    const index_t lane = threadIdx.x & 31u;
    const index_t warpInBlock = threadIdx.x >> 5;
    const index_t warpsPerBlock = blockDim.x >> 5;
    const index_t row = blockIdx.x * warpsPerBlock + warpInBlock;

    if (row < numRows) {
        const index_t start = rowDelimiters[row];
        const index_t end = rowDelimiters[row + 1];
        double sum = 0.0;
        for (index_t j = start + lane; j < end; j += 32u) {
            const index_t col = __ldg(&cols[j]);
            sum += __ldg(&val[j]) * __ldg(&vec[col]);
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_down_sync(0xffffffffu, sum, offset);
        }
        if (lane == 0) {
            out[row] = sum;
        }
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

static void checkCuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(err));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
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

    // Parse command line arguments (all ranks parse the same arguments)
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

    // Row partition across MPI ranks (contiguous blocks for locality and simple gather)
    const index_t baseRows = numRows / static_cast<index_t>(worldSize);
    const index_t remainder = numRows % static_cast<index_t>(worldSize);
    const index_t rowStart = static_cast<index_t>(rank) * baseRows +
                             (static_cast<index_t>(rank) < remainder ? static_cast<index_t>(rank) : remainder);
    const index_t localRows = baseRows + (static_cast<index_t>(rank) < remainder ? 1u : 0u);

    // Host-side data structures
    std::vector<double> h_vec(numRows);
    std::vector<double> h_out(numRows);
    std::vector<index_t> h_rowDelimiters(numRows + 1);

    // Rank 0 generates the full input data (preserving the reference RNG sequence)
    std::vector<double> h_valFull;
    std::vector<index_t> h_colsFull;
    if (rank == 0) {
        printf("Initializing data structures...\n");
        fill(h_vec.data(), numRows, maxVal);
        h_valFull.resize(nItems);
        h_colsFull.resize(nItems);
        fill(h_valFull.data(), nItems, maxVal);
        initRandomMatrix(h_colsFull.data(), h_rowDelimiters.data(), nItems, numRows);
    }

    // Distribute the shared vector and row delimiters
    MPI_Bcast(h_vec.data(), static_cast<int>(numRows), MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(h_rowDelimiters.data(), static_cast<int>(numRows + 1), MPI_UINT32_T, 0, MPI_COMM_WORLD);

    // Compute per-rank nonzero ranges
    const index_t baseOffset = h_rowDelimiters[rowStart];
    const index_t localNnz = h_rowDelimiters[rowStart + localRows] - baseOffset;

    std::vector<int> counts(static_cast<size_t>(worldSize));
    std::vector<int> displs(static_cast<size_t>(worldSize));
    for (int r = 0; r < worldSize; ++r) {
        const index_t rStart = static_cast<index_t>(r) * baseRows +
                               (static_cast<index_t>(r) < remainder ? static_cast<index_t>(r) : remainder);
        const index_t rRows = baseRows + (static_cast<index_t>(r) < remainder ? 1u : 0u);
        counts[static_cast<size_t>(r)] = static_cast<int>(h_rowDelimiters[rStart + rRows] - h_rowDelimiters[rStart]);
        displs[static_cast<size_t>(r)] = static_cast<int>(h_rowDelimiters[rStart]);
    }

    // Scatter local CSR slices from rank 0
    std::vector<double> h_val(localNnz);
    std::vector<index_t> h_cols(localNnz);
    MPI_Scatterv(rank == 0 ? h_valFull.data() : nullptr, counts.data(), displs.data(), MPI_DOUBLE,
                 h_val.data(), static_cast<int>(localNnz), MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Scatterv(rank == 0 ? h_colsFull.data() : nullptr, counts.data(), displs.data(), MPI_UINT32_T,
                 h_cols.data(), static_cast<int>(localNnz), MPI_UINT32_T, 0, MPI_COMM_WORLD);

    // Local row delimiters normalized to start at zero
    std::vector<index_t> h_localRowDelimiters(localRows + 1);
#pragma omp parallel for schedule(static)
    for (index_t i = 0; i < localRows + 1; ++i) {
        h_localRowDelimiters[i] = h_rowDelimiters[rowStart + i] - baseOffset;
    }

    // For validation, compute reference solution on rank 0 from the full matrix
    std::vector<double> h_reference;
    if (validate) {
        if (rank == 0) {
            printf("Computing reference solution...\n");
            h_reference.resize(numRows);
            spmvCpu(h_valFull.data(), h_colsFull.data(), h_rowDelimiters.data(),
                    h_vec.data(), numRows, h_reference.data());
        }
    }

    // Full input arrays are no longer needed on rank 0
    std::vector<double>().swap(h_valFull);
    std::vector<index_t>().swap(h_colsFull);

    // Assign each MPI rank to a GPU on its node
    int deviceCount = 0;
    checkCuda(cudaGetDeviceCount(&deviceCount), "cudaGetDeviceCount");
    if (deviceCount <= 0) {
        fprintf(stderr, "No CUDA-capable device found on rank %d\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    MPI_Comm nodeComm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &nodeComm);
    int localRank = 0;
    MPI_Comm_rank(nodeComm, &localRank);
    MPI_Comm_free(&nodeComm);
    const int device = localRank % deviceCount;
    checkCuda(cudaSetDevice(device), "cudaSetDevice");

    // Allocate device memory and upload local data
    double* d_val = nullptr;
    index_t* d_cols = nullptr;
    index_t* d_rowDelimiters = nullptr;
    double* d_vec = nullptr;
    double* d_out = nullptr;

    const size_t valBytes = localNnz * sizeof(double);
    const size_t idxBytes = localNnz * sizeof(index_t);
    const size_t delBytes = (localRows + 1) * sizeof(index_t);

    checkCuda(cudaMalloc(reinterpret_cast<void**>(&d_val), valBytes > 0 ? valBytes : 1), "cudaMalloc d_val");
    checkCuda(cudaMalloc(reinterpret_cast<void**>(&d_cols), idxBytes > 0 ? idxBytes : 1), "cudaMalloc d_cols");
    checkCuda(cudaMalloc(reinterpret_cast<void**>(&d_rowDelimiters), delBytes > 0 ? delBytes : 1), "cudaMalloc d_rowDelimiters");
    checkCuda(cudaMalloc(reinterpret_cast<void**>(&d_vec), numRows * sizeof(double)), "cudaMalloc d_vec");
    checkCuda(cudaMalloc(reinterpret_cast<void**>(&d_out), (localRows > 0 ? localRows : 1) * sizeof(double)), "cudaMalloc d_out");

    if (localNnz > 0) {
        checkCuda(cudaMemcpy(d_val, h_val.data(), valBytes, cudaMemcpyHostToDevice), "copy val");
        checkCuda(cudaMemcpy(d_cols, h_cols.data(), idxBytes, cudaMemcpyHostToDevice), "copy cols");
    }
    checkCuda(cudaMemcpy(d_rowDelimiters, h_localRowDelimiters.data(), delBytes, cudaMemcpyHostToDevice),
              "copy rowDelimiters");
    checkCuda(cudaMemcpy(d_vec, h_vec.data(), numRows * sizeof(double), cudaMemcpyHostToDevice),
              "copy vec");

    // Perform SpMV computation on the GPU across all MPI ranks
    if (rank == 0) {
        printf("Computing SpMV...\n");
    }

    const unsigned int threadsPerBlock = 128;
    const unsigned int warpsPerBlock = threadsPerBlock / 32;
    const unsigned int blocks = localRows > 0 ? (localRows + warpsPerBlock - 1) / warpsPerBlock : 0;

    MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    for (index_t iter = 0; iter < iterations; ++iter) {
        if (localRows > 0) {
            spmvKernel<<<blocks, threadsPerBlock>>>(d_val, d_cols, d_rowDelimiters, d_vec, localRows, d_out);
        }
    }
    checkCuda(cudaDeviceSynchronize(), "kernel execution");
    checkCuda(cudaGetLastError(), "kernel launch");

    auto end = std::chrono::high_resolution_clock::now();
    MPI_Barrier(MPI_COMM_WORLD);

    // Retrieve local results from device
    std::vector<double> h_localOut(localRows);
    if (localRows > 0) {
        checkCuda(cudaMemcpy(h_localOut.data(), d_out, localRows * sizeof(double), cudaMemcpyDeviceToHost),
                  "copy out");
    }

    // Gather full result vector onto rank 0
    std::vector<int> outCounts(static_cast<size_t>(worldSize));
    std::vector<int> outDispls(static_cast<size_t>(worldSize));
    for (int r = 0; r < worldSize; ++r) {
        const index_t rStart = static_cast<index_t>(r) * baseRows +
                               (static_cast<index_t>(r) < remainder ? static_cast<index_t>(r) : remainder);
        const index_t rRows = baseRows + (static_cast<index_t>(r) < remainder ? 1u : 0u);
        outCounts[static_cast<size_t>(r)] = static_cast<int>(rRows);
        outDispls[static_cast<size_t>(r)] = static_cast<int>(rStart);
    }
    MPI_Gatherv(h_localOut.data(), static_cast<int>(localRows), MPI_DOUBLE,
                rank == 0 ? h_out.data() : nullptr, outCounts.data(), outDispls.data(),
                MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // Free device memory
    cudaFree(d_val);
    cudaFree(d_cols);
    cudaFree(d_rowDelimiters);
    cudaFree(d_vec);
    cudaFree(d_out);

    const double localDurationUs = std::chrono::duration<double, std::micro>(end - start).count();
    double durationUs = 0.0;
    MPI_Reduce(&localDurationUs, &durationUs, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        const long long durationMs = static_cast<long long>(durationUs / 1000);
        printf("Computation time: %lld ms\n", durationMs);

        // Calculate performance metrics
        const double seconds = static_cast<double>(durationUs) / 1e6;
        const double gflops = seconds > 0.0
                                  ? (2.0 * nItems * iterations) / seconds / 1e9
                                  : 0.0;
        const double avgTime = (static_cast<double>(durationUs) / 1000.0) /
                               static_cast<double>(iterations > 0 ? iterations : 1);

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
                MPI_Finalize();
                return 0;
            } else {
                printf("Validation: FAILED\n");
                MPI_Finalize();
                return 1;
            }
        }
    }

    MPI_Finalize();
    return 0;
}
