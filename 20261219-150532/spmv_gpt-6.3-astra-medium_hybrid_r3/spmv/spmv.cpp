#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <cuda_runtime.h>
#include <mpi.h>
#include <omp.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../common/results_output.hpp"

using index_t = uint32_t;

// Constants
constexpr double MAX_RELATIVE_ERROR = 0.02;

// Reproduce the Linux rand() stream at an arbitrary offset. The generator
// adds words 31 and 3 positions back modulo 2^32, then drops the low bit.
// Reduce x^offset modulo x^31 - x^28 - 1 to jump without walking earlier rows.
class RandomStream {
    using Words = std::array<uint32_t, 31>;
    Words state{};
    int head = 0;

    static Words jump(uint64_t offset) {
        Words p{};
        p[0] = 1;
        for (uint64_t bit = uint64_t{1} << 63; bit; bit >>= 1) {
            if (bit > offset) continue;
            uint32_t tmp[62] = {};
            const int shift = (offset & bit) != 0;
            for (int i = 0; i < 31; ++i)
                for (int j = 0; j < 31; ++j)
                    tmp[i + j + shift] += p[i] * p[j];
            for (int i = 61; i >= 31; --i) {
                tmp[i - 31] += tmp[i];
                tmp[i - 3] += tmp[i];
            }
            std::copy_n(tmp, 31, p.begin());
        }
        return p;
    }

public:
    RandomStream(uint32_t seed, uint64_t offset) {
        Words initial{};
        for (int i = 0; i < 31; ++i) {
            initial[(i + 28) % 31] = seed;
            seed = (16807ULL * seed) % 2147483647;
        }
        // The first generated word follows 31 seed words and 310 warmup steps.
        const Words p = jump(offset + 341);
        for (int i = 0; i < 31; ++i) {
            for (int j = 0; j < 31; ++j)
                state[i] += p[j] * initial[(i + j) % 31];
            initial[i] += initial[(i + 28) % 31];
        }
    }

    uint32_t next() {
        const uint32_t word = state[head];
        state[head] += state[head < 3 ? head + 28 : head - 3];
        if (++head == 31) head = 0;
        return word >> 1;
    }
};

int threadCount(uint64_t work) {
    return std::min<uint64_t>(omp_get_max_threads(), 1 + work / 65536);
}

void fill(std::vector<double>& data, uint64_t offset, double maxVal) {
    #pragma omp parallel num_threads(threadCount(data.size()))
    {
        const int tid = omp_get_thread_num(), nt = omp_get_num_threads();
        const size_t begin = data.size() * tid / nt;
        const size_t end = data.size() * (tid + 1) / nt;
        RandomStream rng(1, offset + begin);
        for (size_t i = begin; i < end; ++i)
            data[i] = maxVal * (rng.next() / 2147483648.0);
    }
}

// Each rank owns contiguous rows. Count unconstrained hits first, then apply
// the original global nonzero cap and forced fill at the end of the matrix.
uint64_t initRandomMatrix(std::vector<index_t>& cols, std::vector<index_t>& rows,
                          uint64_t n, index_t dim, index_t first, int rank) {
    const index_t count = rows.size() - 1;
    const uint64_t cells = uint64_t(dim) * dim;
    const double prob = static_cast<double>(n) / cells;
    uint32_t threshold = static_cast<uint32_t>(prob * RAND_MAX);
    if (double(threshold) / RAND_MAX > prob) --threshold;
    const int threads = threadCount(uint64_t(count) * dim);
    std::vector<std::vector<index_t>> hits(count);
    #pragma omp parallel num_threads(threads)
    {
        const int tid = omp_get_thread_num(), nt = omp_get_num_threads();
        const index_t begin = uint64_t(count) * tid / nt;
        const index_t end = uint64_t(count) * (tid + 1) / nt;
        RandomStream rng(8675309, uint64_t(first + begin) * dim);
        for (index_t i = begin; i < end; ++i) {
            hits[i].reserve(n / dim + 8);
            for (index_t j = 0; j < dim; ++j)
                if (rng.next() <= threshold) hits[i].push_back(j);
        }
    }

    uint64_t total = 0, prefix = 0;
    for (const auto& row : hits) total += row.size();
    MPI_Exscan(&total, &prefix, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
    if (rank == 0) prefix = 0;
    auto assigned = [&](index_t i) {
        const uint64_t remaining = uint64_t(dim - first - i) * dim;
        return std::min(n, std::max(prefix, n > remaining ? n - remaining : 0));
    };
    const uint64_t base = assigned(0);
    for (index_t i = 0; i < count; ++i) {
        prefix += hits[i].size();
        const uint64_t end = assigned(i + 1) - base;
        if (end > UINT32_MAX) {
            fprintf(stderr, "Too many local nonzeros for CSR. Use more MPI ranks.\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        rows[i + 1] = end;
    }
    cols.resize(rows.back());
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (index_t i = 0; i < count; ++i) {
        const auto& row = hits[i];
        index_t length = rows[i + 1] - rows[i];
        // Forced fill replaces the last missing positions with nonzeros.
        index_t used = row.size();
        for (index_t col = dim; length > used; ) {
            --col;
            if (used && row[used - 1] == col) --used;
            cols[rows[i] + --length] = col;
        }
        if (length) std::copy_n(row.data(), length, cols.data() + rows[i]);
    }
    return base;
}

void checkCuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}
#define CUDA_CHECK(call) checkCuda((call), #call)

template<class T>
T* upload(const std::vector<T>& data) {
    T* ptr = nullptr;
    if (!data.empty()) {
        CUDA_CHECK(cudaMalloc(&ptr, data.size() * sizeof(T)));
        CUDA_CHECK(cudaMemcpy(ptr, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    return ptr;
}

// A power-of-two group cooperates on each row. Short rows share a warp,
// while longer rows use multiple warps and a final shared-memory reduction.
template<int Width>
__global__ void spmv(const double* __restrict__ values, const index_t* __restrict__ cols,
                     const index_t* __restrict__ rows, const double* __restrict__ vec,
                     index_t count, double* __restrict__ out) {
    const int lane = threadIdx.x % Width;
    const index_t row = blockIdx.x * (blockDim.x / Width) + threadIdx.x / Width;
    const unsigned mask = __ballot_sync(0xffffffff, row < count);
    if (row >= count) return;
    const index_t begin = rows[row], end = rows[row + 1];
    double sum = 0;
    for (uint64_t j = uint64_t(begin) + lane; j < end; j += Width)
        sum += values[j] * vec[cols[j]];
    constexpr int group = Width < 32 ? Width : 32;
    for (int step = group / 2; step; step /= 2)
        sum += __shfl_down_sync(mask, sum, step, group);
    if constexpr (Width > 32) {
        __shared__ double partial[Width / 32];
        if (lane % 32 == 0) partial[lane / 32] = sum;
        __syncthreads();
        if (lane >= 32) return;
        sum = lane < Width / 32 ? partial[lane] : 0;
        for (int step = Width / 64; step; step /= 2)
            sum += __shfl_down_sync(0xffffffff, sum, step);
    }
    if (!lane) out[row] = sum;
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
    #pragma omp parallel for schedule(static) num_threads(threadCount(rowDelimiters[dim]))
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
bool verifyResults(const double* reference, const double* result, const index_t size, index_t first) {
    for (index_t i = 0; i < size; ++i) {
        const double ref = reference[i];
        const double res = result[i];
        if (std::abs(ref) < 1e-10) {
            // For very small values, check absolute error
            if (std::abs(res) > MAX_RELATIVE_ERROR) {
                printf("Validation failed at index %u: reference %.10e, got %.10e\n", first + i, ref, res);
                return false;
            }
        } else {
            // Check relative error
            const double relError = std::abs((res - ref) / ref);
            if (relError > MAX_RELATIVE_ERROR) {
                printf("Validation failed at index %u: reference %.10e, got %.10e (rel error: %.10e)\n",
                       first + i, ref, res, relError);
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

int run(int argc, char** argv, int rank, int ranks) {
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
            if (!rank) printUsage(argv[0]);
            return 0;
        } else {
            if (!rank) printf("Unknown option: %s\n", argv[i]);
            if (!rank) printUsage(argv[0]);
            return 1;
        }
    }

    if (!numRows || numRows > INT_MAX || !sparsity) {
        if (!rank) fprintf(stderr, "Expected 1 to INT_MAX rows and positive sparsity.\n");
        return 1;
    }
    const uint64_t cells = uint64_t(numRows) * numRows;
    const uint64_t nItems = cells / sparsity;
    if (!rank) {
        printf("Sparse Matrix-Vector Multiplication (SpMV) Benchmark\n");
        printf("Matrix size: %u x %u\n", numRows, numRows);
        printf("Sparsity: 1 out of %u entries is non-zero\n", sparsity);
        printf("Non-zero elements: %llu (%.2f%% sparse)\n",
               static_cast<unsigned long long>(nItems), 100.0 * (1.0 - double(nItems) / cells));
        printf("Iterations: %u\n", iterations);
        printf("Max value: %.2f\n", maxVal);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing data structures...\n");
    }

    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
    int localRank, devices;
    MPI_Comm_rank(node, &localRank);
    MPI_Comm_free(&node);
    CUDA_CHECK(cudaGetDeviceCount(&devices));
    if (!devices) {
        fprintf(stderr, "Rank %d requires a CUDA device.\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    CUDA_CHECK(cudaSetDevice(localRank % devices));

    auto boundary = [&](int r) { return index_t(uint64_t(numRows) * r / ranks); };
    const index_t first = boundary(rank), count = boundary(rank + 1) - first;
    std::vector<index_t> rows(count + 1), cols;
    const uint64_t offset = initRandomMatrix(cols, rows, nItems, numRows, first, rank);
    std::vector<double> vec(numRows), values(cols.size()), out(count), reference;
    fill(vec, 0, maxVal);
    fill(values, numRows + offset, maxVal);
    if (validate) {
        if (!rank) printf("Computing reference solution...\n");
        reference.resize(count);
        spmvCpu(values.data(), cols.data(), rows.data(), vec.data(), count, reference.data());
    }

    auto dRows = upload(rows);
    auto dCols = upload(cols);
    auto dValues = upload(values);
    auto dVec = upload(vec);
    double* dOut = nullptr;
    if (count) CUDA_CHECK(cudaMalloc(&dOut, count * sizeof(double)));

    const uint64_t average = nItems / numRows;
    auto multiply = [&]() {
        if (!count) return;
        if (average >= 512)
            spmv<256><<<count, 256>>>(dValues, dCols, dRows, dVec, count, dOut);
        else if (average >= 128)
            spmv<128><<<count, 128>>>(dValues, dCols, dRows, dVec, count, dOut);
        else if (average >= 16)
            spmv<32><<<(count + 3) / 4, 128>>>(dValues, dCols, dRows, dVec, count, dOut);
        else if (average >= 4)
            spmv<8><<<(count + 15) / 16, 128>>>(dValues, dCols, dRows, dVec, count, dOut);
        else
            spmv<2><<<(count + 63) / 64, 128>>>(dValues, dCols, dRows, dVec, count, dOut);
    };

    if (!rank) printf("Computing SpMV...\n");
    if (iterations) multiply();  // Warm up module loading and caches outside the timer.
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    for (index_t iter = 0; iter < iterations; ++iter) multiply();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    const double elapsed = MPI_Wtime() - start;
    double seconds = 0;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (!rank) {
        printf("Computation time: %.3f ms\n", seconds * 1000);
        printf("Average time per iteration: %.3f ms\n", iterations ? seconds * 1000 / iterations : 0);
        printf("Performance: %.3f GFLOPS\n", seconds ? 2e-9 * nItems * iterations / seconds : 0);
    }

    if (count && iterations)
        CUDA_CHECK(cudaMemcpy(out.data(), dOut, count * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(dOut));
    CUDA_CHECK(cudaFree(dVec));
    CUDA_CHECK(cudaFree(dValues));
    CUDA_CHECK(cudaFree(dCols));
    CUDA_CHECK(cudaFree(dRows));

    if (printResults) {
        std::vector<int> counts, starts;
        std::vector<double> result;
        if (!rank) {
            result.resize(numRows);
            for (int r = 0; r < ranks; ++r) {
                starts.push_back(boundary(r));
                counts.push_back(boundary(r + 1) - boundary(r));
            }
        }
        MPI_Gatherv(out.data(), count, MPI_DOUBLE, result.data(), counts.data(), starts.data(),
                    MPI_DOUBLE, 0, MPI_COMM_WORLD);
        if (!rank) print_results(result, "OutputVector");
    }
    if (validate) {
        if (!rank) printf("Validating result...\n");
        int valid = verifyResults(reference.data(), out.data(), count, first);
        MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        if (!rank) printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
        return !valid;
    }
    return 0;
}

int main(int argc, char** argv) {
    int provided, rank, ranks;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) MPI_Abort(MPI_COMM_WORLD, 1);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    const int status = run(argc, argv, rank, ranks);
    MPI_Finalize();
    return status;
}
