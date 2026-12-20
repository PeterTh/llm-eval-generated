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
#include <type_traits>
#include <vector>

#include "../common/results_output.hpp"

using index_t = uint32_t;

// Constants
constexpr double MAX_RELATIVE_ERROR = 0.02;

// The original glibc rand() stream is a lagged additive sequence modulo
// 2^32. Keep its low bit until returning a sample. Jumping to a global
// offset lets every rank and OpenMP thread generate its own contiguous slice.
class RandomStream {
    using State = std::array<uint32_t, 31>;
    State state{};
    int head = 0;

    // Multiply polynomials modulo x^31 - x^28 - 1 (the recurrence).
    static State multiply(const State& a, const State& b) {
        uint32_t product[61]{};
        for (int i = 0; i < 31; ++i)
            for (int j = 0; j < 31; ++j)
                product[i+j] += a[i] * b[j];
        for (int i = 60; i >= 31; --i) {
            product[i-31] += product[i];
            product[i-3] += product[i];
        }
        State result;
        std::copy_n(product, 31, result.begin());
        return result;
    }

public:
    RandomStream(uint32_t seed, uint64_t offset) {
        state[0] = seed;
        for (int i = 1; i < 31; ++i)
            state[i] = (16807ull * state[i-1]) % 2147483647;
        std::rotate(state.begin(), state.begin() + 3, state.end());
        for (int i = 0; i < 310; ++i) next();
        if (!offset) return;

        State power{}, weights{};
        power[1] = weights[0] = 1;
        while (offset) {
            if (offset & 1) weights = multiply(weights, power);
            offset >>= 1;
            if (offset) power = multiply(power, power);
        }
        State shifted{};
        for (auto& sample : shifted) {
            for (int j = 0; j < 31; ++j) sample += weights[j] * state[j];
            const auto carry = weights[30];
            for (int j = 30; j > 0; --j) weights[j] = weights[j-1];
            weights[0] = carry;
            weights[28] += carry;
        }
        state = shifted;
    }

    uint32_t next() {
        const int lag = head < 3 ? head + 28 : head - 3;
        const auto value = (state[head] += state[lag]);
        if (++head == 31) head = 0;
        return value >> 1;
    }
};

void fillValues(std::vector<double>& values, uint64_t offset, double maxVal) {
    const size_t n = values.size();
    #pragma omp parallel if(n >= 32768)
    {
        const size_t id = omp_get_thread_num(), threads = omp_get_num_threads();
        const size_t begin = n * id / threads, end = n * (id+1) / threads;
        RandomStream random(1, offset + begin);
        for (size_t i = begin; i < end; ++i)
            values[i] = maxVal * (random.next() * 0x1p-31);
    }
}

void initRandomMatrix(index_t first, index_t dim, uint64_t total, int rank,
                      std::vector<index_t>& rows, std::vector<index_t>& cols,
                      std::vector<double>& values, double maxVal) {
    const index_t count = rows.size() - 1;
    const uint64_t cells = uint64_t(dim) * dim;
    if (!total) return;
    const double probability = double(total) / cells;
    uint32_t threshold = probability * 2147483647.0;
    // Match the original floating point comparison at exact boundaries.
    if (double(threshold) / 2147483647.0 > probability) --threshold;
    if (double(threshold+1) / 2147483647.0 <= probability) ++threshold;

    std::vector<std::vector<index_t>> selected(count);
    #pragma omp parallel
    {
        const uint64_t id = omp_get_thread_num(), threads = omp_get_num_threads();
        const index_t begin = count * id / threads, end = count * (id+1) / threads;
        RandomStream random(8675309, uint64_t(first + begin) * dim);
        for (index_t i = begin; i < end; ++i) {
            auto& row = selected[i];
            row.reserve(total / dim + 16);
            for (index_t j = 0; j < dim; ++j)
                if (random.next() <= threshold) row.push_back(j);
        }
    }

    uint64_t hits = 0, prefix = 0;
    for (const auto& row : selected) hits += row.size();
    MPI_Exscan(&hits, &prefix, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
    if (!rank) prefix = 0;

    // At every boundary the original generator caps the hit count at total
    // and forces a dense suffix once all remaining cells are needed.
    auto assigned = [&](index_t i) {
        const uint64_t left = cells - uint64_t(first+i) * dim;
        return std::min(total, std::max(prefix, total > left ? total-left : 0));
    };
    const uint64_t base = assigned(0);
    for (index_t i = 0; i < count; ++i) {
        prefix += selected[i].size();
        const uint64_t end = assigned(i+1) - base;
        if (end > UINT32_MAX) {
            fprintf(stderr, "Local CSR exceeds 32-bit offsets. Use more MPI ranks.\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        rows[i+1] = end;
    }
    cols.resize(rows.back());
    #pragma omp parallel for schedule(static)
    for (index_t i = 0; i < count; ++i) {
        const index_t length = rows[i+1] - rows[i];
        const auto& row = selected[i];
        for (index_t j = 0; j < length; ++j) {
            const index_t lastPossible = dim - length + j;
            cols[rows[i]+j] = j < row.size() ? std::min(row[j], lastPossible) : lastPossible;
        }
    }
    selected.clear();
    values.resize(rows.back());
    fillValues(values, dim + base, maxVal);
}

#define CUDA_CHECK(call) do {                                           \
    const cudaError_t error = (call);                                    \
    if (error != cudaSuccess) {                                          \
        fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(error));    \
        MPI_Abort(MPI_COMM_WORLD, 1);                                    \
    }                                                                    \
} while (0)

template<class T>
T* upload(const std::vector<T>& data) {
    T* ptr = nullptr;
    if (!data.empty()) {
        const size_t bytes = data.size() * sizeof(T);
        CUDA_CHECK(cudaMalloc(&ptr, bytes));
        CUDA_CHECK(cudaMemcpy(ptr, data.data(), bytes, cudaMemcpyHostToDevice));
    }
    return ptr;
}

// Adjacent lanes read adjacent CSR entries. Short rows share a warp,
// while longer rows use a full block and a second reduction across warps.
template<int width>
__global__ void spmv(const double* __restrict__ values, const index_t* __restrict__ cols,
                     const index_t* __restrict__ rows, const double* __restrict__ vec,
                     index_t count, double* __restrict__ out) {
    const index_t row = blockIdx.x * (128 / width) + threadIdx.x / width;
    const int lane = threadIdx.x % width;
    double sum = 0;
    if (row < count) {
        const index_t start = rows[row], length = rows[row+1] - start;
        for (index_t j = lane; j < length; j += width)
            sum += values[start+j] * vec[cols[start+j]];
    }
    constexpr int group = width < 32 ? width : 32;
    #pragma unroll
    for (int step = group/2; step; step /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, step, group);
    if constexpr (width > 32) {
        __shared__ double partial[4];
        if (lane % 32 == 0) partial[lane/32] = sum;
        __syncthreads();
        if (lane == 0) out[row] = (partial[0]+partial[1]) + (partial[2]+partial[3]);
    } else if (lane == 0 && row < count) {
        out[row] = sum;
    }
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
bool verifyResults(const double* reference, const double* result, index_t size, index_t first) {
    for (index_t i = 0; i < size; ++i) {
        const double ref = reference[i];
        const double res = result[i];
        if (!std::isfinite(res) || !std::isfinite(ref)) {
            printf("Nonfinite result at index %u: reference %.10e, got %.10e\n", first + i, ref, res);
            return false;
        }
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

int benchmark(int argc, char** argv, int rank, int ranks) {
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

    if (numRows > INT_MAX || !sparsity) {
        if (!rank) fprintf(stderr, "Invalid matrix size or sparsity.\n");
        return 1;
    }
    const uint64_t cells = uint64_t(numRows) * numRows;
    const uint64_t nItems = cells / sparsity;
    if (!rank) {
        printf("Sparse Matrix-Vector Multiplication (SpMV) Benchmark\n");
        printf("Matrix size: %u x %u\n", numRows, numRows);
        printf("Sparsity: 1 out of %u entries is non-zero\n", sparsity);
        printf("Non-zero elements: %" PRIu64 " (%.2f%% sparse)\n",
               nItems, cells ? 100.0 * (1.0 - double(nItems) / cells) : 100.0);
        printf("Iterations: %u\n", iterations);
        printf("Max value: %.2f\n", maxVal);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing data structures...\n");
    }

    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
    int localRank, localSize, devices;
    MPI_Comm_rank(node, &localRank);
    MPI_Comm_size(node, &localSize);
    MPI_Comm_free(&node);
    CUDA_CHECK(cudaGetDeviceCount(&devices));
    if (!devices) {
        fprintf(stderr, "No CUDA device available.\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    CUDA_CHECK(cudaSetDevice(localRank % devices));

    auto boundary = [&](int r) { return index_t(uint64_t(numRows) * r / ranks); };
    const index_t first = boundary(rank), count = boundary(rank+1) - first;
    // Limit team startup costs for small partitions and unbound MPI jobs.
    int threads = omp_get_max_threads();
    if (!getenv("OMP_NUM_THREADS") && threads == omp_get_num_procs())
        threads = std::max(1, threads / localSize);
    omp_set_num_threads(std::min<uint64_t>(threads, 1 + uint64_t(count)*numRows / 131072));

    std::vector<index_t> rows(count+1), cols;
    std::vector<double> values, vec(numRows), out(count), reference;
    fillValues(vec, 0, maxVal);
    initRandomMatrix(first, numRows, nItems, rank, rows, cols, values, maxVal);
    if (validate) {
        if (!rank) printf("Computing reference solution...\n");
        reference.resize(count);
        spmvCpu(values.data(), cols.data(), rows.data(), vec.data(), count, reference.data());
    }

    auto dRows = upload(rows);
    auto dCols = upload(cols);
    auto dValues = upload(values);
    auto dVec = upload(vec);
    // The host CSR is no longer needed, even for validation.
    std::vector<double>().swap(values);
    std::vector<index_t>().swap(cols);
    double* dOut = nullptr;
    if (count) CUDA_CHECK(cudaMalloc(&dOut, count * sizeof(double)));
    // Use the same reduction order regardless of the MPI partition.
    const uint64_t average = numRows ? nItems / numRows : 0;
    auto launch = [&](auto widthTag) {
        constexpr int width = decltype(widthTag)::value;
        constexpr int perBlock = 128 / width;
        spmv<width><<<(count + perBlock - 1) / perBlock, 128>>>(
            dValues, dCols, dRows, dVec, count, dOut);
    };
    auto compute = [&]() {
        if (!count) return;
        if (average <= 4) launch(std::integral_constant<int, 4>{});
        else if (average <= 12) launch(std::integral_constant<int, 8>{});
        else if (average <= 24) launch(std::integral_constant<int, 16>{});
        else if (average < 512 && (numRows >= 4096 || average < 64))
            launch(std::integral_constant<int, 32>{});
        else launch(std::integral_constant<int, 128>{});
    };

    if (!rank) printf("Computing SpMV...\n");
    if (iterations) compute(); // Warm up module loading and caches.
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    for (index_t iter = 0; iter < iterations; ++iter) compute();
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

    if (iterations && count && (validate || printResults))
        CUDA_CHECK(cudaMemcpy(out.data(), dOut, count * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(dOut));
    CUDA_CHECK(cudaFree(dVec));
    CUDA_CHECK(cudaFree(dValues));
    CUDA_CHECK(cudaFree(dCols));
    CUDA_CHECK(cudaFree(dRows));

    if (printResults) {
        std::vector<int> counts, offsets;
        std::vector<double> result;
        if (!rank) {
            result.resize(numRows);
            for (int r = 0; r < ranks; ++r) {
                offsets.push_back(boundary(r));
                counts.push_back(boundary(r+1) - boundary(r));
            }
        }
        MPI_Gatherv(out.data(), count, MPI_DOUBLE, result.data(), counts.data(),
                    offsets.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        if (!rank) print_results(result, "OutputVector");
    }
    if (validate) {
        if (!rank) printf("Validating result...\n");
        int valid = verifyResults(reference.data(), out.data(), count, first);
        MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if (!rank) printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
        return valid ? 0 : 1;
    }
    return 0;
}

int main(int argc, char** argv) {
    int provided, rank, ranks;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) MPI_Abort(MPI_COMM_WORLD, 1);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    const int status = benchmark(argc, argv, rank, ranks);
    MPI_Finalize();
    return status;
}
