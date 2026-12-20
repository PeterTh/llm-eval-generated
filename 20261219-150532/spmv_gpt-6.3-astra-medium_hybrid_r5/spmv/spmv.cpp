#include <algorithm>
#include <climits>
#include <cstdint>
#include <mpi.h>
#include <omp.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../common/results_output.hpp"

using index_t = uint32_t;

// Constants
constexpr double MAX_RELATIVE_ERROR = 0.02;

using offset_t = uint64_t;

// Reproduce glibc rand() without a shared lock or replaying earlier ranks'
// draws. The unshifted words obey r[i] = r[i-31] + r[i-3] modulo 2^32.
class RandomStream {
    uint32_t words[31];
    int head = 0;

public:
    RandomStream(uint32_t seed, offset_t skip) {
        uint32_t initial[34];
        initial[0] = seed;
        for (int i = 1; i < 31; ++i)
            initial[i] = (16807ULL * initial[i-1]) % 2147483647;
        for (int i = 0; i < 3; ++i) initial[31+i] = initial[i];

        // Compute x^skip modulo x^31 - x^28 - 1 by repeated squaring.
        // The first returned word follows 310 discarded additions.
        skip += 310;
        uint32_t coeff[31] = {1};
        for (int bit = 63; bit >= 0; --bit) {
            if (!(skip >> bit)) continue;
            uint32_t product[62] = {};
            int shift = (skip >> bit) & 1;
            for (int i = 0; i < 31; ++i)
                for (int j = 0; j < 31; ++j)
                    product[i+j+shift] += coeff[i] * coeff[j];
            for (int i = 61; i >= 31; --i) {
                product[i-31] += product[i];
                product[i-3] += product[i];
            }
            std::copy_n(product, 31, coeff);
        }
        // Apply the jump to the state preceding the first addition.
        for (int i = 0; i < 31; ++i) {
            words[i] = 0;
            for (int j = 0; j < 31; ++j) words[i] += coeff[j] * initial[j+3];
            uint32_t carry = coeff[30];
            for (int j = 30; j > 0; --j) coeff[j] = coeff[j-1];
            coeff[0] = carry;
            coeff[28] += carry;
        }
    }

    uint32_t next() {
        int lag = head < 3 ? head + 28 : head - 3;
        uint32_t value = (words[head] += words[lag]);
        if (++head == 31) head = 0;
        return value >> 1;
    }
};

int threadCount(offset_t work) {
    return std::min<offset_t>(omp_get_max_threads(), 1 + work / 65536);
}

void fill(std::vector<double>& data, offset_t skip, double maxVal) {
    #pragma omp parallel num_threads(threadCount(data.size()))
    {
        size_t first = data.size() * omp_get_thread_num() / omp_get_num_threads();
        size_t end = data.size() * (omp_get_thread_num()+1) / omp_get_num_threads();
        RandomStream rng(1, skip + first);
        for (size_t i = first; i < end; ++i)
            data[i] = maxVal * (rng.next() / 2147483648.0);
    }
}

// Each rank owns consecutive rows. Count unconstrained Bernoulli hits first,
// then enforce the original exact quota using the global prefix at each row.
offset_t initRandomMatrix(std::vector<index_t>& cols, std::vector<offset_t>& rows,
                          index_t first, index_t count, index_t dim, offset_t n,
                          int rank) {
    offset_t cells = offset_t(dim) * dim;
    double prob = cells ? double(n) / cells : 0;
    uint32_t threshold = uint32_t(prob * RAND_MAX);
    while (double(threshold) / RAND_MAX > prob) --threshold;
    while (threshold < RAND_MAX && double(threshold+1) / RAND_MAX <= prob) ++threshold;

    std::vector<std::vector<index_t>> hits(count);
    int threads = threadCount(n ? offset_t(count) * dim : 0);
    #pragma omp parallel num_threads(threads)
    {
        index_t begin = offset_t(count) * omp_get_thread_num() / omp_get_num_threads();
        index_t end = offset_t(count) * (omp_get_thread_num()+1) / omp_get_num_threads();
        RandomStream rng(8675309, offset_t(first + begin) * dim);
        for (index_t i = begin; i < end; ++i) {
            if (!n || n == cells) continue;
            hits[i].reserve(size_t(dim * prob * 1.1) + 8);
            for (index_t j = 0; j < dim; ++j)
                if (rng.next() <= threshold) hits[i].push_back(j);
        }
    }
    offset_t total = 0, prefix = 0;
    for (const auto& row : hits) total += row.size();
    MPI_Exscan(&total, &prefix, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
    if (!rank) prefix = 0;
    for (index_t i = 0; i <= count; ++i) {
        offset_t left = cells - offset_t(first + i) * dim;
        rows[i] = std::max(std::min(prefix, n), n - std::min(left, n));
        if (i < count) prefix += hits[i].size();
    }
    offset_t base = rows.front();
    for (auto& row : rows) row -= base;
    cols.resize(rows.back());
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (index_t i = 0; i < count; ++i) {
        index_t need = rows[i+1] - rows[i];
        index_t k = 0;
        // Once all remaining positions are required, fill a contiguous tail.
        while (k < need && k < hits[i].size() && hits[i][k] < dim - need + k) {
            cols[rows[i]+k] = hits[i][k];
            ++k;
        }
        for (; k < need; ++k) cols[rows[i]+k] = dim - need + k;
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
    T* device = nullptr;
    if (!data.empty()) {
        CUDA_CHECK(cudaMalloc(&device, data.size() * sizeof(T)));
        CUDA_CHECK(cudaMemcpy(device, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    return device;
}

// Short rows share a warp. Long rows use a whole block with one shared
// partial sum per warp. All lanes participate, including padded final rows.
template<int Width>
__global__ void spmv(const double* __restrict__ values, const index_t* __restrict__ cols,
                     const offset_t* __restrict__ rows, const double* __restrict__ vec,
                     index_t count, double* out) {
    constexpr int group = Width < 32 ? Width : 32;
    index_t row = blockIdx.x * (blockDim.x / Width) + threadIdx.x / Width;
    int lane = threadIdx.x % Width;
    double sum = 0;
    if (row < count) {
        offset_t end = rows[row+1];
        #pragma unroll 4
        for (offset_t j = rows[row] + lane; j < end; j += Width)
            sum += values[j] * vec[cols[j]];
    }
    for (int d = group/2; d; d /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, d, group);
    if constexpr (Width > 32) {
        __shared__ double partial[Width/32];
        if (lane % 32 == 0) partial[lane/32] = sum;
        __syncthreads();
        if (lane >= 32) return;
        sum = lane < Width/32 ? partial[lane] : 0;
        for (int d = Width/64; d; d /= 2)
            sum += __shfl_down_sync(0xffffffff, sum, d);
    }
    if (!lane && row < count) out[row] = sum;
}

void spmvCpu(const double* val, const index_t* cols, const offset_t* rowDelimiters,
             const double* vec, const index_t dim, double* out) {
    #pragma omp parallel for schedule(static) num_threads(threadCount(rowDelimiters[dim]))
    for (index_t i = 0; i < dim; ++i) {
        double t = 0.0;
        for (offset_t j = rowDelimiters[i]; j < rowDelimiters[i + 1]; ++j) {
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
            printf("Non-finite result at index %u\n", first + i);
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

    if (!sparsity || numRows > INT_MAX) {
        if (!rank) fprintf(stderr, "Invalid sparsity or matrix dimension\n");
        return 1;
    }
    const offset_t cells = offset_t(numRows) * numRows;
    const offset_t nItems = cells / sparsity;
    if (!rank) {
        printf("Sparse Matrix-Vector Multiplication (SpMV) Benchmark\n");
        printf("Matrix size: %u x %u\n", numRows, numRows);
        printf("Sparsity: 1 out of %u entries is non-zero\n", sparsity);
        printf("Non-zero elements: %" PRIu64 " (%.2f%% sparse)\n",
               nItems, 100.0 * (1.0 - double(nItems) / cells));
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
        fprintf(stderr, "No CUDA device available\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    CUDA_CHECK(cudaSetDevice(localRank % devices));

    auto boundary = [=](int r) { return index_t(offset_t(numRows) * r / ranks); };
    index_t first = boundary(rank), count = boundary(rank+1) - first;
    std::vector<offset_t> rows(count+1);
    std::vector<index_t> cols;
    offset_t base = initRandomMatrix(cols, rows, first, count, numRows, nItems, rank);
    std::vector<double> vec(numRows), values(cols.size()), out(count), reference;
    fill(vec, 0, maxVal);
    fill(values, numRows + base, maxVal);

    if (validate) {
        if (!rank) printf("Computing reference solution...\n");
        reference.resize(count);
        spmvCpu(values.data(), cols.data(), rows.data(), vec.data(), count, reference.data());
    }
    auto dValues = upload(values);
    auto dCols = upload(cols);
    auto dRows = upload(rows);
    auto dVec = upload(vec);
    double* dOut = nullptr;
    if (count) {
        CUDA_CHECK(cudaMalloc(&dOut, count * sizeof(double)));
        if (!iterations) CUDA_CHECK(cudaMemset(dOut, 0, count * sizeof(double)));
    }
    // Use the same reduction order regardless of the MPI partition.
    const offset_t mean = numRows ? nItems / numRows : 0;
    auto launch = [&]() {
        if (!count) return;
        if (mean <= 4)
            spmv<4><<<(count+31)/32,128>>>(dValues, dCols, dRows, dVec, count, dOut);
        else if (mean <= 16)
            spmv<8><<<(count+15)/16,128>>>(dValues, dCols, dRows, dVec, count, dOut);
        else if (mean <= 256)
            spmv<32><<<(count+3)/4,128>>>(dValues, dCols, dRows, dVec, count, dOut);
        else
            spmv<128><<<count,128>>>(dValues, dCols, dRows, dVec, count, dOut);
    };

    if (!rank) printf("Computing SpMV...\n");
    if (iterations) launch(); // Warm up outside the measurement.
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    for (index_t i = 0; i < iterations; ++i) launch();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    double elapsed = MPI_Wtime() - start, seconds = 0;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (!rank) {
        printf("Computation time: %.3f ms\n", seconds * 1000);
        printf("Average time per iteration: %.3f ms\n", seconds * 1000 / iterations);
        printf("Performance: %.3f GFLOPS\n", 2.0 * nItems * iterations / seconds / 1e9);
    }
    if (count && (validate || printResults))
        CUDA_CHECK(cudaMemcpy(out.data(), dOut, count * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(dOut));
    CUDA_CHECK(cudaFree(dVec));
    CUDA_CHECK(cudaFree(dRows));
    CUDA_CHECK(cudaFree(dCols));
    CUDA_CHECK(cudaFree(dValues));

    if (printResults) {
        std::vector<int> counts(ranks), starts(ranks);
        for (int r = 0; r < ranks; ++r) {
            starts[r] = boundary(r);
            counts[r] = boundary(r+1) - starts[r];
        }
        std::vector<double> result(rank ? 0 : numRows);
        MPI_Gatherv(out.data(), count, MPI_DOUBLE, result.data(), counts.data(),
                    starts.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        if (!rank) print_results(result, "OutputVector");
    }
    if (validate) {
        if (!rank) printf("Validating result...\n");
        int valid = verifyResults(reference.data(), out.data(), count, first);
        int allValid;
        MPI_Allreduce(&valid, &allValid, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if (!rank) printf("Validation: %s\n", allValid ? "PASSED" : "FAILED");
        return !allValid;
    }
    return 0;
}

int main(int argc, char** argv) {
    int provided, rank, ranks;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) MPI_Abort(MPI_COMM_WORLD, 1);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    int status = run(argc, argv, rank, ranks);
    MPI_Finalize();
    return status;
}
