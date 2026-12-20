#include <algorithm>
#include <cmath>
#include <cstdint>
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

void checkCuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}
#define CUDA(call) checkCuda((call), #call)

// Reproduce glibc rand() without a shared lock or replaying earlier ranks' draws.
// The 31-word additive generator uses x[k] = x[k-3] + x[k-31] modulo 2^32.
class RandomStream {
    uint32_t state[31];
    int head = 0;

    uint32_t advance() {
        int lag = head < 3 ? head + 28 : head - 3;
        uint32_t word = (state[head] += state[lag]);
        if (++head == 31) head = 0;
        return word;
    }

public:
    RandomStream(uint32_t seed, uint64_t offset) {
        uint32_t initial[31];
        initial[0] = seed;
        for (int i = 1; i < 31; ++i)
            initial[i] = (16807ULL * initial[i - 1]) % 2147483647;
        for (int i = 0; i < 31; ++i) state[i] = initial[(i + 3) % 31];
        for (int i = 0; i < 310; ++i) advance();
        if (!offset) return;

        // Compute x^offset modulo x^31 - x^28 - 1 by repeated squaring.
        uint32_t coeff[31] = {1};
        for (int bit = 63 - __builtin_clzll(offset); bit >= 0; --bit) {
            uint32_t product[62] = {};
            int shift = (offset >> bit) & 1;
            for (int i = 0; i < 31; ++i)
                for (int j = 0; j < 31; ++j)
                    product[i + j + shift] += coeff[i] * coeff[j];
            for (int i = 61; i >= 31; --i) {
                product[i - 3] += product[i];
                product[i - 31] += product[i];
            }
            std::copy_n(product, 31, coeff);
        }
        uint32_t window[62];
        std::copy_n(state, 31, window);
        for (int i = 31; i < 62; ++i) window[i] = advance();
        for (int i = 0; i < 31; ++i) {
            state[i] = 0;
            for (int j = 0; j < 31; ++j) state[i] += window[i + j] * coeff[j];
        }
    }

    uint32_t next() { return advance() >> 1; }
};

struct Matrix {
    std::vector<index_t> rows, cols;
    std::vector<double> values, vec;
};

Matrix initialize(index_t dim, index_t first, index_t count, uint64_t items,
                  double maxVal, int rank) {
    Matrix a;
    const uint64_t cells = uint64_t(dim) * dim;
    const double prob = cells ? double(items) / cells : 0;
    uint32_t threshold = uint32_t(prob * RAND_MAX);
    // Match the original floating-point comparison at the cutoff.
    if (double(threshold) / RAND_MAX > prob) --threshold;
    if (double(threshold + 1) / RAND_MAX <= prob) ++threshold;

    std::vector<std::vector<index_t>> candidates(count);
    const int threads = std::min<uint64_t>(omp_get_max_threads(), 1 + uint64_t(count) * dim / 65536);
    #pragma omp parallel num_threads(threads)
    {
        const int tid = omp_get_thread_num(), team = omp_get_num_threads();
        index_t begin = uint64_t(count) * tid / team;
        index_t end = uint64_t(count) * (tid + 1) / team;
        RandomStream positions(8675309, uint64_t(first + begin) * dim);
        for (index_t i = begin; i < end; ++i) {
            auto& row = candidates[i];
            row.reserve(size_t(prob * dim * 1.1) + 8);
            for (index_t j = 0; j < dim; ++j)
                if (positions.next() <= threshold) row.push_back(j);
        }
    }

    uint64_t hits = 0, prefix = 0;
    for (const auto& row : candidates) hits += row.size();
    MPI_Exscan(&hits, &prefix, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
    if (!rank) prefix = 0;

    // At any boundary the serial generator caps hits at items and forces
    // enough trailing entries to meet the quota even if every remaining cell is used.
    auto assigned = [&](index_t i) {
        uint64_t left = cells - uint64_t(first + i) * dim;
        return std::min(items, std::max(prefix, items > left ? items - left : 0));
    };
    const uint64_t base = assigned(0);
    a.rows.resize(count + 1);
    for (index_t i = 0; i < count; ++i) {
        prefix += candidates[i].size();
        const uint64_t offset = assigned(i + 1) - base;
        if (offset > UINT32_MAX) {
            fprintf(stderr, "Local CSR exceeds 32-bit offsets. Use more MPI ranks.\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        a.rows[i + 1] = offset;
    }
    a.cols.resize(a.rows.back());
    a.values.resize(a.rows.back());
    a.vec.resize(dim);
    RandomStream vectorStream(1, 0);
    for (double& value : a.vec) value = maxVal * (vectorStream.next() * 0x1p-31);
    #pragma omp parallel num_threads(threads)
    {
        const int tid = omp_get_thread_num(), team = omp_get_num_threads();
        index_t begin = uint64_t(count) * tid / team;
        index_t end = uint64_t(count) * (tid + 1) / team;
        RandomStream values(1, dim + base + a.rows[begin]);
        for (index_t i = begin; i < end; ++i) {
            const auto& row = candidates[i];
            index_t length = a.rows[i + 1] - a.rows[i];
            for (index_t j = 0; j < length; ++j) {
                const index_t k = a.rows[i] + j;
                index_t latest = dim - length + j;
                a.cols[k] = j < row.size() ? std::min(row[j], latest) : latest;
                a.values[k] = maxVal * (values.next() * 0x1p-31);
            }
        }
    }
    return a;
}

constexpr int blockSize = 128;

// Short rows share a warp. Long rows use a full block with one partial sum per warp.
template<int width>
__global__ void spmvKernel(const double* __restrict__ values, const index_t* __restrict__ cols,
                           const index_t* __restrict__ rows, const double* __restrict__ vec,
                           index_t count, double* __restrict__ out) {
    const index_t row = blockIdx.x * (blockSize / width) + threadIdx.x / width;
    const int lane = threadIdx.x % width;
    double sum = 0;
    if (row < count) {
        const index_t end = rows[row + 1];
        for (uint64_t k = uint64_t(rows[row]) + lane; k < end; k += width)
            sum += values[k] * vec[cols[k]];
    }
    constexpr int lanes = width < 32 ? width : 32;
    #pragma unroll
    for (int step = lanes / 2; step; step /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, step, lanes);
    if constexpr (width > 32) {
        __shared__ double partial[width / 32];
        if (lane % 32 == 0) partial[lane / 32] = sum;
        __syncthreads();
        if (lane == 0)
            for (int i = 1; i < width / 32; ++i) sum += partial[i];
    }
    if (lane == 0 && row < count) out[row] = sum;
}

template<class T>
T* upload(const std::vector<T>& host) {
    if (host.empty()) return nullptr;
    T* device;
    const size_t bytes = host.size() * sizeof(T);
    CUDA(cudaMalloc(&device, bytes));
    CUDA(cudaMemcpy(device, host.data(), bytes, cudaMemcpyHostToDevice));
    return device;
}

void spmvCpu(const double* val, const index_t* cols, const index_t* rowDelimiters,
             const double* vec, const index_t dim, double* out) {
    const int threads = std::min<uint64_t>(omp_get_max_threads(), 1 + rowDelimiters[dim] / 32768);
    #pragma omp parallel for schedule(static) num_threads(threads)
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

    if (!sparsity || numRows > INT32_MAX) {
        if (!rank) fprintf(stderr, "Require positive sparsity and at most INT32_MAX rows.\n");
        return 1;
    }
    const uint64_t cells = uint64_t(numRows) * numRows;
    const uint64_t nItems = cells / sparsity;
    if (!rank) {
        printf("Sparse Matrix-Vector Multiplication (SpMV) Benchmark\n");
        printf("Matrix size: %u x %u\n", numRows, numRows);
        printf("Sparsity: 1 out of %u entries is non-zero\n", sparsity);
        printf("Non-zero elements: %" PRIu64 " (%.2f%% sparse)\n",
               nItems, cells ? 100.0 * (1.0 - static_cast<double>(nItems) / cells) : 100.0);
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
    CUDA(cudaGetDeviceCount(&devices));
    if (!devices) {
        fprintf(stderr, "No CUDA device available\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    CUDA(cudaSetDevice(localRank % devices));

    auto boundary = [=](int r) { return index_t(uint64_t(numRows) * r / ranks); };
    const index_t first = boundary(rank), count = boundary(rank + 1) - first;
    Matrix a = initialize(numRows, first, count, nItems, maxVal, rank);
    std::vector<double> reference, result(count);
    if (validate) {
        if (!rank) printf("Computing reference solution...\n");
        reference.resize(count);
        spmvCpu(a.values.data(), a.cols.data(), a.rows.data(), a.vec.data(), count, reference.data());
    }

    auto values = upload(a.values);
    auto cols = upload(a.cols);
    auto rows = upload(a.rows);
    auto vec = upload(a.vec);
    auto out = upload(result);
    // Use the global mean so changing rank count preserves the reduction order.
    const uint64_t average = numRows ? nItems / numRows : 0;
    auto launch = [&]() {
        if (!count) return;
        if (average >= 512)
            spmvKernel<blockSize><<<count, blockSize>>>(values, cols, rows, vec, count, out);
        else if (average >= 16)
            spmvKernel<32><<<(count + 3) / 4, blockSize>>>(values, cols, rows, vec, count, out);
        else if (average >= 4)
            spmvKernel<8><<<(count + 15) / 16, blockSize>>>(values, cols, rows, vec, count, out);
        else
            spmvKernel<2><<<(count + 63) / 64, blockSize>>>(values, cols, rows, vec, count, out);
    };
    if (!rank) printf("Computing SpMV...\n");
    if (iterations) launch(); // Warm up module loading and caches outside the timed interval.
    CUDA(cudaGetLastError());
    CUDA(cudaDeviceSynchronize());
    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    for (index_t iter = 0; iter < iterations; ++iter) launch();
    CUDA(cudaGetLastError());
    CUDA(cudaDeviceSynchronize());
    double elapsed = MPI_Wtime() - start, seconds = 0;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (!rank) {
        printf("Computation time: %.3f ms\n", seconds * 1000);
        printf("Average time per iteration: %.3f ms\n", iterations ? seconds * 1000 / iterations : 0);
        printf("Performance: %.3f GFLOPS\n", seconds ? 2.0 * nItems * iterations / seconds / 1e9 : 0);
    }
    if (count && (printResults || validate))
        CUDA(cudaMemcpy(result.data(), out, count * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA(cudaFree(values));
    CUDA(cudaFree(cols));
    CUDA(cudaFree(rows));
    CUDA(cudaFree(vec));
    CUDA(cudaFree(out));

    int failed = 0;
    if (printResults || validate) {
        std::vector<int> counts(ranks), offsets(ranks);
        for (int r = 0; r < ranks; ++r) {
            offsets[r] = boundary(r);
            counts[r] = boundary(r + 1) - offsets[r];
        }
        auto gather = [&](const std::vector<double>& local) {
            std::vector<double> global(rank ? 0 : numRows);
            MPI_Gatherv(local.data(), count, MPI_DOUBLE, global.data(), counts.data(),
                        offsets.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
            return global;
        };
        auto output = gather(result);
        if (!rank && printResults) print_results(output, "OutputVector");
        if (validate) {
            auto expected = gather(reference);
            if (!rank) {
                printf("Validating result...\n");
                failed = !verifyResults(expected.data(), output.data(), numRows);
                printf("Validation: %s\n", failed ? "FAILED" : "PASSED");
            }
            MPI_Bcast(&failed, 1, MPI_INT, 0, MPI_COMM_WORLD);
        }
    }
    return failed;
}

int main(int argc, char** argv) {
    int provided, rank, ranks;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) MPI_Abort(MPI_COMM_WORLD, 1);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    int status = benchmark(argc, argv, rank, ranks);
    MPI_Finalize();
    return status;
}
