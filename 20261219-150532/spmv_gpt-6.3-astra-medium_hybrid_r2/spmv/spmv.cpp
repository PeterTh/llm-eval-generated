#include <cuda_runtime.h>
#include <mpi.h>
#include <omp.h>
#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../common/results_output.hpp"

using index_t = uint32_t;

// Constants
constexpr double MAX_RELATIVE_ERROR = 0.02;

static void checkCuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}
#define CUDA(call) checkCuda((call), #call)

// glibc rand() uses an additive sequence x[i] = x[i-31] + x[i-3]
// modulo 2^32, discarding the low bit on output. Jump directly to a
// rank/thread's starting position without generating preceding rows.
class RandomStream {
    using State = std::array<uint32_t, 31>;
    State state{};
    int head = 0;

    // Multiply polynomials modulo x^31 - x^28 - 1.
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
        State initial{};
        initial[0] = seed;
        for (int i = 1; i < 31; ++i)
            initial[i] = (16807ULL * initial[i-1]) % 2147483647;
        // Repeat the first three seed words and skip 310 warmup draws.
        std::rotate(initial.begin(), initial.begin()+3, initial.end());
        offset += 310;
        State power{}, jump{};
        power[1] = jump[0] = 1;
        while (offset) {
            if (offset & 1) jump = multiply(jump, power);
            offset >>= 1;
            if (offset) power = multiply(power, power);
        }
        for (auto& word : state) {
            for (int i = 0; i < 31; ++i) word += initial[i] * jump[i];
            const uint32_t high = jump[30];
            for (int i = 30; i > 0; --i) jump[i] = jump[i-1];
            jump[0] = high;
            jump[28] += high;
        }
    }

    uint32_t next() {
        const uint32_t word = state[head] += state[head < 3 ? head+28 : head-3];
        if (++head == 31) head = 0;
        return word >> 1;
    }
};

static void fill(double* data, size_t count, double scale, uint64_t offset) {
    #pragma omp parallel if(count >= 32768)
    {
        const size_t id = omp_get_thread_num(), threads = omp_get_num_threads();
        const size_t begin = count * id / threads, end = count * (id+1) / threads;
        RandomStream stream(1, offset + begin);
        for (size_t i = begin; i < end; ++i)
            data[i] = scale * (stream.next() / 2147483648.0);
    }
}

// Rows in a slice are interleaved by column position. Adjacent CUDA
// threads read adjacent values and indices, preserving each row's original
// summation order. Lengths exclude padding, including for empty rows.
constexpr int slice = 32;
struct Matrix {
    index_t regularRows = 0;
    std::vector<uint64_t> offsets;
    std::vector<index_t> lengths, columns;
    std::vector<double> values;
};

static Matrix makeMatrix(index_t dim, index_t first, index_t rows,
                         uint64_t nnz, double scale) {
    const uint64_t cells = uint64_t(dim) * dim;
    const double probability = cells ? double(nnz) / cells : 0;
    uint32_t threshold = uint32_t(probability * RAND_MAX);
    if (double(threshold) / RAND_MAX > probability) --threshold;
    std::vector<std::vector<index_t>> candidates(rows);
    #pragma omp parallel
    {
        const uint64_t id = omp_get_thread_num(), threads = omp_get_num_threads();
        const index_t begin = rows * id / threads, end = rows * (id+1) / threads;
        RandomStream stream(8675309, uint64_t(first + begin) * dim);
        for (index_t r = begin; r < end; ++r) {
            auto& cols = candidates[r];
            cols.reserve(nnz / dim + 8);
            for (index_t c = 0; c < dim; ++c)
                if (stream.next() <= threshold) cols.push_back(c);
        }
    }

    std::vector<uint64_t> prefix(rows + 1);
    for (index_t r = 0; r < rows; ++r)
        prefix[r+1] = prefix[r] + candidates[r].size();
    uint64_t preceding = 0;
    MPI_Exscan(&prefix.back(), &preceding, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
    if (!first) preceding = 0;
    // The serial generator stops at nnz successes or forces every
    // remaining entry once the budget of zeroes is exhausted.
    for (index_t r = 0; r <= rows; ++r) {
        const uint64_t remaining = cells - uint64_t(first + r) * dim;
        prefix[r] = std::clamp(preceding + prefix[r], nnz - std::min(nnz, remaining), nnz);
    }

    Matrix a;
    // A forced suffix can make the final row much longer than its
    // neighbors. Store it contiguously to avoid padding an entire slice.
    a.regularRows = rows;
    if (rows && first + rows == dim && prefix[rows] - prefix[rows-1] > 2 * (nnz / dim) + 64)
        --a.regularRows;
    a.lengths.resize(rows);
    a.offsets.push_back(0);
    for (index_t r = 0; r < rows; r += slice) {
        index_t width = 0;
        for (index_t i = r; i < std::min(rows, r + slice); ++i) {
            a.lengths[i] = prefix[i+1] - prefix[i];
            if (i < a.regularRows) width = std::max(width, a.lengths[i]);
        }
        a.offsets.push_back(a.offsets.back() + uint64_t(width) * slice);
    }
    const size_t storage = a.offsets.back() + (rows > a.regularRows ? a.lengths.back() : 0);
    a.columns.resize(storage);
    a.values.resize(storage);
    #pragma omp parallel
    {
        const uint64_t id = omp_get_thread_num(), threads = omp_get_num_threads();
        const size_t slices = a.offsets.size()-1;
        const index_t begin = std::min<size_t>(rows, slices * id / threads * slice);
        const index_t end = std::min<size_t>(rows, slices * (id+1) / threads * slice);
        RandomStream stream(1, dim + prefix[begin]);
        for (index_t r = begin; r < end; ++r) {
            const auto& cols = candidates[r];
            const size_t stride = r < a.regularRows ? slice : 1;
            size_t pos = r < a.regularRows ? a.offsets[r/slice] + r%slice : a.offsets.back();
            for (index_t j = 0; j < a.lengths[r]; ++j, pos += stride) {
                const index_t latest = dim - a.lengths[r] + j;
                a.columns[pos] = j < cols.size() ? std::min(cols[j], latest) : latest;
                a.values[pos] = scale * (stream.next() / 2147483648.0);
            }
        }
    }
    return a;
}

template<class T>
static T* upload(const std::vector<T>& data) {
    T* device = nullptr;
    if (!data.empty()) {
        CUDA(cudaMalloc(&device, data.size() * sizeof(T)));
        CUDA(cudaMemcpy(device, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    return device;
}

__global__ void spmv(const double* __restrict__ values, const index_t* __restrict__ cols,
                     const uint64_t* __restrict__ offsets, const index_t* __restrict__ lengths,
                     const double* __restrict__ vec, index_t rows, double* __restrict__ out,
                     size_t tailStart, index_t tailLength) {
    // The first warp cooperatively fetches the long row in tiles. A
    // single lane adds the staged products in their original order.
    if (tailLength && blockIdx.x == 0) {
        constexpr int tile = 256;
        __shared__ double staged[tile];
        double total = 0;
        for (index_t base = 0; base < tailLength; base += tile) {
            const index_t count = min(index_t(tile), tailLength - base);
            #pragma unroll
            for (int k = threadIdx.x; k < tile; k += slice) {
                const size_t i = tailStart + base + k;
                if (k < count) staged[k] = __dmul_rn(values[i], vec[cols[i]]);
            }
            __syncwarp();
            if (threadIdx.x == 0) {
                #pragma unroll 16
                for (index_t k = 0; k < count; ++k) total += staged[k];
            }
            __syncwarp();
        }
        if (threadIdx.x == 0) out[rows] = total;
        return;
    }
    const index_t r = (blockIdx.x - (tailLength != 0)) * slice + threadIdx.x;
    if (r >= rows) return;
    size_t pos = offsets[r/slice] + r%slice;
    double sum = 0;
    // Issue independent gathers together to hide the latency of vec loads.
    constexpr int batch = 16;
    index_t remaining = lengths[r];
    while (remaining >= batch) {
        double products[batch];
        #pragma unroll
        for (int k = 0; k < batch; ++k) {
            const size_t i = pos + k * slice;
            products[k] = __dmul_rn(values[i], vec[cols[i]]);
        }
        #pragma unroll
        for (int k = 0; k < batch; ++k) sum += products[k];
        pos += batch * slice;
        remaining -= batch;
    }
    #pragma unroll
    for (int k = 0; k < batch - 1; ++k) {
        const size_t i = pos + k * slice;
        if (k < remaining) sum += __dmul_rn(values[i], vec[cols[i]]);
    }
    out[r] = sum;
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

static int run(int argc, char** argv, int rank, int ranks) {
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
        if (!rank) fprintf(stderr, "Invalid matrix size or sparsity\n");
        return 1;
    }
    const uint64_t cells = uint64_t(numRows) * numRows;
    const uint64_t nItems = cells / sparsity;
    if (!rank) {
        printf("Sparse Matrix-Vector Multiplication (SpMV) Benchmark\n");
        printf("Matrix size: %u x %u\n", numRows, numRows);
        printf("Sparsity: 1 out of %u entries is non-zero\n", sparsity);
        printf("Non-zero elements: %" PRIu64 " (%.2f%% sparse)\n", nItems,
               100.0 * (1.0 - double(nItems) / cells));
        printf("Iterations: %u\nMax value: %.2f\n", iterations, maxVal);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing data structures...\n");
    }
    MPI_Comm local;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local);
    int localRank, localSize, devices;
    MPI_Comm_rank(local, &localRank);
    MPI_Comm_size(local, &localSize);
    MPI_Comm_free(&local);
    CUDA(cudaGetDeviceCount(&devices));
    if (!devices) {
        fprintf(stderr, "Rank %d has no visible CUDA device\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    CUDA(cudaSetDevice(localRank % devices));

    auto boundary = [&](int p) { return index_t(uint64_t(numRows) * p / ranks); };
    const index_t first = boundary(rank), rows = boundary(rank+1) - first;
    if (!getenv("OMP_NUM_THREADS"))
        omp_set_num_threads(std::max(1, std::min(omp_get_max_threads() / localSize,
                            int(std::min<uint64_t>(64, 1 + uint64_t(rows)*numRows/262144)))));

    std::vector<double> vec(numRows), out(rows), reference;
    fill(vec.data(), numRows, maxVal, 0);
    Matrix a = makeMatrix(numRows, first, rows, nItems, maxVal);
    if (validate) {
        if (!rank) printf("Computing reference solution...\n");
        reference.resize(rows);
        #pragma omp parallel for schedule(static)
        for (index_t r = 0; r < rows; ++r) {
            double sum = 0;
            const size_t stride = r < a.regularRows ? slice : 1;
            size_t pos = r < a.regularRows ? a.offsets[r/slice] + r%slice : a.offsets.back();
            for (index_t j = 0; j < a.lengths[r]; ++j, pos += stride)
                sum += a.values[pos] * vec[a.columns[pos]];
            reference[r] = sum;
        }
    }

    auto values = upload(a.values);
    auto cols = upload(a.columns);
    auto offsets = upload(a.offsets);
    auto lengths = upload(a.lengths);
    auto input = upload(vec);
    double* output = nullptr;
    if (rows) CUDA(cudaMalloc(&output, rows * sizeof(double)));
    const index_t regular = a.regularRows;
    const index_t tailLength = rows > regular ? a.lengths.back() : 0;
    const size_t tailStart = a.offsets.back();
    a = Matrix{};
    constexpr unsigned block = slice;
    const unsigned grid = (regular + block - 1) / block + (tailLength != 0);
    if (rows && iterations) {
        spmv<<<grid, block>>>(values, cols, offsets, lengths, input, regular, output, tailStart, tailLength);
        CUDA(cudaDeviceSynchronize());
    }
    if (!rank) printf("Computing SpMV...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    if (rows && iterations) {
        for (index_t iter = 0; iter < iterations; ++iter)
            spmv<<<grid, block>>>(values, cols, offsets, lengths, input, regular, output, tailStart, tailLength);
        CUDA(cudaGetLastError());
        CUDA(cudaDeviceSynchronize());
    }
    const double elapsed = MPI_Wtime() - start;
    double seconds = 0;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (!rank) {
        printf("Computation time: %.3f ms\n", seconds * 1000);
        printf("Average time per iteration: %.3f ms\n", iterations ? seconds * 1000 / iterations : 0);
        printf("Performance: %.3f GFLOPS\n", seconds ? 2.0 * nItems * iterations / seconds / 1e9 : 0);
    }
    if (rows && iterations)
        CUDA(cudaMemcpy(out.data(), output, rows * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA(cudaFree(output));
    CUDA(cudaFree(input));
    CUDA(cudaFree(lengths));
    CUDA(cudaFree(offsets));
    CUDA(cudaFree(cols));
    CUDA(cudaFree(values));

    if (printResults) {
        std::vector<int> counts(ranks), starts(ranks);
        for (int p = 0; p < ranks; ++p) {
            starts[p] = boundary(p);
            counts[p] = boundary(p+1) - boundary(p);
        }
        std::vector<double> result(rank ? 0 : numRows);
        MPI_Gatherv(out.data(), rows, MPI_DOUBLE, result.data(), counts.data(),
                    starts.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        if (!rank) print_results(result, "OutputVector");
    }
    if (validate) {
        if (!rank) printf("Validating result...\n");
        int valid = verifyResults(reference.data(), out.data(), rows, first);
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
    const int status = run(argc, argv, rank, ranks);
    MPI_Finalize();
    return status;
}
