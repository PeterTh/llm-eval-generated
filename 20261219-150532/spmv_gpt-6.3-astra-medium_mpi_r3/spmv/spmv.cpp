#define OMPI_SKIP_MPICXX 1
#define MPICH_SKIP_MPICXX 1
#include <mpi.h>

#include <algorithm>
#include <array>
#include <bit>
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

// Each rank starts at its own position in the original rand() stream.
// glibc uses a 31-word additive generator, dropping the low bit on output.
class RandomStream {
#ifdef __GLIBC__
    using State = std::array<uint32_t, 31>;
    State state;
    unsigned head = 0;

    // Compute x^offset modulo x^31 - x^28 - 1 by repeated squaring.
    // These coefficients advance the recurrence in logarithmic time.
    static State jump(uint64_t offset) {
        State coeff{};
        coeff[0] = 1;
        for (int bit = static_cast<int>(std::bit_width(offset)) - 1; bit >= 0; --bit) {
            std::array<uint32_t, 62> product{};
            const unsigned shift = (offset >> bit) & 1;
            for (unsigned i = 0; i < 31; ++i)
                for (unsigned j = 0; j < 31; ++j)
                    product[i + j + shift] += coeff[i] * coeff[j];
            for (int i = 61; i >= 31; --i) {
                product[i - 31] += product[i];
                product[i - 3] += product[i];
            }
            std::copy_n(product.begin(), 31, coeff.begin());
        }
        return coeff;
    }

public:
    RandomStream(unsigned seed, uint64_t offset) {
        random_data rng{};
        alignas(int32_t) char buffer[128];
        initstate_r(seed, buffer, sizeof(buffer), &rng);
        // Read the history from oldest to newest, starting at the next
        // word that glibc will replace. All arithmetic wraps modulo 2^32.
        std::array<uint32_t, 61> history;
        for (int i = 0; i < 31; ++i)
            history[i] = rng.state[(rng.fptr - rng.state + i) % 31];
        for (int i = 31; i < 61; ++i)
            history[i] = history[i - 31] + history[i - 3];
        const State coeff = jump(offset);
        for (int i = 0; i < 31; ++i) {
            state[i] = 0;
            for (int j = 0; j < 31; ++j)
                state[i] += coeff[j] * history[i + j];
        }
    }

    uint32_t next() {
        const unsigned lag = head < 3 ? head + 28 : head - 3;
        const uint32_t word = state[head] += state[lag];
        if (++head == 31) head = 0;
        return word >> 1;
    }
#else
public:
    // Other C libraries may implement a different rand() sequence.
    RandomStream(unsigned seed, uint64_t offset) {
        srand(seed);
        for (uint64_t i = 0; i < offset; ++i) rand();
    }
    uint32_t next() { return rand(); }
#endif
};

void fill(std::vector<double>& values, double maxVal, uint64_t offset) {
    RandomStream rng(1, offset);
    for (double& value : values)
        value = maxVal * (rng.next() / (static_cast<double>(RAND_MAX) + 1.0));
}

// Generate independent Bernoulli trials for this contiguous block of rows.
// A single prefix sum then reproduces the serial generator's exact quota.
uint64_t initRandomMatrix(std::vector<index_t>& cols, std::vector<uint64_t>& rows,
                          uint64_t n, index_t dim, index_t first, int rank) {
    if (!n) return 0;
    const uint64_t cells = uint64_t(dim) * dim;
    const uint64_t start = uint64_t(first) * dim;
    const index_t count = rows.size() - 1;
    if (n == cells) {
        cols.resize(uint64_t(count) * dim);
        for (index_t i = 0; i < count; ++i) {
            for (index_t j = 0; j < dim; ++j) cols[rows[i] + j] = j;
            rows[i + 1] = rows[i] + dim;
        }
        return start;
    }
    const double prob = static_cast<double>(n) / cells;
    uint32_t cutoff = prob * RAND_MAX;
    // Match the rounded division in the original comparison at the boundary.
    if (double(cutoff) / RAND_MAX > prob) --cutoff;
    if (double(cutoff + 1) / RAND_MAX <= prob) ++cutoff;

    RandomStream rng(8675309, start);
    const double expected = prob * count * dim;
    cols.reserve(static_cast<size_t>(expected + 8 * std::sqrt(expected)));
    for (index_t i = 0; i < count; ++i) {
        for (index_t j = 0; j < dim; ++j)
            if (rng.next() <= cutoff) cols.push_back(j);
        rows[i + 1] = cols.size();
    }

    const uint64_t hits = cols.size();
    uint64_t prefix = 0;
    MPI_Exscan(&hits, &prefix, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
    if (rank == 0) prefix = 0;

    // At any boundary we keep at most n hits and skip at most cells-n
    // misses. Once either limit is reached, the remaining tail is fixed.
    auto assigned = [&](index_t i) {
        const uint64_t position = start + uint64_t(i) * dim;
        const uint64_t required = n - std::min(n, cells - position);
        return std::clamp(prefix + rows[i], required, n);
    };
    const uint64_t base = assigned(0);
    const uint64_t size = assigned(count) - base;
    cols.resize(size);
    if (size < hits) {
        for (auto& end : rows) end = std::min(end, size);
    } else if (size > hits) {
        // Merge forced entries backwards in place until the original
        // columns and row offsets are valid again.
        uint64_t end = size;
        for (index_t i = count; i > 0 && end > rows[i]; --i) {
            const uint64_t begin = assigned(i - 1) - base;
            uint64_t read = rows[i];
            rows[i] = end;
            for (index_t j = dim; end > begin && end > read; ) {
                --j;
                if (read > rows[i - 1] && cols[read - 1] == j) --read;
                cols[--end] = j;
            }
            end = begin;
        }
    }
    return base;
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
//   vec: global dense input vector
//   dim: number of local rows
//   out: output - result from the spmv calculation
//
// ****************************************************************************
void spmvCpu(const double* val, const index_t* cols, const uint64_t* rowDelimiters,
             const double* vec, const index_t dim, double* out) {
    for (index_t i = 0; i < dim; ++i) {
        double t = 0.0;
        for (uint64_t j = rowDelimiters[i]; j < rowDelimiters[i + 1]; ++j) {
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
            if (rank == 0) printUsage(argv[0]);
            return 0;
        } else {
            if (rank == 0) printf("Unknown option: %s\n", argv[i]);
            if (rank == 0) printUsage(argv[0]);
            return 1;
        }
    }

    if (!sparsity || numRows > INT_MAX) {
        if (rank == 0) fprintf(stderr, "Invalid matrix size or sparsity.\n");
        return 1;
    }
    const uint64_t cells = uint64_t(numRows) * numRows;
    const uint64_t nItems = cells / sparsity;
    if (rank == 0) {
        printf("Sparse Matrix-Vector Multiplication (SpMV) Benchmark\n");
        printf("Matrix size: %u x %u\n", numRows, numRows);
        printf("Sparsity: 1 out of %u entries is non-zero\n", sparsity);
        printf("Non-zero elements: %" PRIu64 " (%.2f%% sparse)\n",
               nItems, 100.0 * (1.0 - static_cast<double>(nItems) / cells));
        printf("Iterations: %u\n", iterations);
        printf("Max value: %.2f\n", maxVal);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing data structures...\n");
    }

    const int block = numRows / ranks;
    const int extra = numRows % ranks;
    auto firstRow = [&](int r) { return r * block + std::min(r, extra); };
    const index_t first = firstRow(rank);
    const index_t count = firstRow(rank + 1) - first;
    std::vector<uint64_t> rows(count + 1);
    std::vector<index_t> cols;
    const uint64_t offset = initRandomMatrix(cols, rows, nItems, numRows, first, rank);
    // Every rank needs random access to the same immutable dense vector.
    std::vector<double> vec(numRows), values(cols.size()), out(count);
    fill(vec, maxVal, 0);
    fill(values, maxVal, numRows + offset);

    std::vector<double> reference;
    if (validate) {
        if (rank == 0) printf("Computing reference solution...\n");
        reference.resize(count);
        spmvCpu(values.data(), cols.data(), rows.data(), vec.data(), count, reference.data());
    }

    if (rank == 0) printf("Computing SpMV...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    for (index_t iter = 0; iter < iterations; ++iter)
        spmvCpu(values.data(), cols.data(), rows.data(), vec.data(), count, out.data());
    const double elapsed = MPI_Wtime() - start;
    double seconds = 0;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("Computation time: %.0f ms\n", seconds * 1000);
        printf("Average time per iteration: %.3f ms\n", iterations ? seconds * 1000 / iterations : 0);
        printf("Performance: %.3f GFLOPS\n", seconds ? 2e-9 * nItems * iterations / seconds : 0);
    }

    if (printResults) {
        std::vector<int> counts, offsets;
        std::vector<double> result;
        if (rank == 0) {
            result.resize(numRows);
            for (int r = 0; r < ranks; ++r) {
                offsets.push_back(firstRow(r));
                counts.push_back(firstRow(r + 1) - firstRow(r));
            }
        }
        MPI_Gatherv(out.data(), count, MPI_DOUBLE, result.data(), counts.data(),
                    offsets.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        if (rank == 0) print_results(result, "OutputVector");
    }

    if (validate) {
        if (rank == 0) printf("Validating result...\n");
        const int valid = verifyResults(reference.data(), out.data(), count, first);
        int allValid;
        MPI_Allreduce(&valid, &allValid, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        if (rank == 0) printf("Validation: %s\n", allValid ? "PASSED" : "FAILED");
        return allValid ? 0 : 1;
    }
    return 0;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, ranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    const int status = benchmark(argc, argv, rank, ranks);
    MPI_Finalize();
    return status;
}
