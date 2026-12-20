#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <mpi.h>

#include "../common/results_output.hpp"

using index_t = uint32_t;

// Constants
constexpr double MAX_RELATIVE_ERROR = 0.02;

// Start at an arbitrary offset in the serial rand() stream. This lets ranks
// generate their own CSR blocks without storing the whole matrix on rank 0.
class RandomStream {
#ifdef __GLIBC__
    // glibc's default generator adds the words 31 and 3 positions back,
    // modulo 2^32, then drops the low bit. Keep the unshifted state.
    using State = std::array<uint32_t, 31>;
    State state{};
    unsigned head = 0;

    static void advance(State& words) {
        const uint32_t next = words[0] + words[28];
        std::rotate(words.begin(), words.begin() + 1, words.end());
        words.back() = next;
    }

    // Compute x^offset modulo x^31 - x^28 - 1 by repeated squaring.
    // The coefficients express the requested word in terms of the seed.
    static State jump(uint64_t offset) {
        State coeff{};
        coeff[0] = 1;
        for (uint64_t bit = uint64_t{1} << 63; bit; bit >>= 1) {
            if (bit > offset) continue;
            uint32_t square[62]{};
            const unsigned shift = (offset & bit) != 0;
            for (unsigned i = 0; i < 31; ++i)
                for (unsigned j = 0; j < 31; ++j)
                    square[i + j + shift] += coeff[i] * coeff[j];
            for (int i = 61; i >= 31; --i) {
                square[i - 31] += square[i];
                square[i - 3] += square[i];
            }
            std::copy_n(square, 31, coeff.begin());
        }
        return coeff;
    }
#endif

public:
    RandomStream(unsigned seed, uint64_t offset) {
#ifdef __GLIBC__
        State initial{};
        initial[0] = seed;
        for (unsigned i = 1; i < 31; ++i)
            initial[i] = (16807ULL * initial[i - 1]) % 2147483647;
        // The first update adds seed words 3 and 0.
        std::rotate(initial.begin(), initial.begin() + 3, initial.end());
        // glibc discards 310 generated words after seeding.
        const State coeff = jump(31 + 310 + offset);
        for (auto& word : state) {
            for (unsigned j = 0; j < 31; ++j)
                word += coeff[j] * initial[j];
            advance(initial);
        }
#else
        // Other C libraries may implement a different rand() sequence.
        std::srand(seed);
        for (uint64_t i = 0; i < offset; ++i) std::rand();
#endif
    }

    uint32_t next() {
#ifdef __GLIBC__
        const uint32_t value = state[head];
        state[head] += state[head < 3 ? head + 28 : head - 3];
        if (++head == 31) head = 0;
        return value >> 1;
#else
        return std::rand();
#endif
    }
};

void fill(std::vector<double>& values, double maxVal, uint64_t offset) {
    RandomStream stream(1, offset);
    for (double& value : values)
        value = maxVal * (stream.next() / (static_cast<double>(RAND_MAX) + 1.0));
}

// Generate the independent random selections first. A prefix sum then tells
// each rank where the serial generator would run out of nonzeros or zeros.
uint64_t initRandomMatrix(std::vector<index_t>& cols, std::vector<index_t>& rows,
                          index_t n, index_t dim, index_t firstRow, int rank) {
    const uint64_t cells = uint64_t{dim} * dim;
    const uint64_t start = uint64_t{firstRow} * dim;
    const index_t count = rows.size() - 1;
    const uint64_t localCells = uint64_t{count} * dim;
    if (!n) return 0;

    if (n == cells) {
        cols.resize(localCells);
        for (index_t i = 0; i < count; ++i) {
            for (index_t j = 0; j < dim; ++j) cols[rows[i] + j] = j;
            rows[i + 1] = rows[i] + dim;
        }
        return start;
    }

    const double prob = static_cast<double>(n) / cells;
    // Convert the original rand()/RAND_MAX <= prob test to an integer test.
    uint32_t threshold = prob * RAND_MAX;
    while (threshold < RAND_MAX && (threshold + 1.0) / RAND_MAX <= prob) ++threshold;
    while (static_cast<double>(threshold) / RAND_MAX > prob) --threshold;
    RandomStream stream(8675309, start);
    cols.reserve(uint64_t{count} * n / dim + dim);
    for (index_t i = 0; i < count; ++i) {
        for (index_t j = 0; j < dim; ++j) {
            if (stream.next() <= threshold && cols.size() < n)
                cols.push_back(j);
        }
        rows[i + 1] = cols.size();
    }

    const uint64_t hits = cols.size();
    uint64_t prefix = 0;
    MPI_Exscan(&hits, &prefix, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
    if (rank == 0) prefix = 0;

    const uint64_t zeros = cells - n;
    const uint64_t skipped = start - prefix;
    const uint64_t allowed = zeros - std::min(zeros, skipped);
    if (prefix + hits >= n) {
        // Once the nonzero quota is reached all remaining rows are empty.
        const index_t keep = n - std::min<uint64_t>(prefix, n);
        cols.resize(keep);
        for (auto& end : rows) end = std::min(end, keep);
    } else if (localCells - hits > allowed) {
        // Once the zero quota is reached the rest of the matrix is dense.
        index_t row = 0;
        while (row < count && uint64_t{row + 1} * dim - rows[row + 1] <= allowed)
            ++row;
        index_t keep = rows[row];
        while (keep < rows[row + 1] && uint64_t{row} * dim + cols[keep] - keep < allowed)
            ++keep;
        index_t col = allowed + keep - uint64_t{row} * dim;
        cols.resize(keep);
        for (; row < count; ++row, col = 0) {
            for (; col < dim; ++col) cols.push_back(col);
            rows[row + 1] = cols.size();
        }
    }
    // Account for any quota reached before this block when indexing values.
    return std::clamp(prefix, start - std::min(start, zeros), uint64_t{n});
}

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
//   first: global index of the first local row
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

    const uint64_t cells = uint64_t{numRows} * numRows;
    if (!sparsity || numRows > INT_MAX || cells / sparsity > UINT32_MAX) {
        if (!rank) fprintf(stderr, "Invalid sparsity or matrix too large for CSR indices.\n");
        return 1;
    }
    const index_t nItems = cells / sparsity;
    if (!rank) {
        printf("Sparse Matrix-Vector Multiplication (SpMV) Benchmark\n");
        printf("Matrix size: %u x %u\n", numRows, numRows);
        printf("Sparsity: 1 out of %u entries is non-zero\n", sparsity);
        printf("Non-zero elements: %u (%.2f%% sparse)\n",
               nItems, 100.0 * (1.0 - static_cast<double>(nItems) / cells));
        printf("Iterations: %u\n", iterations);
        printf("Max value: %.2f\n", maxVal);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing data structures...\n");
    }

    const auto boundary = [=](int r) { return uint64_t{numRows} * r / ranks; };
    const index_t first = boundary(rank);
    const index_t localRows = boundary(rank + 1) - first;
    std::vector<index_t> cols, rows(localRows + 1);
    const uint64_t offset = initRandomMatrix(cols, rows, nItems, numRows, first, rank);
    std::vector<double> vec(numRows), values(cols.size()), out(localRows);
    fill(vec, maxVal, 0);
    fill(values, maxVal, numRows + offset);

    std::vector<double> reference;
    if (validate) {
        if (!rank) printf("Computing reference solution...\n");
        reference.resize(localRows);
        spmvCpu(values.data(), cols.data(), rows.data(), vec.data(), localRows, reference.data());
    }

    if (!rank) printf("Computing SpMV...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    for (index_t iter = 0; iter < iterations; ++iter)
        spmvCpu(values.data(), cols.data(), rows.data(), vec.data(), localRows, out.data());
    const double elapsed = MPI_Wtime() - start;
    double seconds = 0;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (!rank) {
        printf("Computation time: %.0f ms\n", seconds * 1000);
        printf("Average time per iteration: %.3f ms\n", iterations ? seconds * 1000 / iterations : 0);
        printf("Performance: %.3f GFLOPS\n", seconds ? 2.0 * nItems * iterations / seconds / 1e9 : 0);
    }

    if (printResults) {
        std::vector<int> counts, offsets;
        std::vector<double> result;
        if (!rank) {
            result.resize(numRows);
            for (int r = 0; r < ranks; ++r) {
                offsets.push_back(boundary(r));
                counts.push_back(boundary(r + 1) - boundary(r));
            }
        }
        MPI_Gatherv(out.data(), localRows, MPI_DOUBLE, result.data(), counts.data(),
                    offsets.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        if (!rank) print_results(result, "OutputVector");
    }

    if (validate) {
        if (!rank) printf("Validating result...\n");
        const int valid = verifyResults(reference.data(), out.data(), localRows, first);
        int allValid;
        MPI_Allreduce(&valid, &allValid, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        if (!rank) printf("Validation: %s\n", allValid ? "PASSED" : "FAILED");
        return allValid ? 0 : 1;
    }
    return 0;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, ranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    const int status = run(argc, argv, rank, ranks);
    MPI_Finalize();
    return status;
}
