#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <mpi.h>

#include "../common/results_output.hpp"

using index_t = uint32_t;

// Constants
constexpr double MAX_RELATIVE_ERROR = 0.02;

// Seek to a rank's portion of the serial rand() stream without generating
// the preceding rows. glibc's default generator adds words 31 and 3 steps
// back modulo 2^32, then drops the low bit.
class RandomStream {
#ifdef __GLIBC__
    using State = std::array<uint32_t, 31>;
    State words{};
    unsigned head = 0;

    // Multiply shift polynomials modulo x^31 - x^28 - 1.
    static State multiply(const State& a, const State& b) {
        std::array<uint32_t, 61> product{};
        for (int i = 0; i < 31; ++i)
            for (int j = 0; j < 31; ++j)
                product[i + j] += a[i] * b[j];
        for (int i = 60; i >= 31; --i) {
            product[i - 31] += product[i];
            product[i - 3] += product[i];
        }
        State result;
        std::copy_n(product.begin(), 31, result.begin());
        return result;
    }
#endif

public:
    RandomStream(unsigned seed, uint64_t offset) {
#ifdef __GLIBC__
        int32_t buffer[32];
        random_data rng{};
        initstate_r(seed, reinterpret_cast<char*>(buffer), sizeof(buffer), &rng);
        State initial;
        for (int i = 0; i < 31; ++i)
            initial[i] = rng.state[(rng.fptr - rng.state + i) % 31];

        State shift{}, power{};
        shift[0] = power[1] = 1;
        while (offset) {
            if (offset & 1) shift = multiply(shift, power);
            offset >>= 1;
            if (offset) power = multiply(power, power);
        }
        for (auto& word : words) {
            for (int i = 0; i < 31; ++i) word += shift[i] * initial[i];
            // Advance the shift by one for the next state word.
            uint32_t carry = shift[30];
            std::move_backward(shift.begin(), shift.end() - 1, shift.end());
            shift[0] = carry;
            shift[28] += carry;
        }
#else
        // Other C libraries may implement a different rand() sequence.
        srand(seed);
        for (uint64_t i = 0; i < offset; ++i) rand();
#endif
    }

    int next() {
#ifdef __GLIBC__
        const unsigned lag = head < 3 ? head + 28 : head - 3;
        const uint32_t value = words[head] += words[lag];
        if (++head == 31) head = 0;
        return value >> 1;
#else
        return rand();
#endif
    }
};

void fillValues(std::vector<double>& values, uint64_t offset, double maxVal) {
    if (values.empty()) return;
    RandomStream rng(1, offset);
    for (double& value : values)
        value = maxVal * (rng.next() / (static_cast<double>(RAND_MAX) + 1.0));
}

// Generate candidate entries independently, then enforce the serial limits
// on both selected and skipped entries. Return the global value offset.
uint64_t initRandomMatrix(std::vector<index_t>& cols, std::vector<size_t>& rows,
                          uint64_t n, index_t dim, index_t first, index_t count, int rank) {
    const uint64_t total = uint64_t(dim) * dim;
    const uint64_t start = uint64_t(first) * dim;
    const uint64_t skipped = total - n;
    if (!n) return 0;
    if (!skipped) {
        cols.reserve(size_t(count) * dim);
        for (index_t i = 0; i < count; ++i) {
            for (index_t j = 0; j < dim; ++j) cols.push_back(j);
            rows[i + 1] = cols.size();
        }
        return start;
    }
    const double prob = double(n) / total;
    // Use the same inclusive floating-point comparison at the cutoff.
    int cutoff = static_cast<int>(prob * RAND_MAX);
    if (double(cutoff) / RAND_MAX > prob) --cutoff;
    if (cutoff < RAND_MAX && double(cutoff + 1) / RAND_MAX <= prob) ++cutoff;

    RandomStream rng(8675309, start);
    cols.reserve(size_t(double(count) * dim * prob * 1.01) + 32);
    for (index_t i = 0; i < count; ++i) {
        for (index_t j = 0; j < dim; ++j)
            if (rng.next() <= cutoff) cols.push_back(j);
        rows[i + 1] = cols.size();
    }

    uint64_t hits = cols.size(), prefix = 0;
    MPI_Exscan(&hits, &prefix, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
    if (rank == 0) prefix = 0;
    // At most 'skipped' positions before this block can be empty.
    const uint64_t minHits = start > skipped ? start - skipped : 0;
    const uint64_t offset = std::clamp(prefix, minHits, n);
    if (offset + hits > n) {
        cols.resize(n - offset);
        for (auto& end : rows) end = std::min(end, cols.size());
    } else if (start + uint64_t(count) * dim - offset - hits > skipped) {
        // Once the last allowed gap has been skipped, every remaining
        // position must be stored, including any subsequent full rows.
        const uint64_t gaps = skipped - (start - offset);
        index_t i = 0;
        while (uint64_t(i + 1) * dim - rows[i + 1] <= gaps) ++i;
        size_t k = rows[i];
        while (k < rows[i + 1] && uint64_t(i) * dim + cols[k] - k < gaps) ++k;
        cols.resize(k);
        index_t j = gaps + k - uint64_t(i) * dim;
        for (; i < count; ++i) {
            for (; j < dim; ++j) cols.push_back(j);
            rows[i + 1] = cols.size();
            j = 0;
        }
    }
    return offset;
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
//   vec: replicated dense vector of global column dimension
//   dim: number of local rows
//   out: output - result from the spmv calculation
//
// ****************************************************************************
void spmvCpu(const double* val, const index_t* cols, const size_t* rowDelimiters,
             const double* vec, const index_t dim, double* out) {
    for (index_t i = 0; i < dim; ++i) {
        double t = 0.0;
        for (size_t j = rowDelimiters[i]; j < rowDelimiters[i + 1]; ++j) {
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
    const uint64_t total = uint64_t(numRows) * numRows;
    const uint64_t nItems = total / sparsity;
    if (rank == 0) {
        printf("Sparse Matrix-Vector Multiplication (SpMV) Benchmark\n");
        printf("Matrix size: %u x %u\n", numRows, numRows);
        printf("Sparsity: 1 out of %u entries is non-zero\n", sparsity);
        printf("Non-zero elements: %" PRIu64 " (%.2f%% sparse)\n",
               nItems, 100.0 * (1.0 - double(nItems) / total));
        printf("Iterations: %u\n", iterations);
        printf("Max value: %.2f\n", maxVal);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing data structures...\n");
    }

    // Contiguous row blocks keep each dot product in its original order.
    auto boundary = [=](int r) { return int(uint64_t(numRows) * r / ranks); };
    const index_t first = boundary(rank);
    const index_t count = boundary(rank + 1) - first;
    std::vector<index_t> cols;
    std::vector<size_t> rows(count + 1);
    const uint64_t offset = initRandomMatrix(cols, rows, nItems, numRows, first, count, rank);
    std::vector<double> values(cols.size()), vec(numRows), out(count);
    fillValues(vec, 0, maxVal);
    fillValues(values, numRows + offset, maxVal);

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
        printf("Performance: %.3f GFLOPS\n", seconds ? 2.0 * nItems * iterations / seconds / 1e9 : 0);
    }

    if (printResults) {
        std::vector<int> counts, displacements;
        std::vector<double> result;
        if (rank == 0) {
            result.resize(numRows);
            for (int r = 0; r < ranks; ++r) {
                counts.push_back(boundary(r + 1) - boundary(r));
                displacements.push_back(boundary(r));
            }
        }
        MPI_Gatherv(out.data(), count, MPI_DOUBLE, result.data(), counts.data(),
                    displacements.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        if (rank == 0) print_results(result, "OutputVector");
    }
    if (validate) {
        if (rank == 0) printf("Validating result...\n");
        int localValid = verifyResults(reference.data(), out.data(), count, first);
        int valid;
        MPI_Allreduce(&localValid, &valid, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if (rank == 0) printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
        return valid ? 0 : 1;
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
