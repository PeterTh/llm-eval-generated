#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define OMPI_SKIP_MPICXX 1
#include <mpi.h>

#include "../common/results_output.hpp"

using index_t = uint32_t;

// Constants
constexpr double MAX_RELATIVE_ERROR = 0.02;

// Each rank starts at its own position in the original rand() stream.
class RandomStream {
#ifdef __GLIBC__
    // glibc's default generator adds the words 31 and 3 steps back, mod 2^32.
    // Compute x^offset modulo x^31 - x^28 - 1 to jump directly to a block.
    using State = std::array<uint32_t, 31>;
    State words{};
    unsigned head = 0;

    static State multiply(const State& a, const State& b) {
        uint32_t product[61]{};
        for (int i = 0; i < 31; ++i)
            for (int j = 0; j < 31; ++j)
                product[i + j] += a[i] * b[j];
        for (int i = 60; i >= 31; --i) {
            product[i - 31] += product[i];
            product[i - 3] += product[i];
        }
        State result;
        std::copy_n(product, 31, result.begin());
        return result;
    }

public:
    RandomStream(unsigned seed, uint64_t offset) {
        random_data generator{};
        int32_t buffer[32];
        initstate_r(seed, reinterpret_cast<char*>(buffer), sizeof(buffer), &generator);
        // Keep the low bit discarded by rand(), since it affects future draws.
        State initial;
        for (auto& word : initial) {
            auto* next = generator.fptr;
            int32_t unused;
            random_r(&generator, &unused);
            word = *next;
        }
        State coeff{1}, power{0, 1};
        while (offset) {
            if (offset & 1) coeff = multiply(coeff, power);
            offset >>= 1;
            if (offset) power = multiply(power, power);
        }
        for (auto& word : words) {
            for (int i = 0; i < 31; ++i) word += coeff[i] * initial[i];
            const auto carry = coeff.back();
            std::move_backward(coeff.begin(), coeff.end() - 1, coeff.end());
            coeff[0] = carry;
            coeff[28] += carry;
        }
    }

    uint32_t next() {
        const unsigned lag = head < 3 ? head + 28 : head - 3;
        const auto value = words[head];
        words[head] += words[lag];
        if (++head == 31) head = 0;
        return value >> 1;
    }
#else
public:
    RandomStream(unsigned seed, uint64_t offset) {
        srand(seed);
        while (offset--) rand();
    }
    uint32_t next() { return rand(); }
#endif
};

void fill(std::vector<double>& values, uint64_t offset, double maxVal) {
    RandomStream stream(1, offset);
    for (double& value : values)
        value = maxVal * (stream.next() / (static_cast<double>(RAND_MAX) + 1.0));
}

// Generate independent Bernoulli samples, then enforce the global quota using
// the number of successes and failures preceding this rank's rows.
uint64_t initRandomMatrix(std::vector<index_t>& cols, std::vector<size_t>& rows,
                          index_t first, index_t dim, uint64_t n, int rank) {
    const uint64_t cells = uint64_t(dim) * dim;
    const uint64_t start = uint64_t(first) * dim;
    const index_t count = rows.size() - 1;
    if (!n) return 0;
    const double prob = static_cast<double>(n) / cells;
    uint32_t cutoff = static_cast<uint32_t>(prob * RAND_MAX);
    // Match the rounded floating-point comparison at the threshold.
    if (static_cast<double>(cutoff) / RAND_MAX > prob) --cutoff;
    if (cutoff < RAND_MAX && static_cast<double>(cutoff + 1) / RAND_MAX <= prob) ++cutoff;

    RandomStream stream(8675309, start);
    cols.reserve(static_cast<size_t>(count * (double(dim) * prob) * 1.02));
    for (index_t i = 0; i < count; ++i) {
        for (index_t j = 0; j < dim; ++j)
            if (stream.next() <= cutoff) cols.push_back(j);
        rows[i + 1] = cols.size();
    }

    uint64_t local = cols.size(), prefix = 0;
    MPI_Exscan(&local, &prefix, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
    if (rank == 0) prefix = 0;
    const uint64_t zeros = cells - n;
    if (prefix >= n) {
        cols.clear();
        std::fill(rows.begin(), rows.end(), 0);
        return n;
    }
    if (prefix + local >= n) {
        cols.resize(n - prefix);
        for (auto& row : rows) row = std::min<uint64_t>(row, n - prefix);
        return prefix;
    }

    // Once all allowed zeros have occurred, the serial generator fills
    // every remaining position, including those on subsequent ranks.
    const uint64_t base = std::max(prefix, start - std::min(start, zeros));
    for (index_t i = 0; i < count; ++i) {
        const uint64_t pos = start + uint64_t(i) * dim;
        if (pos + dim <= zeros + prefix + rows[i + 1]) continue;
        index_t j = 0;
        size_t k = rows[i];
        while (k < rows[i + 1] && pos + cols[k] < zeros + prefix + k) ++k;
        if (pos < zeros + prefix + k) j = zeros + prefix + k - pos;
        cols.resize(k);
        for (; i < count; ++i) {
            for (; j < dim; ++j) cols.push_back(j);
            rows[i + 1] = cols.size();
            j = 0;
        }
        break;
    }
    return base;
}

// Scalar reference for the local rows, using global column indices.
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

// Interleave four independent dot products to hide the latency of dependent
// additions without reordering any row's floating-point operations.
void multiplyRows(const double* val, const index_t* cols, const size_t* rows,
                  const double* vec, index_t count, double* out) {
    index_t i = 0;
    for (; i + 4 <= count; i += 4) {
        const size_t a = rows[i], b = rows[i + 1], c = rows[i + 2], d = rows[i + 3];
        const size_t common = std::min({b - a, c - b, d - c, rows[i + 4] - d});
        double sums[4]{};
        for (size_t j = 0; j < common; ++j) {
            sums[0] += val[a + j] * vec[cols[a + j]];
            sums[1] += val[b + j] * vec[cols[b + j]];
            sums[2] += val[c + j] * vec[cols[c + j]];
            sums[3] += val[d + j] * vec[cols[d + j]];
        }
        for (int k = 0; k < 4; ++k) {
            double sum = sums[k];
            for (size_t j = rows[i + k] + common; j < rows[i + k + 1]; ++j)
                sum += val[j] * vec[cols[j]];
            out[i + k] = sum;
        }
    }
    if (i < count) spmvCpu(val, cols, rows + i, vec, count - i, out + i);
}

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
            if (rank == 0) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            return 1;
        }
    }

    if (!sparsity || numRows > INT_MAX) {
        if (rank == 0) fprintf(stderr, "Invalid sparsity or matrix dimension.\n");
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

    const auto boundary = [=](int r) { return int(uint64_t(numRows) * r / ranks); };
    const int first = boundary(rank);
    const int count = boundary(rank + 1) - first;
    std::vector<index_t> cols;
    std::vector<size_t> rows(count + size_t{1});
    const auto offset = initRandomMatrix(cols, rows, first, numRows, nItems, rank);
    std::vector<double> vec(numRows), values(cols.size()), out(count);
    fill(vec, 0, maxVal);
    fill(values, numRows + offset, maxVal);

    std::vector<double> reference;
    if (validate) {
        if (rank == 0) printf("Computing reference solution...\n");
        reference.resize(count);
        spmvCpu(values.data(), cols.data(), rows.data(), vec.data(), count, reference.data());
    }

    // The input vector never changes. Each rank owns complete output rows,
    // so there is no communication or synchronization between iterations.
    if (rank == 0) printf("Computing SpMV...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    for (index_t iter = 0; iter < iterations; ++iter)
        multiplyRows(values.data(), cols.data(), rows.data(), vec.data(), count, out.data());
    const double elapsed = MPI_Wtime() - start;
    double seconds = 0;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        printf("Computation time: %.3f ms\n", seconds * 1000);
        printf("Average time per iteration: %.3f ms\n", iterations ? seconds * 1000 / iterations : 0);
        printf("Performance: %.3f GFLOPS\n", seconds ? 2e-9 * nItems * iterations / seconds : 0);
    }

    if (printResults) {
        std::vector<int> counts, offsets;
        std::vector<double> result;
        if (rank == 0) {
            result.resize(numRows);
            for (int r = 0; r < ranks; ++r) {
                offsets.push_back(boundary(r));
                counts.push_back(boundary(r + 1) - boundary(r));
            }
        }
        MPI_Gatherv(out.data(), count, MPI_DOUBLE, result.data(), counts.data(),
                    offsets.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        if (rank == 0) print_results(result, "OutputVector");
    }
    if (validate) {
        if (rank == 0) printf("Validating result...\n");
        int localValid = verifyResults(reference.data(), out.data(), count, first);
        int valid;
        MPI_Allreduce(&localValid, &valid, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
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
