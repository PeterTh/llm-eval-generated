#define OMPI_SKIP_MPICXX 1
#include <mpi.h>

#include <algorithm>
#include <array>
#include <bit>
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

// Each rank needs a slice of the original rand() stream. On glibc the
// unshifted words obey w[i+31] = w[i+28] + w[i] modulo 2^32. Jump to
// the slice by reducing x^offset modulo x^31 - x^28 - 1.
class RandomStream {
#ifdef __GLIBC__
    using Window = std::array<uint32_t, 31>;
    Window words{};
    unsigned head = 0;

    static Window jump(uint64_t offset) {
        Window poly{};
        poly[0] = 1;
        for (int bit = std::bit_width(offset); bit > 0; --bit) {
            std::array<uint32_t, 62> square{};
            const unsigned shift = (offset >> (bit - 1)) & 1;
            for (unsigned i = 0; i < 31; ++i)
                for (unsigned j = 0; j < 31; ++j)
                    square[i + j + shift] += poly[i] * poly[j];
            for (int i = 61; i >= 31; --i) {
                square[i - 3] += square[i];
                square[i - 31] += square[i];
            }
            std::copy_n(square.begin(), 31, poly.begin());
        }
        return poly;
    }
#endif

public:
    RandomStream(unsigned seed, uint64_t offset) {
#ifdef __GLIBC__
        // Initialize the same 128-byte generator used by glibc rand().
        random_data rng{};
        int32_t state[32];
        initstate_r(seed, reinterpret_cast<char*>(state), sizeof(state), &rng);
        Window initial;
        for (auto& word : initial) {
            int32_t* current = rng.fptr;
            int32_t ignored;
            random_r(&rng, &ignored);
            word = *current;
        }
        auto poly = jump(offset);
        for (auto& word : words) {
            for (unsigned j = 0; j < 31; ++j)
                word += poly[j] * initial[j];
            // Multiply by x for the next word.
            uint32_t high = poly.back();
            std::move_backward(poly.begin(), poly.end() - 1, poly.end());
            poly[0] = high;
            poly[28] += high;
        }
#else
        // Other C libraries may use a different recurrence.
        srand(seed);
        for (uint64_t i = 0; i < offset; ++i) rand();
#endif
    }

    uint32_t next() {
#ifdef __GLIBC__
        const uint32_t word = words[head];
        words[head] += words[head < 3 ? head + 28 : head - 3];
        if (++head == 31) head = 0;
        return word >> 1;
#else
        return rand();
#endif
    }
};

void fill(std::vector<double>& data, uint64_t offset, double maxVal) {
    RandomStream stream(1, offset);
    for (double& value : data)
        value = maxVal * (stream.next() / (static_cast<double>(RAND_MAX) + 1.0));
}

// Generate candidate entries independently. The serial generator stops
// accepting hits after n and forces all remaining entries once it has
// skipped dim*dim - n positions. A prefix sum locates both limits.
uint64_t initRandomMatrix(std::vector<index_t>& cols, std::vector<size_t>& rows,
                          uint64_t n, index_t dim, index_t first, int rank) {
    const uint64_t total = uint64_t(dim) * dim;
    const uint64_t start = uint64_t(first) * dim;
    const size_t count = rows.size() - 1;
    if (n == 0) return 0;
    const double prob = double(n) / total;
    uint32_t threshold = static_cast<uint32_t>(prob * RAND_MAX);
    // Match the original floating-point comparison at the boundary.
    if (double(threshold) / RAND_MAX > prob) --threshold;
    RandomStream stream(8675309, start);
    cols.reserve(static_cast<size_t>(count * dim * prob) + dim);
    for (size_t i = 0; i < count; ++i) {
        for (index_t j = 0; j < dim; ++j)
            if (stream.next() <= threshold) cols.push_back(j);
        rows[i + 1] = cols.size();
    }

    uint64_t hits = cols.size(), preceding = 0;
    MPI_Exscan(&hits, &preceding, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
    if (rank == 0) preceding = 0;
    const uint64_t misses = total - n;
    const uint64_t offset = std::min(n, std::max(preceding, start > misses ? start - misses : 0));
    const size_t limit = n - offset;
    for (size_t i = 0; i < count; ++i) {
        if (rows[i + 1] >= limit) {
            cols.resize(limit);
            std::fill(rows.begin() + i + 1, rows.end(), limit);
            break;
        }
        const uint64_t end = start + (i + 1) * dim;
        if (end - (offset + rows[i + 1]) > misses) {
            // Add the last missing positions in this row, then the
            // entire dense suffix. Existing hits in the suffix are kept once.
            size_t missing = end - offset - rows[i + 1] - misses;
            cols.resize(rows[i + 1]);
            index_t col = dim;
            while (missing) {
                --col;
                if (cols.size() > rows[i] && cols.back() == col)
                    cols.pop_back();
                else
                    --missing;
            }
            for (; i < count; ++i) {
                for (; col < dim; ++col) cols.push_back(col);
                rows[i + 1] = cols.size();
                col = 0;
            }
            break;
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
//   vec: dense vector of size dim to be used for multiplication
//   dim: number of rows/columns in the matrix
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

// Report the earliest failing global row without collecting both vectors.
bool verifyResults(const std::vector<double>& reference, const std::vector<double>& result,
                   index_t first, int rank) {
    int local[2] = {INT32_MAX, rank}, failure[2];
    double values[2]{};
    for (size_t i = 0; i < reference.size(); ++i) {
        const double ref = reference[i], res = result[i];
        const double error = std::abs(ref) < 1e-10 ? std::abs(res) : std::abs((res - ref) / ref);
        if (error > MAX_RELATIVE_ERROR) {
            local[0] = static_cast<int>(first + i);
            values[0] = ref;
            values[1] = res;
            break;
        }
    }
    MPI_Allreduce(local, failure, 1, MPI_2INT, MPI_MINLOC, MPI_COMM_WORLD);
    if (failure[0] == INT32_MAX) return true;
    MPI_Bcast(values, 2, MPI_DOUBLE, failure[1], MPI_COMM_WORLD);
    if (rank == 0) {
        printf("Validation failed at index %d: reference %.10e, got %.10e",
               failure[0], values[0], values[1]);
        if (std::abs(values[0]) >= 1e-10)
            printf(" (rel error: %.10e)", std::abs((values[1] - values[0]) / values[0]));
        printf("\n");
    }
    return false;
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

    if (!sparsity || numRows > INT32_MAX) {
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
               nItems, 100.0 * (1.0 - static_cast<double>(nItems) / total));
        printf("Iterations: %u\n", iterations);
        printf("Max value: %.2f\n", maxVal);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");

        printf("Initializing data structures...\n");
    }

    // Contiguous row blocks keep each dot product in its original order.
    auto boundary = [=](int r) { return index_t(uint64_t(numRows) * r / ranks); };
    const index_t first = boundary(rank);
    const index_t localRows = boundary(rank + 1) - first;
    std::vector<size_t> rows(localRows + 1);
    std::vector<index_t> cols;
    const uint64_t offset = initRandomMatrix(cols, rows, nItems, numRows, first, rank);
    std::vector<double> vec(numRows), values(cols.size()), out(localRows);
    // The dense input is fixed across all iterations.
    fill(vec, 0, maxVal);
    fill(values, numRows + offset, maxVal);

    std::vector<double> reference;
    if (validate) {
        if (rank == 0) printf("Computing reference solution...\n");
        reference.resize(localRows);
        spmvCpu(values.data(), cols.data(), rows.data(), vec.data(), localRows, reference.data());
    }

    if (rank == 0) printf("Computing SpMV...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    for (index_t iter = 0; iter < iterations; ++iter)
        spmvCpu(values.data(), cols.data(), rows.data(), vec.data(), localRows, out.data());
    const double elapsed = MPI_Wtime() - start;
    double seconds = 0;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("Computation time: %ld ms\n", static_cast<long>(seconds * 1000));
        printf("Average time per iteration: %.3f ms\n", iterations ? seconds * 1000 / iterations : 0);
        printf("Performance: %.3f GFLOPS\n", seconds ? 2.0 * nItems * iterations / seconds / 1e9 : 0);
    }

    if (printResults) {
        std::vector<int> counts, displacements;
        if (rank == 0) {
            for (int r = 0; r < ranks; ++r) {
                counts.push_back(boundary(r + 1) - boundary(r));
                displacements.push_back(boundary(r));
            }
        }
        std::vector<double> result(rank == 0 ? numRows : 0);
        MPI_Gatherv(out.data(), localRows, MPI_DOUBLE, result.data(), counts.data(),
                    displacements.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        if (rank == 0) print_results(result, "OutputVector");
    }
    if (validate) {
        if (rank == 0) printf("Validating result...\n");
        const bool valid = verifyResults(reference, out, first, rank);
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
