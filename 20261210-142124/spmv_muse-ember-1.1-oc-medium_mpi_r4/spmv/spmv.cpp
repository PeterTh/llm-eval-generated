#include <mpi.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../common/results_output.hpp"

using index_t = uint32_t;

// Constants
constexpr double MAX_RELATIVE_ERROR = 0.02;

// ****************************************************************************
// struct GlibcRandom
//
// Purpose:
//   Reproduction of the glibc rand()/srand() generator (TYPE_3, degree 31)
//   with O(log k) jump-ahead to the k-th value of the sequence.
//
//   The sequential code this benchmark is based on draws every random
//   number from one global rand() stream.  To keep the generated matrix
//   and vectors *bit-identical* to the sequential program while letting
//   each MPI rank races ahead to (and only generates) its own slice of
//   the data, each rank needs the subsequence starting at its slice
//   offset.  The TYPE_3 output state above the 31-bit output mask obeys
//   the linear recurrence  X_t = X_{t-3} + X_{t-31}  (mod 2^32)  for
//   t >= 31, so x^n modulo the characteristic polynomial
//   x^31 = x^28 + 1 gives the needed state after n steps in
//   O(31^2 log n) operations, independent of n.
// ****************************************************************************
struct GlibcRandom {
    uint32_t state[31] = {};
    int f = 3;  // front (write) index
    int r = 0;  // rear (read) index

    void seed(uint32_t s) {
        if (s == 0) s = 1;
        state[0] = s;
        for (int i = 1; i < 31; ++i) {
            int32_t word = static_cast<int32_t>(state[i - 1]);
            const int32_t hi = word / 127773;
            const int32_t lo = word % 127773;
            word = 16807 * lo - 2836 * hi;
            if (word < 0) word += 2147483647;
            state[i] = static_cast<uint32_t>(word);
        }
        f = 3;
        r = 0;
        // glibc discards the first 10 * 31 generated values after seeding.
        for (int i = 0; i < 310; ++i) nextRaw();
    }

    uint32_t nextRaw() {
        state[f] += state[r];
        const uint32_t out = (state[f] >> 1) & 0x7fffffffu;
        if (++f == 31) f = 0;
        if (++r == 31) r = 0;
        return out;
    }

    void jump(uint64_t k) {
        if (k == 0) return;
        if (k < 31) {
            for (uint64_t i = 0; i < k; ++i) nextRaw();
            return;
        }
        // First 31 state values written after seeding (t = 0..30).  The
        // value read from slot r was written 3 steps earlier (or is the
        // seeded slot value for t < 3); the value in slot f when t < 31 is
        // still the seeded slot value.
        uint32_t baseState[31];
        for (int i = 0; i < 31; ++i) baseState[i] = state[i];
        uint32_t base[31];
        for (int t = 0; t < 31; ++t) {
            const int fp = (3 + t) % 31;
            const int rp = (fp + 28) % 31;  // (fp - 3) mod 31
            const uint32_t bval = (t < 3) ? baseState[rp] : base[t - 3];
            base[t] = baseState[fp] + bval;
        }
        // Coefficient vector c with X_{k-31} = sum_i c[i] * base[i]:
        // exponentiate x^(k-31) modulo x^31 - x^28 - 1.
        auto polymul = [](const uint32_t a[31], const uint32_t b[31], uint32_t out[31]) {
            uint32_t tmp[61] = {};
            for (int i = 0; i < 31; ++i) {
                if (a[i] == 0) continue;
                for (int j = 0; j < 31; ++j) {
                    tmp[i + j] += static_cast<uint32_t>(static_cast<uint64_t>(a[i]) * b[j]);
                }
            }
            // x^d = x^(d-3) + x^(d-31) for d >= 31 (from x^31 = x^28 + 1).
            for (int d = 60; d >= 31; --d) {
                tmp[d - 3] += tmp[d];
                tmp[d - 31] += tmp[d];
            }
            for (int i = 0; i < 31; ++i) out[i] = tmp[i];
        };
        uint32_t res[31] = {};
        uint32_t bas[31] = {};
        res[0] = 1;
        bas[1] = 1;
        uint64_t e = k - 31;
        while (e != 0) {
            if (e & 1ull) {
                uint32_t nr[31];
                polymul(res, bas, nr);
                for (int i = 0; i < 31; ++i) res[i] = nr[i];
            }
            e >>= 1;
            if (e != 0) {
                uint32_t nb[31];
                polymul(bas, bas, nb);
                for (int i = 0; i < 31; ++i) bas[i] = nb[i];
            }
        }
        // Emit the 31 consecutive state values X_{k-31}..X_{k-1}, advancing
        // the coefficient vector by one power of x each step, then load
        // them into their ring slots.  The next generated value is X_k.
        uint32_t coeff[31];
        for (int i = 0; i < 31; ++i) coeff[i] = res[i];
        uint32_t block[31];
        for (int sIdx = 0; sIdx < 31; ++sIdx) {
            uint32_t acc = 0;
            for (int i = 0; i < 31; ++i) {
                acc += static_cast<uint32_t>(static_cast<uint64_t>(coeff[i]) * base[i]);
            }
            block[sIdx] = acc;
            uint32_t nc[31] = {};
            for (int i = 0; i < 30; ++i) nc[i + 1] = coeff[i];
            nc[28] += coeff[30];  // x^31 -> x^28
            nc[0] += coeff[30];   // x^31 -> 1
            for (int i = 0; i < 31; ++i) coeff[i] = nc[i];
        }
        for (int i = 0; i < 31; ++i) state[i] = 0;
        for (int sIdx = 0; sIdx < 31; ++sIdx) {
            const uint64_t t = (k - 31) + static_cast<uint64_t>(sIdx);
            state[(3 + t) % 31] = block[sIdx];
        }
        f = static_cast<int>((3 + k) % 31);
        r = (f + 28) % 31;
    }
};

// ****************************************************************************
// Function: spmvCpu
//
// Purpose:
//   Computes sparse matrix-vector multiplication using CSR format for the
//   rows owned by this MPI rank.  Summation is performed in exactly the
//   same order as the sequential code, so results are bit-identical.
//
// Arguments:
//   val: array holding the non-zero values for the local rows
//   cols: array of column indices for each local element
//   rowDelimiters: array of size localRows+1 holding local row offsets
//   vec: dense vector of size dim (replicated on every rank)
//   dim: number of rows owned by this rank
//   out: output - result rows for this rank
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

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    const bool isRoot = (rank == 0);

    index_t numRows = 1024;
    index_t sparsity = 10;
    index_t iterations = 10;
    double maxVal = 1.0;
    bool validate = false;
    bool printResults = false;

    // Parse command line arguments (identical on every rank)
    int exitCode = 0;
    bool earlyExit = false;
    for (int i = 1; i < argc && !earlyExit; ++i) {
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
            if (isRoot) printUsage(argv[0]);
            earlyExit = true;
        } else {
            if (isRoot) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            exitCode = 1;
            earlyExit = true;
        }
    }
    if (earlyExit) {
        MPI_Finalize();
        return exitCode;
    }
    if (sparsity == 0) {
        if (isRoot) printf("Sparsity (-s) must be non-zero\n");
        MPI_Finalize();
        return 1;
    }

    // Non-zero count of the full matrix (64-bit: numRows*numRows can
    // exceed 32 bits for large problems).
    const uint64_t totalEntries = static_cast<uint64_t>(numRows) * numRows;
    const uint64_t nItems = totalEntries / sparsity;

    if (isRoot) {
        printf("Sparse Matrix-Vector Multiplication (SpMV) Benchmark\n");
        printf("Matrix size: %u x %u\n", numRows, numRows);
        printf("Sparsity: 1 out of %u entries is non-zero\n", sparsity);
        printf("Non-zero elements: %llu (%.2f%% sparse)\n",
               static_cast<unsigned long long>(nItems),
               100.0 * (1.0 - (numRows ? static_cast<double>(nItems) /
                                        static_cast<double>(totalEntries) : 1.0)));
        printf("Iterations: %u\n", iterations);
        printf("Max value: %.2f\n", maxVal);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // ---- Row partition: contiguous, near-equal blocks of rows ----------
    // Rows have statistically uniform nnz counts (uniform Bernoulli
    // pattern), so equal row blocks are near-perfectly load balanced.
    const index_t baseRows = (size > 0) ? numRows / static_cast<index_t>(size) : numRows;
    const index_t remRows = (size > 0) ? numRows % static_cast<index_t>(size) : 0;
    const index_t rowStart =
        static_cast<index_t>(rank) * baseRows +
        std::min<index_t>(static_cast<index_t>(rank), remRows);
    const index_t localRows =
        baseRows + (static_cast<index_t>(rank) < remRows ? 1 : 0);
    const uint64_t pStart = static_cast<uint64_t>(rowStart) * numRows;  // first entry index
    const uint64_t localEntries = static_cast<uint64_t>(localRows) * numRows;

    if (isRoot) printf("Initializing data structures...\n");

    // ---- Dense vector ---------------------------------------------------
    // Sequential fill() draws vec[0..dim) first from the default-seeded
    // (seed 1) rand() stream.  Each rank generates only its own segment
    // (jump-ahead to rowStart), then one Allgatherv replicates the whole
    // vector on every rank.  Replication is the right choice for this
    // random matrix: local rows reference essentially every column, so a
    // halo/ghost exchange would move the same data, and the vector is
    // read-only across all iterations -- hence no communication at all
    // inside the timed SpMV loop.
    std::vector<double> vecLocal(localRows);
    {
        GlibcRandom gen;
        gen.seed(1);
        gen.jump(rowStart);
        const double denom = static_cast<double>(RAND_MAX) + 1.0;
        for (index_t i = 0; i < localRows; ++i) {
            vecLocal[i] = maxVal * (static_cast<double>(gen.nextRaw()) / denom);
        }
    }
    std::vector<double> vec(numRows);
    {
        std::vector<int> counts(size), disps(size);
        for (int rnk = 0; rnk < size; ++rnk) {
            counts[rnk] = static_cast<int>(
                baseRows + (static_cast<index_t>(rnk) < remRows ? 1 : 0));
            disps[rnk] = (rnk == 0) ? 0 : disps[rnk - 1] + counts[rnk - 1];
        }
        double dummy = 0.0;
        double* sendPtr = vecLocal.empty() ? &dummy : vecLocal.data();
        double* recvPtr = vec.empty() ? &dummy : vec.data();
        MPI_Allgatherv(sendPtr, static_cast<int>(localRows), MPI_DOUBLE,
                       recvPtr, counts.data(), disps.data(), MPI_DOUBLE,
                       MPI_COMM_WORLD);
    }

    // ---- Matrix pattern, pass 1: Bernoulli hit counts -------------------
    // Sequential initRandomMatrix() draws one rand() per entry in
    // row-major order (fresh srand(8675309) stream), assigns the entry
    // iff rand()/RAND_MAX <= prob, with two end-game rules: stop after n
    // assignments, and force-assign every remaining entry once the number
    // of skipped entries reaches totalEntries-n.  Pass 1 counts Bernoulli
    // hits in each rank's row block; the Allgather of counts then tells
    // every rank exactly how the sequential rules resolve on its block:
    //   * total Bernoulli hits >= n: assignments are the first n hits;
    //   * total Bernoulli hits <  n: hits up to the forced tail, then
    //     every entry of the tail.
    // (If the forced tail starts first, every later entry is forced, so
    // reaching n Bernoulli hits overall implies the tail entries are all
    // Bernoulli hits too -- the two characterisations agree.)
    const double prob = totalEntries
                            ? static_cast<double>(nItems) / static_cast<double>(totalEntries)
                            : 0.0;
    uint64_t bernLocal = 0;
    {
        GlibcRandom gen;
        gen.seed(8675309);
        gen.jump(pStart);
        for (uint64_t e = 0; e < localEntries; ++e) {
            const double randVal = static_cast<double>(gen.nextRaw()) / RAND_MAX;
            if (randVal <= prob) ++bernLocal;
        }
    }
    std::vector<unsigned long long> bernCounts(size);
    MPI_Allgather(&bernLocal, 1, MPI_UNSIGNED_LONG_LONG,
                  bernCounts.data(), 1, MPI_UNSIGNED_LONG_LONG, MPI_COMM_WORLD);
    uint64_t bernBefore = 0;
    uint64_t bernTotal = 0;
    for (int rnk = 0; rnk < size; ++rnk) {
        if (rnk < rank) bernBefore += bernCounts[rnk];
        bernTotal += bernCounts[rnk];
    }

    // ---- Matrix pattern, pass 2: materialise local CSR ------------------
    std::vector<index_t> cols;
    cols.reserve(static_cast<size_t>(bernLocal));
    std::vector<index_t> rowDelimiters(static_cast<size_t>(localRows) + 1);
    {
        const bool capMode = (bernTotal >= nItems);
        const uint64_t nonAssignBudget = totalEntries - nItems;  // skips allowed
        uint64_t bernAssigned = bernBefore;   // Bernoulli hits before this block
        uint64_t missesBefore = pStart - bernBefore;
        bool forced = (!capMode && missesBefore >= nonAssignBudget);
        GlibcRandom gen;
        gen.seed(8675309);
        gen.jump(pStart);
        bool done = false;
        for (index_t li = 0; li < localRows && !done; ++li) {
            rowDelimiters[li] = static_cast<index_t>(cols.size());
            for (index_t j = 0; j < numRows; ++j) {
                const uint32_t rv = gen.nextRaw();
                if (capMode) {
                    if (bernAssigned < nItems &&
                        static_cast<double>(rv) / RAND_MAX <= prob) {
                        cols.push_back(j);
                        ++bernAssigned;
                    }
                } else if (forced) {
                    cols.push_back(j);
                } else if (static_cast<double>(rv) / RAND_MAX <= prob) {
                    cols.push_back(j);
                } else if (++missesBefore >= nonAssignBudget) {
                    forced = true;  // all remaining entries are assigned
                }
            }
            if (capMode && bernAssigned >= nItems) {
                // No further assignments anywhere in this block.
                for (index_t k = li + 1; k <= localRows; ++k) {
                    rowDelimiters[k] = static_cast<index_t>(cols.size());
                }
                done = true;
            }
        }
        if (!done) {
            rowDelimiters[localRows] = static_cast<index_t>(cols.size());
        }
    }
    const size_t localNnz = cols.size();

    // ---- Non-zero values -------------------------------------------------
    // Sequential fill(h_val) continues the seed-1 stream right after the
    // vector: value k uses the k-th draw after the first numRows draws.
    // Jump straight to this rank's slice of the stream.
    std::vector<double> vals(localNnz);
    {
        // Global assignment order of this block's first non-zero is the
        // number of assignments in all preceding blocks: the Bernoulli
        // hit count before the block, capped at nItems, except in the
        // forced-tail case where every entry from the tail start on was
        // assigned (pStart - (totalEntries - nItems) assignments).
        const uint64_t nonAssignBudget = totalEntries - nItems;
        const uint64_t assignBefore =
            (bernTotal >= nItems)
                ? std::min(bernBefore, nItems)
                : ((pStart - bernBefore >= nonAssignBudget)
                       ? (pStart - nonAssignBudget)
                       : bernBefore);
        GlibcRandom gen;
        gen.seed(1);
        gen.jump(static_cast<uint64_t>(numRows) + assignBefore);
        const double denom = static_cast<double>(RAND_MAX) + 1.0;
        for (size_t i = 0; i < localNnz; ++i) {
            vals[i] = maxVal * (static_cast<double>(gen.nextRaw()) / denom);
        }
    }

    std::vector<double> outLocal(localRows);

    // Reference for local rows (validation), computed before timing just
    // like the sequential code.
    std::vector<double> refLocal;
    if (validate) {
        if (isRoot) printf("Computing reference solution...\n");
        refLocal.resize(localRows);
        double dummy = 0.0;
        const double* vp = vals.empty() ? &dummy : vals.data();
        const index_t* cp = cols.empty() ? &rowDelimiters[0] : cols.data();
        const double* xp = vec.empty() ? &dummy : vec.data();
        double* rp = refLocal.empty() ? &dummy : refLocal.data();
        spmvCpu(vp, cp, rowDelimiters.data(), xp, localRows, rp);
    }

    if (isRoot) printf("Computing SpMV...\n");

    // ---- Timed SpMV loop: pure local computation, no communication -----
    // The matrix is partitioned by rows and the (iteration-invariant)
    // vector is replicated, so each iteration needs no messages at all.
    double dummyD = 0.0;
    const double* vp = vals.empty() ? &dummyD : vals.data();
    const index_t* cp = cols.empty() ? &rowDelimiters[0] : cols.data();
    const double* xp = vec.empty() ? &dummyD : vec.data();
    double* op = outLocal.empty() ? &dummyD : outLocal.data();

    MPI_Barrier(MPI_COMM_WORLD);
    const double t0 = MPI_Wtime();
    for (index_t iter = 0; iter < iterations; ++iter) {
        spmvCpu(vp, cp, rowDelimiters.data(), xp, localRows, op);
    }
    const double t1 = MPI_Wtime();
    double localElapsed = t1 - t0;
    double globalElapsed = localElapsed;
    MPI_Allreduce(&localElapsed, &globalElapsed, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

    if (isRoot) {
        const long ms = static_cast<long>(globalElapsed * 1000.0);
        printf("Computation time: %ld ms\n", ms);
        const double gflops = (iterations > 0 && globalElapsed > 0.0)
                                  ? (2.0 * static_cast<double>(nItems) * iterations) /
                                        globalElapsed / 1e9
                                  : 0.0;
        const double avgTime = iterations > 0 ? globalElapsed * 1000.0 / iterations : 0.0;
        printf("Average time per iteration: %.3f ms\n", avgTime);
        printf("Performance: %.3f GFLOPS\n", gflops);
    }

    // ---- Gather results on rank 0 for -r output / validation -----------
    // All ranks join the Gatherv collectives; only rank 0 receives data
    // and prints.
    if (printResults || validate) {
        std::vector<int> counts(size), disps(size);
        for (int rnk = 0; rnk < size; ++rnk) {
            counts[rnk] = static_cast<int>(
                baseRows + (static_cast<index_t>(rnk) < remRows ? 1 : 0));
            disps[rnk] = (rnk == 0) ? 0 : disps[rnk - 1] + counts[rnk - 1];
        }
        std::vector<double> outFull(isRoot ? numRows : 0);
        double* recvPtr = outFull.empty() ? &dummyD : outFull.data();
        MPI_Gatherv(op, static_cast<int>(localRows), MPI_DOUBLE,
                    recvPtr, counts.data(), disps.data(), MPI_DOUBLE, 0,
                    MPI_COMM_WORLD);

        if (isRoot && printResults) {
            print_results(outFull, "OutputVector");
        }

        int validInt = 1;
        if (validate) {
            std::vector<double> refFull(isRoot ? numRows : 0);
            double* rrecvPtr = refFull.empty() ? &dummyD : refFull.data();
            double* rsp = refLocal.empty() ? &dummyD : refLocal.data();
            MPI_Gatherv(rsp, static_cast<int>(localRows), MPI_DOUBLE,
                        rrecvPtr, counts.data(), disps.data(), MPI_DOUBLE, 0,
                        MPI_COMM_WORLD);
            if (isRoot) {
                printf("Validating result...\n");
                const bool valid = verifyResults(refFull.data(), outFull.data(), numRows);
                validInt = valid ? 1 : 0;
            }
        }
        MPI_Bcast(&validInt, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (validate) {
            if (isRoot) printf("Validation: %s\n", validInt ? "PASSED" : "FAILED");
            exitCode = validInt ? 0 : 1;
        }
    }

    MPI_Finalize();
    return exitCode;
}
