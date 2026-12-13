#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE 1
#endif
#include <chrono>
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

// ****************************************************************************
// Parallel RNG that reproduces the serial glibc rand()/srand() sequence
// starting at an arbitrary offset, in O(1) instead of O(offset).
//
// The serial code uses glibc rand(), whose default generator (TYPE_3) is
// an additive lagged Fibonacci generator:
//     a[n] = a[n-31] + a[n-3]   (mod 2^32),   output = a[n] >> 1
// with RAND_MAX = 2^31-1.  We recover the generator state (the last 31
// values a[n-31..n-1], in chronological order) from initstate_r(), then
// jump ahead by `offset` steps with binary exponentiation of x^offset
// modulo the characteristic polynomial x^31 = x^28 + 1 (Kitamasa-style
// polynomial multiplication over Z_{2^32}).  Substituting a jumped
// generator into the original sequential loops reproduces the serial
// random values bit-for-bit on every rank, while each rank only touches
// its own slice of the data.
//
// On non-glibc platforms (or if a run-time self-test against rand()
// fails) we fall back to literally seeding rand() and discarding
// `offset` values, which is always correct.
// ****************************************************************************

#if defined(__linux__) && defined(__GLIBC__)
#define SPMV_HAVE_FAST_RAND 1
#else
#define SPMV_HAVE_FAST_RAND 0
#endif

namespace {

#if SPMV_HAVE_FAST_RAND
// Multiply two polynomials of degree < 31 modulo x^31 = x^28 + 1.
void polyMulMod(const uint32_t p[31], const uint32_t q[31], uint32_t out[31]) {
    uint32_t tmp[61] = {};
    for (int i = 0; i < 31; ++i) {
        if (p[i] == 0) continue;
        for (int j = 0; j < 31; ++j) {
            if (q[j] == 0) continue;
            tmp[i + j] = static_cast<uint32_t>(tmp[i + j] +
                static_cast<uint64_t>(p[i]) * static_cast<uint64_t>(q[j]));
        }
    }
    // Reduce degrees >= 31: x^d = x^(d-3) + x^(d-31).
    for (int d = 60; d >= 31; --d) {
        if (tmp[d] == 0) continue;
        tmp[d - 3] = static_cast<uint32_t>(tmp[d - 3] + tmp[d]);
        tmp[d - 31] = static_cast<uint32_t>(tmp[d - 31] + tmp[d]);
    }
    for (int i = 0; i < 31; ++i) out[i] = tmp[i];
}

// Multiply a polynomial of degree < 31 by x modulo x^31 = x^28 + 1.
void polyMulXMod(const uint32_t p[31], uint32_t out[31]) {
    for (int i = 0; i < 31; ++i) out[i] = 0;
    for (int i = 0; i < 30; ++i) out[i + 1] = p[i];
    out[28] = static_cast<uint32_t>(out[28] + p[30]);
    out[0] = static_cast<uint32_t>(out[0] + p[30]);
}
#endif  // SPMV_HAVE_FAST_RAND

// Raw fast-jump generator (glibc TYPE_3).  initFast() returns false
// when the platform does not provide the expected generator.
class FastGen {
  public:
    FastGen() = default;
    FastGen(const FastGen&) = delete;
    FastGen& operator=(const FastGen&) = delete;

    uint32_t nextFast() {
        const uint32_t a = static_cast<uint32_t>(win_[pos_] + win_[(pos_ + 28) % 31]);
        win_[pos_] = a;
        pos_ = (pos_ + 1) % 31;
        return a >> 1;
    }

    bool initFast(uint32_t seed, uint64_t offset) {
#if SPMV_HAVE_FAST_RAND
        if (RAND_MAX == 2147483647) {
            alignas(16) char buf[128];
            std::memset(buf, 0, sizeof(buf));
            random_data rd{};
            if (initstate_r(seed, buf, sizeof(buf), &rd) == 0 &&
                rd.rand_type == 3 && rd.rand_deg == 31 && rd.rand_sep == 3) {
                // Chronological state window w[i] = a[i-31] (i = 0..30),
                // where a[0] is the first value generated after seeding.
                // The front pointer indexes the oldest stored value.
                uint32_t w[31];
                const long f = static_cast<long>(rd.fptr - rd.state);
                for (int i = 0; i < 31; ++i)
                    w[i] = static_cast<uint32_t>(rd.state[(f + i) % 31]);

                if (offset < 31) {
                    for (int i = 0; i < 31; ++i) win_[i] = w[i];
                    pos_ = 0;
                    for (uint64_t s = 0; s < offset; ++s) {
                        const uint32_t a = win_[pos_] + win_[(pos_ + 28) % 31];
                        win_[pos_] = a;
                        pos_ = (pos_ + 1) % 31;
                    }
                } else {
                    // Previous window a[offset-31 .. offset-1]: the first
                    // element is x^offset in the basis above.
                    uint32_t res[31] = {};
                    uint32_t base[31] = {};
                    res[0] = 1;
                    base[1] = 1;
                    uint64_t e = offset;
                    while (e) {
                        if (e & 1ULL) {
                            uint32_t nr[31];
                            polyMulMod(res, base, nr);
                            std::memcpy(res, nr, sizeof(res));
                        }
                        e >>= 1;
                        if (e) {
                            uint32_t nb[31];
                            polyMulMod(base, base, nb);
                            std::memcpy(base, nb, sizeof(base));
                        }
                    }
                    uint32_t coeff[31];
                    std::memcpy(coeff, res, sizeof(coeff));
                    for (int i = 0; i < 31; ++i) {
                        uint64_t acc = 0;
                        for (int j = 0; j < 31; ++j)
                            acc += static_cast<uint64_t>(coeff[j]) * w[j];
                        win_[i] = static_cast<uint32_t>(acc);
                        uint32_t nc[31];
                        polyMulXMod(coeff, nc);
                        std::memcpy(coeff, nc, sizeof(coeff));
                    }
                    pos_ = 0;
                }
                return true;
            }
        }
#endif
        (void)seed;
        (void)offset;
        return false;
    }

  private:
    uint32_t win_[31] = {};
    int pos_ = 0;
};

// Runtime check that the fast jump reproduces rand() on this platform.
// Its result (cached by RandGen) selects the fast path only when the
// fast generator provably matches raw rand() here.
bool computeFastRandVerified() {
#if SPMV_HAVE_FAST_RAND
    if (RAND_MAX != 2147483647) return false;
    const uint32_t seeds[] = {1u, 8675309u};
    const uint64_t offs[] = {0ULL, 1ULL, 30ULL, 31ULL, 1000ULL, 12345ULL};
    for (uint32_t seed : seeds) {
        for (uint64_t off : offs) {
            FastGen fast;
            if (!fast.initFast(seed, off)) return false;
            srand(seed);
            for (uint64_t i = 0; i < off; ++i) (void)rand();
            for (int i = 0; i < 16; ++i) {
                if (fast.nextFast() != static_cast<uint32_t>(rand())) return false;
            }
        }
    }
    return true;
#else
    return false;
#endif
}

// Generator reproducing rand() values at positions [offset, offset+1,
// ...) of the given seed's sequence: fast jump when verified on this
// platform, otherwise seed rand() and discard `offset` values.
class RandGen {
  public:
    RandGen(uint32_t seed, uint64_t offset) {
        static const bool verified = computeFastRandVerified();
        if (verified && fast_.initFast(seed, offset)) {
            useFast_ = true;
            return;
        }
        srand(seed);
        for (uint64_t i = 0; i < offset; ++i) (void)rand();
    }
    RandGen(const RandGen&) = delete;
    RandGen& operator=(const RandGen&) = delete;

    uint32_t next() { return useFast_ ? fast_.nextFast() : static_cast<uint32_t>(rand()); }

  private:
    FastGen fast_;
    bool useFast_ = false;
};

// Contiguous block partition of `n` items over `p` ranks.
inline void blockPartition(index_t n, int p, int rank, index_t& start, index_t& count) {
    const index_t base = (p > 0) ? n / static_cast<index_t>(p) : n;
    const index_t rem = (p > 0) ? n % static_cast<index_t>(p) : 0;
    const index_t r = static_cast<index_t>(rank);
    count = base + (r < rem ? 1 : 0);
    start = r * base + (r < rem ? r : rem);
}

}  // namespace

// ****************************************************************************
// Function: spmvLocal
//
// Purpose:
//   Computes SpMV for this rank's contiguous block of rows, using CSR data
//   stored locally and the full (replicated) dense vector.  Summation
//   order within each row is identical to the serial code.
// ****************************************************************************
void spmvLocal(const double* __restrict__ val, const index_t* __restrict__ cols,
               const size_t* __restrict__ rowPtr, const double* __restrict__ vec,
               const index_t rowsLocal, double* __restrict__ out) {
    for (index_t i = 0; i < rowsLocal; ++i) {
        double t = 0.0;
        const size_t begin = rowPtr[i];
        const size_t end = rowPtr[i + 1];
        for (size_t j = begin; j < end; ++j) {
            t += val[j] * vec[cols[j]];
        }
        out[i] = t;
    }
}

// ****************************************************************************
// Function: verifyLocal
//
// Purpose:
//   Verifies this rank's rows against the reference; rowOffset is the
//   global index of the first local row (for diagnostics).
// ****************************************************************************
bool verifyLocal(const double* reference, const double* result, const index_t size,
                 const index_t rowOffset) {
    for (index_t i = 0; i < size; ++i) {
        const double ref = reference[i];
        const double res = result[i];
        if (std::abs(ref) < 1e-10) {
            if (std::abs(res) > MAX_RELATIVE_ERROR) {
                printf("Validation failed at index %u: reference %.10e, got %.10e\n",
                       rowOffset + i, ref, res);
                return false;
            }
        } else {
            const double relError = std::abs((res - ref) / ref);
            if (relError > MAX_RELATIVE_ERROR) {
                printf("Validation failed at index %u: reference %.10e, got %.10e (rel error: %.10e)\n",
                       rowOffset + i, ref, res, relError);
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
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    const bool isRoot = (rank == 0);

    index_t numRows = 1024;
    index_t sparsity = 10;
    index_t iterations = 10;
    double maxVal = 1.0;
    bool validate = false;
    bool printResults = false;
    int exitCode = 0;
    bool aborted = false;

    // Parse command line arguments (identical on every rank).
    for (int i = 1; i < argc && !aborted; ++i) {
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
            aborted = true;
        } else {
            if (isRoot) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            exitCode = 1;
            aborted = true;
        }
    }

    const uint64_t dim = numRows;
    // 64-bit product: identical result to the serial code whenever the
    // serial 32-bit product did not overflow.
    const uint64_t totalEntries = dim * dim;
    uint64_t nItems = 0;

    if (!aborted && sparsity == 0 && totalEntries > 0) {
        if (isRoot) printf("Error: sparsity must be non-zero\n");
        exitCode = 1;
        aborted = true;
    }
    if (!aborted) {
        nItems = (sparsity == 0) ? 0 : totalEntries / sparsity;
    }

    // This rank's contiguous block of rows.
    index_t rowStart = 0, rowsLocal = 0;
    blockPartition(numRows, size, rank, rowStart, rowsLocal);
    const uint64_t entriesBefore = static_cast<uint64_t>(rowStart) * dim;
    const uint64_t entriesLocal = static_cast<uint64_t>(rowsLocal) * dim;

    std::vector<double> h_vec;        // full dense vector, replicated
    std::vector<double> h_val;        // this rank's non-zero values
    std::vector<index_t> h_cols;      // this rank's column indices
    std::vector<size_t> h_rowPtr;     // this rank's row delimiters (local)
    std::vector<double> h_out;        // this rank's output rows
    std::vector<double> h_reference;  // this rank's reference rows

    if (!aborted) {
        if (isRoot) {
            printf("Sparse Matrix-Vector Multiplication (SpMV) Benchmark\n");
            printf("Matrix size: %u x %u\n", numRows, numRows);
            printf("Sparsity: 1 out of %u entries is non-zero\n", sparsity);
            printf("Non-zero elements: %llu (%.2f%% sparse)\n",
                   static_cast<unsigned long long>(nItems),
                   100.0 * (1.0 - static_cast<double>(nItems) /
                                    static_cast<double>(std::max<uint64_t>(totalEntries, 1))));
            printf("Iterations: %u\n", iterations);
            printf("Max value: %.2f\n", maxVal);
            printf("Validation: %s\n", validate ? "enabled" : "disabled");
            printf("Initializing data structures...\n");
            fflush(stdout);
        }

        const double prob = (totalEntries > 0)
            ? static_cast<double>(nItems) / static_cast<double>(totalEntries)
            : 0.0;

        // ------------------------------------------------------------------
        // Dense vector: each rank generates its own slice of the serial
        // fill() sequence (seed 1, offset = slice start), then an
        // Allgatherv replicates the whole read-only vector everywhere.
        // The vector never changes between iterations, so the timed
        // loop needs no communication at all.
        // ------------------------------------------------------------------
        {
            std::vector<double> vecSlice(rowsLocal);
            RandGen rngVec(1u, rowStart);
            for (index_t i = 0; i < rowsLocal; ++i) {
                vecSlice[i] = maxVal * (static_cast<double>(rngVec.next()) /
                                         (static_cast<double>(RAND_MAX) + 1.0));
            }
            h_vec.assign(numRows, 0.0);
            std::vector<int> counts(size), displs(size);
            for (int r = 0; r < size; ++r) {
                index_t s0 = 0, c0 = 0;
                blockPartition(numRows, size, r, s0, c0);
                counts[r] = static_cast<int>(c0);
                displs[r] = static_cast<int>(s0);
            }
            MPI_Allgatherv(vecSlice.data(), static_cast<int>(rowsLocal), MPI_DOUBLE,
                           h_vec.data(), counts.data(), displs.data(), MPI_DOUBLE,
                           MPI_COMM_WORLD);
        }

        // ------------------------------------------------------------------
        // Matrix structure, phase 1: count raw random successes
        // (randVal <= prob) in this rank's rows.  The serial algorithm
        // assigns entries in row-major order until either nItems entries
        // are assigned ("A" threshold) or rejections reach
        // totalEntries-nItems ("B" threshold, after which every remaining
        // entry is assigned); comparing the global success count with
        // nItems identifies which threshold, if any, ends the scan.
        // ------------------------------------------------------------------
        uint64_t succLocal = 0;
        // Keep phase-1 outcomes in a bitset (1 bit/entry) so phase 2 does
        // not need a second RNG pass; past the size cap, phase 2 simply
        // re-jumps the RNG instead of storing the bitset.
        const bool useBitset = entriesLocal <= (1ULL << 29);
        std::vector<uint64_t> succBits(
            useBitset ? static_cast<size_t>((entriesLocal + 63) / 64) : size_t(0), 0);
        {
            RandGen rngMat(8675309u, entriesBefore);
            for (uint64_t t = 0; t < entriesLocal; ++t) {
                const double randVal =
                    static_cast<double>(rngMat.next()) / static_cast<double>(RAND_MAX);
                if (randVal <= prob) {
                    ++succLocal;
                    if (useBitset) succBits[t >> 6] |= (1ULL << (t & 63));
                }
            }
        }
        std::vector<uint64_t> allSucc(size, 0);
        MPI_Allgather(&succLocal, 1, MPI_UINT64_T, allSucc.data(), 1, MPI_UINT64_T,
                      MPI_COMM_WORLD);

        uint64_t totalSucc = 0;
        uint64_t prefSucc = 0;
        for (int r = 0; r < size; ++r) {
            totalSucc += allSucc[r];
            if (r < rank) prefSucc += allSucc[r];
        }
        // mode: +1 = A first, -1 = B first, 0 = neither strictly first.
        const int mode = (totalSucc > nItems) ? 1 : ((totalSucc < nItems) ? -1 : 0);
        const uint64_t allowedRejections = totalEntries - nItems;  // >= 0
        const uint64_t prefFail = entriesBefore - prefSucc;

        // Initial state (assigned count / fillRemaining) of the serial
        // scan at this rank's first entry.
        uint64_t nnzAssignedInit = prefSucc;
        bool fillInit = false;
        if (mode > 0 && prefSucc >= nItems) {
            nnzAssignedInit = nItems;  // A threshold passed: assign nothing.
        } else if (mode < 0 && prefFail >= allowedRejections) {
            // B threshold passed: every remaining entry is assigned, and
            // rejections froze at allowedRejections, so assigned entries
            // before this segment equal entriesBefore - allowedRejections.
            nnzAssignedInit = entriesBefore - allowedRejections;
            fillInit = true;
        }

        // ------------------------------------------------------------------
        // Matrix structure, phase 2: replay the exact serial scan over
        // this rank's entries, storing column indices of assigned
        // entries.  Successes come from the phase-1 bitset when kept,
        // otherwise from re-jumping the RNG to this segment.
        // ------------------------------------------------------------------
        h_rowPtr.assign(static_cast<size_t>(rowsLocal) + 1, 0);
        {
            if (fillInit) {
                h_cols.reserve(static_cast<size_t>(std::min<uint64_t>(entriesLocal, UINT64_MAX)));
            } else {
                h_cols.reserve(static_cast<size_t>(std::min<uint64_t>(succLocal + rowsLocal + 1,
                                                                      UINT64_MAX)));
            }
            RandGen rngMat(8675309u, entriesBefore);
            uint64_t nnzAssigned = nnzAssignedInit;
            bool fillRemaining = fillInit;
            uint64_t localT = 0;
            for (index_t i = 0; i < rowsLocal; ++i) {
                for (index_t j = 0; j < numRows; ++j) {
                    const uint64_t t = static_cast<uint64_t>(rowStart + i) * dim + j;
                    const uint64_t entriesLeft = totalEntries - t;
                    const uint64_t needToAssign =
                        (nnzAssigned < nItems) ? (nItems - nnzAssigned) : 0;
                    if (entriesLeft <= needToAssign) fillRemaining = true;
                    bool success;
                    if (useBitset) {
                        success = (succBits[localT >> 6] >> (localT & 63)) & 1ULL;
                    } else {
                        const double randVal =
                            static_cast<double>(rngMat.next()) / static_cast<double>(RAND_MAX);
                        success = (randVal <= prob);
                    }
                    ++localT;
                    if ((nnzAssigned < nItems && success) || fillRemaining) {
                        h_cols.push_back(j);
                        ++nnzAssigned;
                    }
                }
                h_rowPtr[i + 1] = h_cols.size();
            }
        }

        const uint64_t nnzLocal = h_cols.size();
        std::vector<uint64_t> allNnz(size, 0);
        MPI_Allgather(&nnzLocal, 1, MPI_UINT64_T, allNnz.data(), 1, MPI_UINT64_T,
                      MPI_COMM_WORLD);
        uint64_t nnzStart = 0;
        for (int r = 0; r < rank; ++r) nnzStart += allNnz[r];

        // ------------------------------------------------------------------
        // Non-zero values: this rank's slice of the serial fill()
        // sequence, which continues right after the dense vector
        // (offset = dim + global non-zero index).
        // ------------------------------------------------------------------
        h_val.assign(static_cast<size_t>(nnzLocal), 0.0);
        {
            RandGen rngVal(1u, dim + nnzStart);
            for (uint64_t k = 0; k < nnzLocal; ++k) {
                h_val[static_cast<size_t>(k)] =
                    maxVal * (static_cast<double>(rngVal.next()) /
                              (static_cast<double>(RAND_MAX) + 1.0));
            }
        }

        h_out.assign(rowsLocal, 0.0);

        if (validate) {
            if (isRoot) {
                printf("Computing reference solution...\n");
                fflush(stdout);
            }
            MPI_Barrier(MPI_COMM_WORLD);
            h_reference.assign(rowsLocal, 0.0);
            spmvLocal(h_val.data(), h_cols.data(), h_rowPtr.data(), h_vec.data(),
                      rowsLocal, h_reference.data());
        }

        // ------------------------------------------------------------------
        // Timed SpMV loop: purely local computation on this rank's rows.
        // ------------------------------------------------------------------
        if (isRoot) {
            printf("Computing SpMV...\n");
            fflush(stdout);
        }
        MPI_Barrier(MPI_COMM_WORLD);
        const auto start = std::chrono::high_resolution_clock::now();
        for (index_t iter = 0; iter < iterations; ++iter) {
            spmvLocal(h_val.data(), h_cols.data(), h_rowPtr.data(), h_vec.data(),
                      rowsLocal, h_out.data());
        }
        const auto end = std::chrono::high_resolution_clock::now();
        const int64_t localNs =
            std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
        int64_t globalNs = localNs;
        MPI_Reduce(&localNs, &globalNs, 1, MPI_INT64_T, MPI_MAX, 0, MPI_COMM_WORLD);

        if (isRoot) {
            const double seconds = static_cast<double>(globalNs) / 1e9;
            const long ms = static_cast<long>(globalNs / 1000000);
            printf("Computation time: %ld ms\n", ms);
            const double gflops = (iterations > 0 && seconds > 0.0)
                ? (2.0 * static_cast<double>(nItems) * iterations) / seconds / 1e9
                : 0.0;
            const double avgTime = (iterations > 0)
                ? (static_cast<double>(globalNs) / 1e6) / static_cast<double>(iterations)
                : 0.0;
            printf("Average time per iteration: %.3f ms\n", avgTime);
            printf("Performance: %.3f GFLOPS\n", gflops);
            fflush(stdout);
        }

        // Print results for external validation (gathered on rank 0).
        if (printResults) {
            std::vector<double> fullOut;
            if (isRoot) fullOut.assign(numRows, 0.0);
            std::vector<int> counts(size), displs(size);
            for (int r = 0; r < size; ++r) {
                index_t s0 = 0, c0 = 0;
                blockPartition(numRows, size, r, s0, c0);
                counts[r] = static_cast<int>(c0);
                displs[r] = static_cast<int>(s0);
            }
            MPI_Gatherv(h_out.data(), static_cast<int>(rowsLocal), MPI_DOUBLE,
                        isRoot ? fullOut.data() : nullptr,
                        counts.data(), displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
            if (isRoot) {
                print_results(fullOut, "OutputVector");
                fflush(stdout);
            }
        }

        // Validation: every rank checks its rows, results are AND-reduced.
        if (validate) {
            if (isRoot) {
                printf("Validating result...\n");
                fflush(stdout);
            }
            const bool localValid =
                verifyLocal(h_reference.data(), h_out.data(), rowsLocal, rowStart);
            int localFlag = localValid ? 1 : 0;
            int globalFlag = 0;
            MPI_Allreduce(&localFlag, &globalFlag, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
            if (isRoot) {
                if (globalFlag) {
                    printf("Validation: PASSED\n");
                } else {
                    printf("Validation: FAILED\n");
                }
                fflush(stdout);
            }
            exitCode = globalFlag ? 0 : 1;
        }
    }

    MPI_Finalize();
    return exitCode;
}
