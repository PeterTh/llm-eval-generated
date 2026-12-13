#include <mpi.h>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define MATMUL_HAVE_AVX2_FMA 1
#endif

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>
#if defined(__linux__)
#include <sched.h>
#endif

#include "../common/results_output.hpp"

// Generate pseudo-random values for matrix initialization
constexpr double getPseudoRndValue(const size_t N, const size_t i, const size_t j) noexcept {
    return (((i + 1) * (i + j + 1) * 1299709) % (N * N)) / static_cast<double>(N * N);
}

void initMatrix(std::vector<double>& mat, const size_t N) {
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            mat[i * N + j] = getPseudoRndValue(N, i, j);
        }
    }
}

// Fill rows [rowBegin, rowEnd) of a matrix with the same deterministic values
// as initMatrix(), but computed incrementally: for fixed i the numerator
// ((i+1)*(i+j+1)*1299709) % (N*N) advances by the constant (i+1)*1299709
// (mod N*N) when j increments by one, so no per-element 64-bit modulo is
// needed. The produced values are bit-identical to getPseudoRndValue().
static void initRows(double* dst, const size_t N, const size_t rowBegin, const size_t rowEnd) noexcept {
    if (N == 0 || rowBegin >= rowEnd) return;
    const unsigned long long NN = static_cast<unsigned long long>(N) * N;
    const double denom = static_cast<double>(NN);
    for (size_t i = rowBegin; i < rowEnd; ++i) {
        const unsigned long long ip1 = static_cast<unsigned long long>(i) + 1;
        const unsigned long long inc =
            static_cast<unsigned long long>((static_cast<unsigned __int128>(ip1) * 1299709ULL) % NN);
        unsigned long long cur =
            static_cast<unsigned long long>((static_cast<unsigned __int128>(ip1) * ip1 * 1299709ULL) % NN);
        double* __restrict__ row = dst + (i - rowBegin) * N;
        for (size_t j = 0; j < N; ++j) {
            row[j] = static_cast<double>(cur) / denom;
            cur += inc;
            if (cur >= NN) cur -= NN;
        }
    }
}

#if defined(MATMUL_HAVE_AVX2_FMA)
// Packed AVX2/FMA microkernel (used when available).
//
// B is packed panel-by-panel (PC columns at a time) into a contiguous
// buffer so the inner k loop streams sequential addresses. Each
// micro-tile is MR=6 rows x JR=8 columns held in YMM registers and
// accumulated over the full k range in increasing order -- the same
// per-element summation order as the original i-j-k kernel (the only
// rounding difference vs. separate multiply/add is the FMA contraction
// the original -march=native build also applied). Edge tiles with
// fewer than MR rows or JR columns use a scalar register accumulator.
static void matrixMultiplyPacked(const double* __restrict__ A, const double* __restrict__ B,
                                 double* __restrict__ C, const size_t m, const size_t N) {
    constexpr size_t MR = 6;
    constexpr size_t JR = 8;
    constexpr size_t PC = 128;
    std::memset(C, 0, m * N * sizeof(double));
    std::vector<double> Bp(N * PC);
    for (size_t jj = 0; jj < N; jj += PC) {
        const size_t pc = std::min(PC, N - jj);
        for (size_t k = 0; k < N; ++k) {
            std::memcpy(&Bp[k * PC], B + k * N + jj, pc * sizeof(double));
        }
        for (size_t i = 0; i < m; i += MR) {
            const size_t mr = std::min(MR, m - i);
            for (size_t j = 0; j < pc; j += JR) {
                const size_t jr = std::min(JR, pc - j);
                if (mr == MR && jr == JR) {
                    __m256d acc[MR][2];
                    for (size_t r = 0; r < MR; ++r) {
                        acc[r][0] = _mm256_setzero_pd();
                        acc[r][1] = _mm256_setzero_pd();
                    }
                    for (size_t k = 0; k < N; ++k) {
                        const double* __restrict__ Br = &Bp[k * PC + j];
                        const __m256d b0 = _mm256_loadu_pd(Br);
                        const __m256d b1 = _mm256_loadu_pd(Br + 4);
                        for (size_t r = 0; r < MR; ++r) {
                            const __m256d a = _mm256_set1_pd(A[(i + r) * N + k]);
                            acc[r][0] = _mm256_fmadd_pd(a, b0, acc[r][0]);
                            acc[r][1] = _mm256_fmadd_pd(a, b1, acc[r][1]);
                        }
                    }
                    for (size_t r = 0; r < MR; ++r) {
                        _mm256_storeu_pd(C + (i + r) * N + jj + j, acc[r][0]);
                        _mm256_storeu_pd(C + (i + r) * N + jj + j + 4, acc[r][1]);
                    }
                } else {
                    double acc[MR][JR];
                    for (size_t r = 0; r < mr; ++r)
                        for (size_t c = 0; c < jr; ++c) acc[r][c] = 0.0;
                    for (size_t k = 0; k < N; ++k) {
                        const double* __restrict__ Br = &Bp[k * PC + j];
                        for (size_t r = 0; r < mr; ++r) {
                            const double a = A[(i + r) * N + k];
                            for (size_t c = 0; c < jr; ++c) acc[r][c] += a * Br[c];
                        }
                    }
                    for (size_t r = 0; r < mr; ++r)
                        for (size_t c = 0; c < jr; ++c) C[(i + r) * N + jj + j + c] = acc[r][c];
                }
            }
        }
    }
}
#endif

// Local kernel: C_local (m x N) = A_local (m x N) * B (N x N).
//
// Cache-blocked i-k-j loop order:
//   * k is the middle loop, so each C row is accumulated in strictly
//     increasing k order -- the same per-element summation order as the
//     original i-j-k kernel -- while the j loop is contiguous and
//     vectorizable with no horizontal reduction;
//   * blocking (IC x KC x JC) keeps the active C block and B block in
//     L1/L2 even when B no longer fits in cache, and reuses each loaded
//     B[j] row segment across the whole IC row block.
[[maybe_unused]] static void matrixMultiplyGeneric(const double* __restrict__ A, const double* __restrict__ B,
                                  double* __restrict__ C, const size_t m, const size_t N) noexcept {
    if (m == 0 || N == 0) return;
    std::memset(C, 0, m * N * sizeof(double));

    constexpr size_t IC = 64;
    constexpr size_t JC = 256;
    constexpr size_t KC = 128;

    for (size_t ii = 0; ii < m; ii += IC) {
        const size_t iEnd = std::min(ii + IC, m);
        for (size_t kk = 0; kk < N; kk += KC) {
            const size_t kEnd = std::min(kk + KC, N);
            for (size_t jj = 0; jj < N; jj += JC) {
                const size_t jEnd = std::min(jj + JC, N);
                const size_t jc = jEnd - jj;
                for (size_t i = ii; i < iEnd; ++i) {
                    double* __restrict__ Crow = C + i * N + jj;
                    const double* __restrict__ Arow = A + i * N;
                    for (size_t k = kk; k < kEnd; ++k) {
                        const double aik = Arow[k];
                        const double* __restrict__ Brow = B + k * N + jj;
#pragma GCC ivdep
                        for (size_t j = 0; j < jc; ++j) {
                            Crow[j] += aik * Brow[j];
                        }
                    }
                }
            }
        }
    }
}

static void matrixMultiplyLocal(const double* __restrict__ A, const double* __restrict__ B,
                                double* __restrict__ C, const size_t m, const size_t N) {
    if (m == 0 || N == 0) return;
#if defined(MATMUL_HAVE_AVX2_FMA)
    matrixMultiplyPacked(A, B, C, m, N);
#else
    matrixMultiplyGeneric(A, B, C, m, N);
#endif
}

// Simple validation: compute a single element and compare
bool validateResult(const std::vector<double>& A, const std::vector<double>& B,
                    const std::vector<double>& C, const size_t N) {
    // Check a few random positions
    constexpr size_t checkPoints[] = {0, 1, 2, 3, 4};

    for (size_t pi = 0; pi < 5; ++pi) {
        for (size_t pj = 0; pj < 5; ++pj) {
            const size_t i = checkPoints[pi] % N;
            const size_t j = checkPoints[pj] % N;

            double expected = 0.0;
            for (size_t k = 0; k < N; ++k) {
                expected += A[i * N + k] * B[k * N + j];
            }

            const double actual = C[i * N + j];
            const double relError = std::abs((actual - expected) / (expected + 1e-10));

            if (relError > 1e-6) {
                printf("Validation failed at (%zu, %zu): expected %.10f, got %.10f (error: %.10e)\n",
                       i, j, expected, actual, relError);
                return false;
            }
        }
    }

    return true;
}

void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -n <num>     Matrix size N (computes NxN * NxN) (default: 512)\n");
    printf("  -v           Enable validation\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

int main(int argc, char** argv) {
    // MPI is used unconditionally; a single rank (no mpirun) is world size 1.
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    const bool isRoot = (rank == 0);

#if defined(__linux__)
    // Best-effort core pinning for the common case where the launcher did
    // not bind ranks (sched_getaffinity then returns the same multi-CPU
    // mask on every rank of a node): pin each rank to a distinct logical
    // CPU of its node so ranks do not share SMT siblings or migrate
    // mid-kernel. When the launcher already bound this rank to a single
    // CPU the mask has one element and nothing is changed.
    {
        MPI_Comm nodeComm = MPI_COMM_NULL;
        if (MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank,
                                MPI_INFO_NULL, &nodeComm) == MPI_SUCCESS && nodeComm != MPI_COMM_NULL) {
            int nodeRank = 0, nodeSize = 1;
            MPI_Comm_rank(nodeComm, &nodeRank);
            MPI_Comm_size(nodeComm, &nodeSize);
            if (nodeSize > 1) {
                cpu_set_t allowed;
                if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
                    const int usable = CPU_COUNT(&allowed);
                    if (usable >= nodeSize && nodeRank < usable) {
                        int picked = -1, seen = 0;
                        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
                            if (CPU_ISSET(cpu, &allowed) && seen++ == nodeRank) { picked = cpu; break; }
                        }
                        if (picked >= 0) {
                            cpu_set_t one;
                            CPU_ZERO(&one);
                            CPU_SET(picked, &one);
                            (void)sched_setaffinity(0, sizeof(one), &one);
                        }
                    }
                }
            }
            MPI_Comm_free(&nodeComm);
        }
    }
#endif

    size_t N = 512;
    bool validate = false;
    bool printResults = false;
    int exitCode = 0;

    // Parse command line arguments (identical on every rank: mpirun
    // forwards the same argv to all ranks).
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            N = static_cast<size_t>(atoi(argv[++i]));
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            printResults = true;
        } else if (strcmp(argv[i], "-h") == 0) {
            if (isRoot) printUsage(argv[0]);
            MPI_Finalize();
            return 0;
        } else {
            if (isRoot) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 1;
        }
    }

    if (isRoot) {
        printf("Matrix Multiplication Benchmark\n");
        printf("Matrix size: %zu x %zu\n", N, N);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // 1-D row-block decomposition: rank r owns a contiguous block of rows
    // of A and C (sizes differ by at most one row, so load is balanced
    // even when N is not divisible by the number of ranks; ranks beyond
    // N simply own zero rows). B is replicated on every rank.
    //
    // A and B are deterministic functions of (i, j), so each rank
    // generates exactly the data it needs locally -- its own A rows and
    // the full B -- with no broadcast/scatter communication at all and
    // with initialization work spread across ranks.
    const size_t baseRows = (size > 0) ? N / static_cast<size_t>(size) : N;
    const size_t remRows = (size > 0) ? N % static_cast<size_t>(size) : 0;
    const size_t myRowBegin =
        static_cast<size_t>(rank) * baseRows + std::min(static_cast<size_t>(rank), remRows);
    const size_t myRows = baseRows + (static_cast<size_t>(rank) < remRows ? 1 : 0);

    std::vector<double> B;
    std::vector<double> Alocal;
    std::vector<double> Clocal;
    if (N > 0) {
        B.assign(N * N, 0.0);
        Alocal.assign(myRows * N, 0.0);
        Clocal.assign(myRows * N, 0.0);
    }

    if (isRoot) printf("Initializing matrices...\n");
    initRows(B.data(), N, 0, N);                      // full B, replicated
    initRows(Alocal.data(), N, myRowBegin, myRowBegin + myRows);

    if (isRoot) printf("Computing matrix multiplication...\n");

    // Timed region: local compute plus, when the full result is needed
    // for -r/-v output, the gather of C blocks to rank 0. The barrier
    // before the start synchronizes clocks/processes so the reported
    // time is the true makespan including communication.
    const bool needFullC = printResults || validate;
    std::vector<double> Cfull;
    if (needFullC && isRoot && N > 0) Cfull.assign(N * N, 0.0);

    MPI_Barrier(MPI_COMM_WORLD);
    const double t0 = MPI_Wtime();

    matrixMultiplyLocal(Alocal.data(), B.data(), Clocal.data(), myRows, N);

    if (needFullC && N > 0) {
        // Row counts (in elements) and displacements for the gather.
        std::vector<int> recvCounts(size), displs(size);
        int total = 0;
        bool countsFitInt = true;
        for (int r = 0; r < size; ++r) {
            const size_t rr = static_cast<size_t>(r);
            const size_t rowsR = baseRows + (rr < remRows ? 1 : 0);
            const size_t elems = rowsR * N;
            if (elems > static_cast<size_t>(INT_MAX)) countsFitInt = false;
            recvCounts[r] = static_cast<int>(elems);
            displs[r] = total;
            total += static_cast<int>(elems);
        }
        double dummy = 0.0;
        double* sendPtr = Clocal.empty() ? &dummy : Clocal.data();
        if (countsFitInt) {
            // Single Gatherv: each rank contributes its contiguous C rows.
            MPI_Gatherv(sendPtr, static_cast<int>(myRows * N), MPI_DOUBLE,
                        isRoot ? Cfull.data() : nullptr, recvCounts.data(),
                        displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        } else {
            // Fallback for matrices too large for int element counts:
            // move one row at a time in rank order.
            if (isRoot) {
                size_t offset = 0;
                for (int r = 0; r < size; ++r) {
                    const size_t rr = static_cast<size_t>(r);
                    const size_t rowsR = baseRows + (rr < remRows ? 1 : 0);
                    if (r != 0) {
                        for (size_t row = 0; row < rowsR; ++row) {
                            MPI_Recv(Cfull.data() + offset + row * N, static_cast<int>(N),
                                     MPI_DOUBLE, r, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                        }
                    } else {
                        std::copy(Clocal.begin(), Clocal.end(), Cfull.begin());
                    }
                    offset += rowsR * N;
                }
            } else {
                for (size_t row = 0; row < myRows; ++row) {
                    MPI_Send(Clocal.data() + row * N, static_cast<int>(N), MPI_DOUBLE,
                             0, 0, MPI_COMM_WORLD);
                }
            }
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    const double t1 = MPI_Wtime();
    const double localElapsed = t1 - t0;
    double elapsed = 0.0;
    MPI_Reduce(&localElapsed, &elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (isRoot) {
        const long long ms = static_cast<long long>(elapsed * 1000.0);
        printf("Computation time: %lld ms\n", ms);
        // Calculate GFLOPS
        double gflops = (2.0 * N * N * N) / elapsed / 1e9;
        printf("Performance: %.3f GFLOPS\n", gflops);
    }

    // Print results for external validation (root holds the full C).
    if (printResults && isRoot) {
        print_results(Cfull, "MatrixC");
    }

    // Validation: rank 0 regenerates the full A (B is already complete
    // there) and checks the gathered C exactly as the original code did;
    // the verdict is broadcast so every rank exits with the same code.
    int valid = 1;
    if (validate) {
        if (isRoot) {
            printf("Validating result...\n");
            if (N == 0) {
                valid = 1;
            } else {
                std::vector<double> Afull(N * N);
                initMatrix(Afull, N);
                valid = validateResult(Afull, B, Cfull, N) ? 1 : 0;
                printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
            }
        }
        MPI_Bcast(&valid, 1, MPI_INT, 0, MPI_COMM_WORLD);
        exitCode = valid ? 0 : 1;
    }

    MPI_Finalize();
    return exitCode;
}
