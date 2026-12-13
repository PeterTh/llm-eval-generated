#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <mpi.h>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define MATMUL_HAVE_AVX2_FMA 1
#endif

#include "../common/results_output.hpp"

// Generate pseudo-random values for matrix initialization (unchanged semantics)
constexpr double getPseudoRndValue(const size_t N, const size_t i, const size_t j) noexcept {
    return (((i + 1) * (i + j + 1) * 1299709) % (N * N)) / static_cast<double>(N * N);
}

// ---------------------------------------------------------------------------
// Local dense kernel: Cblock(rows x cols) += Ablock(rows x kb) * Bblock(kb x cols)
// ikj order (vectorises over j, FMA-friendly). i/j cache blocking keeps the
// C tile in cache while streaming a B-panel slice. The k contributions for a
// given (i,j) are still accumulated in increasing-k order across panels.
// ---------------------------------------------------------------------------
static inline void localMultiplyGeneric(const double* __restrict__ A,
                                          const double* __restrict__ B,
                                          double* __restrict__ C,
                                          const size_t cols, const size_t kb,
                                          const size_t astride,
                                          const size_t i0, const size_t i1,
                                          const size_t j0, const size_t j1) {
    constexpr size_t IB = 32;
    constexpr size_t JB = 64;
    for (size_t ii = i0; ii < i1; ii += IB) {
        const size_t iend = std::min(i1, ii + IB);
        for (size_t jj = j0; jj < j1; jj += JB) {
            const size_t jend = std::min(j1, jj + JB);
            for (size_t i = ii; i < iend; ++i) {
                double* __restrict__ crow = C + i * cols + jj;
                const double* __restrict__ arow = A + i * astride;
                const size_t jlen = jend - jj;
                for (size_t k = 0; k < kb; ++k) {
                    const double aik = arow[k];
                    const double* __restrict__ brow = B + k * cols + jj;
                    for (size_t j = 0; j < jlen; ++j) crow[j] += aik * brow[j];
                }
            }
        }
    }
}

static inline void localMultiply(const double* __restrict__ A,
                                 const double* __restrict__ B,
                                 double* __restrict__ C,
                                 const size_t rows, const size_t cols,
                                 const size_t kb, const size_t astride) {
    if (rows == 0 || cols == 0 || kb == 0) return;
#if defined(MATMUL_HAVE_AVX2_FMA)
    // Register-blocked MR x (4*NV) micro-kernel: C tile held in MR*NV YMM
    // accumulators across the whole k-panel. MR*NV <= 12 keeps accumulators
    // plus operand temps within the 16 YMM registers (no stack spills in
    // the innermost loop). Main region only; edges use the generic kernel.
    constexpr size_t MR = 6;
    constexpr size_t NV = 2;
    const size_t imain = rows - rows % MR;
    const size_t jmain = cols - cols % (4 * NV);
    // jj-block outer / ii-block inner: the kb x JB_BLOCK slice of B (and the
    // IB_BLOCK x kb slice of A) stay resident in L2 across micro-tiles,
    // instead of streaming the whole B panel once per row tile.
    constexpr size_t IB_BLOCK = (64 / MR) * MR;          // multiple of MR
    constexpr size_t JB_BLOCK = (128 / (4 * NV)) * (4 * NV);  // multiple of 4*NV
    for (size_t jjb = 0; jjb < jmain; jjb += JB_BLOCK) {
        const size_t jbend = std::min(jmain, jjb + JB_BLOCK);
        for (size_t iib = 0; iib < imain; iib += IB_BLOCK) {
            const size_t ibend = std::min(imain, iib + IB_BLOCK);
            for (size_t ii = iib; ii < ibend; ii += MR) {
                for (size_t jj = jjb; jj < jbend; jj += 4 * NV) {
                    __m256d acc[MR][NV];
                    for (size_t r = 0; r < MR; ++r)
                        for (size_t v = 0; v < NV; ++v)
                            acc[r][v] = _mm256_loadu_pd(C + (ii + r) * cols + jj + v * 4);
                    for (size_t k = 0; k < kb; ++k) {
                        const double* brow = B + k * cols + jj;
                        __m256d bvec[NV];
                        for (size_t v = 0; v < NV; ++v) bvec[v] = _mm256_loadu_pd(brow + v * 4);
                        for (size_t r = 0; r < MR; ++r) {
                            const __m256d a = _mm256_set1_pd(A[(ii + r) * astride + k]);
                            for (size_t v = 0; v < NV; ++v)
                                acc[r][v] = _mm256_fmadd_pd(a, bvec[v], acc[r][v]);
                        }
                    }
                    for (size_t r = 0; r < MR; ++r)
                        for (size_t v = 0; v < NV; ++v)
                            _mm256_storeu_pd(C + (ii + r) * cols + jj + v * 4, acc[r][v]);
                }
            }
        }
    }
    if (jmain < cols) localMultiplyGeneric(A, B, C, cols, kb, astride, 0, rows, jmain, cols);
    if (imain < rows) localMultiplyGeneric(A, B, C, cols, kb, astride, imain, rows, 0, jmain);
#else
    localMultiplyGeneric(A, B, C, cols, kb, astride, 0, rows, 0, cols);
#endif
}

// Validation on rank 0: recompute expected entries straight from the
// deterministic initializer (A[i][k] and B[k][j] both use getPseudoRndValue),
// so no full A/B matrices are needed. Identical checkpoint/arithmetic to the
// original validateResult.
static bool validateResult(const std::vector<double>& C, const size_t N) {
    if (N == 0) return true;
    constexpr size_t checkPoints[] = {0, 1, 2, 3, 4};
    for (size_t pi = 0; pi < 5; ++pi) {
        for (size_t pj = 0; pj < 5; ++pj) {
            const size_t i = checkPoints[pi] % N;
            const size_t j = checkPoints[pj] % N;
            double expected = 0.0;
            for (size_t k = 0; k < N; ++k) {
                expected += getPseudoRndValue(N, i, k) * getPseudoRndValue(N, k, j);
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

static void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -n <num>     Matrix size N (computes NxN * NxN) (default: 512)\n");
    printf("  -v           Enable validation\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

// Partition [0,N) into `parts` contiguous ranges; rank r gets start/len,
// with the first (N % parts) ranks taking one extra element (balanced).
static inline void partition(const size_t N, const size_t parts,
                             const size_t r, size_t& start, size_t& len) {
    const size_t base = (parts == 0) ? 0 : N / parts;
    const size_t rem = (parts == 0) ? 0 : N % parts;
    len = base + (r < rem ? 1 : 0);
    start = r * base + std::min(r, rem);
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int worldRank = 0, worldSize = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &worldRank);
    MPI_Comm_size(MPI_COMM_WORLD, &worldSize);
    const bool isRoot = (worldRank == 0);

    size_t N = 512;
    bool validate = false;
    bool printResults = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            N = static_cast<size_t>(std::atoi(argv[++i]));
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

    if (N == 0) {
        if (isRoot) {
            printf("Matrix Multiplication Benchmark\n");
            printf("Matrix size: 0 x 0\n");
            printf("Validation: %s\n", validate ? "enabled" : "disabled");
            printf("Computation time: 0.000 ms\n");
            printf("Performance: 0.000 GFLOPS\n");
            if (printResults) {
                std::vector<double> empty;
                print_results(empty, "MatrixC");
            }
            if (validate) printf("Validation: PASSED\n");
        }
        MPI_Finalize();
        return 0;
    }

    // ---- 2-D process grid pr x pc (pr*pc == P, pr closest to sqrt(P)) ----
    // C is 2-D block distributed: rank (gr,gc) owns rows-partition(gr) x
    // cols-partition(gc). SUMMA-style panel broadcast along process rows
    // (A panels) and process columns (B panels): per-rank communication
    // O(N^2/sqrt(P)) and per-rank memory O(N^2/P) for C, versus O(N^2) for
    // a 1-D row distribution. Falls back to 1xP / Px1 for prime P / P=1.
    const int P = worldSize;
    int pr = 1;
    for (int d = 1; static_cast<long long>(d) * d <= P; ++d) {
        if (P % d == 0) pr = d;  // largest divisor <= sqrt(P)
    }
    const int pc = P / pr;
    const int gr = worldRank / pc;
    const int gc = worldRank % pc;

    size_t rowStart = 0, rows = 0, colStart = 0, cols = 0;
    partition(N, static_cast<size_t>(pr), static_cast<size_t>(gr), rowStart, rows);
    partition(N, static_cast<size_t>(pc), static_cast<size_t>(gc), colStart, cols);

    // Sub-communicators: rowComm = ranks sharing gr (varying gc),
    // colComm = ranks sharing gc (varying gr). Rank 0 of rowComm is gc==0,
    // rank 0 of colComm is gr==0 (key ordering).
    MPI_Comm rowComm = MPI_COMM_NULL, colComm = MPI_COMM_NULL;
    MPI_Comm_split(MPI_COMM_WORLD, gr, gc, &rowComm);
    MPI_Comm_split(MPI_COMM_WORLD, gc, gr, &colComm);

    // ---- Panel setup (outside the timed region, as in the original) -------
    // Every rank builds, in parallel and panel-major layout, exactly the
    // A row-block and B col-block it needs for its C block, straight from
    // the deterministic initializer. A panels are then sent by the gc==0
    // rank of each process row and B panels by the gr==0 rank of each
    // process column via MPI_Ibcast inside the timed loop (SUMMA), so the
    // distributed-memory communication is unconditional; rank 0 never
    // holds or sends full matrices. Each panel occupies a distinct slice,
    // so the next panel's broadcast can be in flight while the current
    // panel is being computed.
    constexpr size_t KB = 64;
    const size_t panels = (N + KB - 1) / KB;
    auto panelKb = [&](const size_t p) { return std::min(KB, N - p * KB); };
    // A panel p: rows x kb(p), packed with row stride kb(p) (contiguous for
    // broadcast), panels stored back-to-back with stride rows*KB slots.
    // B panel p: kb(p) x cols, stored with slot stride KB*cols.
    std::vector<double> Apanels(std::max<size_t>(panels * rows * KB, 1));
    std::vector<double> Bpanels(std::max<size_t>(panels * KB * cols, 1));
    for (size_t p = 0; p < panels; ++p) {
        const size_t k0 = p * KB, kb = panelKb(p);
        double* A = Apanels.data() + p * rows * KB;
        for (size_t i = 0; i < rows; ++i) {
            const size_t gi = rowStart + i;
            double* arow = A + i * kb;
            for (size_t k = 0; k < kb; ++k) arow[k] = getPseudoRndValue(N, gi, k0 + k);
        }
        double* B = Bpanels.data() + p * KB * cols;
        for (size_t k = 0; k < kb; ++k) {
            const size_t gk = k0 + k;
            double* brow = B + k * cols;
            for (size_t j = 0; j < cols; ++j) brow[j] = getPseudoRndValue(N, gk, colStart + j);
        }
    }
    std::vector<double> Cblock(std::max<size_t>(rows * cols, 1), 0.0);

    // ---- Timed SUMMA panel loop with overlapping non-blocking broadcasts --
    MPI_Barrier(MPI_COMM_WORLD);
    const double t0 = MPI_Wtime();

    MPI_Request reqA = MPI_REQUEST_NULL, reqB = MPI_REQUEST_NULL;
    auto issuePanel = [&](const size_t p) {
        const size_t kb = panelKb(p);
        MPI_Ibcast(Apanels.data() + p * rows * KB, static_cast<int>(rows * kb),
                   MPI_DOUBLE, 0, rowComm, &reqA);
        MPI_Ibcast(Bpanels.data() + p * KB * cols, static_cast<int>(cols * kb),
                   MPI_DOUBLE, 0, colComm, &reqB);
    };
    if (panels > 0) issuePanel(0);
    for (size_t p = 0; p < panels; ++p) {
        MPI_Wait(&reqA, MPI_STATUS_IGNORE);
        MPI_Wait(&reqB, MPI_STATUS_IGNORE);
        const size_t kb = panelKb(p);
        if (p + 1 < panels) issuePanel(p + 1);  // overlaps with compute below
        localMultiply(Apanels.data() + p * rows * KB, Bpanels.data() + p * KB * cols,
                      Cblock.data(), rows, cols, kb, kb);
    }

    double elapsedLocal = MPI_Wtime() - t0;
    double elapsed = elapsedLocal;
    MPI_Reduce(&elapsedLocal, &elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    // ---- Gather full C on rank 0 only when needed for -r / -v -------------
    std::vector<double> Cfull;
    if ((printResults || validate) && isRoot) Cfull.assign(N * N, 0.0);
    if (printResults || validate) {
        if (isRoot) {
            // Own block.
            for (size_t i = 0; i < rows; ++i)
                std::memcpy(&Cfull[(rowStart + i) * N + colStart],
                            &Cblock[i * cols], cols * sizeof(double));
        } else {
            MPI_Send(Cblock.data(), static_cast<int>(rows * cols), MPI_DOUBLE, 0, 77, MPI_COMM_WORLD);
        }
        if (isRoot) {
            for (int src = 1; src < P; ++src) {
                const int sgr = src / pc, sgc = src % pc;
                size_t sr0, srows, sc0, scols;
                partition(N, static_cast<size_t>(pr), static_cast<size_t>(sgr), sr0, srows);
                partition(N, static_cast<size_t>(pc), static_cast<size_t>(sgc), sc0, scols);
                std::vector<double> tmp(std::max<size_t>(srows * scols, 1));
                MPI_Recv(tmp.data(), static_cast<int>(srows * scols), MPI_DOUBLE, src, 77,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                for (size_t i = 0; i < srows; ++i)
                    std::memcpy(&Cfull[(sr0 + i) * N + sc0],
                                &tmp[i * scols], scols * sizeof(double));
            }
        }
    }

    if (isRoot) {
        printf("Matrix Multiplication Benchmark\n");
        printf("Matrix size: %zu x %zu\n", N, N);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        const double ms = elapsed * 1000.0;
        printf("Computation time: %.3f ms\n", ms);
        const double gflops = (elapsed > 0.0) ? (2.0 * N * N * N) / elapsed / 1e9 : 0.0;
        printf("Performance: %.3f GFLOPS\n", gflops);
        if (printResults) print_results(Cfull, "MatrixC");
    }

    int exitCode = 0;
    if (validate) {
        bool valid = false;
        if (isRoot) {
            printf("Validating result...\n");
            valid = validateResult(Cfull, N);
            printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
        }
        // Broadcast verdict so every rank exits with the same code.
        MPI_Bcast(&valid, 1, MPI_C_BOOL, 0, MPI_COMM_WORLD);
        exitCode = valid ? 0 : 1;
    }

    MPI_Comm_free(&rowComm);
    MPI_Comm_free(&colComm);
    MPI_Finalize();
    return exitCode;
}
