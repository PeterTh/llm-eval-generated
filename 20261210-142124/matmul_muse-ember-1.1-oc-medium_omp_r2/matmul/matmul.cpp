#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <omp.h>

#if defined(__AVX__) && defined(__FMA__)
#include <immintrin.h>
#define MATMUL_HAS_AVX_FMA 1
#else
#define MATMUL_HAS_AVX_FMA 0
#endif

#include "../common/results_output.hpp"

// Generate pseudo-random values for matrix initialization
constexpr double getPseudoRndValue(const size_t N, const size_t i, const size_t j) noexcept {
    return (((i + 1) * (i + j + 1) * 1299709) % (N * N)) / static_cast<double>(N * N);
}

void initMatrix(std::vector<double>& mat, const size_t N) {
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < N; ++i) {
        double* __restrict__ row = mat.data() + i * N;
        for (size_t j = 0; j < N; ++j) {
            row[j] = getPseudoRndValue(N, i, j);
        }
    }
}

namespace {

// Micro-tile dimensions: 4 rows x 8 columns of accumulators.
// On AVX2/FMA this is 4x2 YMM accumulators, 2 YMM B loads and one
// broadcast A load per row per k step: 8 FMAs per k step.
constexpr size_t MR = 4;
constexpr size_t NR = 8;

// One 4x8 micro-tile over a k-slice [k0, k0+ksz).
// FIRST=true (first k-slice) zeroes accumulators, otherwise they are
// loaded from C. k is traversed in increasing order and slices are
// visited in increasing order by the caller, so each C element sees
// exactly the same sequence of operations as the original i-j-k code.
template <bool FIRST>
inline void microTile(const double* __restrict__ A, const size_t N,
                      const double* __restrict__ Bp, const size_t JB,
                      double* __restrict__ C,
                      const size_t i0, const size_t j0, const size_t jloc,
                      const size_t k0, const size_t ksz) {
#if MATMUL_HAS_AVX_FMA
    __m256d acc[MR][NR / 4];
    if constexpr (FIRST) {
        for (size_t r = 0; r < MR; ++r)
            for (size_t c = 0; c < NR / 4; ++c)
                acc[r][c] = _mm256_setzero_pd();
    } else {
        for (size_t r = 0; r < MR; ++r) {
            const double* __restrict__ crow = C + (i0 + r) * N + j0;
            for (size_t c = 0; c < NR / 4; ++c)
                acc[r][c] = _mm256_loadu_pd(crow + c * 4);
        }
    }
    for (size_t kk = 0; kk < ksz; ++kk) {
        const double* __restrict__ brow = Bp + kk * JB + jloc;
        const __m256d b0 = _mm256_loadu_pd(brow);
        const __m256d b1 = _mm256_loadu_pd(brow + 4);
        const size_t k = k0 + kk;
        for (size_t r = 0; r < MR; ++r) {
            const __m256d a = _mm256_set1_pd(A[(i0 + r) * N + k]);
            acc[r][0] = _mm256_fmadd_pd(a, b0, acc[r][0]);
            acc[r][1] = _mm256_fmadd_pd(a, b1, acc[r][1]);
        }
    }
    for (size_t r = 0; r < MR; ++r) {
        double* __restrict__ crow = C + (i0 + r) * N + j0;
        for (size_t c = 0; c < NR / 4; ++c)
            _mm256_storeu_pd(crow + c * 4, acc[r][c]);
    }
#else
    double acc[MR][NR];
    if constexpr (FIRST) {
        for (size_t r = 0; r < MR; ++r)
            for (size_t c = 0; c < NR; ++c)
                acc[r][c] = 0.0;
    } else {
        for (size_t r = 0; r < MR; ++r) {
            const double* __restrict__ crow = C + (i0 + r) * N + j0;
            for (size_t c = 0; c < NR; ++c)
                acc[r][c] = crow[c];
        }
    }
    for (size_t kk = 0; kk < ksz; ++kk) {
        const double* __restrict__ brow = Bp + kk * JB + jloc;
        const size_t k = k0 + kk;
        for (size_t r = 0; r < MR; ++r) {
            const double a = A[(i0 + r) * N + k];
#pragma GCC unroll
            for (size_t c = 0; c < NR; ++c)
                acc[r][c] += a * brow[c];
        }
    }
    for (size_t r = 0; r < MR; ++r) {
        double* __restrict__ crow = C + (i0 + r) * N + j0;
        for (size_t c = 0; c < NR; ++c)
            crow[c] = acc[r][c];
    }
#endif
}

// Scalar k-slice update for one element (tile remainders, rarely taken).
inline void edgeElement(const double* __restrict__ A, const size_t N,
                        const double* __restrict__ Bp, const size_t JB,
                        double* __restrict__ C,
                        const size_t i, const size_t j, const size_t jloc,
                        const size_t k0, const size_t ksz, const bool first) {
    double acc = first ? 0.0 : C[i * N + j];
    const double* __restrict__ arow = A + i * N + k0;
    for (size_t kk = 0; kk < ksz; ++kk)
        acc += arow[kk] * Bp[kk * JB + jloc];
    C[i * N + j] = acc;
}

}  // namespace

void matrixMultiply(const std::vector<double>& A, const std::vector<double>& B,
                    std::vector<double>& C, const size_t N) {
    if (N == 0)
        return;

    const double* __restrict__ Adata = A.data();
    const double* __restrict__ Bdata = B.data();
    double* __restrict__ Cdata = C.data();

    // Cache-block sizes. The packed B panel (KB x JB) and the C tile
    // (IB x JB) are sized to live in L2 while a tile is computed.
    size_t IB = 64;
    size_t JB = 128;
    const size_t KB = 256;

    const int maxThreads = std::max(1, omp_get_max_threads());

    // Only spawn as many threads as the work can feed: aim for at
    // least ~2M multiply-adds per thread so fork/join and packing
    // overheads stay negligible even for small dense sizes, while
    // honouring OMP_NUM_THREADS (omp_get_max_threads) for large ones.
    const double totalFma = static_cast<double>(N) * N * N;
    long long desired = static_cast<long long>(totalFma / 2000000.0);
    if (desired < 1)
        desired = 1;
    if (desired > maxThreads)
        desired = maxThreads;

    const auto tileCount = [&](size_t ib, size_t jb) {
        return ((N + ib - 1) / ib) * ((N + jb - 1) / jb);
    };

    // Shrink tiles for small N so there are enough independent tiles
    // to keep every desired thread busy.
    while (tileCount(IB, JB) < static_cast<size_t>(desired)) {
        if (JB > 16)
            JB /= 2;
        else if (IB > 8)
            IB /= 2;
        else if (JB > 8)
            JB /= 2;
        else
            break;
    }

    const size_t numIb = (N + IB - 1) / IB;
    const size_t numJb = (N + JB - 1) / JB;
    const size_t numKb = (N + KB - 1) / KB;
    const size_t numTiles = numIb * numJb;
    const size_t numPanels = numJb * numKb;

    const int numThreads =
        static_cast<int>(std::min<size_t>(std::min<size_t>(static_cast<size_t>(desired), numTiles),
                                          static_cast<size_t>(maxThreads)));

    // Pack B into contiguous (KB x JB) panels, once, shared read-only
    // by all threads. Panel p = jb*numKb+kb holds rows
    // [kb*KB, kb*KB+KB) x cols [jb*JB, jb*JB+JB) in row-major order,
    // with fixed KB x JB stride (zero padding at the edges).
    std::vector<double> Bp(numPanels * KB * JB);

#pragma omp parallel for schedule(static) num_threads(numThreads)
    for (size_t p = 0; p < numPanels; ++p) {
        const size_t jb = p / numKb;
        const size_t kb = p % numKb;
        const size_t jbSz = std::min(JB, N - jb * JB);
        const size_t kbSz = std::min(KB, N - kb * KB);
        double* __restrict__ panel = Bp.data() + p * KB * JB;
        for (size_t kk = 0; kk < kbSz; ++kk) {
            const double* __restrict__ src = Bdata + (kb * KB + kk) * N + jb * JB;
            std::memcpy(panel + kk * JB, src, jbSz * sizeof(double));
            if (jbSz < JB)
                std::memset(panel + kk * JB + jbSz, 0, (JB - jbSz) * sizeof(double));
        }
        (void)kbSz;
    }

    // Independent IB x JB output tiles, flattened. Each tile owns its
    // C block exclusively (no races, no k-splitting, no reductions);
    // k-slices run in increasing order inside a tile.
#pragma omp parallel for schedule(static) num_threads(numThreads)
    for (size_t t = 0; t < numTiles; ++t) {
        const size_t ib = t / numJb;
        const size_t jb = t % numJb;
        const size_t i0 = ib * IB;
        const size_t j0 = jb * JB;
        const size_t iEnd = std::min(N, i0 + IB);
        const size_t jEnd = std::min(N, j0 + JB);
        const size_t iMain = i0 + ((iEnd - i0) / MR) * MR;
        const size_t jMain = j0 + ((jEnd - j0) / NR) * NR;

        for (size_t kb = 0; kb < numKb; ++kb) {
            const size_t k0 = kb * KB;
            const size_t ksz = std::min(KB, N - k0);
            const double* __restrict__ panel =
                Bp.data() + (jb * numKb + kb) * KB * JB;
            const bool first = (kb == 0);

            for (size_t i = i0; i < iMain; i += MR) {
                for (size_t j = j0; j < jMain; j += NR) {
                    if (first)
                        microTile<true>(Adata, N, panel, JB, Cdata, i, j, j - j0, k0, ksz);
                    else
                        microTile<false>(Adata, N, panel, JB, Cdata, i, j, j - j0, k0, ksz);
                }
            }
            // Right-edge columns of the main row block.
            for (size_t i = i0; i < iMain; ++i)
                for (size_t j = jMain; j < jEnd; ++j)
                    edgeElement(Adata, N, panel, JB, Cdata, i, j, j - j0, k0, ksz, first);
            // Bottom-edge rows (all columns in this tile).
            for (size_t i = iMain; i < iEnd; ++i)
                for (size_t j = j0; j < jEnd; ++j)
                    edgeElement(Adata, N, panel, JB, Cdata, i, j, j - j0, k0, ksz, first);
        }
    }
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
    size_t N = 512;
    bool validate = false;
    bool printResults = false;

    // Parse command line arguments
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            N = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            printResults = true;
        } else if (strcmp(argv[i], "-h") == 0) {
            printUsage(argv[0]);
            return 0;
        } else {
            printf("Unknown option: %s\n", argv[i]);
            printUsage(argv[0]);
            return 1;
        }
    }

    printf("Matrix Multiplication Benchmark\n");
    printf("Matrix size: %zu x %zu\n", N, N);
    printf("Validation: %s\n", validate ? "enabled" : "disabled");

    // Allocate matrices
    std::vector<double> A(N * N);
    std::vector<double> B(N * N);
    std::vector<double> C(N * N);

    // Initialize matrices
    printf("Initializing matrices...\n");
    initMatrix(A, N);
    initMatrix(B, N);

    // Perform matrix multiplication
    printf("Computing matrix multiplication...\n");
    auto start = std::chrono::high_resolution_clock::now();

    matrixMultiply(A, B, C, N);

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    printf("Computation time: %ld ms\n", duration.count());

    // Calculate GFLOPS
    double gflops = (2.0 * N * N * N) / (duration.count() / 1000.0) / 1e9;
    printf("Performance: %.3f GFLOPS\n", gflops);

    // Print results for external validation
    if (printResults) {
        print_results(C, "MatrixC");
    }

    // Validation
    if (validate) {
        printf("Validating result...\n");
        bool valid = validateResult(A, B, C, N);

        if (valid) {
            printf("Validation: PASSED\n");
            return 0;
        } else {
            printf("Validation: FAILED\n");
            return 1;
        }
    }

    return 0;
}
