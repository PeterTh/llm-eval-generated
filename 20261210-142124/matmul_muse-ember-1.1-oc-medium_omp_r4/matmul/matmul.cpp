#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <omp.h>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define MATMUL_HAVE_AVX2_FMA 1
#else
#define MATMUL_HAVE_AVX2_FMA 0
#endif

#include "../common/results_output.hpp"

// Generate pseudo-random values for matrix initialization
constexpr double getPseudoRndValue(const size_t N, const size_t i, const size_t j) noexcept {
    return (((i + 1) * (i + j + 1) * 1299709) % (N * N)) / static_cast<double>(N * N);
}

void initMatrix(std::vector<double>& mat, const size_t N) {
    const double denom = static_cast<double>(N * N);
    double* __restrict__ m = mat.data();
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            // Identical arithmetic to getPseudoRndValue().
            m[i * N + j] =
                static_cast<double>(((i + 1) * (i + j + 1) * 1299709) % (N * N)) / denom;
        }
    }
}

namespace {

// ---------------------------------------------------------------------------
// Blocked, packed-B GEMM.
//
// Parallelisation: the C tile space (row tiles x column panels) is spread
// over all OpenMP threads with a collapsed static schedule.  Every task owns
// a disjoint tile of C and accumulates over the full K dimension in order,
// so there are no atomics, reductions or locks in the hot loop and threads
// never write to the same cache lines (tiles are many rows/columns wide).
//
// Cache blocking: Kc (k-block) x Nc (column panel).  B is packed once, in
// parallel, panel by panel into contiguous [panel][k][j_local] form (zero
// padded to a full panel).  A packed B micro-panel therefore streams
// contiguously through L1/L2 and is re-used across every row tile, instead
// of the strided column accesses of the naive i-j-k loop.
//
// Microkernel: MR x NR register-blocked tile.  Accumulators live in AVX2
// registers across the whole k-block; A elements are broadcast, B vectors
// are loaded once per k and re-used for all MR rows (FMA).  Remainder rows
// use an MR=1 kernel and remainder columns a short generic loop, so any N
// is handled exactly.
// ---------------------------------------------------------------------------

constexpr size_t kKC = 256;  // k-blocking factor
constexpr size_t kNC = 128;  // column-panel width (multiple of NR below)
constexpr size_t kMR = 6;    // microkernel rows (12 accumulators: no register spills)
constexpr size_t kNR = 8;    // microkernel columns (2x __m256d)

#if MATMUL_HAVE_AVX2_FMA
// One MR x NR microtile for k in [k0, k1).  When initZero is set the
// accumulators start at zero (first k-block), otherwise they are loaded
// from C (subsequent k-blocks), preserving ascending-k accumulation order.
template <size_t MR, size_t NR>
inline void microKernel(const double* __restrict__ A, const double* __restrict__ Bp,
                        double* __restrict__ C, const size_t N, const size_t NCpad,
                        const size_t jcIdx, const size_t i0, const size_t jLocal0,
                        const size_t k0, const size_t k1, const bool initZero) {
    constexpr size_t NV = NR / 4;
    __m256d acc[MR][NV];
    const size_t j0 = jcIdx * kNC + jLocal0;
    for (size_t r = 0; r < MR; ++r) {
        double* __restrict__ crow = C + (i0 + r) * N + j0;
        for (size_t v = 0; v < NV; ++v) {
            acc[r][v] = initZero ? _mm256_setzero_pd() : _mm256_loadu_pd(crow + v * 4);
        }
    }

    const double* __restrict__ bpanel = Bp + jcIdx * N * NCpad + jLocal0;
    for (size_t k = k0; k < k1; ++k) {
        const double* __restrict__ brow = bpanel + k * NCpad;
        __m256d bvec[NV];
        for (size_t v = 0; v < NV; ++v) bvec[v] = _mm256_loadu_pd(brow + v * 4);
        for (size_t r = 0; r < MR; ++r) {
            const __m256d avec = _mm256_set1_pd(A[(i0 + r) * N + k]);
            for (size_t v = 0; v < NV; ++v) {
                acc[r][v] = _mm256_fmadd_pd(avec, bvec[v], acc[r][v]);
            }
        }
    }

    for (size_t r = 0; r < MR; ++r) {
        double* __restrict__ crow = C + (i0 + r) * N + j0;
        for (size_t v = 0; v < NV; ++v) _mm256_storeu_pd(crow + v * 4, acc[r][v]);
    }
}

// MR=1 kernel used for the (< MR) remainder rows of a tile.
template <size_t NR>
inline void microKernel1Row(const double* __restrict__ A, const double* __restrict__ Bp,
                            double* __restrict__ C, const size_t N, const size_t NCpad,
                            const size_t jcIdx, const size_t i0, const size_t jLocal0,
                            const size_t k0, const size_t k1, const bool initZero) {
    constexpr size_t NV = NR / 4;
    __m256d acc[NV];
    double* __restrict__ crow = C + i0 * N + jcIdx * kNC + jLocal0;
    for (size_t v = 0; v < NV; ++v) {
        acc[v] = initZero ? _mm256_setzero_pd() : _mm256_loadu_pd(crow + v * 4);
    }
    const double* __restrict__ brow0 = Bp + (jcIdx * N + k0) * NCpad + jLocal0;
    const double* __restrict__ arow = A + i0 * N;
    for (size_t k = k0; k < k1; ++k) {
        const __m256d avec = _mm256_set1_pd(arow[k]);
        const double* __restrict__ brow = brow0 + (k - k0) * NCpad;
        for (size_t v = 0; v < NV; ++v) {
            acc[v] = _mm256_fmadd_pd(avec, _mm256_loadu_pd(brow + v * 4), acc[v]);
        }
    }
    for (size_t v = 0; v < NV; ++v) _mm256_storeu_pd(crow + v * 4, acc[v]);
}
#endif  // MATMUL_HAVE_AVX2_FMA

// Generic ikj update of a C tile segment [i0,i1) x [jTail0,j1) (global j),
// reading packed B.  Used for remainder columns (< one NR) on AVX2 targets
// and for the whole computation on non-AVX2 targets.  The inner j loop is
// independent across j and auto-vectorises.
inline void genericTileUpdate(const double* __restrict__ A, const double* __restrict__ Bp,
                              double* __restrict__ C, const size_t N, const size_t NCpad,
                              const size_t jcIdx, const size_t i0, const size_t i1,
                              const size_t jLocal0, const size_t jLocal1,
                              const size_t k0, const size_t k1, const bool initZero) {
    const size_t j0 = jcIdx * kNC + jLocal0;
    const size_t width = jLocal1 - jLocal0;
    for (size_t i = i0; i < i1; ++i) {
        double* __restrict__ crow = C + i * N + j0;
        if (initZero) {
            for (size_t j = 0; j < width; ++j) crow[j] = 0.0;
        }
        const double* __restrict__ arow = A + i * N;
        for (size_t k = k0; k < k1; ++k) {
            const double a = arow[k];
            const double* __restrict__ brow =
                Bp + (jcIdx * N + k) * NCpad + jLocal0;
#pragma omp simd
            for (size_t j = 0; j < width; ++j) {
                crow[j] += a * brow[j];
            }
        }
    }
}

}  // namespace

void matrixMultiply(const std::vector<double>& A, const std::vector<double>& B,
                    std::vector<double>& C, const size_t N) {
    if (N == 0) return;

    const double* __restrict__ Ap = A.data();
    const double* __restrict__ Bp0 = B.data();
    double* __restrict__ Cp = C.data();

    const size_t numJC = (N + kNC - 1) / kNC;
    // Padded panel stride (kNC + 16 doubles): a power-of-two stride would
    // map every packed-B row to the same cache sets; the padding rotates
    // successive rows through different sets.
    const size_t NCpad = kNC + 16;

    // --- Pack B panel-by-panel: Bp[jc][k][j_local], zero-padded. ----------
    std::vector<double> Bp(numJC * N * NCpad);
    double* __restrict__ Bpp = Bp.data();
#pragma omp parallel for collapse(2) schedule(static)
    for (size_t jc = 0; jc < numJC; ++jc) {
        for (size_t k = 0; k < N; ++k) {
            const size_t j0 = jc * kNC;
            const size_t width = (j0 + kNC <= N) ? kNC : (N - j0);
            double* __restrict__ dst = Bpp + (jc * N + k) * NCpad;
            std::memcpy(dst, Bp0 + k * N + j0, width * sizeof(double));
            if (width < NCpad) {
                std::memset(dst + width, 0, (NCpad - width) * sizeof(double));
            }
        }
    }

    // --- Row-tile height: enough tiles to keep every thread busy -----
    // (at least ~4 tasks/thread), rounded up to a multiple of kMR and
    // capped so tiles stay cache-resident and load-balanced.
    const int numThreads = omp_get_max_threads();
    const size_t numJTiles = numJC;
    size_t desiredITiles = 1;
    if (numThreads > 0 && numJTiles > 0) {
        const size_t want = static_cast<size_t>(numThreads) * 4;
        desiredITiles = (want + numJTiles - 1) / numJTiles;
        if (desiredITiles == 0) desiredITiles = 1;
    }
    size_t tileRows = (N + desiredITiles - 1) / desiredITiles;
    if (tileRows < kMR) tileRows = kMR;
    if (tileRows > 128) tileRows = 128;
    tileRows = ((tileRows + kMR - 1) / kMR) * kMR;
    const size_t numITiles = (N + tileRows - 1) / tileRows;

    // --- Blocked multiply: disjoint C tiles, no synchronisation. -----
#pragma omp parallel for collapse(2) schedule(static)
    for (size_t jc = 0; jc < numJC; ++jc) {
        for (size_t it = 0; it < numITiles; ++it) {
            const size_t i0 = it * tileRows;
            const size_t i1 = (i0 + tileRows <= N) ? (i0 + tileRows) : N;
            const size_t jPanel0 = jc * kNC;
            const size_t jPanel1 = (jPanel0 + kNC <= N) ? (jPanel0 + kNC) : N;
            const size_t panelWidth = jPanel1 - jPanel0;
#if MATMUL_HAVE_AVX2_FMA
            const size_t fullWidth = (panelWidth / kNR) * kNR;   // < kNR tail left
            const size_t fullRows = ((i1 - i0) / kMR) * kMR;    // < kMR rows left
#else
            const size_t fullWidth = 0;
            const size_t fullRows = 0;
            (void)panelWidth;
#endif

            for (size_t k0 = 0; k0 < N; k0 += kKC) {
                const size_t k1 = (k0 + kKC <= N) ? (k0 + kKC) : N;
                const bool initZero = (k0 == 0);
#if MATMUL_HAVE_AVX2_FMA
                // jj outer / ii inner: each packed B micro-panel
                // (KC x NR) is re-used by every row microtile while hot.
                for (size_t jl = 0; jl < fullWidth; jl += kNR) {
                    for (size_t ii = i0; ii < i0 + fullRows; ii += kMR) {
                        microKernel<kMR, kNR>(Ap, Bpp, Cp, N, NCpad, jc, ii, jl, k0, k1,
                                              initZero);
                    }
                    for (size_t ii = i0 + fullRows; ii < i1; ++ii) {
                        microKernel1Row<kNR>(Ap, Bpp, Cp, N, NCpad, jc, ii, jl, k0, k1,
                                             initZero);
                    }
                }
                if (fullWidth < panelWidth) {
                    genericTileUpdate(Ap, Bpp, Cp, N, NCpad, jc, i0, i1, fullWidth,
                                      panelWidth, k0, k1, initZero);
                }
#else
                genericTileUpdate(Ap, Bpp, Cp, N, NCpad, jc, i0, i1, 0, panelWidth, k0, k1,
                                  initZero);
#endif
            }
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
    const double seconds =
        std::chrono::duration_cast<std::chrono::duration<double>>(end - start).count();

    printf("Computation time: %ld ms\n", duration.count());

    // Calculate GFLOPS (from the precise elapsed time, so sub-ms runs on
    // many threads still report a finite, correct rate)
    double gflops = (seconds > 0.0) ? (2.0 * N * N * N) / seconds / 1e9 : 0.0;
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
