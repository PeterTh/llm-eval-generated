#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>
#include <set>
#if defined(__linux__)
#include <sched.h>
#include <fstream>
#endif

#include <omp.h>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define MATMUL_HAS_AVX2_FMA 1
#else
#define MATMUL_HAS_AVX2_FMA 0
#endif

#include "../common/results_output.hpp"

// Generate pseudo-random values for matrix initialization
constexpr double getPseudoRndValue(const size_t N, const size_t i, const size_t j) noexcept {
    return (((i + 1) * (i + j + 1) * 1299709) % (N * N)) / static_cast<double>(N * N);
}

// Cache-block sizes (doubles). Per task, a kMcMax x kKc panel of A and a
// kKc x kGroupCols panel of B are packed into contiguous per-thread buffers
// sized to stay resident in L2, while kMr x kNr micro-tiles stay in
// registers / L1.
namespace {

constexpr size_t kMcMax = 64;
constexpr size_t kNc = 128;
constexpr size_t kKc = 128;
// Micro-tile: kMr rows x kNr columns (kNr/4 AVX2 registers per row).
constexpr size_t kMr = 4;
constexpr size_t kNr = 8;
// Columns per compute task (a few micro-tiles, sharing one packed A panel).
constexpr size_t kGroupCols = 32;

inline size_t ceilDiv(size_t a, size_t b) noexcept { return (a + b - 1) / b; }

using AlignedBuffer = std::unique_ptr<double, decltype(&std::free)>;

AlignedBuffer allocateAlignedDoubles(const size_t count) {
    const size_t bytes = count * sizeof(double);
    const size_t rounded = ((bytes + 63) / 64) * 64;
    const size_t allocSize = rounded == 0 ? 64 : rounded;
    void* p = std::aligned_alloc(64, allocSize);
    if (p == nullptr) p = std::malloc(allocSize);
    return AlignedBuffer(static_cast<double*>(p), &std::free);
}

// Row-parallel initialization: also performs NUMA first-touch, with a static
// row partition matching the static row-block partition used for compute.
void initMatrix(double* __restrict__ mat, const size_t N) {
    if (N == 0) return;
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < N; ++i) {
        double* __restrict__ row = mat + i * N;
        for (size_t j = 0; j < N; ++j) {
            row[j] = getPseudoRndValue(N, i, j);
        }
    }
}

// Compute one rectangular tile directly (k in increasing order per element).
// Used only for edge strips (at most 3 rows or 7 columns outside the AVX2
// micro-tile region).
inline void computeTileDirect(const double* __restrict__ A,
                              const double* __restrict__ B,
                              double* __restrict__ C, const size_t N,
                              const size_t i0, const size_t i1,
                              const size_t j0, const size_t j1) {
    for (size_t i = i0; i < i1; ++i) {
        const double* __restrict__ Arow = A + i * N;
        double* __restrict__ Crow = C + i * N;
        for (size_t j = j0; j < j1; ++j) {
            double sum = 0.0;
#if MATMUL_HAS_AVX2_FMA
            // Explicit scalar FMA with k in increasing order, matching the
            // arithmetic of the micro-kernel exactly.
            __m128d acc = _mm_setzero_pd();
            for (size_t k = 0; k < N; ++k) {
                acc = _mm_fmadd_sd(_mm_set_sd(Arow[k]),
                                   _mm_set_sd(B[k * N + j]), acc);
            }
            sum = _mm_cvtsd_f64(acc);
#else
            for (size_t k = 0; k < N; ++k) {
                sum += Arow[k] * B[k * N + j];
            }
#endif
            Crow[j] = sum;
        }
    }
}

#if MATMUL_HAS_AVX2_FMA
// Register-blocked micro-kernel on packed panels: a kMr x kNr tile
// accumulated in AVX2 registers over one k-chunk. Ap holds, for successive
// k, the kMr A scalars of this row group contiguously; Bp holds, for
// successive k, the kNr B values of this column group at a fixed stride --
// both are sequential streams. FirstChunk stores zero-initialized
// accumulators; later chunks load the current C tile, accumulate, and store
// it back. k stays in increasing order for every output element.
template <bool FirstChunk>
inline void microKernelPacked(const double* __restrict__ Ap,
                              const double* __restrict__ Bp,
                              double* __restrict__ C, const size_t N,
                              const size_t i0, const size_t j0,
                              const size_t kc, const size_t bStride) {
    constexpr size_t kRv = kNr / 4;
    __m256d acc[kMr][kRv];
    for (size_t r = 0; r < kMr; ++r) {
        double* __restrict__ crow = C + (i0 + r) * N + j0;
        for (size_t v = 0; v < kRv; ++v) {
            acc[r][v] = FirstChunk ? _mm256_setzero_pd()
                                   : _mm256_loadu_pd(crow + v * 4);
        }
    }
    for (size_t kk = 0; kk < kc; ++kk) {
        __m256d b[kRv];
        for (size_t v = 0; v < kRv; ++v) b[v] = _mm256_loadu_pd(Bp + v * 4);
        Bp += bStride;
        const double* __restrict__ ap = Ap + kk * kMr;
        for (size_t r = 0; r < kMr; ++r) {
            const __m256d a = _mm256_set1_pd(ap[r]);
            for (size_t v = 0; v < kRv; ++v) {
                acc[r][v] = _mm256_fmadd_pd(a, b[v], acc[r][v]);
            }
        }
    }
    for (size_t r = 0; r < kMr; ++r) {
        double* __restrict__ crow = C + (i0 + r) * N + j0;
        for (size_t v = 0; v < kRv; ++v) {
            _mm256_storeu_pd(crow + v * 4, acc[r][v]);
        }
    }
}
#endif  // MATMUL_HAS_AVX2_FMA

// Choose the row-block height: large enough for packed-panel reuse (up to
// kMcMax), small enough to expose at least a few compute tasks per thread.
// Compute tasks are (row block) x (NC column block).
size_t chooseMc(const size_t N, const size_t numThreads) noexcept {
    if (N == 0) return 1;
    const size_t numColGroups = ceilDiv(N, kNc);
    const size_t wantBlocks = numThreads * 4;
    const size_t wantIc = ceilDiv(wantBlocks, numColGroups == 0 ? 1 : numColGroups);
    size_t mc = ceilDiv(N, wantIc == 0 ? 1 : wantIc);
    if (mc > kMcMax) mc = kMcMax;
#if MATMUL_HAS_AVX2_FMA
    mc = ceilDiv(mc, kMr) * kMr;
    if (mc < kMr) mc = kMr;
#endif
    if (mc > N) mc = N;
    return mc;
}

void matrixMultiply(const double* __restrict__ A, const double* __restrict__ B,
                    double* __restrict__ C, const size_t N) {
    if (N == 0) return;
    const int maxThreads = omp_get_max_threads();
    const size_t numThreads =
        maxThreads > 0 ? static_cast<size_t>(maxThreads) : 1;
    const size_t mc = chooseMc(N, numThreads);
    const size_t numIc = ceilDiv(N, mc);

#if MATMUL_HAS_AVX2_FMA
    const size_t iMain = N - (N % kMr);
    const size_t jMain = N - (N % kNr);
    const size_t numJc = ceilDiv(N, kNc);

    // Per-thread packed panels, allocated uniformly before the parallel
    // region: Ap is kMcMax x kKc (kMr-row panels, kMr A scalars per k,
    // contiguous); Bp is kKc x kGroupCols (one 32-column group, k-major).
    std::vector<AlignedBuffer> ApBuffers;
    std::vector<AlignedBuffer> BpBuffers;
    ApBuffers.reserve(numThreads);
    BpBuffers.reserve(numThreads);
    bool panelsOk = true;
    for (size_t t = 0; t < numThreads; ++t) {
        ApBuffers.push_back(allocateAlignedDoubles((kMcMax + kMr) * kKc));
        BpBuffers.push_back(allocateAlignedDoubles(kKc * kGroupCols));
        if (!ApBuffers.back() || !BpBuffers.back()) panelsOk = false;
    }
    if (!panelsOk) {
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < N; ++i) {
            computeTileDirect(A, B, C, N, i, i + 1, 0, N);
        }
        return;
    }

#pragma omp parallel for collapse(2) schedule(static)
    for (size_t ic = 0; ic < numIc; ++ic) {
        for (size_t jc = 0; jc < numJc; ++jc) {
            const size_t tid =
                static_cast<size_t>(omp_get_thread_num());
            double* __restrict__ Ap = ApBuffers[tid].get();
            double* __restrict__ Bp = BpBuffers[tid].get();

            const size_t i0 = ic * mc;
            const size_t i1 = (i0 + mc < N) ? (i0 + mc) : N;
            const size_t j0 = jc * kNc;
            const size_t j1 = (j0 + kNc < N) ? (j0 + kNc) : N;
            const size_t iMainEnd = i1 < iMain ? i1 : iMain;
            const size_t jMainEnd = j1 < jMain ? j1 : jMain;

            if (i0 < iMainEnd && j0 < jMainEnd) {
                const size_t rowsMain = iMainEnd - i0;
                const size_t irPanels = rowsMain / kMr;
                const size_t ncMain = jMainEnd - j0;
                bool firstChunk = true;
                for (size_t pc = 0; pc < N; pc += kKc) {
                    const size_t kc = (pc + kKc < N) ? kKc : (N - pc);

                    // Pack A panel for this row block / k-chunk.
                    for (size_t p = 0; p < irPanels; ++p) {
                        const size_t base = i0 + p * kMr;
                        double* __restrict__ dst = Ap + p * kc * kMr;
                        for (size_t kk = 0; kk < kc; ++kk) {
                            for (size_t r = 0; r < kMr; ++r) {
                                dst[kk * kMr + r] =
                                    A[(base + r) * N + pc + kk];
                            }
                        }
                    }

                    // Pack each 32-column group of B and run its tiles.
                    for (size_t g0 = 0; g0 < ncMain; g0 += kGroupCols) {
                        const size_t gAct =
                            (g0 + kGroupCols < ncMain) ? kGroupCols
                                                       : (ncMain - g0);
                        for (size_t kk = 0; kk < kc; ++kk) {
                            std::memcpy(Bp + kk * gAct,
                                        B + (pc + kk) * N + j0 + g0,
                                        gAct * sizeof(double));
                        }
                        for (size_t jr = 0; jr < gAct; jr += kNr) {
                            const double* __restrict__ BpTile =
                                Bp + jr;
                            for (size_t p = 0; p < irPanels; ++p) {
                                const size_t iAbs = i0 + p * kMr;
                                const double* __restrict__ ApTile =
                                    Ap + p * kc * kMr;
                                if (firstChunk) {
                                    microKernelPacked<true>(
                                        ApTile, BpTile, C, N, iAbs,
                                        j0 + g0 + jr, kc, gAct);
                                } else {
                                    microKernelPacked<false>(
                                        ApTile, BpTile, C, N, iAbs,
                                        j0 + g0 + jr, kc, gAct);
                                }
                            }
                        }
                    }
                    firstChunk = false;
                }
            }
            // Right edge strip (columns beyond the micro-tile region).
            if (jMainEnd < j1) {
                computeTileDirect(A, B, C, N, i0, i1, jMainEnd, j1);
            }
            // Bottom edge strip (rows beyond micro-tile region, main cols).
            if (iMainEnd < i1 && j0 < jMainEnd) {
                computeTileDirect(A, B, C, N, iMainEnd, i1, j0, jMainEnd);
            }
        }
    }
#else
    const size_t numJc = ceilDiv(N, kNc);
#pragma omp parallel for collapse(2) schedule(static)
    for (size_t ic = 0; ic < numIc; ++ic) {
        for (size_t jc = 0; jc < numJc; ++jc) {
            const size_t i0 = ic * mc;
            const size_t i1 = (i0 + mc < N) ? (i0 + mc) : N;
            const size_t j0 = jc * kNc;
            const size_t j1 = (j0 + kNc < N) ? (j0 + kNc) : N;
            for (size_t i = i0; i < i1; ++i) {
                double* __restrict__ Crow = C + i * N + j0;
                for (size_t j = j0; j < j1; ++j) Crow[j - j0] = 0.0;
            }
            for (size_t pc = 0; pc < N; pc += kKc) {
                const size_t k1 = (pc + kKc < N) ? (pc + kKc) : N;
                for (size_t i = i0; i < i1; ++i) {
                    const double* __restrict__ Arow = A + i * N;
                    double* __restrict__ Crow = C + i * N;
                    for (size_t k = pc; k < k1; ++k) {
                        const double aik = Arow[k];
                        const double* __restrict__ Brow = B + k * N;
#pragma omp simd
                        for (size_t j = j0; j < j1; ++j) {
                            Crow[j] += aik * Brow[j];
                        }
                    }
                }
            }
        }
    }
#endif
}

// Simple validation: compute a single element and compare
bool validateResult(const double* __restrict__ A, const double* __restrict__ B,
                    const double* __restrict__ C, const size_t N) {
    if (N == 0) return true;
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


// Number of distinct physical cores in the current affinity set (SMT
// siblings share a core and contend for the same FMA units, which hurts
// this FMA-saturated kernel). Falls back to the logical CPU count.
size_t physicalCoreCount(const size_t logicalCount) noexcept {
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        std::set<long long> cores;
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            if (!CPU_ISSET(cpu, &set)) continue;
            const std::string base =
                "/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
                "/topology/";
            long long pkg = -1, core = -1;
            std::ifstream(base + "physical_package_id") >> pkg;
            std::ifstream(base + "core_id") >> core;
            if (pkg >= 0 && core >= 0) cores.insert((pkg << 32) | (core & 0xffffffffLL));
        }
        if (!cores.empty()) return cores.size();
    }
#endif
    return logicalCount;
}

// Cap the OpenMP team at the physical-core count and at a work-based limit
// (at least ~4096 output elements per thread), so small problems and SMT
// siblings do not drown the computation in thread overhead / contention.
void limitThreadCount(const size_t N) {
    int wanted = omp_get_max_threads();
    if (wanted < 1) wanted = 1;
    const size_t phys = physicalCoreCount(static_cast<size_t>(wanted));
    size_t cap = phys;
    const size_t workCap = (N * N) / 4096;
    if (workCap >= 1 && workCap < cap) cap = workCap;
    if (cap >= 1 && cap < static_cast<size_t>(wanted)) {
        omp_set_num_threads(static_cast<int>(cap));
    }
}

void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -n <num>     Matrix size N (computes NxN * NxN) (default: 512)\n");
    printf("  -v           Enable validation\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

}  // namespace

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

    limitThreadCount(N);

    printf("Matrix Multiplication Benchmark\n");
    printf("Matrix size: %zu x %zu\n", N, N);
    printf("Validation: %s\n", validate ? "enabled" : "disabled");

    // Allocate matrices without touching the pages, so that the parallel
    // initialization / first writes below get NUMA-local first-touch placement.
    AlignedBuffer A = allocateAlignedDoubles(N * N);
    AlignedBuffer B = allocateAlignedDoubles(N * N);
    AlignedBuffer C = allocateAlignedDoubles(N * N);
    if (!A || !B || !C) {
        printf("Allocation failed\n");
        return 1;
    }

    // Initialize matrices
    printf("Initializing matrices...\n");
    initMatrix(A.get(), N);
    initMatrix(B.get(), N);

    // Perform matrix multiplication
    printf("Computing matrix multiplication...\n");
    auto start = std::chrono::high_resolution_clock::now();

    matrixMultiply(A.get(), B.get(), C.get(), N);

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    printf("Computation time: %ld ms\n", duration.count());

    // Calculate GFLOPS
    double gflops = (2.0 * N * N * N) / (duration.count() / 1000.0) / 1e9;
    printf("Performance: %.3f GFLOPS\n", gflops);

    // Print results for external validation
    if (printResults) {
        std::vector<double> Cvec(C.get(), C.get() + N * N);
        print_results(Cvec, "MatrixC");
    }

    // Validation
    if (validate) {
        printf("Validating result...\n");
        bool valid = validateResult(A.get(), B.get(), C.get(), N);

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
