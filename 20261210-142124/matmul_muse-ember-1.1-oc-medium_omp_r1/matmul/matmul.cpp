#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <omp.h>

#if defined(__linux__)
#include <sched.h>
#endif

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define MATMUL_HAVE_AVX2_FMA 1
#endif

#include "../common/results_output.hpp"

// Generate pseudo-random values for matrix initialization
constexpr double getPseudoRndValue(const size_t N, const size_t i, const size_t j) noexcept {
    return (((i + 1) * (i + j + 1) * 1299709) % (N * N)) / static_cast<double>(N * N);
}

// 64-byte aligned, uninitialized allocation. Avoiding std::vector's serial
// zero-fill gives a parallel first-touch (see initMatrix) for NUMA locality:
// pages end up on the node of the thread that will compute on them.
static double* allocDoubles(const size_t count) {
    const size_t n = count == 0 ? 1 : count;
    void* p = nullptr;
    if (posix_memalign(&p, 64, n * sizeof(double)) != 0 || p == nullptr) {
        printf("Failed to allocate memory\n");
        std::exit(1);
    }
    return static_cast<double*>(p);
}



// Number of threads to actually use: omp_get_max_threads() capped at the
// number of physical cores. On SMT machines the extra hyperthreads share
// FMA execution units and measurably slow this kernel down, so the OpenMP
// team is sized to physical cores (detected via topology sysfs, with the
// allowed-CPU count from sched_getaffinity). Falls back to the runtime
// default wherever detection is unavailable.
static int effectiveThreads() {
    static int cached = []() {
        int t = omp_get_max_threads();
        if (t <= 0) return 1;
#if defined(__linux__)
        FILE* f = std::fopen("/sys/devices/system/cpu/cpu0/topology/thread_siblings_list", "r");
        if (f != nullptr) {
            char buf[256];
            const size_t len = std::fread(buf, 1, sizeof(buf) - 1, f);
            std::fclose(f);
            buf[len] = '\0';
            // Count entries in a list like "0,128" or "0-1,4-5".
            int siblings = 0;
            const char* p = buf;
            while (*p != '\0') {
                char* end = nullptr;
                const long lo = std::strtol(p, &end, 10);
                if (end == p) break;
                long hi = lo;
                if (*end == '-') {
                    hi = std::strtol(end + 1, &end, 10);
                }
                siblings += static_cast<int>(hi - lo + 1);
                p = end;
                if (*p == ',') ++p;
            }
            cpu_set_t allowed;
            if (siblings > 1 && sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
                const int logical = CPU_COUNT(&allowed);
                if (logical > 0 && logical % siblings == 0) {
                    const int physical = logical / siblings;
                    if (physical > 0 && physical < t) t = physical;
                }
            }
        }
#endif
        return t;
    }();
    return cached;
}

// Pin each OpenMP thread to a distinct allowed CPU (in increasing CPU order,
// which on SMT topologies spreads threads across physical cores first).
// Thread affinity persists across parallel regions, so one warm-up region
// before the timed region makes placement NUMA/core stable for the whole
// run. Skipped if the user explicitly configured OMP_PROC_BIND.
static void pinThreads() {
#if defined(__linux__)
    const char* bind = std::getenv("OMP_PROC_BIND");
    if (bind != nullptr && std::strcmp(bind, "false") != 0 && std::strcmp(bind, "off") != 0) {
        return;  // user/runtime placement already requested
    }
#pragma omp parallel num_threads(effectiveThreads())
    {
        cpu_set_t allowed;
        if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
            const int count = CPU_COUNT(&allowed);
            if (count > 0 && count <= 1024) {
                int cpus[1024];
                int m = 0;
                for (int c = 0; c < CPU_SETSIZE && m < count; ++c) {
                    if (CPU_ISSET(c, &allowed)) cpus[m++] = c;
                }
                if (m > 0) {
                    cpu_set_t mine;
                    CPU_ZERO(&mine);
                    CPU_SET(cpus[omp_get_thread_num() % m], &mine);
                    sched_setaffinity(0, sizeof(mine), &mine);
                }
            }
        }
    }
#endif
}

void initMatrix(double* mat, const size_t N) {
#pragma omp parallel for schedule(static) num_threads(effectiveThreads())
    for (size_t i = 0; i < N; ++i) {
        double* row = mat + i * N;
        for (size_t j = 0; j < N; ++j) {
            row[j] = getPseudoRndValue(N, i, j);
        }
    }
}

void zeroMatrix(double* mat, const size_t N) {
#pragma omp parallel for schedule(static) num_threads(effectiveThreads())
    for (size_t i = 0; i < N; ++i) {
        double* row = mat + i * N;
        for (size_t j = 0; j < N; ++j) {
            row[j] = 0.0;
        }
    }
}

// Cache-blocked ikj update of C[i0:i1, j0:j1] (C must be zero-initialized).
// For each C element the k additions still occur in increasing k order,
// exactly as in the original ijk code. Used for edge tiles, small matrices,
// and as the portable fallback when AVX2/FMA is unavailable.
static void blockedRegion(const double* __restrict__ A, const double* __restrict__ B,
                          double* __restrict__ C, const size_t N,
                          const size_t iBegin, const size_t iEnd,
                          const size_t jBegin, const size_t jEnd) {
    constexpr size_t KB = 64;
    constexpr size_t JB = 256;
    for (size_t kb = 0; kb < N; kb += KB) {
        const size_t kEnd = kb + KB < N ? kb + KB : N;
        for (size_t jb = jBegin; jb < jEnd; jb += JB) {
            const size_t jbEnd = jb + JB < jEnd ? jb + JB : jEnd;
            for (size_t i = iBegin; i < iEnd; ++i) {
                double* __restrict__ Crow = C + i * N;
                const double* __restrict__ Arow = A + i * N;
                for (size_t k = kb; k < kEnd; ++k) {
                    const double aik = Arow[k];
                    const double* __restrict__ Brow = B + k * N;
#pragma omp simd
                    for (size_t j = jb; j < jbEnd; ++j) {
                        Crow[j] += aik * Brow[j];
                    }
                }
            }
        }
    }
}

// Contiguous row-block decomposition shared by all kernels. With
// schedule(static) a thread's rows are contiguous, matching the parallel
// first-touch placement from initMatrix/zeroMatrix (NUMA locality).
static size_t rowBlockFor(const size_t N) {
    const int numThreads = effectiveThreads();
    size_t targetTasks = static_cast<size_t>(numThreads > 0 ? numThreads : 1) * 4;
    if (targetTasks > N) targetTasks = N;
    if (targetTasks == 0) targetTasks = 1;
    return (N + targetTasks - 1) / targetTasks;
}

static void matrixMultiplyGeneric(const double* __restrict__ A, const double* __restrict__ B,
                                  double* __restrict__ C, const size_t N) {
    const size_t rowBlock = rowBlockFor(N);
    const size_t numRowBlocks = (N + rowBlock - 1) / rowBlock;
#pragma omp parallel for schedule(static) num_threads(effectiveThreads())
    for (size_t ib = 0; ib < numRowBlocks; ++ib) {
        const size_t iBegin = ib * rowBlock;
        const size_t iEnd = iBegin + rowBlock < N ? iBegin + rowBlock : N;
        blockedRegion(A, B, C, N, iBegin, iEnd, 0, N);
    }
}

#ifdef MATMUL_HAVE_AVX2_FMA
// Register-blocked micro-kernel: MR rows x (NVEC*4) columns held in AVX2
// registers (NVEC=4 => 16 columns, 4 accumulators per row; the main kernel
// uses MR=2, i.e. 8 accumulators, leaving registers spare for operands).
// Bpanel points to a packed panel: kCount rows of NVEC*4 contiguous doubles
// for this (column-tile, k-block). Accumulates C[i:i+MR, jb:jb+NVEC*4] in
// place (loaded once per k-block, stored once), k in increasing order.
template <int MR, int NVEC>
static inline void microKernel(const double* __restrict__ A, double* __restrict__ C,
                               const size_t N, const size_t i, const size_t jb,
                               const size_t kb, const size_t kCount,
                               const double* __restrict__ Bpanel) {
    constexpr int NR = NVEC * 4;
    __m256d acc[MR][NVEC];
#pragma GCC unroll 4
    for (int r = 0; r < MR; ++r) {
#pragma GCC unroll 4
        for (int v = 0; v < NVEC; ++v) {
            acc[r][v] = _mm256_loadu_pd(C + (i + r) * N + jb + v * 4);
        }
    }
    for (size_t kk = 0; kk < kCount; ++kk) {
        const double* Brow = Bpanel + kk * NR;
        __m256d b[NVEC];
#pragma GCC unroll 4
        for (int v = 0; v < NVEC; ++v) {
            b[v] = _mm256_load_pd(Brow + v * 4);  // packed => 32B aligned
        }
#pragma GCC unroll 4
        for (int r = 0; r < MR; ++r) {
            const __m256d a = _mm256_set1_pd(A[(i + r) * N + kb + kk]);
#pragma GCC unroll 4
            for (int v = 0; v < NVEC; ++v) {
                acc[r][v] = _mm256_fmadd_pd(a, b[v], acc[r][v]);
            }
        }
    }
#pragma GCC unroll 4
    for (int r = 0; r < MR; ++r) {
#pragma GCC unroll 4
        for (int v = 0; v < NVEC; ++v) {
            _mm256_storeu_pd(C + (i + r) * N + jb + v * 4, acc[r][v]);
        }
    }
}
#endif

void matrixMultiply(const double* __restrict__ A, const double* __restrict__ B,
                    double* __restrict__ C, const size_t N) {
    if (N == 0) return;
#ifdef MATMUL_HAVE_AVX2_FMA
    constexpr size_t TILE_NR = 16;  // columns per micro-kernel tile (4x AVX2 registers)
    constexpr size_t TILE_KB = 128;  // k panel depth (packed panel = 16 KiB, L1/L2-resident)
    const size_t numJb = N / TILE_NR;              // full 16-wide column tiles
    if (numJb > 0) {
        const size_t jMainEnd = numJb * TILE_NR;
        const size_t numKb = (N + TILE_KB - 1) / TILE_KB;

        // Pack B once into sequential panels [jb][kb][k][16] so every
        // micro-kernel streams contiguous, prefetcher-friendly data
        // instead of gathering strided 128B slices from the whole matrix.
        double* Bp = allocDoubles(numJb * numKb * TILE_KB * TILE_NR);
#pragma omp parallel for schedule(static) num_threads(effectiveThreads())
        for (size_t p = 0; p < numJb * numKb; ++p) {
            const size_t jbIdx = p / numKb;
            const size_t kbIdx = p % numKb;
            const size_t jb = jbIdx * TILE_NR;
            const size_t kb = kbIdx * TILE_KB;
            const size_t kEnd = kb + TILE_KB < N ? kb + TILE_KB : N;
            double* dst = Bp + p * TILE_KB * TILE_NR;
            for (size_t k = kb; k < kEnd; ++k) {
                std::memcpy(dst + (k - kb) * TILE_NR, B + k * N + jb, TILE_NR * sizeof(double));
            }
        }

        // 2-D tile decomposition: tasks are RI x RJ tiles of C. RI/RJ are
        // shrunk as needed so there are at least ~2 tasks per thread even
        // for small N with many threads, keeping every thread busy. Inside
        // a task, a packed B panel (KB x 16) is reused across all RI rows
        // while resident in L1.
        const int numThreads = effectiveThreads();
        size_t ti = 32;  // rows per task (multiple of 4)
        size_t tj = 32;  // cols per task (multiple of TILE_NR)
        auto taskCount = [&]() {
            return ((N + ti - 1) / ti) * ((N + tj - 1) / tj);
        };
        while (taskCount() < static_cast<size_t>(numThreads) * 2) {
            if (tj > TILE_NR) {
                tj /= 2;
            } else if (ti > 4) {
                ti /= 2;
            } else {
                break;
            }
        }
        const size_t numITiles = (N + ti - 1) / ti;
        const size_t numJTiles = (N + tj - 1) / tj;

#pragma omp parallel for collapse(2) schedule(static) num_threads(effectiveThreads())
        for (size_t iTile = 0; iTile < numITiles; ++iTile) {
            for (size_t jTile = 0; jTile < numJTiles; ++jTile) {
                const size_t iBegin = iTile * ti;
                const size_t iEnd = iBegin + ti < N ? iBegin + ti : N;
                const size_t jBegin = jTile * tj;
                const size_t jEnd = jBegin + tj < N ? jBegin + tj : N;
                const size_t jMain = jEnd < jMainEnd ? jEnd : jMainEnd;

                for (size_t kbIdx = 0; kbIdx < numKb; ++kbIdx) {
                    const size_t kb = kbIdx * TILE_KB;
                    const size_t kCount = kb + TILE_KB < N ? TILE_KB : N - kb;
                    for (size_t jb = jBegin; jb < jMain; jb += TILE_NR) {
                        const size_t jbIdx = jb / TILE_NR;
                        const double* Bpanel =
                            Bp + (jbIdx * numKb + kbIdx) * TILE_KB * TILE_NR;
                        size_t i = iBegin;
                        while (iEnd - i >= 2) {
                            microKernel<2, 4>(A, C, N, i, jb, kb, kCount, Bpanel);
                            i += 2;
                        }
                        if (iEnd - i == 1) {
                            microKernel<1, 4>(A, C, N, i, jb, kb, kCount, Bpanel);
                        }
                    }
                }
                // Right-edge columns not covered by a full tile.
                if (jMainEnd < jEnd) {
                    const size_t eBegin = jBegin > jMainEnd ? jBegin : jMainEnd;
                    blockedRegion(A, B, C, N, iBegin, iEnd, eBegin, jEnd);
                }
            }
        }
        std::free(Bp);
        return;
    }
#endif
    matrixMultiplyGeneric(A, B, C, N);
}

// Simple validation: compute a single element and compare
bool validateResult(const double* A, const double* B,
                   const double* C, const size_t N) {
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
    
    // Allocate matrices (uninitialized; first-touch happens in parallel below)
    double* A = allocDoubles(N * N);
    double* B = allocDoubles(N * N);
    double* C = allocDoubles(N * N);

    // Initialize matrices in parallel: the first-touch places pages on the
    // NUMA node of the writing thread (the same pinned threads then do the
    // compute), and it warms the OpenMP thread pool before the timed region.
    pinThreads();
    printf("Initializing matrices...\n");
    initMatrix(A, N);
    initMatrix(B, N);
    zeroMatrix(C, N);
    
    // Perform matrix multiplication. An untimed warm-up run (followed by
    // re-zeroing C) ramps CPU frequency, faults in the packed-panel pages,
    // and leaves the thread pool hot, so the timed run measures steady-state
    // throughput rather than cold-start effects.
    printf("Computing matrix multiplication...\n");
    if (N >= 256) {
        matrixMultiply(A, B, C, N);
        zeroMatrix(C, N);
    }
    auto start = std::chrono::high_resolution_clock::now();
    
    matrixMultiply(A, B, C, N);
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    const double seconds = std::chrono::duration<double>(end - start).count();

    printf("Computation time: %ld ms\n", duration.count());

    // Calculate GFLOPS
    double gflops = seconds > 0.0 ? (2.0 * N * N * N) / seconds / 1e9 : 0.0;
    printf("Performance: %.3f GFLOPS\n", gflops);
    
    // Print results for external validation
    if (printResults) {
        std::vector<double> Cv(C, C + N * N);
        print_results(Cv, "MatrixC");
    }
    
    // Validation
    if (validate) {
        printf("Validating result...\n");
        bool valid = validateResult(A, B, C, N);
        
        std::free(A);
        std::free(B);
        std::free(C);
        if (valid) {
            printf("Validation: PASSED\n");
            return 0;
        } else {
            printf("Validation: FAILED\n");
            return 1;
        }
    }

    std::free(A);
    std::free(B);
    std::free(C);
    return 0;
}
