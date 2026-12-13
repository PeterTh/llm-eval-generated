#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include <omp.h>

#if defined(__AVX__) && defined(__FMA__)
#include <immintrin.h>
#define MATMUL_HAVE_AVX_FMA 1
#endif

#include "../common/results_output.hpp"

// Generate pseudo-random values for matrix initialization
constexpr double getPseudoRndValue(const size_t N, const size_t i, const size_t j) noexcept {
    return (((i + 1) * (i + j + 1) * 1299709) % (N * N)) / static_cast<double>(N * N);
}

void initMatrix(std::vector<double>& mat, const size_t N) {
    double* __restrict__ data = mat.data();
    // Static scheduling: each thread first-touches (and owns) a contiguous
    // range of rows, which keeps pages on the local NUMA node.
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < N; ++i) {
        double* __restrict__ row = data + i * N;
        for (size_t j = 0; j < N; ++j) {
            row[j] = getPseudoRndValue(N, i, j);
        }
    }
}

namespace {

// Accumulate C[i0:i1, j0:j1] += A * B over all k, in increasing-k order
// per output element (kc blocks are visited in order, k increases inside
// a block), so the rounding sequence matches the original ijk code.
// C must already be zero in the touched rectangle.  The inner j loop is
// over contiguous B and C segments, so it vectorises with FMA.
inline void ikjRange(const double* __restrict__ aPtr,
                     const double* __restrict__ bPtr,
                     double* __restrict__ cPtr,
                     const size_t N,
                     const size_t i0, const size_t i1,
                     const size_t j0, const size_t j1) {
    constexpr size_t KB = 64;
    const size_t jLen = j1 - j0;
    for (size_t k0 = 0; k0 < N; k0 += KB) {
        const size_t kEnd = std::min(k0 + KB, N);
        for (size_t i = i0; i < i1; ++i) {
            const double* __restrict__ aRow = aPtr + i * N;
            double* __restrict__ cRow = cPtr + i * N + j0;
            for (size_t k = k0; k < kEnd; ++k) {
                const double aik = aRow[k];
                const double* __restrict__ bRow = bPtr + k * N + j0;
                #pragma omp simd
                for (size_t j = 0; j < jLen; ++j) {
                    cRow[j] += aik * bRow[j];
                }
            }
        }
    }
}

// Generic blocked ikj over the whole matrix: flattened (ic, jc) tiles,
// each written by exactly one thread, no synchronisation needed.
inline void blockedIkj(const double* __restrict__ aPtr,
                       const double* __restrict__ bPtr,
                       double* __restrict__ cPtr,
                       const size_t N) {
    const long maxThreads = std::max(1, omp_get_max_threads());
    size_t IB = 32;
    size_t JB = 64;
    auto blockCount = [&]() -> size_t {
        return ((N + IB - 1) / IB) * ((N + JB - 1) / JB);
    };
    // Shrink tiles when needed so there are several blocks per thread.
    const size_t targetBlocks = static_cast<size_t>(maxThreads) * 4;
    while (blockCount() < targetBlocks) {
        if (JB > 16) {
            JB /= 2;
        } else if (IB > 4) {
            IB /= 2;
        } else if (JB > 4) {
            JB /= 2;
        } else {
            break;
        }
    }
    const size_t numJB = (N + JB - 1) / JB;
    const size_t numBlocks = ((N + IB - 1) / IB) * numJB;

    // One parallel region: zero C (ikj accumulates into it), then compute.
    #pragma omp parallel
    {
        #pragma omp for schedule(static)
        for (size_t idx = 0; idx < N * N; ++idx) {
            cPtr[idx] = 0.0;
        }
        #pragma omp for schedule(static)
        for (size_t blk = 0; blk < numBlocks; ++blk) {
            const size_t i0 = (blk / numJB) * IB;
            const size_t j0 = (blk % numJB) * JB;
            ikjRange(aPtr, bPtr, cPtr, N,
                     i0, std::min(i0 + IB, N),
                     j0, std::min(j0 + JB, N));
        }
    }
}

} // namespace

void matrixMultiply(const std::vector<double>& A, const std::vector<double>& B,
                    std::vector<double>& C, const size_t N) {
    if (N == 0) return;

    const double* __restrict__ aPtr = A.data();
    const double* __restrict__ bPtr = B.data();
    double* __restrict__ cPtr = C.data();

#if defined(MATMUL_HAVE_AVX_FMA)
    // Register-blocked microkernel for the main N/MR x N/NR region:
    // a 4x8 tile of C is held in AVX registers, B vectors are loaded
    // once and reused for all 4 rows, A values are broadcast.  B column
    // panels of 8 columns are packed contiguously ([tile][k][jj]) so
    // the k loop streams sequentially (prefetcher/TLB friendly) instead
    // of striding through B rows.  Accumulation over k is sequential per
    // output element, exactly as in the original code.
    constexpr size_t MR = 4;   // rows per micro tile
    constexpr size_t NR = 8;   // columns per micro tile (2x __m256d, 16 ymm regs total)
    constexpr size_t NV = NR / 4;

    const size_t iMain = (N / MR) * MR;
    const size_t jMain = (N / NR) * NR;

    if (iMain > 0 && jMain > 0) {
        const size_t numJTiles = jMain / NR;

        // Pack B column panels in parallel (each tile written by one thread).
        std::unique_ptr<double[]> packedB(new double[numJTiles * N * NR]);
        double* __restrict__ pbPtr = packedB.get();

        // Group micro tiles into blocks (computed before the parallel
        // region so a single region covers pack + compute + edges;
        // the implicit barrier after packing makes panels visible).
        const long maxThreads = std::max(1, omp_get_max_threads());
        size_t IB = 32;  // multiple of MR
        size_t JB = 64;  // multiple of NR
        auto blockCountPre = [&]() -> size_t {
            return ((iMain + IB - 1) / IB) * ((jMain + JB - 1) / JB);
        };
        const size_t targetBlocksPre = static_cast<size_t>(maxThreads) * 4;
        while (blockCountPre() < targetBlocksPre) {
            if (JB > NR) {
                JB /= 2;
            } else if (IB > MR) {
                IB /= 2;
            } else {
                break;
            }
        }
        const size_t numJB = (jMain + JB - 1) / JB;
        const size_t numBlocks = ((iMain + IB - 1) / IB) * numJB;

        #pragma omp parallel
        {
        #pragma omp for schedule(static)
        for (size_t jt = 0; jt < numJTiles; ++jt) {
            const size_t j0 = jt * NR;
            double* __restrict__ panel = pbPtr + jt * N * NR;
            for (size_t k = 0; k < N; ++k) {
                const double* __restrict__ bRow = bPtr + k * N + j0;
                double* __restrict__ pRow = panel + k * NR;
                for (size_t jj = 0; jj < NR; ++jj) {
                    pRow[jj] = bRow[jj];
                }
            }
        }

        #pragma omp for schedule(static) nowait
        for (size_t blk = 0; blk < numBlocks; ++blk) {
            const size_t i0 = (blk / numJB) * IB;
            const size_t j0 = (blk % numJB) * JB;
            const size_t iEnd = std::min(i0 + IB, iMain);
            const size_t jEnd = std::min(j0 + JB, jMain);

            for (size_t i = i0; i < iEnd; i += MR) {
                for (size_t j = j0; j < jEnd; j += NR) {
                    const size_t jt = j / NR;
                    const double* __restrict__ panel = pbPtr + jt * N * NR;

                    __m256d acc[MR][NV];
                    for (size_t m = 0; m < MR; ++m)
                        for (size_t v = 0; v < NV; ++v)
                            acc[m][v] = _mm256_setzero_pd();

                    for (size_t k = 0; k < N; ++k) {
                        const double* __restrict__ pRow = panel + k * NR;
                        __m256d bv0 = _mm256_loadu_pd(pRow);
                        __m256d bv1 = _mm256_loadu_pd(pRow + 4);
                        // Force the B vectors into registers so they are
                        // reused for all 4 rows instead of rematerialising
                        // as memory-operand FMAs.
                        __asm__ volatile("" : "+x"(bv0), "+x"(bv1));
                        const __m256d a0 = _mm256_set1_pd(aPtr[i * N + k]);
                        const __m256d a1 = _mm256_set1_pd(aPtr[(i + 1) * N + k]);
                        const __m256d a2 = _mm256_set1_pd(aPtr[(i + 2) * N + k]);
                        const __m256d a3 = _mm256_set1_pd(aPtr[(i + 3) * N + k]);
                        acc[0][0] = _mm256_fmadd_pd(a0, bv0, acc[0][0]);
                        acc[1][0] = _mm256_fmadd_pd(a1, bv0, acc[1][0]);
                        acc[2][0] = _mm256_fmadd_pd(a2, bv0, acc[2][0]);
                        acc[3][0] = _mm256_fmadd_pd(a3, bv0, acc[3][0]);
                        acc[0][1] = _mm256_fmadd_pd(a0, bv1, acc[0][1]);
                        acc[1][1] = _mm256_fmadd_pd(a1, bv1, acc[1][1]);
                        acc[2][1] = _mm256_fmadd_pd(a2, bv1, acc[2][1]);
                        acc[3][1] = _mm256_fmadd_pd(a3, bv1, acc[3][1]);
                    }

                    for (size_t m = 0; m < MR; ++m) {
                        double* __restrict__ cRow = cPtr + (i + m) * N + j;
                        _mm256_storeu_pd(cRow, acc[m][0]);
                        _mm256_storeu_pd(cRow + 4, acc[m][1]);
                    }
                }
            }
        }

        // Edge rows (i >= iMain): zero then generic ikj.  Disjoint from
        // the main region, so it may run without waiting for it.
        #pragma omp for schedule(static) nowait
        for (size_t i = iMain; i < N; ++i) {
            double* __restrict__ cRow = cPtr + i * N;
            for (size_t j = 0; j < N; ++j) cRow[j] = 0.0;
            ikjRange(aPtr, bPtr, cPtr, N, i, i + 1, 0, N);
        }
        // Edge columns (j >= jMain) of the main rows.
        #pragma omp for schedule(static) nowait
        for (size_t i = 0; i < iMain; ++i) {
            double* __restrict__ cRow = cPtr + i * N + jMain;
            for (size_t j = jMain; j < N; ++j) cRow[j - jMain] = 0.0;
            ikjRange(aPtr, bPtr, cPtr, N, i, i + 1, jMain, N);
        }
        } // omp parallel
        return;
    }
#endif

    blockedIkj(aPtr, bPtr, cPtr, N);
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
