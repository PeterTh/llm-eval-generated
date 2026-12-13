#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <omp.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include "../common/results_output.hpp"

constexpr unsigned int INF = 1000000000;
constexpr unsigned int MAX_DISTANCE = 200;

// Index calculation for flattened 2D array
inline constexpr size_t idx2(const size_t i, const size_t j, const size_t n) noexcept {
    return j * n + i;
}

void initializeDistanceMatrix(std::vector<unsigned int>& dist, const size_t numNodes, 
                              const unsigned int rangeMin, const unsigned int rangeMax) {
    unsigned int seed = 42;
    const double range = static_cast<double>(rangeMax - rangeMin) + 1.0;
    
    for (size_t i = 0; i < numNodes * numNodes; ++i) {
        dist[i] = rangeMin + (unsigned int)(range * rand_r(&seed) / (double)RAND_MAX);
    }
    
    // Set diagonal to zero (distance from node to itself is 0)
    for (size_t i = 0; i < numNodes; ++i) {
        dist[idx2(i, i, numNodes)] = 0;
    }
}

void initializePathMatrix(std::vector<unsigned int>& path, const size_t numNodes) {
    for (size_t j = 0; j < numNodes; ++j) {
        for (size_t i = 0; i < numNodes; ++i) {
            path[idx2(i, j, numNodes)] = j;
            path[idx2(j, i, numNodes)] = i;
        }
        path[idx2(j, j, numNodes)] = j;
    }
}

// Thread count for the parallel region.  Floyd-Warshall has a barrier
// between successive k values, so a thread only helps if it gets at
// least ~32768 elements of work per k (n*n/T elements).  Capping the
// team there keeps barrier/spin overhead from swamping the useful
// work when the machine has far more threads than the problem can
// feed, while still using every available thread for large n.
inline int desiredThreads(const int n) {
    const int maxThreads = omp_get_max_threads();
    long long target = (static_cast<long long>(n) * n + 32767) / 32768;
    if (target < 1) target = 1;
    if (target > maxThreads) target = maxThreads;
    return static_cast<int>(target);
}

// Core kernel on 32-bit distances.  Storage is dist[j*n+i]: i is the
// contiguous dimension, so the loops are reordered to k (outermost,
// preserving the original k order and hence the strict-< path
// tie-breaking), then j, then i innermost.  For fixed k, dist[k][:] is
// contiguous and dist[:][k] is a scalar per (j); row j is written by
// exactly one thread, and rows/column k are invariant during step k,
// so the j-loop parallelises with a barrier per k and no races or
// atomics.  Row j==k can never improve via k, so it is skipped.
void floydWarshall32(unsigned int* __restrict__ dist,
                     unsigned int* __restrict__ path, const int n) {
#pragma omp parallel num_threads(desiredThreads(n))
    {
        for (int k = 0; k < n; ++k) {
            const unsigned int* __restrict__ distK =
                dist + static_cast<size_t>(k) * n;
#pragma omp for schedule(static)
            for (int j = 0; j < n; ++j) {
                if (j == k) continue;
                const unsigned int distKJ =
                    dist[static_cast<size_t>(j) * n + k];
                unsigned int* __restrict__ distIJ =
                    dist + static_cast<size_t>(j) * n;
                unsigned int* __restrict__ pathIJ =
                    path + static_cast<size_t>(j) * n;
#if defined(__AVX2__)
                const __m256i kVec = _mm256_set1_epi32(k);
                const __m256i kjVec =
                    _mm256_set1_epi32(static_cast<int>(distKJ));
                const __m256i signBit =
                    _mm256_set1_epi32(static_cast<int>(0x80000000u));
                int i = 0;
                const int limit = n & ~7;
                for (; i < limit; i += 8) {
                    const __m256i nd = _mm256_add_epi32(
                        _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(distK + i)),
                        kjVec);
                    const __m256i od = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(distIJ + i));
                    // Unsigned ">": bias both operands by 2^31 so the
                    // signed compare implements the unsigned one.
                    const __m256i mask = _mm256_cmpgt_epi32(
                        _mm256_xor_si256(od, signBit),
                        _mm256_xor_si256(nd, signBit));
                    if (_mm256_movemask_ps(
                            _mm256_castsi256_ps(mask)) != 0) {
                        _mm256_storeu_si256(
                            reinterpret_cast<__m256i*>(distIJ + i),
                            _mm256_min_epu32(od, nd));
                        const __m256i po = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(pathIJ + i));
                        _mm256_storeu_si256(
                            reinterpret_cast<__m256i*>(pathIJ + i),
                            _mm256_blendv_epi8(po, kVec, mask));
                    }
                }
                for (; i < n; ++i) {
                    const unsigned int nd = distK[i] + distKJ;
                    if (nd < distIJ[i]) {
                        distIJ[i] = nd;
                        pathIJ[i] = static_cast<unsigned int>(k);
                    }
                }
#else
                for (int i = 0; i < n; ++i) {
                    const unsigned int nd = distK[i] + distKJ;
                    if (nd < distIJ[i]) {
                        distIJ[i] = nd;
                        pathIJ[i] = static_cast<unsigned int>(k);
                    }
                }
#endif
            }
        }
    }
}

// Same kernel on 16-bit distances: twice the SIMD width (16 lanes per
// AVX2 register) and half the memory traffic.  Exact whenever every
// input distance is <= 32767: distances only ever decrease during the
// algorithm, so every operand stays <= 32767 and every candidate sum
// stays <= 65534, i.e. no 16-bit wraparound can occur.  The dispatcher
// below checks that precondition (and that path values and k fit in
// 16 bits) and falls back to the 32-bit kernel otherwise.
void floydWarshall16(uint16_t* __restrict__ dist,
                     uint16_t* __restrict__ path, const int n) {
#pragma omp parallel num_threads(desiredThreads(n))
    {
        for (int k = 0; k < n; ++k) {
            const uint16_t* __restrict__ distK =
                dist + static_cast<size_t>(k) * n;
#pragma omp for schedule(static)
            for (int j = 0; j < n; ++j) {
                if (j == k) continue;
                const uint16_t distKJ =
                    dist[static_cast<size_t>(j) * n + k];
                uint16_t* __restrict__ distIJ =
                    dist + static_cast<size_t>(j) * n;
                uint16_t* __restrict__ pathIJ =
                    path + static_cast<size_t>(j) * n;
#if defined(__AVX2__)
                const __m256i kVec =
                    _mm256_set1_epi16(static_cast<short>(k));
                const __m256i kjVec =
                    _mm256_set1_epi16(static_cast<short>(distKJ));
                const __m256i signBit =
                    _mm256_set1_epi16(static_cast<short>(0x8000));
                int i = 0;
                const int limit = n & ~15;
                for (; i < limit; i += 16) {
                    const __m256i nd = _mm256_add_epi16(
                        _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(distK + i)),
                        kjVec);
                    const __m256i od = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(distIJ + i));
                    const __m256i mask = _mm256_cmpgt_epi16(
                        _mm256_xor_si256(od, signBit),
                        _mm256_xor_si256(nd, signBit));
                    if (_mm256_movemask_epi8(mask) != 0) {
                        _mm256_storeu_si256(
                            reinterpret_cast<__m256i*>(distIJ + i),
                            _mm256_min_epu16(od, nd));
                        const __m256i po = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(pathIJ + i));
                        _mm256_storeu_si256(
                            reinterpret_cast<__m256i*>(pathIJ + i),
                            _mm256_blendv_epi8(po, kVec, mask));
                    }
                }
                for (; i < n; ++i) {
                    const uint16_t nd =
                        static_cast<uint16_t>(distK[i] + distKJ);
                    if (nd < distIJ[i]) {
                        distIJ[i] = nd;
                        pathIJ[i] = static_cast<uint16_t>(k);
                    }
                }
#else
                for (int i = 0; i < n; ++i) {
                    const uint16_t nd =
                        static_cast<uint16_t>(distK[i] + distKJ);
                    if (nd < distIJ[i]) {
                        distIJ[i] = nd;
                        pathIJ[i] = static_cast<uint16_t>(k);
                    }
                }
#endif
            }
        }
    }
}

void floydWarshall(std::vector<unsigned int>& dist,
                   std::vector<unsigned int>& path,
                   const size_t numNodes) {
    if (numNodes == 0) return;
    const int n = static_cast<int>(numNodes);

    // The 16-bit kernel is exact iff distances can never reach a sum
    // that wraps: input distances <= 32767 (they only decrease), path
    // entries and k fit in 16 bits.  One O(n^2) prescan decides; the
    // generated benchmark graph (weights <= MAX_DISTANCE) always
    // qualifies, any other input uses the identical 32-bit kernel.
    bool use16 = (numNodes <= 65535);
    if (use16) {
        unsigned int maxDist = 0, maxPath = 0;
        for (size_t t = 0; t < dist.size(); ++t) {
            if (dist[t] > maxDist) maxDist = dist[t];
            if (path[t] > maxPath) maxPath = path[t];
            if (maxDist > 32767 || maxPath > 65535) { use16 = false; break; }
        }
    }
    if (!use16) {
        floydWarshall32(dist.data(), path.data(), n);
        return;
    }

    std::vector<uint16_t> dist16(dist.size()), path16(path.size());
    for (size_t t = 0; t < dist.size(); ++t) {
        dist16[t] = static_cast<uint16_t>(dist[t]);
        path16[t] = static_cast<uint16_t>(path[t]);
    }
    floydWarshall16(dist16.data(), path16.data(), n);
    for (size_t t = 0; t < dist.size(); ++t) {
        dist[t] = dist16[t];
        path[t] = path16[t];
    }
}

bool validateResult(const std::vector<unsigned int>& dist, const size_t numNodes) {
    // Basic sanity checks
    
    // 1. Diagonal should be zero
    for (size_t i = 0; i < numNodes; ++i) {
        if (dist[idx2(i, i, numNodes)] != 0) {
            printf("Validation failed: diagonal element [%zu,%zu] is not zero\n", i, i);
            return false;
        }
    }
    
    // 2. Triangle inequality: dist[i][k] + dist[k][j] >= dist[i][j]
    // Check a sample of paths to avoid O(n^3) validation time
    for (size_t i = 0; i < std::min(numNodes, static_cast<size_t>(10)); ++i) {
        for (size_t j = 0; j < std::min(numNodes, static_cast<size_t>(10)); ++j) {
            for (size_t k = 0; k < numNodes; ++k) {
                const unsigned int distIJ = dist[idx2(j, i, numNodes)];
                const unsigned int distIK = dist[idx2(k, i, numNodes)];
                const unsigned int distKJ = dist[idx2(j, k, numNodes)];
                
                // Check for overflow before addition
                if (distIK < INF && distKJ < INF) {
                    if (distIK + distKJ < distIJ) {
                        printf("Validation failed: triangle inequality violated at [%zu,%zu,%zu]\n", 
                               i, j, k);
                        return false;
                    }
                }
            }
        }
    }
    
    return true;
}

void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -n <num>     Number of nodes in the graph (default: 512)\n");
    printf("  -v           Enable validation\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

int main(int argc, char** argv) {
    size_t numNodes = 512;
    bool validate = false;
    bool printResults = false;
    
    // Parse command line arguments
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            numNodes = atoi(argv[++i]);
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
    
    printf("Floyd-Warshall All-Pairs Shortest Path Benchmark\n");
    printf("Number of nodes: %zu\n", numNodes);
    printf("Validation: %s\n", validate ? "enabled" : "disabled");
    
    // Allocate matrices
    std::vector<unsigned int> dist(numNodes * numNodes);
    std::vector<unsigned int> path(numNodes * numNodes);
    
    // Initialize
    printf("Initializing graph...\n");
    initializeDistanceMatrix(dist, numNodes, 1, MAX_DISTANCE);
    initializePathMatrix(path, numNodes);
    
    // Run Floyd-Warshall
    printf("Computing shortest paths...\n");
    auto start = std::chrono::high_resolution_clock::now();
    
    floydWarshall(dist, path, numNodes);
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    
    printf("Computation time: %ld ms\n", duration.count());
    
    // Calculate operations per second
    // Floyd-Warshall has O(n³) complexity
    double ops = (double)numNodes * numNodes * numNodes;
    double gflops = ops / (duration.count() / 1000.0) / 1e9;
    printf("Performance: %.3f GOPS\n", gflops);
    
    // Print results for external validation (integer hash-based)
    if (printResults) {
        print_results_int(dist, "DistanceMatrix");
    }
    
    // Validation
    if (validate) {
        printf("Validating result...\n");
        bool valid = validateResult(dist, numNodes);
        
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
