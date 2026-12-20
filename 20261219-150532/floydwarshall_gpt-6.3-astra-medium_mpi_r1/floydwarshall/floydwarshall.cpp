#include <algorithm>
#include <bit>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <mpi.h>
#ifdef __AVX2__
#include <immintrin.h>
#endif

#include "../common/results_output.hpp"

constexpr unsigned int MAX_DISTANCE = 200;
// Even rand_r == RAND_MAX produces at most 201. Relaxations only decrease
// distances, so saturating a candidate at 255 cannot hide an improvement.
using Distance = unsigned char;
static_assert(MAX_DISTANCE + 1 < UCHAR_MAX);

unsigned int seedAt(size_t offset) {
    unsigned int seed = 42;
#ifdef __GLIBC__
    // Each glibc rand_r call advances its 32-bit LCG three times. Compose
    // powers of the affine step to start each rank at its serial offset.
    unsigned int mul = 1103515245u, add = 12345u;
    for (size_t steps = 3 * offset; steps; steps >>= 1) {
        if (steps & 1) seed = mul * seed + add;
        add *= mul + 1;
        mul *= mul;
    }
#else
    for (size_t i = 0; i < offset; ++i) rand_r(&seed);
#endif
    return seed;
}

void initialize(std::vector<Distance>& dist, std::vector<unsigned int>& path,
                size_t first, size_t rows, size_t n) {
    unsigned int seed = seedAt(first * n);
    for (size_t i = 0; i < rows; ++i) {
        for (size_t j = 0; j < n; ++j) {
            dist[i * n + j] = 1 + static_cast<unsigned int>(
                static_cast<double>(MAX_DISTANCE) * rand_r(&seed) / RAND_MAX);
        }
        dist[i * n + first + i] = 0;
        std::fill_n(path.data() + i * n, n, first + i);
    }
}

inline void relax(Distance* row, const Distance* pivot, size_t n,
                  unsigned int k, unsigned int* path) {
    const unsigned int via = row[k];
    size_t j = 0;
#ifdef __AVX2__
    const auto offset = _mm256_set1_epi8(static_cast<char>(via));
    for (; j + 32 <= n; j += 32) {
        const auto old = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + j));
        const auto rhs = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pivot + j));
        const auto best = _mm256_min_epu8(old, _mm256_adds_epu8(offset, rhs));
        unsigned int changed = ~static_cast<unsigned int>(
            _mm256_movemask_epi8(_mm256_cmpeq_epi8(old, best)));
        if (!changed) continue;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(row + j), best);
        if (path) {
            do {
                path[j + std::countr_zero(changed)] = k;
                changed &= changed - 1;
            } while (changed);
        }
    }
#endif
    for (; j < n; ++j) {
        const unsigned int candidate = via + pivot[j];
        if (candidate < row[j]) {
            row[j] = candidate;
            if (path) path[j] = k;
        }
    }
}

void floydWarshall(std::vector<Distance>& dist, std::vector<unsigned int>& path,
                   size_t n, const std::vector<int>& starts, int rank) {
    const size_t rows = starts[rank + 1] - starts[rank];
    // Amortize collective latency while limiting serial work on the owner.
    const size_t batch = std::min<size_t>({32, 1 + static_cast<size_t>(starts[1]) / 8, INT_MAX / n});
    std::vector<Distance> pivots(batch * n);
    for (int owner = 0; owner + 1 < static_cast<int>(starts.size()); ++owner) {
        const size_t end = starts[owner + 1];
        for (size_t base = starts[owner]; base < end; base += batch) {
            const size_t count = std::min(batch, end - base);
            if (rank == owner) {
                // Snapshot each pivot as it would appear at iteration k.
                // Only earlier pivots in this batch can affect that snapshot.
                std::copy_n(dist.data() + (base - starts[rank]) * n,
                            count * n, pivots.data());
                for (size_t t = 1; t < count; ++t) {
                    for (size_t u = 0; u < t; ++u) {
                        relax(pivots.data() + t * n, pivots.data() + u * n,
                              n, base + u, nullptr);
                    }
                }
            }
            MPI_Bcast(pivots.data(), count * n, MPI_UNSIGNED_CHAR, owner, MPI_COMM_WORLD);
            // Reuse each local row in cache, applying pivots in serial order
            // so equal-cost paths retain their original intermediate node.
            for (size_t i = 0; i < rows; ++i) {
                for (size_t t = 0; t < count; ++t) {
                    relax(dist.data() + i * n, pivots.data() + t * n,
                          n, base + t, path.data() + i * n);
                }
            }
        }
    }
}

bool validateResult(const std::vector<Distance>& dist, size_t n,
                    const std::vector<int>& starts, int rank) {
    const size_t sample = std::min<size_t>(10, n);
    const size_t first = starts[rank], rows = starts[rank + 1] - first;
    int valid = 1;
    for (size_t i = 0; i < rows; ++i) {
        if (dist[i * n + first + i] != 0) valid = 0;
    }
    // Each rank checks the sampled triangles whose intermediate row it owns.
    std::vector<Distance> source(n);
    for (size_t i = 0; i < sample; ++i) {
        const int owner = std::upper_bound(starts.begin(), starts.end(), i) - starts.begin() - 1;
        if (rank == owner) std::copy_n(dist.data() + (i - first) * n, n, source.data());
        MPI_Bcast(source.data(), n, MPI_UNSIGNED_CHAR, owner, MPI_COMM_WORLD);
        for (size_t k = 0; k < rows; ++k) {
            for (size_t j = 0; j < sample; ++j) {
                if (source[first + k] + dist[k * n + j] < source[j]) valid = 0;
            }
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    return valid;
}

void printResultsMatrix(const std::vector<Distance>& dist, size_t n,
                        const std::vector<int>& starts, int rank) {
    // Gather in row units to avoid overflowing MPI's int displacements.
    std::vector<int> counts(starts.size() - 1);
    for (size_t r = 0; r < counts.size(); ++r) counts[r] = starts[r + 1] - starts[r];
    std::vector<Distance> matrix(rank == 0 ? n * n : 0);
    if (n) {
        MPI_Datatype row;
        MPI_Type_contiguous(n, MPI_UNSIGNED_CHAR, &row);
        MPI_Type_commit(&row);
        MPI_Gatherv(dist.data(), counts[rank], row, matrix.data(), counts.data(),
                    starts.data(), row, 0, MPI_COMM_WORLD);
        MPI_Type_free(&row);
    }
    if (rank == 0) {
        // The reference hashes each distance as an unsigned int.
        print_results_int(std::vector<unsigned int>(matrix.begin(), matrix.end()), "DistanceMatrix");
    }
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
    MPI_Init(&argc, &argv);
    int rank, ranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);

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
        } else {
            const bool help = strcmp(argv[i], "-h") == 0;
            if (rank == 0) {
                if (!help) printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return help ? 0 : 1;
        }
    }
    if (numNodes > INT_MAX) {
        if (rank == 0) fprintf(stderr, "Invalid number of nodes\n");
        MPI_Finalize();
        return 1;
    }

    if (rank == 0) {
        printf("Floyd-Warshall All-Pairs Shortest Path Benchmark\n");
        printf("Number of nodes: %zu\n", numNodes);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing graph...\n");
    }
    std::vector<int> starts(ranks + 1);
    for (int r = 0; r <= ranks; ++r) {
        starts[r] = r * (numNodes / ranks) + std::min<size_t>(r, numNodes % ranks);
    }
    const size_t rows = starts[rank + 1] - starts[rank];
    std::vector<Distance> dist(rows * numNodes);
    std::vector<unsigned int> path(rows * numNodes);
    initialize(dist, path, starts[rank], rows, numNodes);

    if (rank == 0) printf("Computing shortest paths...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    if (numNodes) floydWarshall(dist, path, numNodes, starts, rank);
    const double elapsed = MPI_Wtime() - start;
    double duration;
    MPI_Reduce(&elapsed, &duration, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        const double ops = static_cast<double>(numNodes) * numNodes * numNodes;
        printf("Computation time: %ld ms\n", static_cast<long>(duration * 1000));
        printf("Performance: %.3f GOPS\n", duration > 0 ? ops / duration / 1e9 : 0.0);
    }
    if (printResults) printResultsMatrix(dist, numNodes, starts, rank);
    bool valid = true;
    if (validate) {
        if (rank == 0) printf("Validating result...\n");
        valid = validateResult(dist, numNodes, starts, rank);
        if (rank == 0) printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
    }
    MPI_Finalize();
    return valid ? 0 : 1;
}
