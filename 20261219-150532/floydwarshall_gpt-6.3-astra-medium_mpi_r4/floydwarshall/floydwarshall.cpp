#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <mpi.h>
#ifdef __AVX2__
#include <immintrin.h>
#endif

#include "../common/results_output.hpp"

using Distance = unsigned char;
// Initial weights are at most 201 (including rand_r == RAND_MAX).
// Distances only decrease, so sums saturated at 255 can never win.
constexpr unsigned int MAX_DISTANCE = 200;

struct Partition {
    size_t n;
    int ranks;

    size_t begin(int rank) const {
        return n / ranks * rank + std::min(n % ranks, size_t(rank));
    }
};

unsigned int seedAt(size_t offset) {
    unsigned int seed = 42;
#ifdef __GLIBC__
    // glibc rand_r advances its 32-bit LCG three times per call.
    // Exponentiate the affine map modulo 2^32 to start at our first row.
    unsigned int mul = 1103515245, add = 12345;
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

inline void relax(Distance* row, unsigned int* path, const Distance* pivot,
                  size_t n, size_t k) {
    const unsigned int via = row[k];
    size_t j = 0;
#ifdef __AVX2__
    const auto offset = _mm256_set1_epi8(static_cast<char>(via));
    for (; j + 32 <= n; j += 32) {
        const auto old = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + j));
        const auto suffix = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pivot + j));
        const auto best = _mm256_min_epu8(old, _mm256_adds_epu8(offset, suffix));
        unsigned int changed = ~_mm256_movemask_epi8(_mm256_cmpeq_epi8(old, best));
        if (changed) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(row + j), best);
            // Improvements become sparse as the graph converges.
            do {
                path[j + __builtin_ctz(changed)] = k;
                changed &= changed - 1;
            } while (changed);
        }
    }
#endif
    for (; j < n; ++j) {
        const unsigned int candidate = via + pivot[j];
        if (candidate < row[j]) {
            row[j] = candidate;
            path[j] = k;
        }
    }
}

void floydWarshall(std::vector<Distance>& dist, std::vector<unsigned int>& path,
                   Partition graph, int rank) {
    const size_t n = graph.n;
    const size_t first = graph.begin(rank), last = graph.begin(rank + 1);
    // Amortize collective latency while limiting serial work on the owner.
    const size_t width = std::min<size_t>(32, 1 + n / graph.ranks / 8);
    std::vector<Distance> panel(width * n);
    for (int owner = 0; owner < graph.ranks; ++owner) {
        const size_t end = graph.begin(owner + 1);
        for (size_t base = graph.begin(owner); base < end; base += width) {
            const size_t count = std::min(width, end - base);
            if (rank == owner) {
                // Capture each pivot after all earlier pivots, before any later ones.
                for (size_t t = 0; t < count; ++t) {
                    const size_t pos = (base + t - first) * n;
                    for (size_t u = 0; u < t; ++u)
                        relax(dist.data() + pos, path.data() + pos,
                              panel.data() + u * n, n, base + u);
                    std::copy_n(dist.data() + pos, n, panel.data() + t * n);
                }
            }
            MPI_Bcast(panel.data(), count * n, MPI_UNSIGNED_CHAR, owner, MPI_COMM_WORLD);
            for (size_t i = first; i < last; ++i) {
                const size_t pos = (i - first) * n;
                // Panel rows already consumed their prefix. Their own pivot is a no-op.
                const size_t start = (i >= base && i < base + count) ? i - base + 1 : 0;
                for (size_t t = start; t < count; ++t)
                    relax(dist.data() + pos, path.data() + pos,
                          panel.data() + t * n, n, base + t);
            }
        }
    }
}

bool validateResult(const std::vector<Distance>& dist, Partition graph, int rank) {
    const size_t n = graph.n, sample = std::min<size_t>(10, n);
    std::vector<Distance> rows(sample * n);
    // Only the sampled source rows are needed everywhere. Each rank checks
    // the triangle inequality for the intermediate vertices it owns.
    for (int r = 0; r < graph.ranks && graph.begin(r) < sample; ++r) {
        const size_t start = graph.begin(r);
        const size_t len = (std::min(sample, graph.begin(r + 1)) - start) * n;
        if (r == rank) std::copy_n(dist.data(), len, rows.data() + start * n);
        MPI_Bcast(rows.data() + start * n, len, MPI_UNSIGNED_CHAR, r, MPI_COMM_WORLD);
    }
    int valid = 1;
    const size_t first = graph.begin(rank);
    for (size_t k = first; k < graph.begin(rank + 1); ++k) {
        const auto* row = dist.data() + (k - first) * n;
        if (row[k] != 0) valid = 0;
        for (size_t i = 0; i < sample; ++i)
            for (size_t j = 0; j < sample; ++j)
                if (rows[i*n + k] + row[j] < rows[i*n + j]) valid = 0;
    }
    MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    return valid;
}

void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -n <num>     Number of nodes in the graph (default: 512)\n");
    printf("  -v           Enable validation\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

// Restore the original unsigned int representation for the external hash.
// Transfer bounded chunks so MPI counts fit in an int even for large graphs.
void printResults(const std::vector<Distance>& dist, Partition graph, int rank) {
    constexpr size_t chunk = 1 << 20;
    if (rank != 0) {
        for (size_t i = 0; i < dist.size(); i += chunk)
            MPI_Send(dist.data() + i, std::min(chunk, dist.size() - i),
                     MPI_UNSIGNED_CHAR, 0, 0, MPI_COMM_WORLD);
        return;
    }
    std::vector<unsigned int> result(graph.n * graph.n);
    std::copy(dist.begin(), dist.end(), result.begin());
    std::vector<Distance> buffer(std::min(chunk, dist.size()));
    for (int r = 1; r < graph.ranks; ++r) {
        const size_t end = graph.begin(r + 1) * graph.n;
        for (size_t i = graph.begin(r) * graph.n; i < end; i += chunk) {
            const size_t len = std::min(chunk, end - i);
            MPI_Recv(buffer.data(), len, MPI_UNSIGNED_CHAR, r, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            std::copy_n(buffer.data(), len, result.data() + i);
        }
    }
    print_results_int(result, "DistanceMatrix");
}

int run(int argc, char** argv, int rank, int ranks) {
    size_t n = 512;
    bool validate = false, report = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            const int nodes = atoi(argv[++i]);
            if (nodes < 0) {
                if (rank == 0) printUsage(argv[0]);
                return 1;
            }
            n = nodes;
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            report = true;
        } else if (strcmp(argv[i], "-h") == 0) {
            if (rank == 0) printUsage(argv[0]);
            return 0;
        } else {
            if (rank == 0) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            return 1;
        }
    }

    if (rank == 0) {
        printf("Floyd-Warshall All-Pairs Shortest Path Benchmark\n");
        printf("Number of nodes: %zu\n", n);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing graph...\n");
    }
    const Partition graph{n, ranks};
    const size_t first = graph.begin(rank), last = graph.begin(rank + 1);
    std::vector<Distance> dist((last - first) * n);
    std::vector<unsigned int> path(dist.size());
    unsigned int seed = seedAt(first * n);
    for (auto& d : dist)
        d = 1 + static_cast<unsigned int>(double(MAX_DISTANCE) * rand_r(&seed) / RAND_MAX);
    for (size_t i = first; i < last; ++i) {
        const size_t pos = (i - first) * n;
        dist[pos + i] = 0;
        std::fill_n(path.data() + pos, n, i);
    }

    if (rank == 0) printf("Computing shortest paths...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    floydWarshall(dist, path, graph, rank);
    const double elapsed = MPI_Wtime() - start;
    double seconds = 0;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        printf("Computation time: %ld ms\n", static_cast<long>(seconds * 1000));
        printf("Performance: %.3f GOPS\n", seconds > 0 ? double(n) * n * n / seconds / 1e9 : 0);
    }
    if (report) printResults(dist, graph, rank);
    if (validate) {
        if (rank == 0) printf("Validating result...\n");
        const bool valid = validateResult(dist, graph, rank);
        if (rank == 0) printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
        return valid ? 0 : 1;
    }
    return 0;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, ranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    const int status = run(argc, argv, rank, ranks);
    MPI_Finalize();
    return status;
}
