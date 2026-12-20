#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define OMPI_SKIP_MPICXX 1
#include <mpi.h>
#ifdef __AVX2__
#include <immintrin.h>
#endif

#include "../common/results_output.hpp"

// The graph is complete. Even rand_r == RAND_MAX gives at most 201,
// and relaxation can only decrease an entry.
using Distance = unsigned char;
constexpr unsigned MAX_DISTANCE = 200;
constexpr int PANEL = 16;

struct Partition {
    int n, ranks;

    int first(int rank) const {
        return rank * (n / ranks) + std::min(rank, n % ranks);
    }

    int rows(int rank) const {
        return first(rank + 1) - first(rank);
    }
};

unsigned initialSeed(size_t offset) {
    unsigned seed = 42;
#ifdef __GLIBC__
    // glibc rand_r advances its 32-bit LCG three times per result.
    // Exponentiate the affine map to start directly at this rank's row.
    unsigned a = 1103515245u, b = 12345u;
    for (size_t steps = 3 * offset; steps; steps >>= 1) {
        if (steps & 1) seed = a * seed + b;
        b *= a + 1;
        a *= a;
    }
#else
    for (size_t i = 0; i < offset; ++i) rand_r(&seed);
#endif
    return seed;
}

void relax(Distance* row, unsigned* path, const Distance* pivot, int k, size_t n) {
    const unsigned via = row[k];
    size_t j = 0;
#ifdef __AVX2__
    const auto offset = _mm256_set1_epi8(static_cast<char>(via));
    for (; j + 32 <= n; j += 32) {
        const auto old = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + j));
        const auto other = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pivot + j));
        // Sums above 255 cannot improve any distance.
        const auto best = _mm256_min_epu8(old, _mm256_adds_epu8(offset, other));
        unsigned changed = ~static_cast<unsigned>(
            _mm256_movemask_epi8(_mm256_cmpeq_epi8(old, best)));
        if (changed) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(row + j), best);
            do {
                path[j + std::countr_zero(changed)] = k;
                changed &= changed - 1;
            } while (changed);
        }
    }
#endif
    for (; j < n; ++j) {
        const unsigned candidate = via + pivot[j];
        if (candidate < row[j]) {
            row[j] = candidate;
            path[j] = k;
        }
    }
}

void floydWarshall(std::vector<Distance>& dist, std::vector<unsigned>& path,
                   const Partition& part, int rank, MPI_Datatype rowType) {
    const size_t n = part.n;
    const int first = part.first(rank), end = part.first(rank + 1);
    std::vector<Distance> pivots(PANEL * n);
    for (int owner = 0; owner < part.ranks; ++owner) {
        const int limit = part.first(owner + 1);
        for (int base = part.first(owner); base < limit; ) {
            const int count = std::min(PANEL, limit - base);
            auto update = [&](int i, int begin, int stop) {
                const size_t pos = (i - first) * n;
                for (int t = begin; t < stop; ++t)
                    relax(dist.data() + pos, path.data() + pos,
                          pivots.data() + t * n, base + t, n);
            };

            // Snapshot each pivot exactly when the serial loop would use it.
            // Only earlier pivots can affect that snapshot.
            if (rank == owner) {
                for (int t = 0; t < count; ++t) {
                    update(base + t, 0, t);
                    std::copy_n(dist.data() + (base + t - first) * n, n,
                                pivots.data() + t * n);
                }
            }
            MPI_Bcast(pivots.data(), count, rowType, owner, MPI_COMM_WORLD);

            // Finish each row while it is hot. Pivot rows already processed
            // their predecessors and their own zero diagonal changes nothing.
            for (int i = first; i < end; ++i) {
                const int begin = (i >= base && i < base + count) ? i - base + 1 : 0;
                update(i, begin, count);
            }
            base += count;
        }
    }
}

bool validateResult(const std::vector<Distance>& dist, const Partition& part,
                    int rank, MPI_Datatype rowType) {
    const size_t n = part.n;
    const int sample = std::min(10, part.n);
    std::vector<Distance> sources(sample * n);
    for (int r = 0; r < part.ranks && part.first(r) < sample; ++r) {
        const int count = std::min(sample - part.first(r), part.rows(r));
        auto target = sources.data() + part.first(r) * n;
        if (rank == r) std::copy_n(dist.data(), count * n, target);
        MPI_Bcast(target, count, rowType, r, MPI_COMM_WORLD);
    }

    // Check the original sample of (i,j) pairs for locally owned k.
    int valid = 1;
    for (int local = 0; local < part.rows(rank); ++local) {
        const int k = part.first(rank) + local;
        const auto row = dist.data() + local * n;
        if (row[k] != 0) valid = 0;
        for (int i = 0; i < sample; ++i)
            for (int j = 0; j < sample; ++j)
                if (sources[i * n + k] + row[j] < sources[i * n + j]) valid = 0;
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

int run(int argc, char** argv, int rank, int ranks) {
    int nodes = 512;
    bool validate = false, printResults = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            nodes = atoi(argv[++i]);
            if (nodes < 0) {
                if (rank == 0) printUsage(argv[0]);
                return 1;
            }
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            printResults = true;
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
        printf("Number of nodes: %d\n", nodes);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing graph...\n");
    }

    const Partition part{nodes, ranks};
    const size_t n = nodes;
    const int first = part.first(rank), rows = part.rows(rank);
    std::vector<Distance> dist(rows * n);
    std::vector<unsigned> path(rows * n);
    unsigned seed = initialSeed(first * n);
    for (auto& d : dist)
        d = 1 + static_cast<unsigned>(double(MAX_DISTANCE) * rand_r(&seed) / RAND_MAX);
    for (int i = 0; i < rows; ++i) {
        dist[i * n + first + i] = 0;
        std::fill_n(path.data() + i * n, n, first + i);
    }

    // Express collective counts and displacements in rows, even for large graphs.
    MPI_Datatype rowType;
    MPI_Type_contiguous(nodes, MPI_UNSIGNED_CHAR, &rowType);
    MPI_Type_commit(&rowType);
    if (rank == 0) printf("Computing shortest paths...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    floydWarshall(dist, path, part, rank, rowType);
    const double elapsed = MPI_Wtime() - start;
    double seconds = 0;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        printf("Computation time: %ld ms\n", static_cast<long>(seconds * 1000));
        const double ops = static_cast<double>(n) * n * n;
        printf("Performance: %.3f GOPS\n", seconds > 0 ? ops / seconds / 1e9 : 0);
    }

    if (printResults) {
        std::vector<int> counts(ranks), offsets(ranks);
        std::vector<Distance> result;
        if (rank == 0) {
            result.resize(n * n);
            for (int r = 0; r < ranks; ++r) {
                counts[r] = part.rows(r);
                offsets[r] = part.first(r);
            }
        }
        MPI_Gatherv(dist.data(), rows, rowType, result.data(), counts.data(),
                    offsets.data(), rowType, 0, MPI_COMM_WORLD);
        if (rank == 0) {
            // The reference hash includes all four bytes of each unsigned int.
            print_results_int(std::vector<unsigned>(result.begin(), result.end()),
                              "DistanceMatrix");
        }
    }

    bool valid = true;
    if (validate) {
        if (rank == 0) printf("Validating result...\n");
        valid = validateResult(dist, part, rank, rowType);
        if (rank == 0) printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
    }
    MPI_Type_free(&rowType);
    return valid ? 0 : 1;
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
