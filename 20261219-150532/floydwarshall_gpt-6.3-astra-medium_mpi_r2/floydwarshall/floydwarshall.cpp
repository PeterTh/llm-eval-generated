#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <mpi.h>

#include "../common/results_output.hpp"

// Every pair has a direct edge of at most 201 (including rand_r == RAND_MAX).
// Distances only decrease, so even the sum of two distances fits in 16 bits.
using Distance = uint16_t;
constexpr unsigned MAX_DISTANCE = 200;

struct Partition {
    int n, ranks;

    int first(int rank) const {
        return rank * (n / ranks) + std::min(rank, n % ranks);
    }

    int rows(int rank) const {
        return first(rank + 1) - first(rank);
    }
};

void generateRows(Distance* block, const Partition& part, int rank, unsigned& seed) {
    const size_t n = part.n;
    const size_t count = part.rows(rank) * n;
    for (size_t i = 0; i < count; ++i) {
        block[i] = 1 + static_cast<unsigned>(double(MAX_DISTANCE) * rand_r(&seed) / RAND_MAX);
    }
    for (int i = 0; i < part.rows(rank); ++i) {
        block[i * n + part.first(rank) + i] = 0;
    }
}

void initialize(Distance* dist, const Partition& part, int rank, [[maybe_unused]] MPI_Datatype row) {
    unsigned seed = 42;
#if defined(__GLIBC__)
    // glibc rand_r advances its 32-bit LCG three times per result. Square
    // the affine map to skip directly to this rank's first random number.
    // Unsigned wraparound supplies the generator's modulo-2^32 arithmetic.
    unsigned multiplier = 1103515245u, increment = 12345u;
    for (uint64_t steps = 3ULL * part.first(rank) * part.n; steps; steps >>= 1) {
        if (steps & 1) seed = multiplier * seed + increment;
        increment *= multiplier + 1;
        multiplier *= multiplier;
    }
    generateRows(dist, part, rank, seed);
#else
    // Other rand_r implementations have no portable skip-ahead operation.
    // Stream partitions in order without holding the entire graph on rank 0.
    if (rank != 0) {
        MPI_Recv(dist, part.rows(rank), row, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        return;
    }
    generateRows(dist, part, 0, seed);
    std::vector<Distance> buffer;
    for (int r = 1; r < part.ranks; ++r) {
        buffer.resize(size_t(part.rows(r)) * part.n);
        generateRows(buffer.data(), part, r, seed);
        MPI_Send(buffer.data(), part.rows(r), row, r, 0, MPI_COMM_WORLD);
    }
#endif
}

template<class Index>
inline void relax(Distance* __restrict__ row, Index* __restrict__ path,
                  const Distance* __restrict__ pivot, Distance via, int k, int n) {
    for (int j = 0; j < n; ++j) {
        const Distance candidate = via + pivot[j];
        // Use an explicit mask so SIMD works even without masked stores.
        const Index mask = -static_cast<Index>(candidate < row[j]);
        path[j] = (path[j] & ~mask) | (static_cast<Index>(k) & mask);
        row[j] = std::min(row[j], candidate);
    }
}

template<class Index>
void floydWarshall(Distance* dist, Index* path, const Partition& part,
                   int rank, MPI_Datatype rowType) {
    const size_t n = part.n;
    const int localRows = part.rows(rank);
    // Limit serial pivot preparation as the number of ranks grows.
    const int width = std::clamp(part.n / part.ranks / 8, 1, 32);
    std::vector<Distance> panel(width * n);
    std::vector<Distance> upper(localRows, MAX_DISTANCE + 1);

    for (int owner = 0; owner < part.ranks; ++owner) {
        const int end = part.first(owner + 1);
        for (int base = part.first(owner); base < end; ) {
            const int count = std::min(width, end - base);
            if (rank == owner) {
                // Reconstruct each pivot as it would appear at iteration k.
                // Keep the local matrix untouched so path updates below see
                // exactly the same strict improvements as the serial loop.
                for (int t = 0; t < count; ++t) {
                    Distance* pivot = panel.data() + t * n;
                    std::copy_n(dist + (base + t - part.first(rank)) * n, n, pivot);
                    for (int p = 0; p < t; ++p) {
                        const Distance via = pivot[base + p];
                        const Distance* prev = panel.data() + p * n;
                        for (size_t j = 0; j < n; ++j) {
                            pivot[j] = std::min<Distance>(pivot[j], via + prev[j]);
                        }
                    }
                }
            }
            MPI_Bcast(panel.data(), count, rowType, owner, MPI_COMM_WORLD);

            for (int i = 0; i < localRows; ++i) {
                Distance* row = dist + i * n;
                Index* route = path + i * n;
                // A stale row maximum remains an upper bound. Refresh it
                // periodically to skip pivots that cannot improve any entry.
                if (base / 64 != (base + count) / 64) {
                    upper[i] = *std::max_element(row, row + n);
                }
                for (int t = 0; t < count; ++t) {
                    const int k = base + t;
                    const Distance via = row[k];
                    // Off-diagonal distances are positive and j=k is unchanged.
                    if (via != 0 && via + 1 < upper[i]) {
                        relax(row, route, panel.data() + t * n, via, k, part.n);
                    }
                }
            }
            base += count;
        }
    }
}

bool validateResult(const Distance* dist, const Partition& part, int rank,
                    MPI_Datatype rowType) {
    // Only the first ten source rows are needed for the sampled triangles.
    const size_t n = part.n;
    const int sample = std::min(10, part.n);
    std::vector<Distance> sources(sample * n);
    for (int r = 0; r < part.ranks && part.first(r) < sample; ++r) {
        const int count = std::min(part.rows(r), sample - part.first(r));
        Distance* dest = sources.data() + part.first(r) * n;
        if (rank == r) std::copy_n(dist, count * n, dest);
        MPI_Bcast(dest, count, rowType, r, MPI_COMM_WORLD);
    }
    int valid = 1;
    for (int local = 0; local < part.rows(rank); ++local) {
        const int k = part.first(rank) + local;
        const Distance* row = dist + local * n;
        if (row[k] != 0) valid = 0;
        for (int i = 0; i < sample; ++i) {
            const Distance* src = sources.data() + i * n;
            for (int j = 0; j < sample; ++j) {
                if (src[k] + row[j] < src[j]) valid = 0;
            }
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    return valid != 0;
}

void printResults(const std::vector<Distance>& dist, const Partition& part, int rank) {
    // The existing hash consumes the original unsigned int representation.
    std::vector<unsigned> local(dist.begin(), dist.end());
    std::vector<unsigned> result;
    std::vector<int> counts(part.ranks), offsets(part.ranks);
    if (rank == 0) {
        result.resize(size_t(part.n) * part.n);
        for (int r = 0; r < part.ranks; ++r) {
            counts[r] = part.rows(r);
            offsets[r] = part.first(r);
        }
    }
    MPI_Datatype row;
    MPI_Type_contiguous(part.n, MPI_UNSIGNED, &row);
    MPI_Type_commit(&row);
    MPI_Gatherv(local.data(), part.rows(rank), row, result.data(), counts.data(),
                offsets.data(), row, 0, MPI_COMM_WORLD);
    MPI_Type_free(&row);
    if (rank == 0) print_results_int(result, "DistanceMatrix");
}

void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -n <num>     Number of nodes in the graph (default: 512)\n");
    printf("  -v           Enable validation\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

template<class Index>
void benchmark(std::vector<Distance>& dist, const Partition& part, int rank,
               MPI_Datatype row) {
    std::vector<Index> path(dist.size());
    for (int i = 0; i < part.rows(rank); ++i) {
        std::fill_n(path.data() + size_t(i) * part.n, part.n, part.first(rank) + i);
    }
    if (rank == 0) printf("Computing shortest paths...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    floydWarshall(dist.data(), path.data(), part, rank, row);
    const double elapsed = MPI_Wtime() - start;
    double seconds = 0;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        const double ops = double(part.n) * part.n * part.n;
        printf("Computation time: %ld ms\n", static_cast<long>(seconds * 1000));
        printf("Performance: %.3f GOPS\n", seconds > 0 ? ops / seconds / 1e9 : 0);
    }
}

int run(int argc, char** argv, int rank, int ranks) {
    int n = 512;
    bool validate = false;
    bool results = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            n = atoi(argv[++i]);
            if (n < 0) {
                if (rank == 0) printf("Number of nodes must be nonnegative\n");
                return 1;
            }
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            results = true;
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
        printf("Number of nodes: %d\n", n);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing graph...\n");
    }
    const Partition part{n, ranks};
    std::vector<Distance> dist(size_t(part.rows(rank)) * n);
    MPI_Datatype row;
    MPI_Type_contiguous(n, MPI_UINT16_T, &row);
    MPI_Type_commit(&row);
    initialize(dist.data(), part, rank, row);
    if (n <= 65536) {
        benchmark<uint16_t>(dist, part, rank, row);
    } else {
        benchmark<unsigned>(dist, part, rank, row);
    }
    if (results) printResults(dist, part, rank);
    bool valid = true;
    if (validate) {
        if (rank == 0) printf("Validating result...\n");
        valid = validateResult(dist.data(), part, rank, row);
        if (rank == 0) printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
    }
    MPI_Type_free(&row);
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
