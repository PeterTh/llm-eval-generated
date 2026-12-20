#include <algorithm>
#include <cstdint>
#include <mpi.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../common/results_output.hpp"

constexpr unsigned int MAX_DISTANCE = 200;

// Every direct edge is at most 201, so even the sum of two distances fits.
using Distance = short;
static_assert(2 * (MAX_DISTANCE + 1) <= 32767);

struct Rows {
    int first;
    int count;
};

Rows partition(int n, int ranks, int rank) {
    const int extra = n % ranks;
    return {rank * (n / ranks) + std::min(rank, extra), n / ranks + (rank < extra)};
}

unsigned int initialSeed(size_t offset) {
    unsigned int seed = 42;
#ifdef __GLIBC__
    // glibc rand_r advances its 32-bit LCG three times per result.
    // Square the affine map to skip directly to this rank's first element.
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

template<class Path>
void relax(Distance* __restrict__ row, Path* __restrict__ path,
           const Distance* __restrict__ pivot, int k, int n) {
    const Distance toPivot = row[k];
    for (int j = 0; j < n; ++j) {
        const Distance candidate = toPivot + pivot[j];
        // A full-width mask lets the compiler vectorize 16-bit path updates.
        const Path mask = -static_cast<Path>(candidate < row[j]);
        path[j] ^= (path[j] ^ static_cast<Path>(k)) & mask;
        row[j] = std::min(row[j], candidate);
    }
}

template<class Path>
void floydWarshall(std::vector<Distance>& dist, std::vector<Path>& path,
                   int n, Rows local, int rank, int ranks) {
    // Limit serial work on the owner as the number of rows per rank shrinks.
    const int batch = std::clamp(n / ranks / 8, 1, 16);
    std::vector<Distance> pivots(size_t(batch) * n);
    for (int owner = 0; owner < ranks; ++owner) {
        const Rows block = partition(n, ranks, owner);
        const int end = block.first + block.count;
        for (int first = block.first; first < end; ) {
            const int count = std::min(batch, end - first);
            // Snapshot each pivot after all earlier pivots, before any later
            // ones. This preserves the original strict tie-breaking for paths.
            if (rank == owner) {
                for (int b = 0; b < count; ++b) {
                    const size_t offset = size_t(first + b - local.first) * n;
                    for (int a = 0; a < b; ++a) {
                        relax(dist.data() + offset, path.data() + offset,
                              pivots.data() + size_t(a) * n, first + a, n);
                    }
                    std::copy_n(dist.data() + offset, n, pivots.data() + size_t(b) * n);
                }
            }
            MPI_Bcast(pivots.data(), count * n, MPI_SHORT, owner, MPI_COMM_WORLD);

            for (int i = 0; i < local.count; ++i) {
                const size_t offset = size_t(i) * n;
                const int b = local.first + i - first;
                // Pivot rows already consumed earlier pivots. Their own
                // relaxation is a no-op because the diagonal is zero.
                const int start = (b >= 0 && b < count) ? b + 1 : 0;
                for (int a = start; a < count; ++a) {
                    relax(dist.data() + offset, path.data() + offset,
                          pivots.data() + size_t(a) * n, first + a, n);
                }
            }
            first += count;
        }
    }
}

bool validateResult(const std::vector<Distance>& dist, int n, Rows local,
                    int rank, int ranks) {
    // Each rank checks the triangle inequality for its own intermediate nodes.
    // Only the first ten source rows are needed on every rank.
    const int sample = std::min(n, 10);
    std::vector<Distance> source(n);
    int diagonal = n;
    for (int i = 0; i < local.count; ++i) {
        const int k = local.first + i;
        if (dist[size_t(i) * n + k] != 0) {
            diagonal = k;
            break;
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, &diagonal, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if (diagonal < n) {
        if (rank == 0)
            printf("Validation failed: diagonal element [%d,%d] is not zero\n", diagonal, diagonal);
        return false;
    }

    int owner = 0;
    for (int i = 0; i < sample; ++i) {
        while (i >= partition(n, ranks, owner + 1).first)
            ++owner;
        if (rank == owner)
            std::copy_n(dist.data() + size_t(i - local.first) * n, n, source.data());
        MPI_Bcast(source.data(), n, MPI_SHORT, owner, MPI_COMM_WORLD);
        // Encode (j,k) in scan order to report the original first failure.
        long long failure = 1LL * sample * n;
        for (int a = 0; a < local.count; ++a) {
            const int k = local.first + a;
            for (int j = 0; j < sample; ++j) {
                if (source[k] + dist[size_t(a) * n + j] < source[j])
                    failure = std::min(failure, 1LL * j * n + k);
            }
        }
        MPI_Allreduce(MPI_IN_PLACE, &failure, 1, MPI_LONG_LONG_INT, MPI_MIN, MPI_COMM_WORLD);
        if (failure < 1LL * sample * n) {
            if (rank == 0)
                printf("Validation failed: triangle inequality violated at [%d,%lld,%lld]\n",
                       i, failure / n, failure % n);
            return false;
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

// Use row units so MPI counts and displacements stay in range for large graphs.
std::vector<unsigned int> gatherDistances(const std::vector<Distance>& dist,
                                          int n, Rows local, int rank, int ranks) {
    std::vector<unsigned int> result;
    if (n == 0) return result;
    std::vector<int> counts(ranks), starts(ranks);
    std::vector<Distance> gathered;
    if (rank == 0) {
        gathered.resize(size_t(n) * n);
        for (int r = 0; r < ranks; ++r) {
            const Rows rows = partition(n, ranks, r);
            counts[r] = rows.count;
            starts[r] = rows.first;
        }
    }
    MPI_Datatype row;
    MPI_Type_contiguous(n, MPI_SHORT, &row);
    MPI_Type_commit(&row);
    MPI_Gatherv(dist.data(), local.count, row, gathered.data(), counts.data(),
                starts.data(), row, 0, MPI_COMM_WORLD);
    MPI_Type_free(&row);
    // The external hash includes the original unsigned int byte representation.
    result.assign(gathered.begin(), gathered.end());
    return result;
}

template<class Path>
void run(std::vector<Distance>& dist, int n, Rows local, int rank, int ranks) {
    std::vector<Path> path(dist.size());
    unsigned int seed = initialSeed(size_t(local.first) * n);
    for (int i = 0; i < local.count; ++i) {
        const size_t offset = size_t(i) * n;
        for (int j = 0; j < n; ++j) {
            dist[offset + j] = 1 + int(double(MAX_DISTANCE) * rand_r(&seed) / RAND_MAX);
        }
        dist[offset + local.first + i] = 0;
        std::fill_n(path.data() + offset, n, local.first + i);
    }

    if (rank == 0) printf("Computing shortest paths...\n");
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    floydWarshall(dist, path, n, local, rank, ranks);
    const double elapsed = MPI_Wtime() - start;
    double seconds = 0;
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        printf("Computation time: %ld ms\n", long(seconds * 1000));
        const double ops = double(n) * n * n;
        printf("Performance: %.3f GOPS\n", seconds > 0 ? ops / seconds / 1e9 : 0);
    }
}

int benchmark(int argc, char** argv, int rank, int ranks) {
    int numNodes = 512;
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
            if (rank == 0) printUsage(argv[0]);
            return 0;
        } else {
            if (rank == 0) printf("Unknown option: %s\n", argv[i]);
            if (rank == 0) printUsage(argv[0]);
            return 1;
        }
    }

    if (numNodes < 0) {
        if (rank == 0) fprintf(stderr, "Number of nodes must be nonnegative\n");
        return 1;
    }
    if (rank == 0) {
        printf("Floyd-Warshall All-Pairs Shortest Path Benchmark\n");
        printf("Number of nodes: %d\n", numNodes);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        printf("Initializing graph...\n");
    }

    const Rows local = partition(numNodes, ranks, rank);
    std::vector<Distance> dist(size_t(local.count) * numNodes);
    if (numNodes <= 65536)
        run<uint16_t>(dist, numNodes, local, rank, ranks);
    else
        run<unsigned int>(dist, numNodes, local, rank, ranks);

    if (printResults) {
        auto result = gatherDistances(dist, numNodes, local, rank, ranks);
        if (rank == 0) print_results_int(result, "DistanceMatrix");
    }
    if (validate) {
        if (rank == 0) printf("Validating result...\n");
        const bool valid = validateResult(dist, numNodes, local, rank, ranks);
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
    const int status = benchmark(argc, argv, rank, ranks);
    MPI_Finalize();
    return status;
}
