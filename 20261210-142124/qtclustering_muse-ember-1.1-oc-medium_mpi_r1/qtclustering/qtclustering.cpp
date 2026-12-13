// QT Clustering Benchmark - MPI Parallel Version
//
// QT (Quality Threshold) clustering builds clusters by starting with a
// seed point and iteratively adding the closest point that maintains the
// cluster's diameter below a threshold.  In each round the best (largest)
// candidate cluster over all unclustered seeds is committed, and the
// process repeats with the remaining points.
//
// MPI parallelisation (distributed memory):
//   * Points (and the clustered/unclustered state) are replicated on every
//     rank: generating a candidate cluster needs distances to arbitrary
//     points, so replication is O(N) memory but avoids communication in
//     the inner loop.  Point coordinates are generated on rank 0 and
//     broadcast once.
//   * The expensive part of a round -- building a candidate cluster for
//     every unclustered seed -- is embarrassingly parallel over seeds.
//     Seeds are assigned cyclically (position mod world size), which
//     spreads spatially-correlated consecutive seeds across ranks.
//   * Per round, each rank reports its local best (cardinality, seed) via
//     one MPI_Allgather; every rank deterministically elects the winner
//     (largest cardinality, smallest seed on ties -- exactly the
//     sequential rule) and the owner broadcasts the winning member list
//     (one small MPI_Bcast).  All ranks then apply the identical update,
//     so the replicated state stays in sync with no extra communication.
//   * Communication is therefore O(world) small messages plus
//     O(cluster size) integers per round, independent of N, while the
//     O(seeds * N * cluster-size) work per round is divided by the
//     number of ranks.
//
// Exactness: candidate construction maintains, for every point, the
// maximum *squared* distance to the current members, updating it only
// against the newly added member (O(N) per added member instead of
// O(N * members)).  sqrt(max squared distance) equals the maximum of
// the individual (rounded) distances because correctly-rounded sqrt is
// monotone, so all "< threshold" and "closest" comparisons -- including
// tie behaviour (strict improvement, earliest index wins) -- are
// bit-identical to the sequential algorithm.  A point whose current
// max-distance already reaches the threshold can never be admitted
// later (the max only grows), so it is marked dead and skipped.
// A candidate whose optimistic upper bound (current members + still
// alive candidates) cannot exceed the incumbent best cardinality is
// abandoned early; this cannot change the winner.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include <mpi.h>

#include "../common/results_output.hpp"

static const double MAX_WIDTH = 20.0;
static const double MAX_HEIGHT = 20.0;

// Structure to represent a point in 2D space
struct Point {
    double x, y;
};

// Structure to represent a cluster
struct Cluster {
    std::vector<int> members;
    int seed_point;
};

// Generate synthetic 2D point data in clusters
void generateSyntheticData(std::vector<Point>& points, const int N, unsigned int seed = 42) {
    auto frand = [&seed]() mutable { return rand_r(&seed) / static_cast<double>(RAND_MAX); };

    const double min_dim = std::min(MAX_WIDTH, MAX_HEIGHT);
    int count = 0;

    while (count < N) {
        const double cntr_x = frand() * MAX_WIDTH;
        const double cntr_y = frand() * MAX_HEIGHT;
        const double R = frand() * min_dim / 2.0;
        int group_cnt = static_cast<int>(frand() * (N / 30.0));

        if (group_cnt > (N - count)) {
            group_cnt = N - count;
        }

        while (group_cnt > 0) {
            const double sign = (frand() < 0.5) ? -1.0 : 1.0;
            const double r = frand() * R;
            const double dx = (2.0 * frand() - 1.0) * r;
            const double dy = std::sqrt(r * r - dx * dx) * sign;
            const double x = cntr_x + dx;
            const double y = cntr_y + dy;

            if (x < 0 || x > MAX_WIDTH || y < 0 || y > MAX_HEIGHT) {
                continue;
            }

            points[count] = {x, y};
            count++;
            group_cnt--;
        }
    }
}

// Calculate Euclidean distance between two points
inline double distance(const Point& p1, const Point& p2) {
    double dx = p1.x - p2.x;
    double dy = p1.y - p2.y;
    return std::sqrt(dx * dx + dy * dy);
}

// Reusable scratch space for candidate-cluster construction (one per rank).
struct Scratch {
    std::vector<double> curSq;            // max squared distance to members
    std::vector<unsigned char> alive;     // may still join this candidate
    std::vector<unsigned char> inCluster; // member of current candidate
    std::vector<int> members;             // members, in order added
};

// Build the greedy candidate cluster for one seed, exactly as the
// sequential algorithm does.  If an upper bound on the final size is
// <= pruneLimit, the candidate cannot improve on the incumbent and -1
// is returned (its members are discarded by the caller).  Otherwise the
// member list is left in scratch.members and its size is returned.
inline int generateCandidateCluster(const int seed_point,
                                    const unsigned char* __restrict__ clustered,
                                    const double* __restrict__ xs,
                                    const double* __restrict__ ys,
                                    const double threshold,
                                    const double thresholdSqCheck,
                                    const int point_count,
                                    const int pruneLimit,
                                    Scratch& sc) {
    double* __restrict__ curSq = sc.curSq.data();
    unsigned char* __restrict__ alive = sc.alive.data();
    unsigned char* __restrict__ inCluster = sc.inCluster.data();
    std::vector<int>& members = sc.members;
    members.clear();

    const double sx = xs[seed_point];
    const double sy = ys[seed_point];

    inCluster[seed_point] = 1;
    members.push_back(seed_point);

    // Initialise max-squared-distance to {seed} for every live point.
    int aliveCount = 0;
    for (int j = 0; j < point_count; ++j) {
        if (clustered[j] || j == seed_point) {
            alive[j] = 0;
            curSq[j] = 0.0;
            continue;
        }
        const double dx = xs[j] - sx;
        const double dy = ys[j] - sy;
        const double sq = dx * dx + dy * dy;
        curSq[j] = sq;
        if (sq >= thresholdSqCheck) {
            // Near/above the threshold: confirm with an exact sqrt
            // (such a point can never be admitted once at/over it).
            alive[j] = (std::sqrt(sq) < threshold) ? 1 : 0;
        } else {
            alive[j] = 1;
        }
        aliveCount += alive[j];
    }

    int result = -1;
    for (;;) {
        // Optimistic bound: even admitting every alive point could not
        // beat the incumbent (and a tie keeps the earlier seed).
        if (static_cast<int>(members.size()) + aliveCount <= pruneLimit) {
            break;
        }

        // Closest admissible point: smallest max-distance, earliest
        // index on ties (strict <), exactly as sequential scan.
        int best = -1;
        double bestDist = std::numeric_limits<double>::max();
        for (int j = 0; j < point_count; ++j) {
            if (!alive[j]) continue;  // clustered, in-cluster, or dead
            const double d = std::sqrt(curSq[j]);
            if (d < threshold && d < bestDist) {
                bestDist = d;
                best = j;
            }
        }
        if (best < 0) {
            result = static_cast<int>(members.size());
            break;
        }

        // Admit best; update every other alive point's max distance.
        inCluster[best] = 1;
        members.push_back(best);
        alive[best] = 0;
        --aliveCount;

        const double bx = xs[best];
        const double by = ys[best];
        for (int j = 0; j < point_count; ++j) {
            if (!alive[j]) continue;
            const double dx = xs[j] - bx;
            const double dy = ys[j] - by;
            const double sq = dx * dx + dy * dy;
            if (sq > curSq[j]) {
                curSq[j] = sq;
                if (sq >= thresholdSqCheck && std::sqrt(sq) >= threshold) {
                    alive[j] = 0;
                    --aliveCount;
                }
            }
        }
    }

    for (int m : members) inCluster[m] = 0;
    return result;
}

// Main QT clustering algorithm, with the per-round seed search split
// cyclically over MPI ranks.  All ranks hold identical replicated
// state (points, clustered flags, unclustered list, chosen clusters).
std::vector<Cluster> qtClustering(const std::vector<double>& xs,
                                  const std::vector<double>& ys,
                                  const double threshold,
                                  const int rank,
                                  const int worldSize) {
    const int N = static_cast<int>(xs.size());
    const double thresholdSq = threshold * threshold;
    // Points at/above this squared distance get an exact sqrt check;
    // points below it are certainly within threshold.  (1-1e-9 leaves
    // a margin far above any rounding error.)
    const double thresholdSqCheck = thresholdSq * (1.0 - 1e-9);

    std::vector<unsigned char> clustered(N, 0);
    std::vector<int> unclustered(N);
    for (int i = 0; i < N; ++i) unclustered[i] = i;
    std::vector<Cluster> clusters;

    Scratch sc;
    sc.curSq.assign(N, 0.0);
    sc.alive.assign(N, 0);
    sc.inCluster.assign(N, 0);
    sc.members.reserve(1024);

    std::vector<int> bestMembers;
    std::vector<int> gathered(2 * worldSize);

    while (!unclustered.empty()) {
        // --- Local search over this rank's cyclic share of seeds. ---
        // Seeds are processed in batches; after each batch the current
        // local incumbents are allgathered so every rank can prune
        // candidates against the *global* incumbent, not just its own.
        // A candidate is abandoned only when it provably cannot change
        // the winner (its upper bound is below the global cardinality,
        // or equal to it with a larger seed, or it cannot beat the
        // local incumbent).  The rank owning the global incumbent
        // always retains its members, so the final election below is
        // unaffected.  All ranks run the same number of batches.
        int localBestCard = -1;
        int localBestSeed = -1;
        bestMembers.clear();

        int globalBestCard = -1;
        int globalBestSeed = -1;
        int owner = -1;

        const size_t U = unclustered.size();
        const size_t myCount =
            (U > static_cast<size_t>(rank))
                ? (U - 1 - static_cast<size_t>(rank)) / worldSize + 1
                : 0;
        const size_t maxCount = (U + worldSize - 1) / worldSize;
        const size_t BATCH = 64;
        const size_t batches = (maxCount + BATCH - 1) / BATCH;

        for (size_t batch = 0; batch < batches; ++batch) {
            const size_t k0 = batch * BATCH;
            const size_t k1 = std::min(k0 + BATCH, myCount);
            for (size_t k = k0; k < k1; ++k) {
                const int seed =
                    unclustered[static_cast<size_t>(rank) +
                                k * static_cast<size_t>(worldSize)];
                int limit = localBestCard;
                if (globalBestSeed >= 0) {
                    const int glimit = (seed < globalBestSeed)
                                           ? globalBestCard - 1
                                           : globalBestCard;
                    if (glimit > limit) limit = glimit;
                }
                const int card = generateCandidateCluster(
                    seed, clustered.data(), xs.data(), ys.data(),
                    threshold, thresholdSqCheck, N, limit, sc);
                if (card > localBestCard) {
                    localBestCard = card;
                    localBestSeed = seed;
                    bestMembers = sc.members;
                }
            }

            const int localPack[2] = {localBestCard, localBestSeed};
            MPI_Allgather(localPack, 2, MPI_INT, gathered.data(), 2, MPI_INT,
                          MPI_COMM_WORLD);
            globalBestCard = -1;
            globalBestSeed = -1;
            owner = -1;
            for (int r = 0; r < worldSize; ++r) {
                const int card = gathered[2 * r];
                const int seed = gathered[2 * r + 1];
                if (seed < 0) continue;
                if (card > globalBestCard ||
                    (card == globalBestCard && seed < globalBestSeed)) {
                    globalBestCard = card;
                    globalBestSeed = seed;
                    owner = r;
                }
            }
        }
        if (owner < 0) break;  // no candidate anywhere

        // --- Broadcast the winning cluster's members. ---
        int bestSize = (rank == owner) ? static_cast<int>(bestMembers.size()) : 0;
        MPI_Bcast(&bestSize, 1, MPI_INT, owner, MPI_COMM_WORLD);
        std::vector<int> winner(bestSize);
        if (rank == owner) winner = bestMembers;
        if (bestSize > 0) {
            MPI_Bcast(winner.data(), bestSize, MPI_INT, owner, MPI_COMM_WORLD);
        }

        Cluster cluster;
        cluster.seed_point = globalBestSeed;
        cluster.members = winner;
        clusters.push_back(std::move(cluster));

        for (int m : winner) clustered[m] = 1;

        // Drop clustered points from the unclustered list (ascending
        // order is preserved, matching the sequential algorithm).
        size_t kept = 0;
        for (size_t i = 0; i < unclustered.size(); ++i) {
            if (!clustered[unclustered[i]]) {
                unclustered[kept++] = unclustered[i];
            }
        }
        unclustered.resize(kept);
    }

    return clusters;
}

// Validation: check that clusters satisfy the QT clustering properties
bool validateClusters(const std::vector<Cluster>& clusters,
                      const std::vector<Point>& points,
                      const double threshold) {
    bool valid = true;

    printf("Validating clusters:\n");

    for (size_t c = 0; c < clusters.size(); ++c) {
        const auto& cluster = clusters[c];
        double max_diameter = 0.0;

        for (size_t i = 0; i < cluster.members.size(); ++i) {
            for (size_t j = i + 1; j < cluster.members.size(); ++j) {
                const double dist = distance(points[cluster.members[i]],
                                             points[cluster.members[j]]);
                max_diameter = std::max(max_diameter, dist);
            }
        }

        if (c < 10) {
            printf("  Cluster %zu: size=%zu, seed=%d, diameter=%.4f\n",
                   c, cluster.members.size(), cluster.seed_point, max_diameter);
        }

        if (max_diameter > threshold * 1.001) {
            printf("ERROR: Cluster %zu has diameter %.4f > threshold %.4f\n",
                   c, max_diameter, threshold);
            valid = false;
        }
    }

    std::vector<int> membership(points.size(), -1);
    for (size_t c = 0; c < clusters.size(); ++c) {
        for (size_t i = 0; i < clusters[c].members.size(); ++i) {
            const int member = clusters[c].members[i];
            if (membership[member] >= 0) {
                printf("ERROR: Point %d appears in multiple clusters (%d and %zu)\n",
                       member, membership[member], c);
                valid = false;
            }
            membership[member] = static_cast<int>(c);
        }
    }

    int clustered_count = 0;
    for (size_t i = 0; i < membership.size(); ++i) {
        if (membership[i] >= 0) clustered_count++;
    }

    printf("Total points: %zu, Clustered: %d, Unclustered: %zu\n",
           points.size(), clustered_count, points.size() - clustered_count);

    return valid;
}

void printUsage(const char* progName) {
    printf("Usage: %s [options]\n", progName);
    printf("Options:\n");
    printf("  -n <num>     Number of points (default: 1000)\n");
    printf("  -t <float>   Distance threshold for clustering (default: 2.0)\n");
    printf("  -v           Enable validation\n");
    printf("  -r           Print results for external validation\n");
    printf("  -h           Show this help message\n");
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, worldSize = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &worldSize);
    const bool isRoot = (rank == 0);

    int num_points = 1000;
    double threshold = 2.0;
    bool validate = false;
    bool printResults = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            num_points = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-t") == 0 && i + 1 < argc) {
            threshold = atof(argv[++i]);
        } else if (strcmp(argv[i], "-v") == 0) {
            validate = true;
        } else if (strcmp(argv[i], "-r") == 0) {
            printResults = true;
        } else if (strcmp(argv[i], "-h") == 0) {
            if (isRoot) printUsage(argv[0]);
            MPI_Finalize();
            return 0;
        } else {
            if (isRoot) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 1;
        }
    }

    if (num_points <= 0 || threshold <= 0.0) {
        if (isRoot) {
            printf("Error: Invalid parameters (num_points=%d, threshold=%.2f)\n",
                   num_points, threshold);
        }
        MPI_Finalize();
        return 1;
    }

    if (isRoot) {
        printf("QT Clustering Benchmark\n");
        printf("Number of points: %d\n", num_points);
        printf("Distance threshold: %.2f\n", threshold);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // Generate points on rank 0 (identical deterministic sequence) and
    // broadcast coordinates once; every rank then works on the same data.
    std::vector<double> xs(num_points), ys(num_points);
    if (isRoot) {
        std::vector<Point> points(num_points);
        generateSyntheticData(points, num_points);
        for (int i = 0; i < num_points; ++i) {
            xs[i] = points[i].x;
            ys[i] = points[i].y;
        }
    }
    MPI_Bcast(xs.data(), num_points, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(ys.data(), num_points, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    auto cluster_start = std::chrono::high_resolution_clock::now();

    const std::vector<Cluster> clusters =
        qtClustering(xs, ys, threshold, rank, worldSize);

    MPI_Barrier(MPI_COMM_WORLD);
    auto cluster_end = std::chrono::high_resolution_clock::now();
    const long local_cluster_time = std::chrono::duration_cast<std::chrono::milliseconds>(
        cluster_end - cluster_start).count();
    long cluster_time = 0;
    MPI_Reduce(&local_cluster_time, &cluster_time, 1, MPI_LONG, MPI_MAX,
               0, MPI_COMM_WORLD);
    const double time_sec = cluster_time / 1000.0;

    int exitCode = 0;
    if (isRoot) {
        printf("Clustering time: %ld ms\n", cluster_time);
        printf("Clusters found: %zu\n", clusters.size());

        int total_clustered = 0;
        int max_cluster_size = 0;
        for (size_t i = 0; i < clusters.size(); ++i) {
            const int size = static_cast<int>(clusters[i].members.size());
            total_clustered += size;
            max_cluster_size = std::max(max_cluster_size, size);
        }

        const double avg_cluster_size = clusters.empty() ? 0.0 :
            static_cast<double>(total_clustered) / clusters.size();

        printf("Points clustered: %d / %d (%.1f%%)\n",
               total_clustered, num_points,
               100.0 * total_clustered / num_points);
        printf("Average cluster size: %.2f\n", avg_cluster_size);
        printf("Maximum cluster size: %d\n", max_cluster_size);

        const double clusters_per_sec = time_sec > 0.0 ? clusters.size() / time_sec : 0.0;
        const double points_per_sec = time_sec > 0.0 ? num_points / time_sec : 0.0;
        printf("Performance: %.1f clusters/s, %.1f points/s\n",
               clusters_per_sec, points_per_sec);

        if (printResults) {
            std::vector<double> membershipData;
            membershipData.reserve(num_points);
            std::vector<int> membership(num_points, -1);
            for (size_t c = 0; c < clusters.size(); ++c) {
                for (size_t i = 0; i < clusters[c].members.size(); ++i) {
                    membership[clusters[c].members[i]] = static_cast<int>(c);
                }
            }
            for (int m : membership) {
                membershipData.push_back(static_cast<double>(m));
            }
            print_results(membershipData, "ClusterMembership");
        }

        if (validate) {
            std::vector<Point> points(num_points);
            for (int i = 0; i < num_points; ++i) points[i] = {xs[i], ys[i]};
            const bool valid = validateClusters(clusters, points, threshold);
            printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
            exitCode = valid ? 0 : 1;
        }
    }
    MPI_Bcast(&exitCode, 1, MPI_INT, 0, MPI_COMM_WORLD);

    MPI_Finalize();
    return exitCode;
}
