// QT Clustering Benchmark - MPI Parallel Version
//
// QT (Quality Threshold) clustering builds clusters by starting with a
// seed point and iteratively adding the closest point that keeps the
// cluster diameter below a threshold.  In each round every unclustered
// point is tried as a seed, the largest resulting candidate cluster is
// kept, and the process repeats on the remaining points.
//
// Parallelisation (distributed memory, MPI):
//   * Points are generated on rank 0 and broadcast once; every rank
//     holds a replicated read-only copy (N points, 16 bytes each).
//   * The expensive work -- trying all seeds of a round -- is split
//     across ranks with a cyclic (round-robin) assignment of the
//     unclustered seed list, which balances the very uneven per-seed
//     costs.  Each rank evaluates only its own seeds against the
//     replicated points and the (identical) clustered state.
//   * Per round the ranks AllGather their local best (seed, size),
//     pick the global winner deterministically (largest cardinality,
//     ties broken by smallest seed -- exactly the serial rule), and
//     the winner broadcasts its member list.  All ranks then apply
//     the identical update to the unclustered list, so no other
//     state needs to be communicated.  Communication per round is
//     O(P) small integers plus one broadcast of the winning cluster.
//   * Candidate generation uses incremental diameter tracking: for
//     each candidate we maintain max distance to the current members,
//     updated only against the newly added member (O(K*N) distances
//     instead of O(K^2*N)), dropping candidates that reach the
//     threshold since they can never become eligible again.  Distances
//     themselves are computed exactly as in the serial code
//     (sqrt of squared differences) and selection/tie-breaking scan
//     candidates in increasing index order with strict comparisons,
//     so results are bit-identical to the serial algorithm.  A
//     candidate is abandoned early when its size plus the number of
//     still-eligible points cannot beat the current local best.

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

        // For N <= 30 the expression above is always 0 and the serial
        // generator would never make progress; force one point per
        // group in that regime only (sequence unchanged for N > 30).
        if (group_cnt == 0 && N <= 30) {
            group_cnt = 1;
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

// Generate a candidate cluster starting from a seed point, using
// incremental max-distance tracking.  `unclustered` is the ascending
// list of points not yet assigned to any cluster (including the seed).
// `best_to_beat` is the cardinality to exceed: if this candidate can
// no longer exceed it, generation stops early and -1 is returned
// (its true cardinality is then <= best_to_beat, so the caller, which
// only accepts strict improvements, is unaffected).  On success the
// members are written to `members_scratch` (capacity >= N) in greedy
// addition order and the cardinality is returned.
//
// Equivalence with the serial definition: at each step the eligible
// set is exactly the unclustered, not-in-cluster points whose maximum
// distance to all current members is < threshold (a candidate whose
// running maximum reaches the threshold is dropped permanently, as
// the maximum can only grow).  The minimum running maximum is chosen,
// scanning in increasing index order with a strict comparison, i.e.
// ties go to the smallest index -- identical to the serial scan.
static inline int generateCandidateCluster(const int seed_point,
                                           const std::vector<int>& unclustered,
                                           const double* __restrict__ xs,
                                           const double* __restrict__ ys,
                                           const double threshold,
                                           const int best_to_beat,
                                           int* __restrict__ active,
                                           double* __restrict__ cur_max,
                                           int* __restrict__ members_scratch) {
    const double sx = xs[seed_point];
    const double sy = ys[seed_point];

    int active_sz = 0;
    for (const int cand : unclustered) {
        if (cand == seed_point) continue;
        const double dx = xs[cand] - sx;
        const double dy = ys[cand] - sy;
        const double d = std::sqrt(dx * dx + dy * dy);
        if (d < threshold) {
            cur_max[cand] = d;
            active[active_sz++] = cand;
        }
    }

    int members_sz = 0;
    members_scratch[members_sz++] = seed_point;

    while (active_sz > 0) {
        // Upper bound on final size: current members plus every
        // still-eligible point.  Cannot strictly improve -> prune.
        if (members_sz + active_sz <= best_to_beat) return -1;

        // Pick candidate minimising the resulting diameter growth:
        // smallest cur_max, ties to smallest index (active[] is in
        // increasing index order and compaction preserves it).
        int best_pos = 0;
        double best_val = cur_max[active[0]];
        for (int i = 1; i < active_sz; ++i) {
            const double v = cur_max[active[i]];
            if (v < best_val) {
                best_val = v;
                best_pos = i;
            }
        }

        const int chosen = active[best_pos];
        if (best_pos + 1 < active_sz) {
            std::memmove(active + best_pos, active + best_pos + 1,
                         static_cast<size_t>(active_sz - best_pos - 1) * sizeof(int));
        }
        --active_sz;
        members_scratch[members_sz++] = chosen;

        if (active_sz == 0) break;
        if (members_sz + active_sz <= best_to_beat) return -1;

        // Update running maxima against the newly added member only;
        // drop candidates that reach the threshold.
        const double cx = xs[chosen];
        const double cy = ys[chosen];
        int w = 0;
        for (int r = 0; r < active_sz; ++r) {
            const int cand = active[r];
            const double dx = xs[cand] - cx;
            const double dy = ys[cand] - cy;
            const double d = std::sqrt(dx * dx + dy * dy);
            const double m = cur_max[cand] > d ? cur_max[cand] : d;
            if (m < threshold) {
                active[w++] = cand;
                cur_max[cand] = m;
            }
        }
        active_sz = w;
    }

    return members_sz;
}

// Main QT clustering algorithm (MPI).  Points are replicated on all
// ranks; seed trials of each round are distributed cyclically.
std::vector<Cluster> qtClustering(const std::vector<Point>& points,
                                  const double threshold,
                                  const int rank,
                                  const int size,
                                  MPI_Comm comm) {
    const int N = static_cast<int>(points.size());

    // Split-coordinate arrays for contiguous, vectorisable access.
    std::vector<double> xs(N), ys(N);
    for (int i = 0; i < N; ++i) {
        xs[i] = points[i].x;
        ys[i] = points[i].y;
    }

    std::vector<int> unclustered;
    unclustered.reserve(N);
    for (int i = 0; i < N; ++i) unclustered.push_back(i);

    std::vector<Cluster> clusters;

    // Reused scratch buffers (avoid per-candidate allocation).
    std::vector<int> active(N);
    std::vector<double> cur_max(N);
    std::vector<int> cand_members(N);
    std::vector<int> local_best_members;
    std::vector<char> in_winning_cluster(N, 0);
    std::vector<int> all_pairs(2 * static_cast<size_t>(size));
    std::vector<int> winning_members;

    const double* xs_ptr = xs.data();
    const double* ys_ptr = ys.data();

    while (!unclustered.empty()) {
        // --- Local phase: evaluate this rank's cyclic share of seeds.
        int local_best_seed = -1;
        int local_best_card = -1;

        for (size_t idx = static_cast<size_t>(rank); idx < unclustered.size();
             idx += static_cast<size_t>(size)) {
            const int seed = unclustered[idx];
            const int card = generateCandidateCluster(
                seed, unclustered, xs_ptr, ys_ptr, threshold, local_best_card,
                active.data(), cur_max.data(), cand_members.data());
            if (card > local_best_card) {
                local_best_card = card;
                local_best_seed = seed;
                local_best_members.assign(cand_members.begin(),
                                          cand_members.begin() + card);
            }
        }

        // --- Global winner: largest cardinality, tie -> smallest seed.
        const int local_pair[2] = {local_best_seed, local_best_card};
        MPI_Allgather(local_pair, 2, MPI_INT, all_pairs.data(), 2, MPI_INT, comm);

        int global_seed = -1;
        int global_card = -1;
        int winner = -1;
        for (int r = 0; r < size; ++r) {
            const int s = all_pairs[2 * r];
            const int c = all_pairs[2 * r + 1];
            if (c > global_card ||
                (c == global_card && s >= 0 && (global_seed < 0 || s < global_seed))) {
                global_card = c;
                global_seed = s;
                winner = r;
            }
        }
        if (winner < 0 || global_card <= 0) break;  // no cluster can be formed

        // --- Broadcast the winning member list from its owner.
        MPI_Bcast(&global_card, 1, MPI_INT, winner, comm);
        winning_members.assign(static_cast<size_t>(global_card), 0);
        if (rank == winner) {
            std::copy(local_best_members.begin(), local_best_members.end(),
                      winning_members.begin());
        }
        MPI_Bcast(winning_members.data(), global_card, MPI_INT, winner, comm);

        Cluster cluster;
        cluster.seed_point = global_seed;
        cluster.members = winning_members;
        clusters.push_back(std::move(cluster));

        // Apply the identical update on every rank.
        for (const int m : winning_members) in_winning_cluster[m] = 1;
        std::vector<int> remaining;
        remaining.reserve(unclustered.size() - winning_members.size());
        for (const int idx : unclustered) {
            if (!in_winning_cluster[idx]) remaining.push_back(idx);
        }
        for (const int m : winning_members) in_winning_cluster[m] = 0;
        unclustered.swap(remaining);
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

    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    const bool is_root = (rank == 0);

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
            if (is_root) printUsage(argv[0]);
            MPI_Finalize();
            return 0;
        } else {
            if (is_root) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 1;
        }
    }

    if (num_points <= 0 || threshold <= 0.0) {
        if (is_root) {
            printf("Error: Invalid parameters (num_points=%d, threshold=%.2f)\n",
                   num_points, threshold);
        }
        MPI_Finalize();
        return 1;
    }

    if (is_root) {
        printf("QT Clustering Benchmark\n");
        printf("Number of points: %d\n", num_points);
        printf("Distance threshold: %.2f\n", threshold);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        fflush(stdout);
    }

    // Generate synthetic data on rank 0 and replicate it everywhere.
    std::vector<Point> points(static_cast<size_t>(num_points));
    if (is_root) generateSyntheticData(points, num_points);
    MPI_Bcast(points.data(), 2 * num_points, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // Perform QT clustering (timed on the critical path: barrier,
    // then the maximum per-rank elapsed time).
    MPI_Barrier(MPI_COMM_WORLD);
    auto cluster_start = std::chrono::high_resolution_clock::now();

    const std::vector<Cluster> clusters =
        qtClustering(points, threshold, rank, size, MPI_COMM_WORLD);

    auto cluster_end = std::chrono::high_resolution_clock::now();
    double local_time_sec =
        std::chrono::duration<double>(cluster_end - cluster_start).count();
    double cluster_time_sec = local_time_sec;
    MPI_Reduce(&local_time_sec, &cluster_time_sec, 1, MPI_DOUBLE, MPI_MAX, 0,
               MPI_COMM_WORLD);

    int exit_code = 0;

    if (is_root) {
        printf("Clustering time: %ld ms\n",
               static_cast<long>(cluster_time_sec * 1000.0));
        printf("Clusters found: %zu\n", clusters.size());

        int total_clustered = 0;
        int max_cluster_size = 0;
        for (size_t i = 0; i < clusters.size(); ++i) {
            const int sz = static_cast<int>(clusters[i].members.size());
            total_clustered += sz;
            max_cluster_size = std::max(max_cluster_size, sz);
        }

        const double avg_cluster_size = clusters.empty() ? 0.0 :
            static_cast<double>(total_clustered) / clusters.size();

        printf("Points clustered: %d / %d (%.1f%%)\n",
               total_clustered, num_points,
               100.0 * total_clustered / num_points);
        printf("Average cluster size: %.2f\n", avg_cluster_size);
        printf("Maximum cluster size: %d\n", max_cluster_size);

        const double clusters_per_sec = cluster_time_sec > 0.0 ?
            clusters.size() / cluster_time_sec : 0.0;
        const double points_per_sec = cluster_time_sec > 0.0 ?
            num_points / cluster_time_sec : 0.0;
        printf("Performance: %.1f clusters/s, %.1f points/s\n",
               clusters_per_sec, points_per_sec);
        fflush(stdout);
    }

    // Print results for external validation (identical on all ranks).
    if (printResults && is_root) {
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
        fflush(stdout);
    }

    // Validation computed on rank 0, verdict broadcast to all ranks.
    if (validate) {
        int valid_int = 1;
        if (is_root) {
            valid_int = validateClusters(clusters, points, threshold) ? 1 : 0;
        }
        MPI_Bcast(&valid_int, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (is_root) printf("Validation: %s\n", valid_int ? "PASSED" : "FAILED");
        exit_code = valid_int ? 0 : 1;
    }

    MPI_Finalize();
    return exit_code;
}
