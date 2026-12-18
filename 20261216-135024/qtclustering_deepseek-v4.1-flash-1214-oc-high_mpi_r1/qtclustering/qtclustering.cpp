// QT Clustering Benchmark - MPI Parallel Version
//
// QT (Quality Threshold) clustering is an algorithm that builds clusters
// by starting with a seed point and iteratively adding the closest point
// that maintains the cluster's diameter below a threshold.
//
// Parallelization: each MPI rank evaluates a disjoint subset of the
// currently unclustered seed points. The best candidate cluster is chosen
// collectively using a deterministic tie-break (cardinality, then lowest
// seed index), matching the sequential semantics exactly.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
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
        // Create group_cnt points within a circle of radius R
        // around center point (cntr_x, cntr_y)
        const double cntr_x = frand() * MAX_WIDTH;
        const double cntr_y = frand() * MAX_HEIGHT;
        const double R = frand() * min_dim / 2.0;
        int group_cnt = static_cast<int>(frand() * (N / 30.0));

        // Make sure we don't make more points than we need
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

// Find the closest unclustered point to the current cluster that maintains diameter < threshold
// Returns -1 if no such point exists
int findClosestPoint(const std::vector<int>& cluster_members,
                     const std::vector<int>& candidates,
                     const std::vector<uint64_t>& in_cluster_stamp,
                     const uint64_t stamp,
                     const std::vector<Point>& points,
                     const double threshold) {
    int closest_point = -1;
    double min_diameter = std::numeric_limits<double>::max();

    // Try each unclustered point as a candidate (ascending point index order)
    for (size_t ci = 0; ci < candidates.size(); ++ci) {
        const int candidate = candidates[ci];
        // Skip if already in this cluster
        if (in_cluster_stamp[candidate] == stamp) continue;

        const Point& pc = points[candidate];
        // Calculate the maximum squared distance from candidate to all cluster members
        double max_dist_sq = 0.0;
        for (size_t i = 0; i < cluster_members.size(); ++i) {
            const Point& pm = points[cluster_members[i]];
            const double dx = pc.x - pm.x;
            const double dy = pc.y - pm.y;
            const double dist_sq = dx * dx + dy * dy;
            if (dist_sq > max_dist_sq) max_dist_sq = dist_sq;
        }
        const double max_dist = std::sqrt(max_dist_sq);

        // If adding this point keeps diameter below threshold and is better than current best
        if (max_dist < threshold && max_dist < min_diameter) {
            min_diameter = max_dist;
            closest_point = candidate;
        }
    }

    return closest_point;
}

// Generate a candidate cluster starting from a seed point
// Returns the cardinality (size) of the cluster
int generateCandidateCluster(const int seed_point,
                             const std::vector<int>& candidates,
                             const std::vector<Point>& points,
                             const double threshold,
                             const int point_count,
                             std::vector<uint64_t>& in_cluster_stamp,
                             uint64_t stamp,
                             std::vector<int>* cluster_members = nullptr) {
    std::vector<int> members;
    members.reserve(32);

    // Add seed point
    in_cluster_stamp[seed_point] = stamp;
    members.push_back(seed_point);

    // Iteratively add closest points
    while (static_cast<int>(members.size()) < point_count) {
        // Find closest point to current cluster that maintains diameter < threshold
        const int closest = findClosestPoint(members, candidates, in_cluster_stamp, stamp,
                                             points, threshold);

        if (closest < 0) break; // No more points can be added

        in_cluster_stamp[closest] = stamp;
        members.push_back(closest);
    }

    // Copy members if requested
    if (cluster_members) {
        *cluster_members = std::move(members);
    }

    return cluster_members ? static_cast<int>(cluster_members->size())
                           : static_cast<int>(members.size());
}

// Main QT clustering algorithm (MPI distributed over seed points)
std::vector<Cluster> qtClustering(const std::vector<Point>& points,
                                  const double threshold) {
    int rank = 0;
    int world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    const int N = static_cast<int>(points.size());
    std::vector<unsigned char> clustered(N, 0);
    std::vector<int> unclustered_indices(N);
    std::iota(unclustered_indices.begin(), unclustered_indices.end(), 0);
    std::vector<Cluster> clusters;

    // Stamp array avoids O(N) reinitialization for every candidate cluster
    std::vector<uint64_t> in_cluster_stamp(N, 0);
    uint64_t stamp_counter = 0;

    std::vector<uint64_t> all_keys(world_size);
    std::vector<int> candidate_members;
    std::vector<int> best_members;

    // Main clustering loop
    while (!unclustered_indices.empty()) {
        int local_best_card = -1;
        int local_best_seed = std::numeric_limits<int>::max();
        std::vector<int> local_best_members;

        // Each rank evaluates a cyclic subset of unclustered seeds
        for (size_t i = static_cast<size_t>(rank); i < unclustered_indices.size();
             i += static_cast<size_t>(world_size)) {
            const int seed = unclustered_indices[i];
            if (clustered[seed]) continue;

            ++stamp_counter;
            const int cardinality = generateCandidateCluster(
                seed, unclustered_indices, points, threshold, N,
                in_cluster_stamp, stamp_counter, &candidate_members);

            if (cardinality > local_best_card ||
                (cardinality == local_best_card && seed < local_best_seed)) {
                local_best_card = cardinality;
                local_best_seed = seed;
                local_best_members.swap(candidate_members);
            }
        }

        // Pack (cardinality, -seed) into a single comparable key so that the
        // maximum key selects highest cardinality and, on ties, lowest seed.
        uint64_t local_key = 0;
        if (local_best_card >= 0) {
            local_key = (static_cast<uint64_t>(static_cast<uint32_t>(local_best_card)) << 32) |
                        static_cast<uint64_t>(UINT32_MAX - static_cast<uint32_t>(local_best_seed));
        }

        MPI_Allgather(&local_key, 1, MPI_UINT64_T,
                      all_keys.data(), 1, MPI_UINT64_T, MPI_COMM_WORLD);

        int winner = -1;
        uint64_t best_key = 0;
        for (int r = 0; r < world_size; ++r) {
            if (all_keys[r] > best_key) {
                best_key = all_keys[r];
                winner = r;
            }
        }

        if (winner < 0) {
            // No more clusters can be formed
            break;
        }

        // Broadcast the winning candidate cluster from its owning rank
        int member_count = (rank == winner) ? static_cast<int>(local_best_members.size()) : 0;
        MPI_Bcast(&member_count, 1, MPI_INT, winner, MPI_COMM_WORLD);

        best_members.resize(member_count);
        if (rank == winner && member_count > 0) {
            std::memcpy(best_members.data(), local_best_members.data(),
                        static_cast<size_t>(member_count) * sizeof(int));
        }
        if (member_count > 0) {
            MPI_Bcast(best_members.data(), member_count, MPI_INT, winner, MPI_COMM_WORLD);
        }

        int best_seed = (rank == winner) ? local_best_seed : -1;
        MPI_Bcast(&best_seed, 1, MPI_INT, winner, MPI_COMM_WORLD);

        Cluster cluster;
        cluster.seed_point = best_seed;
        cluster.members = best_members;
        clusters.push_back(std::move(cluster));

        // Mark all members as clustered
        for (int m : best_members) {
            clustered[m] = 1;
        }

        // Remove clustered points from unclustered list
        unclustered_indices.erase(
            std::remove_if(unclustered_indices.begin(), unclustered_indices.end(),
                           [&clustered](int idx) { return clustered[idx] != 0; }),
            unclustered_indices.end());
    }

    return clusters;
}

// Validation: check that clusters satisfy the QT clustering properties
bool validateClusters(const std::vector<Cluster>& clusters,
                      const std::vector<Point>& points,
                      const double threshold) {
    bool valid = true;

    printf("Validating clusters:\n");

    // Check each cluster
    for (size_t c = 0; c < clusters.size(); ++c) {
        const auto& cluster = clusters[c];
        double max_diameter = 0.0;

        // Check diameter (max distance between any two points)
        for (size_t i = 0; i < cluster.members.size(); ++i) {
            for (size_t j = i + 1; j < cluster.members.size(); ++j) {
                const double dist = distance(points[cluster.members[i]],
                                             points[cluster.members[j]]);
                max_diameter = std::max(max_diameter, dist);
            }
        }

        if (c < 10) { // Print first 10 clusters
            printf("  Cluster %zu: size=%zu, seed=%d, diameter=%.4f\n",
                   c, cluster.members.size(), cluster.seed_point, max_diameter);
        }

        // Validate diameter is within threshold
        if (max_diameter > threshold * 1.001) { // Allow small numerical error
            printf("ERROR: Cluster %zu has diameter %.4f > threshold %.4f\n",
                   c, max_diameter, threshold);
            valid = false;
        }
    }

    // Check for duplicate memberships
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

    // Count clustered points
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

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    int num_points = 1000;
    double threshold = 2.0;
    bool validate = false;
    bool printResults = false;

    // Parse command line arguments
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
            if (rank == 0) printUsage(argv[0]);
            MPI_Finalize();
            return 0;
        } else {
            if (rank == 0) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 1;
        }
    }

    if (num_points <= 0 || threshold <= 0.0) {
        if (rank == 0) {
            printf("Error: Invalid parameters (num_points=%d, threshold=%.2f)\n",
                   num_points, threshold);
        }
        MPI_Finalize();
        return 1;
    }

    if (rank == 0) {
        printf("QT Clustering Benchmark\n");
        printf("Number of points: %d\n", num_points);
        printf("Distance threshold: %.2f\n", threshold);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // Generate synthetic data (deterministic, identical on every rank)
    std::vector<Point> points(num_points);
    generateSyntheticData(points, num_points);

    // Perform QT clustering
    MPI_Barrier(MPI_COMM_WORLD);
    auto cluster_start = std::chrono::high_resolution_clock::now();

    const std::vector<Cluster> clusters = qtClustering(points, threshold);

    MPI_Barrier(MPI_COMM_WORLD);
    auto cluster_end = std::chrono::high_resolution_clock::now();
    auto cluster_time = std::chrono::duration_cast<std::chrono::milliseconds>(
        cluster_end - cluster_start);
    const long local_cluster_ms = cluster_time.count();
    long max_cluster_ms = 0;
    MPI_Reduce(&local_cluster_ms, &max_cluster_ms, 1, MPI_LONG, MPI_MAX, 0,
               MPI_COMM_WORLD);
    cluster_time = std::chrono::milliseconds(max_cluster_ms);

    if (rank == 0) {
        printf("Clustering time: %ld ms\n", cluster_time.count());
        printf("Clusters found: %zu\n", clusters.size());

        // Calculate statistics and performance metrics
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

        // Performance metrics
        const double time_sec = cluster_time.count() / 1000.0;
        const double clusters_per_sec = clusters.size() / time_sec;
        const double points_per_sec = num_points / time_sec;
        printf("Performance: %.1f clusters/s, %.1f points/s\n",
               clusters_per_sec, points_per_sec);

        // Print results for external validation
        if (printResults) {
            // Serialize cluster membership for hashing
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

    }

    int result = 0;
    if (rank == 0 && validate) {
        const bool valid = validateClusters(clusters, points, threshold);

        if (valid) {
            printf("Validation: PASSED\n");
        } else {
            printf("Validation: FAILED\n");
            result = 1;
        }
    }

    MPI_Bcast(&result, 1, MPI_INT, 0, MPI_COMM_WORLD);

    MPI_Finalize();
    return result;
}
