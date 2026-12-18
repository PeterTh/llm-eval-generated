// QT Clustering Benchmark - MPI Parallel Version
//
// QT (Quality Threshold) clustering is an algorithm that builds clusters
// by starting with a seed point and iteratively adding the closest point
// that maintains the cluster's diameter below a threshold.

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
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

// Generate a candidate cluster starting from a seed point.
// Uses incremental maintenance of the maximum distance from each candidate
// to the members of the growing cluster. This produces exactly the same
// sequence of members as the naive implementation while avoiding recomputing
// distances on every iteration.
template <bool UseMatrix>
int generateCandidateCluster(const int seed_point,
                              const std::vector<int>& unclustered_indices,
                              const std::vector<Point>& points,
                              const double* dist_matrix,
                              const int point_count,
                              const double threshold,
                              std::vector<double>& max_dist,
                              std::vector<int>& stamp,
                              int& generation,
                              std::vector<int>& members) {
    members.clear();
    members.reserve(64);
    members.push_back(seed_point);

    const int gen = generation++;
    stamp[seed_point] = gen;

    auto getDist = [&](int a, int b) -> double {
        if constexpr (UseMatrix) {
            return dist_matrix[static_cast<size_t>(a) * point_count + b];
        } else {
            return distance(points[a], points[b]);
        }
    };

    double min_diameter = std::numeric_limits<double>::max();
    int closest_point = -1;

    // First member is the seed point; initialize max distances and find the
    // first point to add.
    for (const int candidate : unclustered_indices) {
        if (candidate == seed_point) continue;
        const double d = getDist(seed_point, candidate);
        max_dist[candidate] = d;
        if (d < threshold && d < min_diameter) {
            min_diameter = d;
            closest_point = candidate;
        }
    }

    while (static_cast<int>(members.size()) < point_count) {
        if (closest_point < 0) break;

        const int new_member = closest_point;
        members.push_back(new_member);
        stamp[new_member] = gen;

        if (static_cast<int>(members.size()) >= point_count) break;

        double next_min_diameter = std::numeric_limits<double>::max();
        int next_closest = -1;

        // Update candidate max distances using the newly added member and,
        // in the same pass, select the next closest valid point.
        for (const int candidate : unclustered_indices) {
            if (stamp[candidate] == gen) continue;

            const double d = getDist(new_member, candidate);
            double md = max_dist[candidate];
            if (d > md) {
                md = d;
                max_dist[candidate] = md;
            }

            if (md < threshold && md < next_min_diameter) {
                next_min_diameter = md;
                next_closest = candidate;
            }
        }

        closest_point = next_closest;
    }

    return static_cast<int>(members.size());
}

template <bool UseMatrix>
std::vector<Cluster> qtClusteringMPI(const std::vector<Point>& points,
                                     const double threshold,
                                     const double* dist_matrix,
                                     const int rank,
                                     const int world_size) {
    const int N = static_cast<int>(points.size());
    std::vector<unsigned char> clustered(N, 0);
    std::vector<int> unclustered_indices(N);
    std::iota(unclustered_indices.begin(), unclustered_indices.end(), 0);
    std::vector<Cluster> clusters;

    std::vector<double> max_dist(N, 0.0);
    std::vector<int> stamp(N, 0);
    int generation = 1;

    std::vector<int> temp_members;
    std::vector<int> local_best_members;
    std::vector<int> best_members;

    while (!unclustered_indices.empty()) {
        int local_best_cardinality = -1;
        int local_best_seed = -1;
        local_best_members.clear();

        const int U = static_cast<int>(unclustered_indices.size());

        // Distribute candidate seeds cyclically across ranks.
        for (int i = rank; i < U; i += world_size) {
            const int seed = unclustered_indices[i];

            const int cardinality = generateCandidateCluster<UseMatrix>(
                seed, unclustered_indices, points, dist_matrix, N, threshold,
                max_dist, stamp, generation, temp_members);

            if (cardinality > local_best_cardinality) {
                local_best_cardinality = cardinality;
                local_best_seed = seed;
                local_best_members = temp_members;
            }
        }

        int global_max_cardinality = -1;
        MPI_Allreduce(&local_best_cardinality, &global_max_cardinality, 1,
                      MPI_INT, MPI_MAX, MPI_COMM_WORLD);

        // Tie-break by smaller seed index (equivalent to first seed in the
        // ascending unclustered order, as in the sequential implementation).
        struct {
            int seed;
            int rank;
        } in_pair, out_pair;

        if (local_best_cardinality == global_max_cardinality && local_best_seed >= 0) {
            in_pair.seed = local_best_seed;
            in_pair.rank = rank;
        } else {
            in_pair.seed = INT_MAX;
            in_pair.rank = INT_MAX;
        }

        MPI_Allreduce(&in_pair, &out_pair, 1, MPI_2INT, MPI_MINLOC, MPI_COMM_WORLD);

        const int best_seed = out_pair.seed;
        const int owner_rank = out_pair.rank;
        const int best_size = global_max_cardinality;

        if (best_size <= 0 || best_seed < 0) {
            break;
        }

        best_members.resize(best_size);
        if (rank == owner_rank) {
            std::copy(local_best_members.begin(), local_best_members.begin() + best_size,
                      best_members.begin());
        }
        MPI_Bcast(best_members.data(), best_size, MPI_INT, owner_rank, MPI_COMM_WORLD);

        Cluster cluster;
        cluster.seed_point = best_seed;
        cluster.members.swap(best_members);
        clusters.push_back(std::move(cluster));

        const std::vector<int>& members = clusters.back().members;
        for (const int member : members) {
            clustered[member] = 1;
        }

        // Remove clustered points while preserving ascending order.
        size_t write = 0;
        for (const int idx : unclustered_indices) {
            if (!clustered[idx]) {
                unclustered_indices[write++] = idx;
            }
        }
        unclustered_indices.resize(write);
    }

    return clusters;
}

// Find the closest unclustered point to the current cluster that maintains diameter < threshold
// Returns -1 if no such point exists (kept for reference/compatibility)
int findClosestPoint(const std::vector<int>& cluster_members,
                     const std::vector<bool>& clustered,
                     const std::vector<bool>& in_cluster,
                     const std::vector<Point>& points,
                     const double threshold,
                     const int point_count) {
    int closest_point = -1;
    double min_diameter = std::numeric_limits<double>::max();

    for (int candidate = 0; candidate < point_count; ++candidate) {
        if (clustered[candidate] || in_cluster[candidate]) continue;

        double max_dist = 0.0;
        for (size_t i = 0; i < cluster_members.size(); ++i) {
            const int member = cluster_members[i];
            const double dist = distance(points[candidate], points[member]);
            max_dist = std::max(max_dist, dist);
        }

        if (max_dist < threshold && max_dist < min_diameter) {
            min_diameter = max_dist;
            closest_point = candidate;
        }
    }

    return closest_point;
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
    int world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    int num_points = 1000;
    double threshold = 2.0;
    bool validate = false;
    bool printResults = false;
    bool early_exit = false;
    int return_code = 0;

    // Parse command line arguments (same on all ranks)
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
            early_exit = true;
        } else {
            if (rank == 0) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            early_exit = true;
            return_code = 1;
        }
    }

    if (!early_exit && (num_points <= 0 || threshold <= 0.0)) {
        if (rank == 0) {
            printf("Error: Invalid parameters (num_points=%d, threshold=%.2f)\n",
                   num_points, threshold);
        }
        early_exit = true;
        return_code = 1;
    }

    if (early_exit) {
        MPI_Finalize();
        return return_code;
    }

    if (rank == 0) {
        printf("QT Clustering Benchmark\n");
        printf("Number of points: %d\n", num_points);
        printf("Distance threshold: %.2f\n", threshold);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // Generate synthetic data on rank 0 and distribute it.
    std::vector<Point> points(num_points);
    if (rank == 0) {
        generateSyntheticData(points, num_points);
    }
    MPI_Bcast(points.data(), num_points * static_cast<int>(sizeof(Point)),
              MPI_BYTE, 0, MPI_COMM_WORLD);

    auto cluster_start = std::chrono::high_resolution_clock::now();

    // Precompute the full distance matrix when it fits a reasonable memory
    // budget. The matrix is built in parallel across ranks and gathered,
    // preserving bit-exact distance values.
    constexpr size_t MAX_MATRIX_BYTES = 256ull * 1024ull * 1024ull;
    const size_t matrix_entries = static_cast<size_t>(num_points) * num_points;
    const bool use_matrix = matrix_entries <= (MAX_MATRIX_BYTES / sizeof(double));

    std::vector<double> dist_matrix;
    if (use_matrix) {
        dist_matrix.resize(matrix_entries);

        long long start_row = static_cast<long long>(num_points) * rank / world_size;
        long long end_row = static_cast<long long>(num_points) * (rank + 1) / world_size;

        for (long long i = start_row; i < end_row; ++i) {
            double* row = dist_matrix.data() + static_cast<size_t>(i) * num_points;
            for (int j = 0; j < num_points; ++j) {
                row[j] = distance(points[static_cast<size_t>(i)], points[j]);
            }
        }

        std::vector<int> counts(world_size, 0);
        std::vector<int> displs(world_size, 0);
        for (int r = 0; r < world_size; ++r) {
            long long s = static_cast<long long>(num_points) * r / world_size;
            long long e = static_cast<long long>(num_points) * (r + 1) / world_size;
            counts[r] = static_cast<int>((e - s) * num_points);
            displs[r] = static_cast<int>(s * num_points);
        }

        MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DOUBLE,
                       dist_matrix.data(), counts.data(), displs.data(),
                       MPI_DOUBLE, MPI_COMM_WORLD);
    }

    // Perform QT clustering

    std::vector<Cluster> clusters;
    if (use_matrix) {
        clusters = qtClusteringMPI<true>(points, threshold, dist_matrix.data(),
                                         rank, world_size);
    } else {
        clusters = qtClusteringMPI<false>(points, threshold, nullptr,
                                          rank, world_size);
    }

    auto cluster_end = std::chrono::high_resolution_clock::now();
    const long local_cluster_time_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        cluster_end - cluster_start).count();
    long max_cluster_time_ms = 0;
    MPI_Reduce(&local_cluster_time_ms, &max_cluster_time_ms, 1,
               MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    const auto cluster_time = std::chrono::milliseconds(max_cluster_time_ms);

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

    // Validation (performed on rank 0; outcome shared with all ranks)
    if (validate) {
        int valid_flag = 1;
        if (rank == 0) {
            const bool valid = validateClusters(clusters, points, threshold);
            if (valid) {
                printf("Validation: PASSED\n");
                valid_flag = 1;
            } else {
                printf("Validation: FAILED\n");
                valid_flag = 0;
            }
        }
        MPI_Bcast(&valid_flag, 1, MPI_INT, 0, MPI_COMM_WORLD);
        return_code = valid_flag ? 0 : 1;
    }

    MPI_Finalize();
    return return_code;
}
