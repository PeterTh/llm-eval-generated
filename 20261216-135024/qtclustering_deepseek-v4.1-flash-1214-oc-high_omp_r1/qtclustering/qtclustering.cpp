// QT Clustering Benchmark - Simplified Sequential Version
// 
// QT (Quality Threshold) clustering is an algorithm that builds clusters
// by starting with a seed point and iteratively adding the closest point
// that maintains the cluster's diameter below a threshold.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include <omp.h>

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

// Per-thread scratch space for building candidate clusters
struct ClusterWorkspace {
    std::vector<double> max_dist;
    std::vector<double> max_dist_sq;
    std::vector<int> candidates;

    void init(const int point_count) {
        max_dist.resize(point_count);
        max_dist_sq.resize(point_count);
        candidates.reserve(point_count);
    }
};

// Generate a candidate cluster starting from a seed point.
// The maximum distance of every eligible candidate to the growing cluster is
// maintained incrementally; this yields exactly the same sequence of chosen
// points as recomputing all distances from scratch at every step.
template <bool UseDistanceMatrix>
int generateCandidateClusterImpl(const int seed_point,
                                 const std::vector<unsigned char>& clustered,
                                 const std::vector<Point>& points,
                                 const double threshold,
                                 const int point_count,
                                 const double* distance_matrix,
                                 ClusterWorkspace& ws,
                                 std::vector<int>* cluster_members) {
    auto& max_dist = ws.max_dist;
    auto& max_dist_sq = ws.max_dist_sq;
    auto& candidates = ws.candidates;
    candidates.clear();

    std::vector<int> local_members;
    std::vector<int>& members = cluster_members ? *cluster_members : local_members;
    members.clear();
    members.push_back(seed_point);

    const size_t seed_offset = static_cast<size_t>(seed_point) * point_count;
    for (int c = 0; c < point_count; ++c) {
        if (clustered[c] || c == seed_point) continue;

        double d;
        if constexpr (UseDistanceMatrix) {
            d = distance_matrix[seed_offset + c];
        } else {
            const double dx = points[c].x - points[seed_point].x;
            const double dy = points[c].y - points[seed_point].y;
            const double d2 = dx * dx + dy * dy;
            max_dist_sq[c] = d2;
            d = std::sqrt(d2);
        }
        max_dist[c] = d;
        if (d < threshold) {
            candidates.push_back(c);
        }
    }

    while (static_cast<int>(members.size()) < point_count) {
        int closest = -1;
        double min_diameter = std::numeric_limits<double>::max();

        // candidates keeps its original ascending index order, so ties are
        // resolved in favor of the smallest point index exactly as before.
        for (const int c : candidates) {
            const double d = max_dist[c];
            if (d < min_diameter) {
                min_diameter = d;
                closest = c;
            }
        }

        if (closest < 0) break;

        members.push_back(closest);
        const Point& chosen = points[closest];
        const size_t chosen_offset = static_cast<size_t>(closest) * point_count;

        size_t write = 0;
        for (size_t idx = 0; idx < candidates.size(); ++idx) {
            const int c = candidates[idx];
            if (c == closest) continue;

            if constexpr (UseDistanceMatrix) {
                const double d = distance_matrix[chosen_offset + c];
                if (d > max_dist[c]) {
                    max_dist[c] = d;
                }
                if (max_dist[c] < threshold) {
                    candidates[write++] = c;
                }
            } else {
                const double dx = points[c].x - chosen.x;
                const double dy = points[c].y - chosen.y;
                const double d2 = dx * dx + dy * dy;
                if (d2 > max_dist_sq[c]) {
                    max_dist_sq[c] = d2;
                    max_dist[c] = std::sqrt(d2);
                }
                if (max_dist[c] < threshold) {
                    candidates[write++] = c;
                }
            }
        }
        candidates.resize(write);
    }

    return static_cast<int>(members.size());
}

// Generate a candidate cluster starting from a seed point
// Returns the cardinality (size) of the cluster
int generateCandidateCluster(const int seed_point,
                             const std::vector<unsigned char>& clustered,
                             const std::vector<Point>& points,
                             const double threshold,
                             const int point_count,
                             const double* distance_matrix,
                             ClusterWorkspace& ws,
                             std::vector<int>* cluster_members = nullptr) {
    if (distance_matrix) {
        return generateCandidateClusterImpl<true>(
            seed_point, clustered, points, threshold, point_count,
            distance_matrix, ws, cluster_members);
    }
    return generateCandidateClusterImpl<false>(
        seed_point, clustered, points, threshold, point_count,
        nullptr, ws, cluster_members);
}

// Main QT clustering algorithm
std::vector<Cluster> qtClustering(const std::vector<Point>& points,
                                  const double threshold) {
    const int N = static_cast<int>(points.size());
    std::vector<unsigned char> clustered(N, 0);
    std::vector<int> unclustered_indices(N);
    std::vector<Cluster> clusters;
    clusters.reserve(N);

    for (int i = 0; i < N; ++i) {
        unclustered_indices[i] = i;
    }

    // Precompute the symmetric distance matrix when it fits comfortably in
    // memory. This removes repeated square roots from the hot clustering loops.
    static constexpr size_t DISTANCE_MATRIX_LIMIT = 16000000ULL;
    std::vector<double> distance_matrix;
    const double* distance_matrix_ptr = nullptr;
    if (N > 0 && static_cast<size_t>(N) * static_cast<size_t>(N) <= DISTANCE_MATRIX_LIMIT) {
        const size_t matrix_size = static_cast<size_t>(N) * static_cast<size_t>(N);
        distance_matrix.resize(matrix_size);
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < N; ++i) {
            const Point& pi = points[i];
            double* row = distance_matrix.data() + static_cast<size_t>(i) * N;
            for (int j = 0; j < N; ++j) {
                row[j] = distance(pi, points[j]);
            }
        }
        distance_matrix_ptr = distance_matrix.data();
    }

    const int max_threads = omp_get_max_threads();
    std::vector<int> thread_cardinality(max_threads, -1);
    std::vector<int> thread_seed(max_threads, -1);
    std::vector<int> thread_index(max_threads, std::numeric_limits<int>::max());
    std::vector<std::vector<int>> thread_members(max_threads);
    bool stop = false;

    #pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        const int team_size = omp_get_num_threads();

        ClusterWorkspace ws;
        ws.init(N);
        std::vector<int> candidate_members;
        candidate_members.reserve(64);

        while (true) {
            const int seed_count = static_cast<int>(unclustered_indices.size());
            if (seed_count == 0) break;

            int local_cardinality = -1;
            int local_seed = -1;
            int local_index = std::numeric_limits<int>::max();

            #pragma omp for schedule(dynamic, 1) nowait
            for (int i = 0; i < seed_count; ++i) {
                const int seed = unclustered_indices[i];
                if (clustered[seed]) continue;

                candidate_members.clear();
                const int cardinality = generateCandidateCluster(
                    seed, clustered, points, threshold, N, distance_matrix_ptr,
                    ws, &candidate_members);

                if (cardinality > local_cardinality ||
                    (cardinality == local_cardinality && i < local_index)) {
                    local_cardinality = cardinality;
                    local_seed = seed;
                    local_index = i;
                    thread_members[tid].swap(candidate_members);
                }
            }

            thread_cardinality[tid] = local_cardinality;
            thread_seed[tid] = local_seed;
            thread_index[tid] = local_index;
            #pragma omp barrier

            #pragma omp single
            {
                int best_cardinality = -1;
                int best_seed = -1;
                int best_index = std::numeric_limits<int>::max();
                int winner = -1;

                for (int t = 0; t < team_size; ++t) {
                    if (thread_seed[t] < 0) continue;
                    if (thread_cardinality[t] > best_cardinality ||
                        (thread_cardinality[t] == best_cardinality &&
                         thread_index[t] < best_index)) {
                        best_cardinality = thread_cardinality[t];
                        best_seed = thread_seed[t];
                        best_index = thread_index[t];
                        winner = t;
                    }
                }

                if (best_seed >= 0 && best_cardinality > 0) {
                    Cluster cluster;
                    cluster.seed_point = best_seed;
                    cluster.members.swap(thread_members[winner]);

                    for (size_t i = 0; i < cluster.members.size(); ++i) {
                        clustered[cluster.members[i]] = 1;
                    }
                    clusters.push_back(std::move(cluster));

                    unclustered_indices.erase(
                        std::remove_if(unclustered_indices.begin(),
                                       unclustered_indices.end(),
                                       [&clustered](int idx) { return clustered[idx] != 0; }),
                        unclustered_indices.end());
                    stop = false;
                } else {
                    stop = true;
                }
            }

            if (stop) break;
        }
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
            printUsage(argv[0]);
            return 0;
        } else {
            printf("Unknown option: %s\n", argv[i]);
            printUsage(argv[0]);
            return 1;
        }
    }
    
    if (num_points <= 0 || threshold <= 0.0) {
        printf("Error: Invalid parameters (num_points=%d, threshold=%.2f)\n", 
               num_points, threshold);
        return 1;
    }
    
    printf("QT Clustering Benchmark\n");
    printf("Number of points: %d\n", num_points);
    printf("Distance threshold: %.2f\n", threshold);
    printf("Validation: %s\n", validate ? "enabled" : "disabled");
    
    // Generate synthetic data
    std::vector<Point> points(num_points);
    generateSyntheticData(points, num_points);
    
    // Perform QT clustering
    auto cluster_start = std::chrono::high_resolution_clock::now();
    
    const std::vector<Cluster> clusters = qtClustering(points, threshold);
    
    auto cluster_end = std::chrono::high_resolution_clock::now();
    auto cluster_time = std::chrono::duration_cast<std::chrono::milliseconds>(
        cluster_end - cluster_start);
    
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
    
    // Validation
    if (validate) {
        const bool valid = validateClusters(clusters, points, threshold);
        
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
