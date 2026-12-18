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

// Best candidate state; ties go to the lowest index.
struct CandidateBest {
    double dist;
    int index;
};

// Generate a candidate cluster starting from a seed point.
// Maintains the maximum distance from every point to the current cluster
// incrementally, which is exactly equivalent to recomputing it each round.
// Returns the cardinality (size) of the cluster.
int generateCandidateCluster(const int seed_point,
                              const std::vector<unsigned char>& clustered,
                              const std::vector<Point>& points,
                              const double threshold,
                              const int point_count,
                              std::vector<int>& members,
                              const double* dist_matrix,
                              std::vector<unsigned char>& in_cluster,
                              std::vector<double>& max_dist) {
    members.clear();
    std::fill(in_cluster.begin(), in_cluster.end(), static_cast<unsigned char>(0));
    
    // Add seed point
    in_cluster[seed_point] = 1;
    members.push_back(seed_point);
    
    // Initialize max distance to the cluster (currently just the seed)
    if (dist_matrix) {
        const double* seed_row = dist_matrix + static_cast<size_t>(seed_point) * point_count;
        std::copy(seed_row, seed_row + point_count, max_dist.begin());
    } else {
        const Point seed = points[seed_point];
        for (int c = 0; c < point_count; ++c) {
            max_dist[c] = distance(points[c], seed);
        }
    }
    
    // Iteratively add closest points
    while (static_cast<int>(members.size()) < point_count) {
        CandidateBest best{std::numeric_limits<double>::max(), -1};
        
        for (int candidate = 0; candidate < point_count; ++candidate) {
            if (clustered[candidate] || in_cluster[candidate]) continue;
            const double candidate_dist = max_dist[candidate];
            if (candidate_dist < threshold && candidate_dist < best.dist) {
                best.dist = candidate_dist;
                best.index = candidate;
            }
        }
        
        const int closest = best.index;
        if (closest < 0) break; // No more points can be added
        
        in_cluster[closest] = 1;
        members.push_back(closest);
        
        // Update max distance to include the newly added member
        if (dist_matrix) {
            const double* row = dist_matrix + static_cast<size_t>(closest) * point_count;
            for (int c = 0; c < point_count; ++c) {
                const double d = row[c];
                if (d > max_dist[c]) max_dist[c] = d;
            }
        } else {
            const Point added = points[closest];
            for (int c = 0; c < point_count; ++c) {
                const double d = distance(points[c], added);
                if (d > max_dist[c]) max_dist[c] = d;
            }
        }
    }
    
    return static_cast<int>(members.size());
}

// Main QT clustering algorithm
std::vector<Cluster> qtClustering(const std::vector<Point>& points,
                                  const double threshold) {
    const int N = static_cast<int>(points.size());
    std::vector<unsigned char> clustered(N, 0);
    std::vector<int> unclustered_indices;
    std::vector<Cluster> clusters;
    
    // Initialize unclustered indices
    unclustered_indices.reserve(N);
    for (int i = 0; i < N; ++i) {
        unclustered_indices.push_back(i);
    }
    
    // Precompute pairwise distances when memory footprint is reasonable
    constexpr size_t MAX_MATRIX_POINTS = 4096;
    const bool use_matrix = static_cast<size_t>(N) <= MAX_MATRIX_POINTS;
    std::vector<double> dist_matrix;
    const double* matrix_ptr = nullptr;
    if (use_matrix) {
        dist_matrix.resize(static_cast<size_t>(N) * static_cast<size_t>(N));
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < N; ++i) {
            const Point pi = points[i];
            double* row_i = dist_matrix.data() + static_cast<size_t>(i) * N;
            row_i[i] = 0.0;
            for (int j = i + 1; j < N; ++j) {
                const double d = distance(pi, points[j]);
                row_i[j] = d;
                dist_matrix[static_cast<size_t>(j) * N + i] = d;
            }
        }
        matrix_ptr = dist_matrix.data();
    }
    
    std::vector<unsigned char> in_cluster(N, 0);
    std::vector<double> max_dist(N);
    
    // Main clustering loop
    while (!unclustered_indices.empty()) {
        int max_cardinality = -1;
        int best_seed = -1;
        size_t best_pos = std::numeric_limits<size_t>::max();
        std::vector<int> best_cluster_members;
        
        const size_t num_unclustered = unclustered_indices.size();
        
        if (num_unclustered >= 2) {
            // Parallelize across candidate seeds
            #pragma omp parallel
            {
                std::vector<unsigned char> local_in_cluster(N, 0);
                std::vector<double> local_max_dist(N);
                int local_max_cardinality = -1;
                size_t local_best_pos = std::numeric_limits<size_t>::max();
                int local_best_seed = -1;
                std::vector<int> local_best_members;
                std::vector<int> candidate_members;
                
                #pragma omp for schedule(dynamic, 1)
                for (size_t i = 0; i < num_unclustered; ++i) {
                    const int seed = unclustered_indices[i];
                    if (clustered[seed]) continue;
                    
                    const int cardinality = generateCandidateCluster(
                        seed, clustered, points, threshold, N, candidate_members,
                        matrix_ptr, local_in_cluster, local_max_dist);
                    
                    if (cardinality > local_max_cardinality) {
                        local_max_cardinality = cardinality;
                        local_best_pos = i;
                        local_best_seed = seed;
                        local_best_members = candidate_members;
                    }
                }
                
                #pragma omp critical
                {
                    if (local_max_cardinality > max_cardinality ||
                        (local_max_cardinality == max_cardinality &&
                         local_best_pos < best_pos)) {
                        max_cardinality = local_max_cardinality;
                        best_pos = local_best_pos;
                        best_seed = local_best_seed;
                        best_cluster_members = std::move(local_best_members);
                    }
                }
            }
        } else {
            // Only one seed remains: generate its candidate cluster directly
            std::vector<int> candidate_members;
            for (size_t i = 0; i < num_unclustered; ++i) {
                const int seed = unclustered_indices[i];
                if (clustered[seed]) continue;
                
                const int cardinality = generateCandidateCluster(
                    seed, clustered, points, threshold, N, candidate_members,
                    matrix_ptr, in_cluster, max_dist);
                
                if (cardinality > max_cardinality) {
                    max_cardinality = cardinality;
                    best_pos = i;
                    best_seed = seed;
                    best_cluster_members = candidate_members;
                }
            }
        }
        
        // If we found a cluster, add it
        if (best_seed >= 0 && max_cardinality > 0) {
            Cluster cluster;
            cluster.seed_point = best_seed;
            cluster.members = best_cluster_members;
            clusters.push_back(cluster);
            
            // Mark all members as clustered
            for (size_t i = 0; i < best_cluster_members.size(); ++i) {
                clustered[best_cluster_members[i]] = 1;
            }
            
            // Remove clustered points from unclustered list
            unclustered_indices.erase(
                std::remove_if(unclustered_indices.begin(), unclustered_indices.end(),
                              [&clustered](int idx) { return clustered[idx] != 0; }),
                unclustered_indices.end()
            );
        } else {
            // No more clusters can be formed
            break;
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
