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

// Test whether a pair of points is within threshold, optionally skipping the
// sqrt for pairs that are far outside the threshold.
inline bool isNeighbor(const Point& p1, const Point& p2, double threshold,
                       bool use_cutoff, double cutoff_sq, double& dist) {
    const double dx = p1.x - p2.x;
    const double dy = p1.y - p2.y;
    const double d2 = dx * dx + dy * dy;
    if (use_cutoff && d2 > cutoff_sq) return false;
    dist = std::sqrt(d2);
    return dist < threshold;
}

// Precomputed threshold-neighborhood lists in CSR form. Each row is sorted by
// point index so candidate tie-breaking matches the sequential scan order.
struct NeighborGraph {
    std::vector<int> offsets;
    std::vector<int> indices;
    std::vector<double> distances;
    bool available = false;
    bool use_cutoff = false;
    double cutoff_sq = 0.0;
};

static const long long MAX_NEIGHBOR_EDGES = 16000000LL;

NeighborGraph buildNeighborGraph(const std::vector<Point>& points,
                                 const double threshold) {
    const int N = static_cast<int>(points.size());
    NeighborGraph graph;

    if (std::isfinite(threshold)) {
        const double upper = threshold * (1.0 + 1e-9) + 1e-300;
        const double sq = upper * upper;
        if (std::isfinite(sq)) {
            graph.use_cutoff = true;
            graph.cutoff_sq = sq;
        }
    }
    const bool use_cutoff = graph.use_cutoff;
    const double cutoff_sq = graph.cutoff_sq;

    std::vector<long long> counts(N, 0);

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
        long long count = 0;
        const Point& pi = points[i];
        for (int j = 0; j < N; ++j) {
            if (j == i) continue;
            double d;
            if (isNeighbor(points[j], pi, threshold, use_cutoff, cutoff_sq, d)) {
                ++count;
            }
        }
        counts[i] = count;
    }

    long long total = 0;
    for (int i = 0; i < N; ++i) total += counts[i];
    if (total > MAX_NEIGHBOR_EDGES) {
        return graph;
    }

    graph.offsets.resize(N + 1);
    graph.offsets[0] = 0;
    for (int i = 0; i < N; ++i) {
        graph.offsets[i + 1] = graph.offsets[i] + static_cast<int>(counts[i]);
    }
    graph.indices.resize(static_cast<size_t>(total));
    graph.distances.resize(static_cast<size_t>(total));

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
        int pos = graph.offsets[i];
        const Point& pi = points[i];
        for (int j = 0; j < N; ++j) {
            if (j == i) continue;
            double d;
            if (isNeighbor(points[j], pi, threshold, use_cutoff, cutoff_sq, d)) {
                graph.indices[pos] = j;
                graph.distances[pos] = d;
                ++pos;
            }
        }
    }

    graph.available = true;
    return graph;
}

// Reusable per-thread scratch buffers for candidate cluster generation
struct CandidateScratch {
    std::vector<int> active_idx;
    std::vector<double> active_dist;
    std::vector<int> next_idx;
    std::vector<double> next_dist;
};

// Generate a candidate cluster starting from a seed point.
// Maintains the maximum distance from every active candidate to the cluster so
// each point is evaluated incrementally rather than rescanned per addition.
int generateCandidateCluster(const int seed_point,
                             const std::vector<unsigned char>& clustered,
                             const std::vector<Point>& points,
                             const double threshold,
                             const int point_count,
                             const NeighborGraph& graph,
                             CandidateScratch& scratch,
                             std::vector<int>* cluster_members = nullptr) {
    std::vector<int>& active_idx = scratch.active_idx;
    std::vector<double>& active_dist = scratch.active_dist;
    std::vector<int>& next_idx = scratch.next_idx;
    std::vector<double>& next_dist = scratch.next_dist;

    active_idx.clear();
    active_dist.clear();

    if (graph.available) {
        const int begin = graph.offsets[seed_point];
        const int end = graph.offsets[seed_point + 1];
        for (int p = begin; p < end; ++p) {
            const int j = graph.indices[p];
            if (!clustered[j]) {
                active_idx.push_back(j);
                active_dist.push_back(graph.distances[p]);
            }
        }
    } else {
        for (int candidate = 0; candidate < point_count; ++candidate) {
            if (clustered[candidate] || candidate == seed_point) continue;
            double d;
            if (isNeighbor(points[candidate], points[seed_point], threshold,
                           graph.use_cutoff, graph.cutoff_sq, d)) {
                active_idx.push_back(candidate);
                active_dist.push_back(d);
            }
        }
    }

    if (cluster_members) {
        cluster_members->clear();
        cluster_members->push_back(seed_point);
    }
    int count = 1;

    while (!active_idx.empty()) {
        double min_diameter = std::numeric_limits<double>::max();
        int best_pos = -1;
        for (size_t k = 0; k < active_idx.size(); ++k) {
            const double d = active_dist[k];
            if (d < min_diameter) {
                min_diameter = d;
                best_pos = static_cast<int>(k);
            }
        }
        if (best_pos < 0) break;

        const int closest = active_idx[best_pos];
        ++count;
        if (cluster_members) cluster_members->push_back(closest);

        next_idx.clear();
        next_dist.clear();
        for (size_t k = 0; k < active_idx.size(); ++k) {
            if (static_cast<int>(k) == best_pos) continue;
            const int candidate = active_idx[k];
            const Point& pc = points[candidate];
            const Point& pb = points[closest];
            const double dx = pc.x - pb.x;
            const double dy = pc.y - pb.y;
            const double d2 = dx * dx + dy * dy;
            if (graph.use_cutoff && d2 > graph.cutoff_sq) continue;
            const double d = std::sqrt(d2);
            double max_dist = active_dist[k];
            if (d > max_dist) max_dist = d;
            if (max_dist < threshold) {
                next_idx.push_back(candidate);
                next_dist.push_back(max_dist);
            }
        }
        active_idx.swap(next_idx);
        active_dist.swap(next_dist);
    }

    return count;
}

// Main QT clustering algorithm
std::vector<Cluster> qtClustering(const std::vector<Point>& points,
                                  const double threshold) {
    const int N = static_cast<int>(points.size());
    std::vector<unsigned char> clustered(N, 0);
    std::vector<int> unclustered_indices;
    std::vector<Cluster> clusters;

    const NeighborGraph graph = buildNeighborGraph(points, threshold);

    // Initialize unclustered indices
    unclustered_indices.reserve(N);
    for (int i = 0; i < N; ++i) {
        unclustered_indices.push_back(i);
    }

    std::vector<int> cardinalities(static_cast<size_t>(N));
    CandidateScratch serial_scratch;
    volatile bool done = false;

    // Main clustering loop: keep one persistent parallel team across all
    // iterations so per-iteration fork/join overhead stays minimal.
    #pragma omp parallel
    {
        CandidateScratch scratch;
        while (true) {
            if (done) break;

            const int M = static_cast<int>(unclustered_indices.size());
            #pragma omp for schedule(dynamic, 4)
            for (int i = 0; i < M; ++i) {
                const int seed = unclustered_indices[static_cast<size_t>(i)];
                if (clustered[seed]) {
                    cardinalities[static_cast<size_t>(i)] = -1;
                    continue;
                }
                cardinalities[static_cast<size_t>(i)] =
                    generateCandidateCluster(seed, clustered, points, threshold,
                                             N, graph, scratch, nullptr);
            }

            // Select the first seed (in ascending index order) with maximum
            // cardinality, matching the sequential scan exactly.
            #pragma omp single
            {
                int max_cardinality = -1;
                int best_seed = -1;
                for (int i = 0; i < M; ++i) {
                    const int seed = unclustered_indices[static_cast<size_t>(i)];
                    if (clustered[seed]) continue;
                    const int cardinality = cardinalities[static_cast<size_t>(i)];
                    if (cardinality > max_cardinality) {
                        max_cardinality = cardinality;
                        best_seed = seed;
                    }
                }

                if (best_seed >= 0 && max_cardinality > 0) {
                    std::vector<int> best_cluster_members;
                    generateCandidateCluster(best_seed, clustered, points, threshold,
                                             N, graph, serial_scratch,
                                             &best_cluster_members);

                    Cluster cluster;
                    cluster.seed_point = best_seed;
                    cluster.members = std::move(best_cluster_members);
                    clusters.push_back(std::move(cluster));

                    // Mark all members as clustered
                    const std::vector<int>& members = clusters.back().members;
                    for (size_t i = 0; i < members.size(); ++i) {
                        clustered[members[i]] = 1;
                    }

                    // Remove clustered points from unclustered list
                    unclustered_indices.erase(
                        std::remove_if(unclustered_indices.begin(), unclustered_indices.end(),
                                      [&clustered](int idx) { return clustered[idx] != 0; }),
                        unclustered_indices.end()
                    );
                    if (unclustered_indices.empty()) done = true;
                } else {
                    // No more clusters can be formed
                    done = true;
                }
            }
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
