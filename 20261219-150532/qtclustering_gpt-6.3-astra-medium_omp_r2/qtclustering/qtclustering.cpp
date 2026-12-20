// QT Clustering Benchmark - OpenMP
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
#include <numbers>
#include <numeric>
#include <omp.h>
#include <utility>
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

struct Candidate {
    Point point;
    double max_distance;
    int index;

    bool closerThan(const Candidate& other) const {
        return max_distance < other.max_distance ||
               (max_distance == other.max_distance && index < other.index);
    }
};

// A point's maximum distance can only increase as the cluster grows.
// Keep just the feasible points and update them against the newest member.
static void generateCandidateCluster(int seed, const std::vector<Point>& points,
                                     const std::vector<int>& by_x, int position,
                                     const std::vector<unsigned char>& clustered,
                                     double threshold, std::vector<Candidate>& pool,
                                     std::vector<int>& members) {
    pool.clear();
    members.clear();
    members.push_back(seed);

    size_t best = 0;
    // Search outwards from the seed in x order to skip distant points.
    for (int step : {-1, 1}) {
        for (int j = position + step; j >= 0 && j < static_cast<int>(by_x.size()); j += step) {
            const int index = by_x[j];
            if (std::abs(points[index].x - points[seed].x) > threshold) break;
            if (clustered[index]) continue;
            const double d = distance(points[index], points[seed]);
            if (d < threshold) {
                pool.push_back({points[index], d, index});
                if (pool.back().closerThan(pool[best])) best = pool.size() - 1;
            }
        }
    }

    size_t count = pool.size();
    while (count > 0) {
        const Candidate chosen = pool[best];
        members.push_back(chosen.index);
        pool[best] = pool[--count];

        best = 0;
        for (size_t i = 0; i < count;) {
            const double d = distance(pool[i].point, chosen.point);
            if (d < threshold) {
                pool[i].max_distance = std::max(pool[i].max_distance, d);
                if (pool[i].closerThan(pool[best])) best = i;
                ++i;
            } else {
                pool[i] = pool[--count];
            }
        }
    }
}

std::vector<Cluster> qtClustering(const std::vector<Point>& points,
                                  const double threshold) {
    const int N = static_cast<int>(points.size());
    std::vector<int> by_x(N), position(N);
    std::iota(by_x.begin(), by_x.end(), 0);
    std::sort(by_x.begin(), by_x.end(), [&](int a, int b) {
        return points[a].x < points[b].x;
    });
    for (int i = 0; i < N; ++i) position[by_x[i]] = i;

    std::vector<unsigned char> clustered(N, false);
    std::vector<std::vector<int>> candidates(N);
    std::vector<Cluster> clusters;
    std::vector<int> active(N);
    std::iota(active.begin(), active.end(), 0);
    std::vector<int> pending = active;
    const int max_threads = omp_get_max_threads();
    // Estimate neighborhood size from the fraction of the domain covered.
    // The cost of growing one seed is quadratic in its neighborhood size.
    const double radius = std::min(threshold, MAX_WIDTH);
    const double neighbors = std::min<double>(N, std::numbers::pi * N * radius * radius /
                                                  (MAX_WIDTH * MAX_HEIGHT));
    const double work_per_seed = N * radius / MAX_WIDTH + neighbors * neighbors;

    while (!active.empty()) {
        // Each seed owns its result. Limit team overhead for small refreshes.
        const int jobs = static_cast<int>(pending.size());
        const int limit = std::min(max_threads, (jobs + 1) / 2);
        // Balance roughly linear team startup cost against work per thread.
        constexpr double startup_cost = 20000.0;  // approximate distance updates
        const double target = 1 + std::sqrt(jobs * work_per_seed / startup_cost);
        const int minimum = clusters.empty() ? std::min(2, max_threads) : 1;
        const int threads = std::max(minimum, static_cast<int>(std::min<double>(limit, target)));
        #pragma omp parallel num_threads(threads)
        {
            std::vector<Candidate> pool;
            #pragma omp for schedule(dynamic, 2) nowait
            for (int i = 0; i < jobs; ++i) {
                const int seed = pending[i];
                generateCandidateCluster(seed, points, by_x, position[seed], clustered,
                                         threshold, pool, candidates[seed]);
            }
        }

        // Active seeds stay in index order, so the first maximum wins ties.
        const int winner = *std::max_element(active.begin(), active.end(), [&](int a, int b) {
            return candidates[a].size() < candidates[b].size();
        });
        if (candidates[winner].size() == 1) {
            // No pair is feasible. Removing points cannot create a new pair.
            for (int seed : active) clusters.push_back({std::move(candidates[seed]), seed});
            break;
        }
        clusters.push_back({std::move(candidates[winner]), winner});
        for (int member : clusters.back().members) clustered[member] = true;

        // Removing unchosen points leaves every greedy choice unchanged.
        // Rebuild only candidates that lost at least one of their members.
        pending.clear();
        size_t remaining = 0;
        for (int seed : active) {
            if (clustered[seed]) continue;
            active[remaining++] = seed;
            const auto& members = candidates[seed];
            if (std::any_of(members.begin(), members.end(),
                            [&](int member) { return clustered[member]; })) {
                pending.push_back(seed);
            }
        }
        active.resize(remaining);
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
    const double time_sec = std::chrono::duration<double>(cluster_end - cluster_start).count();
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
