// QT Clustering Benchmark - OpenMP Version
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
#include <numeric>
#include <utility>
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

// Defer square roots until comparing distances at a threshold or tie.
inline double squaredDistance(const Point& p1, const Point& p2) {
    double dx = p1.x - p2.x;
    double dy = p1.y - p2.y;
    return dx * dx + dy * dy;
}

inline double distance(const Point& p1, const Point& p2) {
    return std::sqrt(squaredDistance(p1, p2));
}

// Each worker reuses its own buffers across seeds. Keep coordinates contiguous
// so the distance update and minimum reduction can run in SIMD lanes.
struct alignas(64) Workspace {
    std::vector<double> x, y, farthest;
    std::vector<int> indices;
};

static void generateCandidateCluster(int seed, const std::vector<Point>& points,
                                     const std::vector<int>& active, double threshold,
                                     Workspace& work, std::vector<int>& members) {
    members.clear();
    members.push_back(seed);
    work.indices.clear();
    work.x.clear();
    work.y.clear();
    work.farthest.resize(active.size());

    const Point origin = points[seed];
    #pragma omp simd
    for (size_t i = 0; i < active.size(); ++i) {
        work.farthest[i] = squaredDistance(points[active[i]], origin);
    }

    // Only points within the threshold of the seed can ever join.
    constexpr double excluded = std::numeric_limits<double>::max();
    double best = excluded;
    const double threshold2 = threshold * threshold;
    for (size_t i = 0; i < active.size(); ++i) {
        const int id = active[i];
        const double d = work.farthest[i];
        if (d <= threshold2 && id != seed && std::sqrt(d) < threshold) {
            work.farthest[work.indices.size()] = d;
            work.indices.push_back(id);
            work.x.push_back(points[id].x);
            work.y.push_back(points[id].y);
            best = std::min(best, d);
        }
    }

    const size_t count = work.indices.size();
    while (best < excluded && std::sqrt(best) < threshold) {
        // Active indices stay sorted, so the first minimum wins every tie.
        // Different squared distances can round to the same square root.
        // Screen out larger values using the next representable distance.
        const double radius = std::sqrt(best);
        const double upper = std::nextafter(radius, excluded);
        const double bound = upper * upper;
        size_t next = 0;
        while (work.farthest[next] > bound || std::sqrt(work.farthest[next]) != radius) ++next;
        members.push_back(work.indices[next]);
        work.farthest[next] = excluded;
        const Point added = points[members.back()];

        // The previous maximum already accounts for every earlier member.
        best = excluded;
        #pragma omp simd reduction(min:best)
        for (size_t i = 0; i < count; ++i) {
            const double d = squaredDistance({work.x[i], work.y[i]}, added);
            work.farthest[i] = std::max(work.farthest[i], d);
            best = std::min(best, work.farthest[i]);
        }
    }
}

std::vector<Cluster> qtClustering(const std::vector<Point>& points, double threshold) {
    const int n = static_cast<int>(points.size());
    std::vector<int> active(n);
    std::iota(active.begin(), active.end(), 0);
    std::vector<int> pending = active;
    std::vector<std::vector<int>> candidates(n);
    std::vector<unsigned char> removed(n, 0);
    std::vector<Cluster> clusters;
    const int max_workers = std::min(omp_get_max_threads(), std::max(2, n / 64));
    std::vector<Workspace> workspaces(max_workers);

    while (!active.empty()) {
        // Small batches are common near the end. Limit team overhead while
        // distributing the more expensive dense neighborhoods dynamically.
        if (!pending.empty()) {
            const int workers = pending.size() >= 16 ? max_workers : 1;
            #pragma omp parallel for num_threads(workers) schedule(dynamic, 4)
            for (size_t i = 0; i < pending.size(); ++i) {
                const int seed = pending[i];
                generateCandidateCluster(seed, points, active, threshold,
                                         workspaces[omp_get_thread_num()], candidates[seed]);
            }
        }

        // Commit one winner in original seed order after all workers finish.
        int winner = active.front();
        for (int seed : active) {
            if (candidates[seed].size() > candidates[winner].size()) winner = seed;
        }
        // If no pair qualifies, every remaining seed is a singleton.
        if (candidates[winner].size() == 1) {
            for (int seed : active) {
                clusters.push_back({std::move(candidates[seed]), seed});
            }
            break;
        }
        clusters.push_back({std::move(candidates[winner]), winner});
        for (int id : clusters.back().members) removed[id] = 1;

        // Removing unchosen points cannot change a greedy choice. Rebuild
        // only candidates that actually lost a member in this round.
        pending.clear();
        size_t kept = 0;
        for (int seed : active) {
            if (removed[seed]) continue;
            active[kept++] = seed;
            for (int id : candidates[seed]) {
                if (removed[id]) {
                    pending.push_back(seed);
                    break;
                }
            }
        }
        active.resize(kept);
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
