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
#include <numeric>
#include <queue>
#include <utility>
#include <omp.h>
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
    int index;
    double max_distance;
};

// Each worker reuses its own scratch space across seeds. Once a point
// exceeds the diameter limit, adding more members cannot make it eligible.
static void generateCandidateCluster(int seed, const std::vector<int>& neighbors,
                                     const std::vector<unsigned char>& clustered,
                                     const std::vector<Point>& points, double threshold,
                                     std::vector<Candidate>& active, std::vector<int>& members) {
    active.clear();
    for (int i : neighbors) {
        if (!clustered[i]) active.push_back({i, 0.0});
    }

    members.clear();
    members.push_back(seed);
    while (!active.empty()) {
        const Point newest = points[members.back()];
        double best = threshold;
        size_t closest = 0;
        size_t count = 0;
        for (Candidate candidate : active) {
            const double d = distance(points[candidate.index], newest);
            if (d >= threshold) continue;

            candidate.max_distance = std::max(candidate.max_distance, d);
            // Removal by swapping can change the scan order. Break ties
            // exactly as an ascending scan of the original points would.
            if (candidate.max_distance < best ||
                (candidate.max_distance == best && candidate.index < active[closest].index)) {
                best = candidate.max_distance;
                closest = count;
            }
            active[count++] = candidate;
        }
        if (!count) break;
        members.push_back(active[closest].index);
        active[closest] = active[count - 1];
        active.resize(count - 1);
    }
}

std::vector<Cluster> qtClustering(const std::vector<Point>& points, double threshold) {
    const int n = static_cast<int>(points.size());
    std::vector<unsigned char> clustered(n, 0), queued(n, 0);
    std::vector<std::vector<int>> neighbors(n), candidates(n);
    std::vector<Cluster> clusters;
    std::vector<int> seeds(n);
    std::iota(seeds.begin(), seeds.end(), 0);

    // Only points within the threshold of the seed can ever join it.
    // Search a strip in x order, then check the exact Euclidean distance.
    std::vector<int> order = seeds;
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return points[a].x < points[b].x;
    });
    // Amortize team startup on small inputs and dispatch enough seeds
    // per worker to balance dense neighborhoods against sparse ones.
    const int workers = std::min(omp_get_max_threads(), std::max(2, 1 + (n - 1) / 192));
    #pragma omp parallel for num_threads(workers) schedule(static)
    for (int pos = 0; pos < n; ++pos) {
        const int seed = order[pos];
        const Point p = points[seed];
        auto& row = neighbors[seed];
        for (int step : {-1, 1}) {
            for (int j = pos + step; j >= 0 && j < n; j += step) {
                const int other = order[j];
                if (std::abs(p.x - points[other].x) >= threshold) break;
                if (distance(p, points[other]) < threshold) row.push_back(other);
            }
        }
    }

    // Larger clusters win, followed by smaller seed indices. Old scores
    // can remain in the heap until they reach the top and are discarded.
    std::priority_queue<std::pair<int, int>> scores;
    std::vector<int> last_score(n, 0);
    while (!seeds.empty() || !scores.empty()) {
        if (!seeds.empty()) {
            // Keep the team stable across rounds. Tiny updates cost less
            // than waking the full team and synchronizing it again.
            const int team = seeds.size() < static_cast<size_t>(workers * 2) ? 1 : workers;
            #pragma omp parallel num_threads(team)
            {
                std::vector<Candidate> active;
                #pragma omp for schedule(dynamic, 2) nowait
                for (int k = 0; k < static_cast<int>(seeds.size()); ++k) {
                    const int seed = seeds[k];
                    auto& members = candidates[seed];
                    // Removing points outside the chosen sequence leaves
                    // every greedy choice for this seed unchanged.
                    if (members.empty() || std::any_of(members.begin(), members.end(),
                            [&](int i) { return clustered[i]; })) {
                        generateCandidateCluster(seed, neighbors[seed], clustered,
                                                 points, threshold, active, members);
                    }
                }
            }
            for (int seed : seeds) {
                queued[seed] = 0;
                const int size = static_cast<int>(candidates[seed].size());
                if (size != last_score[seed]) {
                    scores.emplace(size, -seed);
                    last_score[seed] = size;
                }
            }
            seeds.clear();
        }

        while (!scores.empty()) {
            const auto [size, neg_seed] = scores.top();
            scores.pop();
            const int seed = -neg_seed;
            if (clustered[seed] || size != last_score[seed]) continue;

            clusters.push_back({std::move(candidates[seed]), seed});
            const auto& members = clusters.back().members;
            for (int i : members) clustered[i] = 1;

            // Only seeds adjacent to a removed member could have used it.
            for (int i : members) {
                for (int other : neighbors[i]) {
                    if (!clustered[other] && !queued[other]) {
                        queued[other] = 1;
                        seeds.push_back(other);
                    }
                }
            }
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
