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
    int index;
    double max_distance;
};

struct Seed {
    std::vector<int> neighbors;
    std::vector<int> members;
    int remaining = 0;
    bool changed = false;
};

// Only the newest member can increase a candidate's running maximum.
// Stable compaction keeps the original lowest-index tie break.
static void growCluster(int seed, Seed& state, const std::vector<Point>& points,
                        const std::vector<unsigned char>& used, double threshold,
                        std::vector<Candidate>& candidates) {
    auto& members = state.members;
    members.push_back(seed);
    candidates.clear();
    for (int i : state.neighbors) {
        if (!used[i]) candidates.push_back({i, 0.0});
    }

    while (!candidates.empty()) {
        const int last = members.back();
        const Point center = points[last];
        double best = threshold;
        int closest = -1;
        size_t count = 0;
        for (const Candidate c : candidates) {
            if (c.index == last) continue;
            const double d = std::max(c.max_distance, distance(points[c.index], center));
            if (d < threshold) {
                candidates[count++] = {c.index, d};
                if (d < best) {
                    best = d;
                    closest = c.index;
                }
            }
        }
        if (closest < 0) break;
        members.push_back(closest);
        candidates.resize(count);
    }
}

std::vector<Cluster> qtClustering(const std::vector<Point>& points, double threshold) {
    const int n = static_cast<int>(points.size());
    std::vector<Seed> seeds(n);
    std::vector<unsigned char> used(n);
    std::vector<int> active(n);
    std::iota(active.begin(), active.end(), 0);
    std::vector<Cluster> clusters;

    // A seed can only accept points strictly within its own threshold.
    // Store just these edges, in ascending point order.
    // Keep at least roughly 64 rows per worker to amortize team overhead.
    const int threads = std::min(omp_get_max_threads(), 1 + n / 64);
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (int i = 0; i < n; ++i) {
        auto& neighbors = seeds[i].neighbors;
        for (int j = 0; j < n; ++j) {
            if (i != j && distance(points[i], points[j]) < threshold)
                neighbors.push_back(j);
        }
        seeds[i].remaining = static_cast<int>(neighbors.size()) + 1;
    }

    // If every pair qualifies, seed zero must win. Grow it once to
    // preserve the greedy order of its members.
    if (n && std::all_of(seeds.begin(), seeds.end(),
                         [n](const Seed& s) { return s.remaining == n; })) {
        std::vector<Candidate> scratch;
        growCluster(0, seeds[0], points, used, threshold, scratch);
        clusters.push_back({std::move(seeds[0].members), 0});
        return clusters;
    }

    std::vector<int> pending;
    // Rank by size, then by the smallest seed index as in the serial scan.
    using Rank = std::pair<int, int>;
    while (!active.empty()) {
        Rank best{0, 0}, bound{0, 0};
        for (int i : active) {
            Seed& s = seeds[i];
            if (s.changed) {
                if (std::any_of(s.members.begin(), s.members.end(),
                                [&](int m) { return used[m]; }))
                    s.members.clear();
                s.changed = false;
            }
            if (s.members.empty())
                bound = std::max(bound, Rank{s.remaining, -i});
            else
                best = std::max(best, Rank{static_cast<int>(s.members.size()), -i});
        }

        if (std::max(bound, best).first == 1) {
            for (int i : active) clusters.push_back({{i}, i});
            break;
        }
        if (bound > best) {
            // Evaluate a band of promising seeds together. Recheck the bounds
            // before committing, since a smaller neighborhood can still win.
            const int cutoff = bound.first - bound.first / 5;
            pending.clear();
            for (int i : active) {
                const Seed& s = seeds[i];
                if (s.members.empty() && s.remaining >= cutoff &&
                    Rank{s.remaining, -i} > best)
                    pending.push_back(i);
            }
            const int jobs = static_cast<int>(pending.size());
            // Reuse a stable team across rounds, avoiding repeated worker creation.
            #pragma omp parallel num_threads(threads)
            {
                std::vector<Candidate> scratch;
                #pragma omp for schedule(dynamic, 1)
                for (int k = 0; k < jobs; ++k) {
                    const int i = pending[k];
                    growCluster(i, seeds[i], points, used, threshold, scratch);
                }
            }
            continue;
        }

        const int winner = -best.second;
        clusters.push_back({std::move(seeds[winner].members), winner});
        for (int i : clusters.back().members) used[i] = 1;

        // Removing a point that was never chosen cannot change any greedy
        // choice. Only revisit cached clusters that lost a member.
        for (int i : clusters.back().members) {
            for (int j : seeds[i].neighbors) {
                if (used[j]) continue;
                Seed& s = seeds[j];
                --s.remaining;
                s.changed = true;
            }
        }
        active.erase(std::remove_if(active.begin(), active.end(),
                                    [&](int i) { return used[i]; }), active.end());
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
