// QT Clustering Benchmark - Simplified Sequential Version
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

// ---------------------------------------------------------------------------
// Candidate-cluster generation with incremental diameter maintenance.
//
// For a candidate cluster we maintain, for every point c, the squared
// maximum distance from c to any current cluster member:
//
//     maxD2[c] = max over members m of |points[c] - points[m]|^2
//
// Clustered points and points already in the candidate cluster carry
// maxD2 = INF, so they are never selected.  When a new member is added only
// maxD2[c] = max(maxD2[c], |points[c]-points[new]|^2) needs updating: this
// yields exactly the same values (and hence the same greedy choices, with
// ties broken by the lowest point index, and the same strict
// "< threshold" test, applied to the squared quantities) as recomputing
// the maximum distance to all members for every candidate, but costs
// O(N) per added member instead of O(N * |cluster|).
//
// The initialisation also returns an upper bound on the final cardinality:
// every later member must lie within the threshold of the seed, so the
// cluster can contain at most the (unclustered) points initially within
// the threshold of the seed.  Seeds whose upper bound cannot beat the
// best cluster found so far (respecting the tie-break) are pruned.
// ---------------------------------------------------------------------------

// Initialise maxD2 for a candidate starting at seed; returns the
// cardinality upper bound described above.
static inline int initCandidate(const int seed,
                                const char* __restrict__ clustered,
                                const double* __restrict__ xs,
                                const double* __restrict__ ys,
                                const double thr2,
                                const int N,
                                double* __restrict__ maxD2,
                                std::vector<int>& members) {
    const double INF = std::numeric_limits<double>::infinity();
    const double sx = xs[seed];
    const double sy = ys[seed];
    int ub = 0;
#pragma omp simd reduction(+ : ub)
    for (int c = 0; c < N; ++c) {
        if (clustered[c]) {
            maxD2[c] = INF;
        } else {
            const double dx = xs[c] - sx;
            const double dy = ys[c] - sy;
            const double d2 = dx * dx + dy * dy;
            maxD2[c] = d2;
            if (d2 < thr2) ++ub;
        }
    }
    maxD2[seed] = INF;  // seed is in the cluster; ub already counts it
    members.clear();
    members.push_back(seed);
    return ub;
}

// Greedily expand the candidate cluster initialised by initCandidate().
static inline int expandCandidate(const double* __restrict__ xs,
                                  const double* __restrict__ ys,
                                  const double thr2,
                                  const int N,
                                  double* __restrict__ maxD2,
                                  std::vector<int>& members) {
    const double INF = std::numeric_limits<double>::infinity();

    for (;;) {
        // Closest eligible point: smallest maxD2, lowest index on ties.
        double best = thr2;
#pragma omp simd reduction(min : best)
        for (int c = 0; c < N; ++c) {
            best = std::min(best, maxD2[c]);
        }
        if (!(best < thr2)) break;  // no point keeps diameter < threshold
        int closest = 0;
        while (maxD2[closest] != best) ++closest;

        members.push_back(closest);
        const double mx = xs[closest];
        const double my = ys[closest];

        // maxD2[c] = max(maxD2[c], dist2(c, closest)) for all c.
#pragma omp simd
        for (int c = 0; c < N; ++c) {
            const double dx = xs[c] - mx;
            const double dy = ys[c] - my;
            const double d2 = dx * dx + dy * dy;
            if (d2 > maxD2[c]) maxD2[c] = d2;
        }
        maxD2[closest] = INF;
        if (static_cast<int>(members.size()) >= N) break;
    }
    return static_cast<int>(members.size());
}

// Main QT clustering algorithm.
//
// Parallelisation: in every round, the candidate cluster for each
// unclustered seed depends only on the (read-only) clustered[] snapshot
// taken at the start of the round, so seeds are evaluated concurrently
// with OpenMP.  Each thread keeps private scratch buffers (allocated once
// for the whole run) and its own best candidate; thread bests are merged
// using the original selection rule -- largest cardinality, ties broken
// by the earliest seed in the (ascending) unclustered list, i.e. the
// smallest seed index -- which makes the chosen cluster independent of
// thread count and scheduling.  dynamic scheduling balances the varying
// candidate sizes.  One persistent team serves all rounds: a single
// thread updates the shared state between rounds (inside an omp single
// construct, synchronised by barriers), avoiding repeated fork/join and
// allocation overhead.
std::vector<Cluster> qtClustering(const std::vector<Point>& points,
                                  const double threshold) {
    const int N = static_cast<int>(points.size());
    const double thr2 = threshold * threshold;
    std::vector<char> clustered(N, 0);
    std::vector<Cluster> clusters;

    std::vector<double> xs(N), ys(N);
    for (int i = 0; i < N; ++i) {
        xs[i] = points[i].x;
        ys[i] = points[i].y;
    }
    const double* xsPtr = xs.data();
    const double* ysPtr = ys.data();
    const char* clusteredPtr = clustered.data();

    std::vector<int> unclustered_indices;
    unclustered_indices.reserve(N);
    for (int i = 0; i < N; ++i) unclustered_indices.push_back(i);

    // Round state shared by the team (read-only during candidate
    // evaluation; updated by one thread between rounds).
    int S = N;
    const int* seedsPtr = unclustered_indices.data();
    int max_cardinality = -1;
    int best_seed = -1;
    std::vector<int> best_cluster_members;
    bool done = (N == 0);

    // Use at most omp_get_max_threads() threads (honours OMP_NUM_THREADS),
    // but avoid gross oversubscription for small inputs: at least ~16
    // points per thread.
    const int teamSize =
        std::min(omp_get_max_threads(), std::max(1, N / 16));

#pragma omp parallel num_threads(teamSize)
    {
        std::vector<double> maxD2(N);
        std::vector<int> members;
        members.reserve(64);
        std::vector<int> local_best_members;

        while (!done) {
            int local_best_card = -1;
            int local_best_seed = INT_MAX;

#pragma omp for schedule(dynamic, 1)
            for (int i = 0; i < S; ++i) {
                const int seed = seedsPtr[i];

                const int ub = initCandidate(seed, clusteredPtr, xsPtr, ysPtr,
                                             thr2, N, maxD2.data(), members);
                // Prune: this seed cannot beat the thread-local best
                // (cardinality upper bound, with the seed tie-break).
                if (ub < local_best_card ||
                    (ub == local_best_card && seed > local_best_seed)) {
                    continue;
                }
                const int cardinality = expandCandidate(xsPtr, ysPtr,
                                                        thr2, N, maxD2.data(), members);
                if (cardinality > local_best_card ||
                    (cardinality == local_best_card && seed < local_best_seed)) {
                    local_best_card = cardinality;
                    local_best_seed = seed;
                    local_best_members = members;
                }
            }

            // Merge this thread's best into the round best (deterministic
            // total order: cardinality descending, seed ascending).
#pragma omp critical
            {
                if (local_best_card > max_cardinality ||
                    (local_best_card == max_cardinality && local_best_seed < best_seed)) {
                    max_cardinality = local_best_card;
                    best_seed = local_best_seed;
                    best_cluster_members = local_best_members;
                }
            }

            // All merges must be visible before the round winner is taken.
#pragma omp barrier

#pragma omp single
            {
                if (best_seed >= 0 && max_cardinality > 0) {
                    Cluster cluster;
                    cluster.seed_point = best_seed;
                    cluster.members = best_cluster_members;
                    clusters.push_back(cluster);

                    for (int member : best_cluster_members) clustered[member] = 1;

                    unclustered_indices.erase(
                        std::remove_if(unclustered_indices.begin(), unclustered_indices.end(),
                                      [&clustered](int idx) { return clustered[idx]; }),
                        unclustered_indices.end()
                    );
                    S = static_cast<int>(unclustered_indices.size());
                    seedsPtr = unclustered_indices.data();
                    if (S == 0) done = true;
                } else {
                    done = true;
                }
                // Reset round best for the next round.
                max_cardinality = -1;
                best_seed = -1;
                best_cluster_members.clear();
            }
            // Implicit barrier at end of single: all threads observe the
            // updated shared state before the next round.
        }
    }  // omp parallel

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
