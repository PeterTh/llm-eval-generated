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

// ---------------------------------------------------------------------------
// Parallel QT clustering
// ---------------------------------------------------------------------------
// Parallelism: one persistent OpenMP team spans the whole clustering loop.
// In every round, each unclustered point is tried as a seed in parallel
// (`#pragma omp for schedule(dynamic,chunk)`); all candidate clusters in a round
// are built from the same read-only snapshot of the point coordinates and of
// the unclustered set, so they are independent.  A single thread then picks
// the winner exactly as the sequential code did -- strictly-greater
// cardinality wins, scanning seeds in ascending order, i.e. the lowest-index
// seed among maximum-cardinality candidates -- commits it, and the next
// round starts.  Results are therefore identical to the sequential program
// for any thread count.
//
// Per-candidate optimisation (semantics-preserving): instead of recomputing,
// at every growth step, the diameter contribution of every candidate against
// every member (O(N*K^2) distances per candidate), each candidate's running
// maximum distance to the current members is maintained incrementally
// (O(N*K)).  Only still-feasible candidates are tracked: once a candidate's
// running maximum reaches the threshold it can never be admitted (the
// maximum only grows as members are added), so it is dropped from the active
// list.  The active list stays in ascending point order, hence scanning it
// for the strict minimum reproduces the original tie-breaking.  Distances
// are screened with squared distances and a small guard band around
// threshold^2; anything in the guard band is decided with an exact sqrt()
// comparison, and admitted candidates store the exact sqrt() distance, so
// every accept/reject and ordering decision matches the original code.
//
// Each thread owns a Workspace (running maxima, active list, members) that
// is reused across all seeds and rounds -- no per-candidate allocation of
// timestamp/flag arrays, and no sharing/false-sharing between threads:
// during a round, threads only read the shared xs/ys/unclustered/clustered
// data and write private workspace plus their own result slot.

// Per-thread reusable scratch space.
struct Workspace {
    std::vector<double> cand_max;  // running max distance to current members, by point id
    std::vector<int> active;       // feasible candidates, ascending point id
    std::vector<int> members;      // cluster under construction

    explicit Workspace(int n) : cand_max(static_cast<size_t>(n), 0.0) {
        active.reserve(static_cast<size_t>(n));
        members.reserve(static_cast<size_t>(n > 1024 ? 1024 : n));
    }
};

// Build the greedy candidate cluster for one seed, filling ws.members.
// `unclustered` is the ascending snapshot of not-yet-clustered points for
// this round (exactly the points eligible as candidates, seed included).
// Returns the cluster cardinality.  Runs entirely on thread-private ws.
static inline int generateCandidateCluster(
        Workspace& ws, const int seed_point,
        const int* __restrict__ unclustered, const size_t unclustered_count,
        const double* __restrict__ xs, const double* __restrict__ ys,
        const double threshold, const double threshold2_hi) {
    double* __restrict__ cand_max = ws.cand_max.data();
    int* __restrict__ active = ws.active.data();
    const size_t active_cap = ws.active.capacity();
    (void)active_cap;
    size_t active_size = 0;

    ws.members.clear();
    ws.members.push_back(seed_point);

    // Initialise running maxima against the seed over unclustered points.
    const double sx = xs[seed_point];
    const double sy = ys[seed_point];
    for (size_t k = 0; k < unclustered_count; ++k) {
        const int cand = unclustered[k];
        if (cand == seed_point) continue;
        const double dx = xs[cand] - sx;
        const double dy = ys[cand] - sy;
        const double d2 = dx * dx + dy * dy;
        if (d2 >= threshold2_hi) continue;  // certainly >= threshold: infeasible forever
        const double d = std::sqrt(d2);
        if (d >= threshold) continue;       // guard band: exact decision
        cand_max[cand] = d;
        active[active_size++] = cand;
    }

    // Greedily add the feasible candidate minimising the running maximum
    // (the post-addition diameter), ties resolved to the smallest point id
    // because `active` is kept in ascending order and the scan is strict.
    while (active_size > 0) {
        double best_dist = threshold;
        size_t best_pos = active_size;
        for (size_t p = 0; p < active_size; ++p) {
            const int cand = active[p];
            const double cm = cand_max[cand];
            if (cm < best_dist) {
                best_dist = cm;
                best_pos = p;
            }
        }
        if (best_pos == active_size) break;  // no feasible candidate (defensive)

        const int best = active[best_pos];
        ws.members.push_back(best);

        // Update survivors against the new member and compact the list,
        // dropping the chosen point and every candidate that becomes
        // infeasible (its running maximum would reach the threshold).
        const double bx = xs[best];
        const double by = ys[best];
        size_t w = 0;
        for (size_t p = 0; p < active_size; ++p) {
            const int cand = active[p];
            if (cand == best) continue;
            const double dx = xs[cand] - bx;
            const double dy = ys[cand] - by;
            const double d2 = dx * dx + dy * dy;
            if (d2 >= threshold2_hi) continue;
            const double d = std::sqrt(d2);
            if (d >= threshold) continue;
            double& cm = cand_max[cand];
            if (d > cm) cm = d;
            active[w++] = cand;
        }
        active_size = w;
    }

    ws.active.resize(active_size);  // keep capacity; contents are per-call scratch
    return static_cast<int>(ws.members.size());
}

// Main QT clustering algorithm
std::vector<Cluster> qtClustering(const std::vector<Point>& points,
                                  const double threshold) {
    const int N = static_cast<int>(points.size());
    std::vector<Cluster> clusters;
    if (N <= 0) return clusters;

    // Flat coordinate arrays: read-only and shared by all threads.
    std::vector<double> xs(static_cast<size_t>(N));
    std::vector<double> ys(static_cast<size_t>(N));
    for (int i = 0; i < N; ++i) {
        xs[static_cast<size_t>(i)] = points[static_cast<size_t>(i)].x;
        ys[static_cast<size_t>(i)] = points[static_cast<size_t>(i)].y;
    }
    const double* const xs_data = xs.data();
    const double* const ys_data = ys.data();

    const double threshold2 = threshold * threshold;
    // Guard band: squared distances at/above this are certainly >= threshold
    // in exact arithmetic (relative margin dwarfs double rounding); values
    // between threshold2 and this bound fall back to an exact sqrt test.
    const double threshold2_hi = threshold2 * (1.0 + 4e-12);

    unsigned char* clustered_data = nullptr;
    std::vector<unsigned char> clustered(static_cast<size_t>(N), 0);
    clustered_data = clustered.data();

    std::vector<int> unclustered_indices;
    unclustered_indices.reserve(static_cast<size_t>(N));
    for (int i = 0; i < N; ++i) unclustered_indices.push_back(i);

    // Per-seed result slots, indexed by position in unclustered_indices.
    // Each parallel task writes only its own slot; slots (and their vector
    // capacities) persist across rounds.
    std::vector<int> cardinalities(static_cast<size_t>(N), 0);
    std::vector<std::vector<int>> all_candidates(static_cast<size_t>(N));

    bool done = unclustered_indices.empty();

    #pragma omp parallel default(shared)
    {
        Workspace ws(N);

        while (!done) {
            const size_t M = unclustered_indices.size();
            const int* const unc_data = unclustered_indices.data();

            // Try every unclustered point as a seed.  Candidate costs vary
            // widely with local density, so dynamic scheduling is used for
            // load balance; the chunk is sized to leave several chunks per
            // thread, which keeps dispatch overhead negligible when there
            // are far more seeds than threads.
            const int chunk = static_cast<int>(std::max<size_t>(
                    1, M / (static_cast<size_t>(omp_get_num_threads()) * 8)));
            #pragma omp for schedule(dynamic, chunk)
            for (size_t i = 0; i < M; ++i) {
                const int seed = unc_data[i];
                const int cardinality = generateCandidateCluster(
                        ws, seed, unc_data, M, xs_data, ys_data,
                        threshold, threshold2_hi);
                cardinalities[i] = cardinality;
                // Hand the built members to this seed's slot without a copy;
                // the slot's previous contents move into ws and are cleared
                // (capacity retained) for reuse by the next task.
                all_candidates[i].swap(ws.members);
                ws.members.clear();
            }
            // Implicit barrier: all candidate clusters of this round are ready.

            // Select the winner exactly as the sequential scan did: first
            // seed (lowest position) attaining the maximum cardinality.
            #pragma omp single
            {
                int max_cardinality = -1;
                size_t best_pos = 0;
                for (size_t i = 0; i < M; ++i) {
                    if (cardinalities[i] > max_cardinality) {
                        max_cardinality = cardinalities[i];
                        best_pos = i;
                    }
                }

                if (max_cardinality <= 0) {
                    done = true;  // no cluster can be formed
                } else {
                    Cluster cluster;
                    cluster.seed_point = unclustered_indices[best_pos];
                    cluster.members = std::move(all_candidates[best_pos]);
                    clusters.push_back(std::move(cluster));

                    const std::vector<int>& committed = clusters.back().members;
                    for (size_t i = 0; i < committed.size(); ++i) {
                        clustered_data[committed[i]] = 1;
                    }
                    unclustered_indices.erase(
                        std::remove_if(unclustered_indices.begin(), unclustered_indices.end(),
                                      [&](int idx) { return clustered_data[idx]; }),
                        unclustered_indices.end());
                    if (unclustered_indices.empty()) done = true;
                }
            }
            // Implicit barrier at end of `single` broadcasts done/clustered/
            // unclustered_indices updates before the next round's `omp for`.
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
