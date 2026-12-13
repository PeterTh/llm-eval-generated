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

// ---- Parallel QT helpers -------------------------------------------------
// A uniform grid (cell size == threshold) lets a seed enumerate exactly the
// points within threshold of it (3x3 neighbouring cells) instead of all
// points.  Counting-sort layout: points grouped by cell, read-only/shared.
struct GridIndex {
    bool enabled = false;
    double min_x = 0.0, min_y = 0.0, cell = 1.0;
    int nx = 0, ny = 0;
    std::vector<int> cell_start;   // size nx*ny+1
    std::vector<int> cell_points;  // point ids sorted by cell
};

GridIndex buildGrid(const std::vector<double>& xs, const std::vector<double>& ys,
                    double threshold) {
    GridIndex g;
    const int n = static_cast<int>(xs.size());
    if (n == 0 || !(threshold > 0.0)) return g;
    double min_x = xs[0], max_x = xs[0], min_y = ys[0], max_y = ys[0];
    for (int i = 1; i < n; ++i) {
        min_x = std::min(min_x, xs[i]); max_x = std::max(max_x, xs[i]);
        min_y = std::min(min_y, ys[i]); max_y = std::max(max_y, ys[i]);
    }
    const double ndx = (max_x - min_x) / threshold + 1.0;
    const double ndy = (max_y - min_y) / threshold + 1.0;
    // Fall back to a full scan if the grid would be absurdly large.
    if (!(ndx >= 1.0) || !(ndy >= 1.0) || ndx > 1e6 || ndy > 1e6 ||
        ndx * ndy > std::max(4000000.0, 8.0 * static_cast<double>(n))) {
        return g;
    }
    g.cell = threshold;
    g.min_x = min_x; g.min_y = min_y;
    g.nx = std::max(1, static_cast<int>(ndx));
    g.ny = std::max(1, static_cast<int>(ndy));
    const int ncells = g.nx * g.ny;
    g.cell_start.assign(static_cast<size_t>(ncells) + 1, 0);
    auto cell_of = [&](int i) {
        int cx = static_cast<int>((xs[i] - min_x) / threshold);
        int cy = static_cast<int>((ys[i] - min_y) / threshold);
        cx = std::min(std::max(cx, 0), g.nx - 1);
        cy = std::min(std::max(cy, 0), g.ny - 1);
        return cy * g.nx + cx;
    };
    for (int i = 0; i < n; ++i) g.cell_start[cell_of(i) + 1]++;
    for (int c = 0; c < ncells; ++c) g.cell_start[c + 1] += g.cell_start[c];
    g.cell_points.resize(n);
    std::vector<int> cursor(g.cell_start.begin(), g.cell_start.end() - 1);
    for (int i = 0; i < n; ++i) g.cell_points[cursor[cell_of(i)]++] = i;
    g.enabled = true;
    return g;
}

// Per-thread reusable buffers for candidate-cluster evaluation.
struct CandidateScratch {
    std::vector<int> members;
    std::vector<int> active;
    std::vector<double> max_dist2;        // per point: max dist^2 to members
    std::vector<unsigned char> in_cluster;
    CandidateScratch() = default;
    explicit CandidateScratch(int n) : max_dist2(n, 0.0), in_cluster(n, 0) {
        members.reserve(64);
        active.reserve(64);
    }
};

// Greedy candidate cluster from `seed`, with exactly the original semantics:
// repeatedly add the unclustered point minimising the largest distance to
// the current members (ties: smallest point index), provided that largest
// distance squared stays below threshold^2.  Maintaining, for every still
// eligible point, its maximum squared distance to the members seen so far
// (and dropping a point as soon as that maximum reaches the threshold, since
// it can then never become eligible again) avoids the original
// O(cluster_size) recomputation per candidate per addition.  Squared
// distances are compared throughout; sqrt is monotone, so the minimiser and
// the threshold test coincide with the original distance formulation.
inline int evaluateCandidate(int seed, const unsigned char* clustered,
                             const double* xs, const double* ys, int n,
                             double thresh2, const GridIndex* grid,
                             CandidateScratch& scr,
                             std::vector<int>* out_members) {
    scr.members.clear();
    scr.active.clear();
    scr.members.push_back(seed);
    scr.in_cluster[seed] = 1;
    const double sx = xs[seed], sy = ys[seed];
    auto consider = [&](int p) {
        if (p == seed || clustered[p] || scr.in_cluster[p]) return;
        const double dx = xs[p] - sx, dy = ys[p] - sy;
        const double d2 = dx * dx + dy * dy;
        if (d2 < thresh2) {
            scr.max_dist2[p] = d2;
            scr.active.push_back(p);
        }
    };
    if (grid != nullptr && grid->enabled) {
        int cx = static_cast<int>((sx - grid->min_x) / grid->cell);
        int cy = static_cast<int>((sy - grid->min_y) / grid->cell);
        cx = std::min(std::max(cx, 0), grid->nx - 1);
        cy = std::min(std::max(cy, 0), grid->ny - 1);
        for (int gy = std::max(cy - 1, 0); gy <= std::min(cy + 1, grid->ny - 1); ++gy) {
            for (int gx = std::max(cx - 1, 0); gx <= std::min(cx + 1, grid->nx - 1); ++gx) {
                const int c = gy * grid->nx + gx;
                for (int idx = grid->cell_start[c]; idx < grid->cell_start[c + 1]; ++idx)
                    consider(grid->cell_points[idx]);
            }
        }
    } else {
        for (int p = 0; p < n; ++p) consider(p);
    }

    while (!scr.active.empty()) {
        // Closest eligible point: min max_dist2, tie-break smallest index.
        int best_pos = 0;
        int best_point = scr.active[0];
        double best_d2 = scr.max_dist2[best_point];
        for (size_t i = 1; i < scr.active.size(); ++i) {
            const int p = scr.active[i];
            const double d2 = scr.max_dist2[p];
            if (d2 < best_d2 || (d2 == best_d2 && p < best_point)) {
                best_d2 = d2; best_point = p; best_pos = static_cast<int>(i);
            }
        }
        (void)best_pos;
        scr.members.push_back(best_point);
        scr.in_cluster[best_point] = 1;
        const double bx = xs[best_point], by = ys[best_point];
        int write = 0;
        for (size_t i = 0; i < scr.active.size(); ++i) {
            const int p = scr.active[i];
            if (p == best_point) continue;
            const double dx = xs[p] - bx, dy = ys[p] - by;
            const double d2 = dx * dx + dy * dy;
            const double nd2 = scr.max_dist2[p] > d2 ? scr.max_dist2[p] : d2;
            if (nd2 < thresh2) {
                scr.max_dist2[p] = nd2;
                scr.active[write++] = p;
            }
        }
        scr.active.resize(write);
    }

    const int cardinality = static_cast<int>(scr.members.size());
    for (int m : scr.members) scr.in_cluster[m] = 0;
    if (out_members != nullptr) *out_members = scr.members;
    return cardinality;
}

// Main QT clustering algorithm
std::vector<Cluster> qtClustering(const std::vector<Point>& points,
                                  const double threshold) {
    const int N = static_cast<int>(points.size());
    if (N == 0) return {};

    // Split coordinates for contiguous, vector-friendly access.
    std::vector<double> xs(N), ys(N);
    for (int i = 0; i < N; ++i) { xs[i] = points[i].x; ys[i] = points[i].y; }
    const double* xs_data = xs.data();
    const double* ys_data = ys.data();
    const double thresh2 = threshold * threshold;

    GridIndex grid = buildGrid(xs, ys, threshold);
    const GridIndex* grid_ptr = grid.enabled ? &grid : nullptr;

    std::vector<unsigned char> clustered(N, 0);
    std::vector<int> unclustered_indices(N);
    for (int i = 0; i < N; ++i) unclustered_indices[i] = i;
    std::vector<Cluster> clusters;

    // One scratch buffer per thread, reused for every seed evaluation:
    // no allocation or synchronisation inside the parallel loops.
    const int max_threads = std::max(1, omp_get_max_threads());
    // Never launch more threads than the per-round work below can feed;
    // this also caps oversubscription on many-core hosts for small inputs.
    const int scratch_count = std::min(max_threads, 128);
    std::vector<CandidateScratch> scratches;
    scratches.reserve(scratch_count);
    for (int t = 0; t < scratch_count; ++t) scratches.emplace_back(N);

    // Rough per-seed work estimate (grid neighbours scanned + active-set
    // filtering over a typical cluster), used only to size the team.
    double bbox_area = 0.0;
    {
        double min_x = xs[0], max_x = xs[0], min_y = ys[0], max_y = ys[0];
        for (int i = 1; i < N; ++i) {
            min_x = std::min(min_x, xs[i]); max_x = std::max(max_x, xs[i]);
            min_y = std::min(min_y, ys[i]); max_y = std::max(max_y, ys[i]);
        }
        bbox_area = (max_x - min_x) * (max_y - min_y);
        if (!(bbox_area > 0.0)) bbox_area = 1.0;
    }
    const double density = static_cast<double>(N) / bbox_area;
    const double scan_est = grid.enabled
        ? std::min(static_cast<double>(N), density * 9.0 * thresh2)
        : static_cast<double>(N);
    const double active_est =
        std::min(static_cast<double>(N), density * 3.141592653589793 * thresh2);
    const double work_per_seed = scan_est + 8.0 * active_est + 16.0;

    std::vector<int> cardinalities(N);

    // Main clustering loop.  In each round every unclustered seed is
    // evaluated independently against the same read-only `clustered`
    // snapshot, so seeds can be tried in parallel; the winning seed is
    // then chosen deterministically (largest cardinality, earliest
    // unclustered index on ties -- exactly as the sequential scan did).
    while (!unclustered_indices.empty()) {
        const int num_seeds = static_cast<int>(unclustered_indices.size());

        int team = static_cast<int>(work_per_seed * num_seeds / 16384.0);
        team = std::max(1, std::min(scratch_count, team));
        team = std::min(team, std::max(1, (num_seeds + 15) / 16));

        #pragma omp parallel num_threads(team)
        {
            const int tid = omp_get_thread_num();
            CandidateScratch& scr = scratches[tid];
            // Dynamic scheduling: candidate sizes vary widely per seed.
            #pragma omp for schedule(dynamic, 16)
            for (int i = 0; i < num_seeds; ++i) {
                cardinalities[i] = evaluateCandidate(
                    unclustered_indices[i], clustered.data(), xs_data, ys_data, N,
                    thresh2, grid_ptr, scr, nullptr);
            }
        }

        int max_cardinality = -1;
        int best_idx = -1;
        for (int i = 0; i < num_seeds; ++i) {
            if (cardinalities[i] > max_cardinality) {
                max_cardinality = cardinalities[i];
                best_idx = i;
            }
        }
        if (best_idx < 0 || max_cardinality <= 0) break;

        const int best_seed = unclustered_indices[best_idx];
        // Regenerate only the winning cluster (cheap, and avoids storing a
        // member list for every candidate in every round).
        std::vector<int> best_cluster_members;
        evaluateCandidate(best_seed, clustered.data(), xs_data, ys_data, N,
                          thresh2, grid_ptr, scratches[0], &best_cluster_members);

        Cluster cluster;
        cluster.seed_point = best_seed;
        cluster.members = std::move(best_cluster_members);
        for (int m : cluster.members) clustered[m] = 1;
        clusters.push_back(std::move(cluster));

        // Compact the unclustered list, preserving order.
        size_t write = 0;
        for (size_t i = 0; i < unclustered_indices.size(); ++i) {
            const int idx = unclustered_indices[i];
            if (!clustered[idx]) unclustered_indices[write++] = idx;
        }
        unclustered_indices.resize(write);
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
