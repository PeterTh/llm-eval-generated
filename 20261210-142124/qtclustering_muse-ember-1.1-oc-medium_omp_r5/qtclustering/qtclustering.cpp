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
//
// Semantics preserved (up to the monotonic sqrt <-> squared-distance
// equivalence used for every comparison):
//  * A candidate cluster grows by repeatedly adding the unclustered point
//    whose maximum distance to the current members is smallest, subject to
//    that maximum being < threshold; ties go to the smallest point index.
//  * Each round selects, among all seeds, the candidate cluster of maximum
//    cardinality; ties go to the earliest seed in unclustered order.
//
// Two equivalent optimisations make this fast and scalable:
//  1. Incremental diameter tracking.  For a candidate point, its maximum
//     distance to the cluster is non-decreasing as the cluster grows, so we
//     maintain it incrementally (max with the distance to the newly added
//     member) instead of recomputing it over all members at every step.
//     Candidates whose maintained maximum reaches the threshold can never be
//     added later and are dropped.  The surviving ("alive") set is therefore
//     exactly the set of points within threshold of every current member.
//  2. A uniform spatial grid (cell size = threshold, when that is not too
//     fine).  Any point that can join a cluster seeded at s must lie within
//     threshold of s, hence in s's cell or a neighbouring cell.  Restricting
//     the initial candidate scan to those cells skips far-away points that
//     could never be admitted; alive-order does not matter because ties are
//     broken explicitly by point index.
//
// Parallelism: within a round every seed trial is independent (the
// `clustered` set is fixed for the whole round), so seeds are distributed
// over threads with a guided schedule.  Each thread keeps the best trial it
// has seen and merges are done under a critical section using the same
// (cardinality, seed-order) total order as the sequential scan, making the
// chosen cluster identical for any thread count / schedule.
// ---------------------------------------------------------------------------

struct Grid {
    int nx = 1, ny = 1;
    double cell_w = 1.0, cell_h = 1.0;
    std::vector<int> cell_start; // size nx*ny+1
    std::vector<int> cell_ids;   // points grouped by cell, ascending id within a cell
};

static inline int cellIndex(const Grid& g, double x, double y) {
    int cx = static_cast<int>(x / g.cell_w);
    int cy = static_cast<int>(y / g.cell_h);
    if (cx < 0) cx = 0; else if (cx >= g.nx) cx = g.nx - 1;
    if (cy < 0) cy = 0; else if (cy >= g.ny) cy = g.ny - 1;
    return cy * g.nx + cx;
}

Grid buildGrid(const std::vector<double>& xs, const std::vector<double>& ys,
               double threshold) {
    Grid g;
    const int kMaxCellsPerDim = 4096;
    const double thr = threshold;
    const double ndx = std::ceil(MAX_WIDTH / thr);
    const double ndy = std::ceil(MAX_HEIGHT / thr);
    const bool nx_capped = ndx > kMaxCellsPerDim;
    const bool ny_capped = ndy > kMaxCellsPerDim;
    int nx = nx_capped ? kMaxCellsPerDim : static_cast<int>(ndx);
    int ny = ny_capped ? kMaxCellsPerDim : static_cast<int>(ndy);
    if (nx < 1) nx = 1;
    if (ny < 1) ny = 1;
    if (nx_capped) nx = kMaxCellsPerDim;
    if (ny_capped) ny = kMaxCellsPerDim;
    g.nx = nx; g.ny = ny;
    // Cell width >= thr in all cases (uncapped: exactly thr, except a possibly
    // narrower final cell; capped: MAX/kMaxCellsPerDim > thr).  Hence a point
    // within thr of a seed differs by at most one cell index in each dimension.
    g.cell_w = nx_capped ? MAX_WIDTH / nx : thr;
    g.cell_h = ny_capped ? MAX_HEIGHT / ny : thr;
    const int ncells = nx * ny;
    g.cell_start.assign(static_cast<size_t>(ncells) + 1, 0);
    const int N = static_cast<int>(xs.size());
    for (int i = 0; i < N; ++i) g.cell_start[cellIndex(g, xs[i], ys[i]) + 1]++;
    for (int c = 0; c < ncells; ++c) g.cell_start[c + 1] += g.cell_start[c];
    g.cell_ids.resize(N);
    std::vector<int> cursor(g.cell_start.begin(), g.cell_start.end() - 1);
    for (int i = 0; i < N; ++i) {
        const int c = cellIndex(g, xs[i], ys[i]);
        g.cell_ids[cursor[c]++] = i;
    }
    return g;
}

// Per-thread reusable scratch buffers for candidate-cluster generation.
struct Scratch {
    std::vector<int> alive_id;
    std::vector<double> alive_max2; // squared max distance to current members
    std::vector<int> cand;
    std::vector<int> members;
};

// Generate a candidate cluster starting from a seed point.
// Returns its cardinality; the member list is left in scratch.members.
static inline int generateCandidateCluster(const int seed,
                                           const unsigned char* clustered,
                                           const double* xs, const double* ys,
                                           const double threshold2,
                                           const int point_count,
                                           const Grid& grid,
                                           Scratch& scratch) {
    scratch.cand.clear();
    scratch.alive_id.clear();
    scratch.alive_max2.clear();
    scratch.members.clear();

    const double sx = xs[seed], sy = ys[seed];
    scratch.members.push_back(seed);

    // Initial alive set: unclustered points (other than the seed) within
    // threshold of the seed, scanned either over the neighbouring grid cells
    // or over all points when the neighbourhood covers much of the data.
    const int scx = std::min(grid.nx - 1, std::max(0, static_cast<int>(sx / grid.cell_w)));
    const int scy = std::min(grid.ny - 1, std::max(0, static_cast<int>(sy / grid.cell_h)));
    int neighbour_count = 0;
    for (int cy = std::max(0, scy - 1); cy <= std::min(grid.ny - 1, scy + 1); ++cy)
        for (int cx = std::max(0, scx - 1); cx <= std::min(grid.nx - 1, scx + 1); ++cx) {
            const int c = cy * grid.nx + cx;
            neighbour_count += grid.cell_start[c + 1] - grid.cell_start[c];
        }

    auto consider = [&](int cand) {
        if (cand == seed || clustered[cand]) return;
        const double dx = xs[cand] - sx;
        const double dy = ys[cand] - sy;
        const double d2 = dx * dx + dy * dy;
        if (d2 < threshold2) {
            scratch.alive_id.push_back(cand);
            scratch.alive_max2.push_back(d2);
        }
    };

    if (neighbour_count * 2 < point_count) {
        scratch.cand.reserve(static_cast<size_t>(neighbour_count));
        for (int cy = std::max(0, scy - 1); cy <= std::min(grid.ny - 1, scy + 1); ++cy)
            for (int cx = std::max(0, scx - 1); cx <= std::min(grid.nx - 1, scx + 1); ++cx) {
                const int c = cy * grid.nx + cx;
                for (int k = grid.cell_start[c]; k < grid.cell_start[c + 1]; ++k)
                    scratch.cand.push_back(grid.cell_ids[k]);
            }
        for (int cand : scratch.cand) consider(cand);
    } else {
        for (int cand = 0; cand < point_count; ++cand) consider(cand);
    }

    int* alive_id = scratch.alive_id.data();
    double* alive_max2 = scratch.alive_max2.data();
    int alive_sz = static_cast<int>(scratch.alive_id.size());

    while (alive_sz > 0) {
        // Closest candidate: smallest maintained max distance, tie -> smallest id.
        int best_idx = 0;
        for (int i = 1; i < alive_sz; ++i) {
            if (alive_max2[i] < alive_max2[best_idx] ||
                (alive_max2[i] == alive_max2[best_idx] && alive_id[i] < alive_id[best_idx])) {
                best_idx = i;
            }
        }
        const int best = alive_id[best_idx];
        scratch.members.push_back(best);

        // Fold the new member into every other candidate's maintained maximum
        // and drop those that can no longer satisfy the diameter threshold.
        const double bx = xs[best], by = ys[best];
        int w = 0;
        for (int r = 0; r < alive_sz; ++r) {
            if (r == best_idx) continue;
            const int id = alive_id[r];
            const double dx = xs[id] - bx;
            const double dy = ys[id] - by;
            const double d2 = dx * dx + dy * dy;
            const double nd = d2 > alive_max2[r] ? d2 : alive_max2[r];
            if (nd < threshold2) {
                alive_id[w] = id;
                alive_max2[w] = nd;
                ++w;
            }
        }
        alive_sz = w;
    }

    return static_cast<int>(scratch.members.size());
}

// Main QT clustering algorithm
std::vector<Cluster> qtClustering(const std::vector<Point>& points,
                                  const double threshold) {
    const int N = static_cast<int>(points.size());
    std::vector<unsigned char> clustered(N, 0);
    std::vector<int> unclustered_indices;
    unclustered_indices.reserve(static_cast<size_t>(N));
    for (int i = 0; i < N; ++i) unclustered_indices.push_back(i);
    std::vector<Cluster> clusters;

    // Flat coordinate arrays and the static spatial grid (points never move).
    std::vector<double> xs(static_cast<size_t>(N)), ys(static_cast<size_t>(N));
    for (int i = 0; i < N; ++i) { xs[i] = points[i].x; ys[i] = points[i].y; }
    const Grid grid = buildGrid(xs, ys, threshold);
    const double threshold2 = threshold * threshold;
    const double* xs_data = xs.data();
    const double* ys_data = ys.data();
    const unsigned char* clustered_data = clustered.data();

    // Main clustering loop: one best cluster is selected per round.  A single
    // persistent OpenMP team carries the whole loop (one work-sharing round
    // per cluster), avoiding repeated team creation between rounds.  Every
    // seed trial in a round reads the same `clustered` state and writes only
    // thread-private scratch, so trials run fully in parallel; the winning
    // trial is merged deterministically and applied by a single thread.
    int global_cardinality = -1;
    int global_seed_order = -1;
    int global_seed = -1;
    std::vector<int> global_members;
    bool done = false;

    // Respect the runtime's thread limit (OMP_NUM_THREADS / cores), but do
    // not field more threads than the round's seed trials can feed (aiming
    // for at least ~64 trials per thread in the first, largest round): with
    // hundreds of threads the per-round barriers/scheduling cost dominates.
    const int team_size =
        std::min(omp_get_max_threads(), std::max(1, N / 64));

    #pragma omp parallel num_threads(team_size)
    {
        Scratch scratch;
        scratch.alive_id.reserve(256);
        scratch.alive_max2.reserve(256);
        scratch.cand.reserve(256);
        scratch.members.reserve(64);

        while (true) {
            const int U = static_cast<int>(unclustered_indices.size());
            int local_cardinality = -1;
            int local_seed_order = -1;
            int local_seed = -1;
            std::vector<int> local_members;

            #pragma omp for schedule(guided, 1) nowait
            for (int i = 0; i < U; ++i) {
                const int seed = unclustered_indices[i];
                if (clustered_data[seed]) continue;
                const int cardinality = generateCandidateCluster(
                    seed, clustered_data, xs_data, ys_data, threshold2, N, grid, scratch);
                if (cardinality > local_cardinality ||
                    (cardinality == local_cardinality && i < local_seed_order)) {
                    local_cardinality = cardinality;
                    local_seed_order = i;
                    local_seed = seed;
                    local_members.assign(scratch.members.begin(), scratch.members.end());
                }
            }

            // Deterministic merge: largest cardinality, then earliest seed order.
            #pragma omp critical
            {
                if (local_seed >= 0 &&
                    (local_cardinality > global_cardinality ||
                     (local_cardinality == global_cardinality &&
                      (global_seed_order < 0 || local_seed_order < global_seed_order)))) {
                    global_cardinality = local_cardinality;
                    global_seed_order = local_seed_order;
                    global_seed = local_seed;
                    global_members = local_members;
                }
            }

            #pragma omp barrier // all merges visible before the winner is applied

            #pragma omp single
            {
                if (global_seed >= 0 && global_cardinality > 0) {
                    Cluster cluster;
                    cluster.seed_point = global_seed;
                    cluster.members = global_members;
                    clusters.push_back(std::move(cluster));

                    for (int m : global_members) clustered[m] = 1;

                    int w = 0;
                    for (int idx : unclustered_indices)
                        if (!clustered[idx]) unclustered_indices[w++] = idx;
                    unclustered_indices.resize(static_cast<size_t>(w));
                } else {
                    done = true;
                }
                global_cardinality = -1;
                global_seed_order = -1;
                global_seed = -1;
                global_members.clear();
            } // implicit barrier: round updates visible to every thread

            if (done) break;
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
