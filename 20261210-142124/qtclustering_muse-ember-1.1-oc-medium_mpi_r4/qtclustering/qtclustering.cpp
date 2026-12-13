// QT Clustering Benchmark - MPI parallel version
//
// QT (Quality Threshold) clustering builds clusters greedily: repeatedly
// select, among all unclustered seeds, the candidate cluster of maximum
// cardinality (smallest seed on ties), starting each candidate from its
// seed and iteratively adding the point whose maximum distance to the
// current cluster is smallest while staying below the threshold.
//
// Parallelization (MPI, distributed memory):
//  * Seeds are statically partitioned cyclically (seed % size == rank),
//    which interleaves spatially-correlated seeds across ranks.
//  * Data (points, spatial grid, clustered flags, chosen clusters) is
//    replicated; it is read-only except for the clustered flags.
//  * Each rank evaluates candidate clusters for its own seeds, keeping
//    the local best (largest cardinality, smallest seed). One
//    MPI_Allgather per outer iteration selects the global best with the
//    original tie-breaking, then MPI_Bcast distributes its members.
//  * Every rank applies the same update, so all ranks stay in lockstep.
//
// Exactness-preserving optimizations inside candidate generation:
//  * Squared distances are compared (monotone); sqrt() is consulted
//    only for candidates within 1e-12 relative of the incumbent best or
//    of the threshold, reproducing the original sqrt-based decisions
//    and tie-breaking (smallest candidate index).
//  * The maximum squared distance to the growing cluster is maintained
//    incrementally: O(|cluster| * neighbours) instead of
//    O(|cluster|^2 * N). Candidates at/above threshold are dead forever
//    within a candidate (the max only grows) and are skipped.
//  * Only points within threshold of the seed can ever join a candidate
//    (all members are within diameter of the seed), so candidates are
//    restricted to a uniform-grid neighbourhood of the seed.
//  * Candidate clusters are cached per owned seed across outer
//    iterations. A cached candidate remains valid iff none of its
//    members has since been clustered (removing points that were never
//    chosen cannot change any greedy pick: induction on the picks).
//    Invalidated candidates are rebuilt; only they cost work in later
//    iterations. A candidate whose neighbour-count upper bound cannot
//    beat the current local best is skipped (never cached).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include <mpi.h>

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

// Uniform grid over the point set (CSR by cell) for neighbourhood queries.
struct Grid {
    int nx = 1, ny = 1;
    double cell_w = MAX_WIDTH, cell_h = MAX_HEIGHT;
    int rx = 1, ry = 1;                 // cell rings that can contain distance < threshold
    std::vector<int> offsets;           // nx*ny+1 CSR offsets
    std::vector<int> cell_points;       // point ids grouped by cell
};

Grid buildGrid(const std::vector<double>& xs, const std::vector<double>& ys,
               const int n, const double threshold) {
    Grid g;
    // Cap the grid resolution so a tiny threshold cannot explode it;
    // widening cells only increases the ring radius, never misses points.
    const int max_cells_per_dim = 1024;
    auto cells_for = [&](double extent) {
        double c = std::ceil(extent / threshold);
        if (!(c >= 1.0)) c = 1.0;
        if (c > max_cells_per_dim) c = max_cells_per_dim;
        return static_cast<int>(c);
    };
    g.nx = cells_for(MAX_WIDTH);
    g.ny = cells_for(MAX_HEIGHT);
    g.cell_w = MAX_WIDTH / g.nx;
    g.cell_h = MAX_HEIGHT / g.ny;
    g.rx = std::min(g.nx, static_cast<int>(std::ceil(threshold / g.cell_w)));
    g.ry = std::min(g.ny, static_cast<int>(std::ceil(threshold / g.cell_h)));
    if (g.rx < 1) g.rx = 1;
    if (g.ry < 1) g.ry = 1;

    const int ncells = g.nx * g.ny;
    g.offsets.assign(ncells + 1, 0);
    std::vector<int> cell_of(n);
    for (int i = 0; i < n; ++i) {
        int cx = static_cast<int>(xs[i] / g.cell_w);
        int cy = static_cast<int>(ys[i] / g.cell_h);
        cx = std::min(std::max(cx, 0), g.nx - 1);
        cy = std::min(std::max(cy, 0), g.ny - 1);
        const int cell = cy * g.nx + cx;
        cell_of[i] = cell;
        ++g.offsets[cell + 1];
    }
    for (int c = 0; c < ncells; ++c) g.offsets[c + 1] += g.offsets[c];
    g.cell_points.resize(n);
    std::vector<int> cursor(g.offsets.begin(), g.offsets.end() - 1);
    for (int i = 0; i < n; ++i) g.cell_points[cursor[cell_of[i]]++] = i;
    return g;
}

// True iff sqrt(sq) >= threshold, deciding near-boundary cases with sqrt()
// exactly as the original code did.
inline bool atOrAboveThreshold(const double sq, const double thr_sq,
                               const double threshold) {
    if (sq < thr_sq * (1.0 - 1e-12)) return false;
    if (sq > thr_sq * (1.0 + 1e-12)) return true;
    return std::sqrt(sq) >= threshold;
}

// Main QT clustering algorithm, MPI-parallel over seeds (see header).
std::vector<Cluster> qtClustering(const std::vector<Point>& points,
                                  const double threshold,
                                  const int rank, const int size) {
    const int n = static_cast<int>(points.size());
    const double thr_sq = threshold * threshold;

    // Flat coordinate arrays for cache-friendly distance work.
    std::vector<double> xs(n), ys(n);
    for (int i = 0; i < n; ++i) { xs[i] = points[i].x; ys[i] = points[i].y; }

    const Grid grid = buildGrid(xs, ys, n, threshold);

    std::vector<char> clustered(n, 0);
    std::vector<Cluster> clusters;

    // Per-owned-seed candidate cache (candidates of other ranks are
    // recomputed there, never transferred except the winning cluster).
    std::vector<std::vector<int>> cache_members(n);
    std::vector<char> cache_valid(n, 0);

    // Scratch reused across candidate generations.
    std::vector<double> max_sq(n, 0.0);   // max squared dist to current cluster (alive only)
    std::vector<char> in_cluster(n, 0);
    std::vector<char> dead(n, 0);
    std::vector<int> alive;
    alive.reserve(1024);
    std::vector<int> cand_members;
    cand_members.reserve(1024);

    auto dist_sq = [&](int a, int b) {
        const double dx = xs[a] - xs[b];
        const double dy = ys[a] - ys[b];
        return dx * dx + dy * dy;
    };

    // Collect unclustered points within threshold of the seed (the only
    // points that can ever join this candidate), ascending by index, and
    // initialise their max squared distance (to the seed).
    auto build_alive = [&](const int seed) {
        alive.clear();
        int cx = static_cast<int>(xs[seed] / grid.cell_w);
        int cy = static_cast<int>(ys[seed] / grid.cell_h);
        cx = std::min(std::max(cx, 0), grid.nx - 1);
        cy = std::min(std::max(cy, 0), grid.ny - 1);
        const int x0 = std::max(0, cx - grid.rx), x1 = std::min(grid.nx - 1, cx + grid.rx);
        const int y0 = std::max(0, cy - grid.ry), y1 = std::min(grid.ny - 1, cy + grid.ry);
        for (int gy = y0; gy <= y1; ++gy) {
            for (int gx = x0; gx <= x1; ++gx) {
                const int cell = gy * grid.nx + gx;
                for (int k = grid.offsets[cell]; k < grid.offsets[cell + 1]; ++k) {
                    const int idx = grid.cell_points[k];
                    if (idx == seed || clustered[idx]) continue;
                    const double sq = dist_sq(idx, seed);
                    if (!atOrAboveThreshold(sq, thr_sq, threshold)) {
                        alive.push_back(idx);
                        max_sq[idx] = sq;
                        dead[idx] = 0;
                    }
                }
            }
        }
        std::sort(alive.begin(), alive.end());
    };

    // Greedy candidate generation for a seed whose alive set is built.
    // Fills cand_members; returns its size. Restores in_cluster scratch.
    auto generate_candidate = [&](const int seed) {
        cand_members.clear();
        cand_members.push_back(seed);
        in_cluster[seed] = 1;

        for (;;) {
            // Closest alive candidate: smallest max distance, ties to the
            // smallest index (alive is sorted ascending, comparisons are
            // strict). Squared distances decide except within 1e-12
            // relative, where sqrt() reproduces the original ordering.
            int best = -1;
            double best_sq = 0.0;
            for (const int c : alive) {
                if (in_cluster[c] || dead[c]) continue;
                const double sq = max_sq[c];
                if (best < 0) { best = c; best_sq = sq; continue; }
                if (sq < best_sq) {
                    if (best_sq - sq > 1e-12 * best_sq) {
                        best = c; best_sq = sq;
                    } else if (std::sqrt(sq) < std::sqrt(best_sq)) {
                        best = c; best_sq = sq;
                    }
                }
            }
            if (best < 0) break;

            cand_members.push_back(best);
            in_cluster[best] = 1;
            const double bx = xs[best], by = ys[best];
            for (const int c : alive) {
                if (in_cluster[c] || dead[c]) continue;
                const double dx = xs[c] - bx;
                const double dy = ys[c] - by;
                const double sq = dx * dx + dy * dy;
                if (sq > max_sq[c]) {
                    max_sq[c] = sq;
                    if (atOrAboveThreshold(sq, thr_sq, threshold)) dead[c] = 1;
                }
            }
        }
        for (const int m : cand_members) in_cluster[m] = 0;
        return static_cast<int>(cand_members.size());
    };

    std::vector<int> all_cards(size), all_seeds(size);
    int remaining = n;

    while (remaining > 0) {
        int local_card = -1;
        int local_seed = -1;

        // Evaluate owned seeds in ascending order (tie -> smallest seed).
        for (int seed = rank; seed < n; seed += size) {
            if (clustered[seed]) continue;

            int card;
            if (cache_valid[seed]) {
                // Valid iff no member has been clustered since it was built.
                bool valid = true;
                for (const int m : cache_members[seed]) {
                    if (clustered[m]) { valid = false; break; }
                }
                if (valid) {
                    card = static_cast<int>(cache_members[seed].size());
                    if (card > local_card) { local_card = card; local_seed = seed; }
                    continue;
                }
                cache_valid[seed] = 0;
            }

            build_alive(seed);
            // Upper bound: every member must lie within threshold of the seed.
            const int ub = static_cast<int>(alive.size()) + 1;
            if (local_card >= 0 &&
                (ub < local_card || (ub == local_card && seed > local_seed))) {
                continue;  // cannot beat the local best; do not cache
            }

            card = generate_candidate(seed);
            cache_members[seed] = cand_members;
            cache_valid[seed] = 1;
            if (card > local_card) { local_card = card; local_seed = seed; }
        }

        // Global winner: maximum cardinality, smallest seed on ties.
        MPI_Allgather(&local_card, 1, MPI_INT, all_cards.data(), 1, MPI_INT, MPI_COMM_WORLD);
        MPI_Allgather(&local_seed, 1, MPI_INT, all_seeds.data(), 1, MPI_INT, MPI_COMM_WORLD);

        int win_card = -1, win_seed = -1, win_owner = -1;
        for (int r = 0; r < size; ++r) {
            if (all_cards[r] > win_card ||
                (all_cards[r] == win_card && all_seeds[r] >= 0 &&
                 (win_seed < 0 || all_seeds[r] < win_seed))) {
                win_card = all_cards[r];
                win_seed = all_seeds[r];
                win_owner = r;
            }
        }
        // win_owner must be the rank whose local_seed == win_seed; the
        // loop above records exactly that rank for the winning pair, but
        // a later rank tying on card with a larger seed does not replace
        // it, and a smaller seed always replaces it. Guard against a
        // rank reporting seed -1 with card -1 overwriting via == above:
        // that requires all_seeds[r] >= 0, so it cannot happen.

        if (win_card <= 0 || win_seed < 0) break;

        // win_card is the winner's cached candidate size on its owner.
        const int best_size = win_card;
        std::vector<int> best_members(best_size);
        if (rank == win_owner) {
            best_members = cache_members[win_seed];
        }
        MPI_Bcast(best_members.data(), best_size, MPI_INT, win_owner, MPI_COMM_WORLD);

        Cluster cluster;
        cluster.seed_point = win_seed;
        cluster.members = best_members;
        clusters.push_back(std::move(cluster));

        for (const int m : best_members) clustered[m] = 1;
        remaining -= best_size;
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
    MPI_Init(&argc, &argv);
    int rank = 0, mpi_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);
    const bool is_root = (rank == 0);

    int num_points = 1000;
    double threshold = 2.0;
    bool validate = false;
    bool printResults = false;
    int exit_code = 0;

    // Parse command line arguments (identical on every rank)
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
            if (is_root) printUsage(argv[0]);
            MPI_Finalize();
            return 0;
        } else {
            if (is_root) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 1;
        }
    }

    if (num_points <= 0 || threshold <= 0.0) {
        if (is_root) {
            printf("Error: Invalid parameters (num_points=%d, threshold=%.2f)\n",
                   num_points, threshold);
        }
        MPI_Finalize();
        return 1;
    }

    if (is_root) {
        printf("QT Clustering Benchmark\n");
        printf("Number of points: %d\n", num_points);
        printf("Distance threshold: %.2f\n", threshold);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // Generate synthetic data (deterministic: identical on every rank)
    std::vector<Point> points(num_points);
    generateSyntheticData(points, num_points);

    // Perform QT clustering; synchronise so the timer spans all ranks.
    MPI_Barrier(MPI_COMM_WORLD);
    auto cluster_start = std::chrono::high_resolution_clock::now();

    const std::vector<Cluster> clusters = qtClustering(points, threshold, rank, mpi_size);

    auto cluster_end = std::chrono::high_resolution_clock::now();
    MPI_Barrier(MPI_COMM_WORLD);
    const long local_cluster_time = std::chrono::duration_cast<std::chrono::milliseconds>(
        cluster_end - cluster_start).count();
    long max_cluster_time = local_cluster_time;
    MPI_Reduce(&local_cluster_time, &max_cluster_time, 1, MPI_LONG, MPI_MAX,
               0, MPI_COMM_WORLD);
    const auto cluster_time = std::chrono::milliseconds(max_cluster_time);

    // Statistics are replicated identically on every rank; only root prints.
    int total_clustered = 0;
    int max_cluster_size = 0;
    for (size_t i = 0; i < clusters.size(); ++i) {
        const int sz = static_cast<int>(clusters[i].members.size());
        total_clustered += sz;
        max_cluster_size = std::max(max_cluster_size, sz);
    }
    const double avg_cluster_size = clusters.empty() ? 0.0 :
        static_cast<double>(total_clustered) / clusters.size();
    const double time_sec = cluster_time.count() / 1000.0;
    const double clusters_per_sec = time_sec > 0.0 ? clusters.size() / time_sec : 0.0;
    const double points_per_sec = time_sec > 0.0 ? num_points / time_sec : 0.0;

    if (is_root) {
        printf("Clustering time: %ld ms\n", cluster_time.count());
        printf("Clusters found: %zu\n", clusters.size());
        printf("Points clustered: %d / %d (%.1f%%)\n",
               total_clustered, num_points,
               100.0 * total_clustered / num_points);
        printf("Average cluster size: %.2f\n", avg_cluster_size);
        printf("Maximum cluster size: %d\n", max_cluster_size);
        printf("Performance: %.1f clusters/s, %.1f points/s\n",
               clusters_per_sec, points_per_sec);
    }

    // Print results for external validation (root only)
    if (is_root && printResults) {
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

    // Validation (root only; verdict broadcast so all ranks exit alike)
    if (validate) {
        bool valid = true;
        if (is_root) {
            valid = validateClusters(clusters, points, threshold);
            if (valid) {
                printf("Validation: PASSED\n");
            } else {
                printf("Validation: FAILED\n");
            }
        }
        MPI_Bcast(&valid, 1, MPI_C_BOOL, 0, MPI_COMM_WORLD);
        exit_code = valid ? 0 : 1;
    }

    MPI_Finalize();
    return exit_code;
}
