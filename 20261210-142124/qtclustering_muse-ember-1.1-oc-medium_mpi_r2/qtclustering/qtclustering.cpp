// QT Clustering Benchmark - MPI Parallel Version
//
// QT (Quality Threshold) clustering builds clusters by starting with a
// seed point and iteratively adding the closest point that maintains the
// cluster's diameter below a threshold.
//
// Parallelization (MPI, distributed memory):
//   Within one outer iteration the set of already-clustered points is
//   fixed, so the candidate cluster generated from every unclustered
//   seed is independent of the candidates generated from other seeds.
//   Seeds are distributed cyclically over ranks, each rank evaluates
//   its own seeds, and the best candidate (largest cardinality, ties
//   broken by the smallest seed index / earliest position in the
//   unclustered list -- exactly as in the sequential code) is selected
//   with a custom MPI_Allreduce.  The winning cluster's members are
//   broadcast to all ranks, which update their replicated replica of
//   the clustered set.  One outer iteration is therefore one
//   evaluation phase plus one small reduction/broadcast, and the
//   sequential semantics (cluster order, membership, tie-breaking)
//   are preserved exactly.
//
// Sequential optimizations that preserve exact semantics:
//   * A candidate can only join a cluster if it is within the
//     threshold of every member, in particular of the seed.  A uniform
//     grid (cell size = threshold) therefore restricts the candidate
//     pool to the seed's neighbourhood instead of all N points.
//   * For each pool point the value maxDist = max distance to current
//     cluster members is maintained incrementally (updated only with
//     the distance to the most recently added member), which is the
//     same maximum the sequential code recomputes from scratch.
//   * Pool points are scanned in increasing index order and the best
//     is updated only on a strict improvement, reproducing the
//     sequential tie-breaking exactly.
//   * A candidate is abandoned early when an upper bound on its final
//     size (current members + reachable pool points, or pool size + 1)
//     cannot beat the locally best cardinality found so far.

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

// Generate synthetic 2D point data in clusters (identical on all ranks)
void generateSyntheticData(std::vector<Point>& points, const int N, unsigned int seed = 42) {
    auto frand = [&seed]() mutable { return rand_r(&seed) / static_cast<double>(RAND_MAX); };

    const double min_dim = std::min(MAX_WIDTH, MAX_HEIGHT);
    int count = 0;

    while (count < N) {
        const double cntr_x = frand() * MAX_WIDTH;
        const double cntr_y = frand() * MAX_HEIGHT;
        const double R = frand() * min_dim / 2.0;
        int group_cnt = static_cast<int>(frand() * (N / 30.0));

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

// ---------------------------------------------------------------------
// Uniform grid over the point domain (cell size ~ threshold), used to
// enumerate, for a seed, all points that could possibly be within the
// threshold of the seed -- a necessary condition for cluster membership.
// ---------------------------------------------------------------------
struct Grid {
    int nx = 1;
    int ny = 1;
    double cell = 1.0;
    std::vector<std::vector<int>> cells;

    void build(const std::vector<Point>& points, double threshold) {
        cell = threshold;
        // Cap the number of cells so a tiny threshold cannot create a
        // huge grid; enlarging the cell only enlarges the candidate
        // pool, which is then filtered by exact distance to the seed.
        const int max_dim = 256;
        if (MAX_WIDTH / cell > max_dim) cell = MAX_WIDTH / max_dim;
        if (MAX_HEIGHT / cell > max_dim) cell = MAX_HEIGHT / max_dim;
        nx = std::max(1, static_cast<int>(std::ceil(MAX_WIDTH / cell)));
        ny = std::max(1, static_cast<int>(std::ceil(MAX_HEIGHT / cell)));
        cells.assign(static_cast<size_t>(nx) * static_cast<size_t>(ny), {});
        for (int i = 0; i < static_cast<int>(points.size()); ++i) {
            int ix = static_cast<int>(points[i].x / cell);
            int iy = static_cast<int>(points[i].y / cell);
            if (ix < 0) ix = 0; else if (ix >= nx) ix = nx - 1;
            if (iy < 0) iy = 0; else if (iy >= ny) iy = ny - 1;
            cells[static_cast<size_t>(iy) * nx + ix].push_back(i);
        }
    }
};

// Reusable scratch space for one candidate generation (avoids repeated
// allocation in the hot loop).
struct Workspace {
    std::vector<int> stamp;      // per-point "in current cluster" stamp
    int cur_stamp = 0;
    std::vector<int> pool;       // candidate point indices, ascending
    std::vector<double> maxDist; // aligned with pool
    std::vector<int> active;     // pool positions still within threshold of all members
    std::vector<int> next_active;
    std::vector<int> members;    // generated candidate (output)

    explicit Workspace(int n = 0) : stamp(n, 0) {}

    int next_stamp() {
        if (++cur_stamp == std::numeric_limits<int>::max()) {
            std::fill(stamp.begin(), stamp.end(), 0);
            cur_stamp = 1;
        }
        return cur_stamp;
    }
};

// Generate a candidate cluster starting from a seed point.
// Returns its cardinality, or a value <= best_to_beat if this candidate
// provably cannot beat best_to_beat (its members are then incomplete).
// On a successful return, ws.members holds the members in the exact
// order the sequential algorithm adds them.
int generateCandidateCluster(const int seed_point,
                             const std::vector<char>& clustered,
                             const std::vector<Point>& points,
                             const double threshold,
                             const Grid& grid,
                             Workspace& ws,
                             const int best_to_beat) {
    ws.members.clear();
    ws.pool.clear();
    ws.maxDist.clear();

    // --- Build candidate pool: unclustered points within threshold of seed.
    const double sx = points[seed_point].x;
    const double sy = points[seed_point].y;
    int x0 = static_cast<int>(std::floor((sx - threshold) / grid.cell));
    int x1 = static_cast<int>(std::floor((sx + threshold) / grid.cell));
    int y0 = static_cast<int>(std::floor((sy - threshold) / grid.cell));
    int y1 = static_cast<int>(std::floor((sy + threshold) / grid.cell));
    if (x0 < 0) x0 = 0; else if (x0 >= grid.nx) x0 = grid.nx - 1;
    if (x1 < 0) x1 = 0; else if (x1 >= grid.nx) x1 = grid.nx - 1;
    if (y0 < 0) y0 = 0; else if (y0 >= grid.ny) y0 = grid.ny - 1;
    if (y1 < 0) y1 = 0; else if (y1 >= grid.ny) y1 = grid.ny - 1;

    for (int iy = y0; iy <= y1; ++iy) {
        for (int ix = x0; ix <= x1; ++ix) {
            for (int idx : grid.cells[static_cast<size_t>(iy) * grid.nx + ix]) {
                if (idx != seed_point && !clustered[idx]) {
                    ws.pool.push_back(idx);
                }
            }
        }
    }
    // Increasing index order reproduces sequential scan/tie-breaking.
    std::sort(ws.pool.begin(), ws.pool.end());

    // Filter by exact distance to seed; store it as initial maxDist.
    size_t kept = 0;
    for (size_t i = 0; i < ws.pool.size(); ++i) {
        const int idx = ws.pool[i];
        const double d = distance(points[idx], points[seed_point]);
        if (d < threshold) {
            ws.pool[kept] = idx;
            ws.maxDist.push_back(d);
            ++kept;
        }
    }
    ws.pool.resize(kept);

    // Upper bound on final cardinality is pool size + 1 (the seed).
    if (static_cast<int>(ws.pool.size()) + 1 <= best_to_beat) {
        return 0; // cannot beat the incumbent; caller discards members
    }

    const int stamp = ws.next_stamp();
    ws.stamp[seed_point] = stamp;
    ws.members.push_back(seed_point);

    // Iteratively add the point whose maximum distance to the current
    // cluster is smallest (and < threshold).  maxDist is updated with
    // the distance to the most recently added member during the scan
    // that selects the next member.  Only "active" pool positions are
    // scanned: a point whose maxDist has reached the threshold can
    // never become eligible again (maxDist is non-decreasing), and the
    // active list preserves the pool's increasing index order, so
    // tie-breaking is unchanged.
    ws.active.clear();
    ws.active.reserve(ws.pool.size());
    for (size_t pos = 0; pos < ws.pool.size(); ++pos) {
        ws.active.push_back(static_cast<int>(pos));
    }

    int pending = -1; // point whose contribution is not yet in maxDist
    while (!ws.active.empty()) {
        int best_pos = -1;
        double best_val = threshold; // require strict improvement on < threshold
        int reachable = 0;           // upper bound on further additions

        const double px = (pending >= 0) ? points[pending].x : 0.0;
        const double py = (pending >= 0) ? points[pending].y : 0.0;

        ws.next_active.clear();
        for (int pos : ws.active) {
            const int idx = ws.pool[pos];
            if (ws.stamp[idx] == stamp) continue;
            if (pending >= 0) {
                const double dx = points[idx].x - px;
                const double dy = points[idx].y - py;
                const double d = std::sqrt(dx * dx + dy * dy);
                if (d > ws.maxDist[pos]) ws.maxDist[pos] = d;
            }
            const double v = ws.maxDist[pos];
            if (v < threshold) {
                ws.next_active.push_back(pos);
                ++reachable;
                if (v < best_val) {
                    best_val = v;
                    best_pos = pos;
                }
            }
        }
        ws.active.swap(ws.next_active);

        if (best_pos < 0) break;

        // Even adding every currently reachable point cannot beat the
        // incumbent: abandon this candidate.
        if (static_cast<int>(ws.members.size()) + reachable <= best_to_beat) {
            return 0;
        }

        const int chosen = ws.pool[best_pos];
        ws.stamp[chosen] = stamp;
        ws.members.push_back(chosen);
        pending = chosen;
    }

    return static_cast<int>(ws.members.size());
}

// ---------------------------------------------------------------------
// MPI reduction for the global best candidate: larger cardinality wins,
// ties go to the smaller seed (earliest in the unclustered list, since
// that list is maintained in increasing index order).
// ---------------------------------------------------------------------
struct BestInfo {
    int cardinality;
    int seed;
};

void bestReduce(void* invec, void* inoutvec, int* len, MPI_Datatype* /*datatype*/) {
    BestInfo* in = static_cast<BestInfo*>(invec);
    BestInfo* inout = static_cast<BestInfo*>(inoutvec);
    for (int i = 0; i < *len; ++i) {
        const BestInfo cand = in[i];
        BestInfo& best = inout[i];
        if (cand.cardinality > best.cardinality ||
            (cand.cardinality == best.cardinality && cand.seed < best.seed)) {
            best = cand;
        }
    }
}

// Main QT clustering algorithm (MPI parallel over seed evaluation).
std::vector<Cluster> qtClustering(const std::vector<Point>& points,
                                  const double threshold,
                                  MPI_Comm comm, int rank, int size) {
    const int N = static_cast<int>(points.size());
    std::vector<char> clustered(N, 0);
    std::vector<int> unclustered_indices;
    unclustered_indices.reserve(N);
    std::vector<Cluster> clusters;

    for (int i = 0; i < N; ++i) {
        unclustered_indices.push_back(i);
    }

    Grid grid;
    grid.build(points, threshold);

    Workspace ws(N);

    // Datatype / op for BestInfo reduction.
    MPI_Datatype best_type;
    {
        int blocklen[2] = {1, 1};
        MPI_Datatype types[2] = {MPI_INT, MPI_INT};
        MPI_Aint offsets[2] = {offsetof(BestInfo, cardinality), offsetof(BestInfo, seed)};
        MPI_Type_create_struct(2, blocklen, offsets, types, &best_type);
        MPI_Type_commit(&best_type);
    }
    MPI_Op best_op;
    MPI_Op_create(&bestReduce, 1, &best_op);

    std::vector<int> broadcast_members;

    // Main clustering loop: one iteration selects exactly one cluster,
    // the same cluster the sequential algorithm would select.
    while (!unclustered_indices.empty()) {
        // --- Local phase: evaluate this rank's cyclic share of seeds.
        BestInfo local_best{-1, std::numeric_limits<int>::max()};
        std::vector<int> local_best_members;

        for (size_t i = static_cast<size_t>(rank); i < unclustered_indices.size();
             i += static_cast<size_t>(size)) {
            const int seed = unclustered_indices[i];
            if (clustered[seed]) continue;

            const int cardinality = generateCandidateCluster(
                seed, clustered, points, threshold, grid, ws,
                local_best.cardinality);

            if (cardinality > local_best.cardinality) {
                local_best.cardinality = cardinality;
                local_best.seed = seed;
                local_best_members.swap(ws.members);
            }
        }

        // --- Global selection of the best candidate.
        BestInfo global_best = local_best;
        MPI_Allreduce(&local_best, &global_best, 1, best_type, best_op, comm);

        if (global_best.cardinality <= 0 || global_best.seed == std::numeric_limits<int>::max()) {
            break; // no (further) cluster can be formed; all ranks agree
        }

        // Rank that evaluated the winning seed: its position in the
        // unclustered list determines its owner under cyclic assignment.
        const auto pos_ptr = std::lower_bound(unclustered_indices.begin(),
                                              unclustered_indices.end(),
                                              global_best.seed);
        const int owner = static_cast<int>(pos_ptr - unclustered_indices.begin()) % size;

        // --- Broadcast the winning cluster's members to all ranks.
        int member_count = 0;
        if (rank == owner) {
            member_count = static_cast<int>(local_best_members.size());
        }
        MPI_Bcast(&member_count, 1, MPI_INT, owner, comm);
        if (rank == owner) {
            broadcast_members = local_best_members;
        } else {
            broadcast_members.assign(static_cast<size_t>(member_count), 0);
        }
        if (member_count > 0) {
            MPI_Bcast(broadcast_members.data(), member_count, MPI_INT, owner, comm);
        }

        // --- All ranks record/update identically; only rank 0 keeps
        // the full cluster list needed for output/validation.
        if (rank == 0) {
            Cluster cluster;
            cluster.seed_point = global_best.seed;
            cluster.members = broadcast_members;
            clusters.push_back(std::move(cluster));
        }
        for (int m : broadcast_members) {
            clustered[m] = 1;
        }

        unclustered_indices.erase(
            std::remove_if(unclustered_indices.begin(), unclustered_indices.end(),
                          [&clustered](int idx) { return clustered[idx]; }),
            unclustered_indices.end());
    }

    MPI_Op_free(&best_op);
    MPI_Type_free(&best_type);
    return clusters;
}

// Validation: check that clusters satisfy the QT clustering properties
bool validateClusters(const std::vector<Cluster>& clusters,
                     const std::vector<Point>& points,
                     const double threshold) {
    bool valid = true;

    printf("Validating clusters:\n");

    for (size_t c = 0; c < clusters.size(); ++c) {
        const auto& cluster = clusters[c];
        double max_diameter = 0.0;

        for (size_t i = 0; i < cluster.members.size(); ++i) {
            for (size_t j = i + 1; j < cluster.members.size(); ++j) {
                const double dist = distance(points[cluster.members[i]],
                                             points[cluster.members[j]]);
                max_diameter = std::max(max_diameter, dist);
            }
        }

        if (c < 10) {
            printf("  Cluster %zu: size=%zu, seed=%d, diameter=%.4f\n",
                   c, cluster.members.size(), cluster.seed_point, max_diameter);
        }

        if (max_diameter > threshold * 1.001) {
            printf("ERROR: Cluster %zu has diameter %.4f > threshold %.4f\n",
                   c, max_diameter, threshold);
            valid = false;
        }
    }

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
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    const bool is_root = (rank == 0);

    int num_points = 1000;
    double threshold = 2.0;
    bool validate = false;
    bool printResults = false;
    int exit_code = 0;
    bool done = false;

    // Parse command line arguments (identical on all ranks)
    for (int i = 1; i < argc && !done; ++i) {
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
            exit_code = 0;
            done = true;
        } else {
            if (is_root) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            exit_code = 1;
            done = true;
        }
    }

    if (!done && (num_points <= 0 || threshold <= 0.0)) {
        if (is_root) {
            printf("Error: Invalid parameters (num_points=%d, threshold=%.2f)\n",
                   num_points, threshold);
        }
        exit_code = 1;
        done = true;
    }

    if (done) {
        MPI_Finalize();
        return exit_code;
    }

    if (is_root) {
        printf("QT Clustering Benchmark\n");
        printf("Number of points: %d\n", num_points);
        printf("Distance threshold: %.2f\n", threshold);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        fflush(stdout);
    }

    // Generate synthetic data (identical replica on every rank)
    std::vector<Point> points(num_points);
    generateSyntheticData(points, num_points);

    MPI_Barrier(MPI_COMM_WORLD);
    auto cluster_start = std::chrono::high_resolution_clock::now();

    const std::vector<Cluster> clusters =
        qtClustering(points, threshold, MPI_COMM_WORLD, rank, size);

    auto cluster_end = std::chrono::high_resolution_clock::now();
    long local_cluster_time = std::chrono::duration_cast<std::chrono::milliseconds>(
        cluster_end - cluster_start).count();
    long max_cluster_time = 0;
    MPI_Reduce(&local_cluster_time, &max_cluster_time, 1, MPI_LONG, MPI_MAX,
               0, MPI_COMM_WORLD);
    auto cluster_time = std::chrono::milliseconds(max_cluster_time);

    if (!is_root) {
        MPI_Finalize();
        return 0;
    }

    printf("Clustering time: %ld ms\n", cluster_time.count());
    printf("Clusters found: %zu\n", clusters.size());

    int total_clustered = 0;
    int max_cluster_size = 0;

    for (size_t i = 0; i < clusters.size(); ++i) {
        const int sz = static_cast<int>(clusters[i].members.size());
        total_clustered += sz;
        max_cluster_size = std::max(max_cluster_size, sz);
    }

    const double avg_cluster_size = clusters.empty() ? 0.0 :
        static_cast<double>(total_clustered) / clusters.size();

    printf("Points clustered: %d / %d (%.1f%%)\n",
           total_clustered, num_points,
           100.0 * total_clustered / num_points);
    printf("Average cluster size: %.2f\n", avg_cluster_size);
    printf("Maximum cluster size: %d\n", max_cluster_size);

    const double time_sec = std::max<long long>(cluster_time.count(), 1) / 1000.0;
    const double clusters_per_sec = clusters.size() / time_sec;
    const double points_per_sec = num_points / time_sec;
    printf("Performance: %.1f clusters/s, %.1f points/s\n",
           clusters_per_sec, points_per_sec);
    fflush(stdout);

    // Print results for external validation
    if (printResults) {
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
            exit_code = 0;
        } else {
            printf("Validation: FAILED\n");
            exit_code = 1;
        }
    }

    MPI_Finalize();
    return exit_code;
}
