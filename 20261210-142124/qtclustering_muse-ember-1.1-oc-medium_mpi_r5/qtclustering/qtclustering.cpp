// QT Clustering Benchmark - MPI Parallel Version
//
// QT (Quality Threshold) clustering is an algorithm that builds clusters
// by starting with a seed point and iteratively adding the closest point
// that maintains the cluster's diameter below a threshold.
//
// Parallelization strategy (distributed memory, MPI):
//   * Points are generated deterministically and replicated on every rank
//     (each candidate-cluster construction repeatedly touches all points,
//     so replication avoids per-access communication; the data is small).
//   * In every outer iteration, trying each unclustered point as a seed is
//     independent given the broadcast `clustered` state.  Seeds are dealt
//     cyclically over ranks (rank r takes positions r, r+size, ... of the
//     sorted unclustered list).  Cyclic dealing interleaves spatially
//     neighbouring seeds (consecutive indices belong to the same synthetic
//     group) over ranks, which balances the very uneven per-seed cost.
//   * One MPI_Allreduce (custom MIN/MAX-style op: largest cardinality,
//     ties broken by smallest seed -- exactly the sequential semantics)
//     elects the winning candidate, and one MPI_Bcast disseminates its
//     members.  All ranks then update the clustered state identically.
//     Communication per cluster is O(1) + O(cluster size), negligible
//     against the O(seeds x points x cluster) work per iteration.
//
// Single-rank kernel optimizations (semantics preserving):
//   * Squared distances only (sqrt is monotonic, so ordering, ties by
//     smallest index, and the diameter test against threshold^2 match).
//   * Incremental per-candidate max-distance-to-cluster: when a member is
//     added, only distances to that member are computed.  O(k*E) instead
//     of O(k^2*N), where E is the still-eligible candidate count.
//   * A uniform spatial grid (replicated) yields the initially eligible
//     points of a seed from neighbouring cells instead of scanning all N.
//     Eligible candidates must lie within threshold of every member, so
//     the eligible set only shrinks as a cluster grows; it is compacted
//     in place, in index order, after each addition.
//   * Pruning: members + eligible is an upper bound on the final
//     cardinality of a candidate.  Once it cannot beat the best candidate
//     found so far by the owning rank (seeds are tried in increasing
//     order, so a tie would keep the earlier -- smaller -- seed), the
//     candidate is abandoned without affecting the result.
//   * Reused scratch buffers and an int timestamp array for in-cluster
//     marking (no per-candidate allocation or O(N) clearing).

#include <algorithm>
#include <cstddef>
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

// Calculate Euclidean distance between two points (validation only)
inline double distance(const Point& p1, const Point& p2) {
    double dx = p1.x - p2.x;
    double dy = p1.y - p2.y;
    return std::sqrt(dx * dx + dy * dy);
}

// ---------------------------------------------------------------------------
// Uniform grid over the domain, replicated on every rank.  Cell size is
// threshold/4 and lookups visit a generous neighbourhood ((2*range+1)^2
// cells, range = ceil(threshold/cell) + 1) so every point within the
// threshold of a seed is guaranteed to be examined.
// ---------------------------------------------------------------------------
struct Grid {
    int nx = 1, ny = 1;
    int range = 0;
    double cell = 1.0;
    std::vector<std::vector<int>> buckets;  // index = gy*nx + gx, increasing point id

    int cellX(double x) const {
        int ix = static_cast<int>(x / cell);
        return ix < 0 ? 0 : (ix >= nx ? nx - 1 : ix);
    }
    int cellY(double y) const {
        int iy = static_cast<int>(y / cell);
        return iy < 0 ? 0 : (iy >= ny ? ny - 1 : iy);
    }
};

static Grid buildGrid(const std::vector<double>& xs, const std::vector<double>& ys,
                      const double threshold) {
    Grid g;
    g.cell = 0.25 * threshold;
    if (!(g.cell > 0.0)) g.cell = 1.0;
    g.nx = std::max(1, static_cast<int>(std::ceil(MAX_WIDTH / g.cell)));
    g.ny = std::max(1, static_cast<int>(std::ceil(MAX_HEIGHT / g.cell)));
    g.range = static_cast<int>(std::ceil(threshold / g.cell)) + 1;
    g.buckets.assign(static_cast<size_t>(g.nx) * g.ny, {});
    const int N = static_cast<int>(xs.size());
    for (int i = 0; i < N; ++i) {
        g.buckets[static_cast<size_t>(g.cellY(ys[i])) * g.nx + g.cellX(xs[i])].push_back(i);
    }
    return g;
}

// ---------------------------------------------------------------------------
// Reusable scratch state for candidate-cluster construction on one rank.
// ---------------------------------------------------------------------------
struct Scratch {
    std::vector<double> maxd2;      // per point: max squared dist to current cluster
    std::vector<int> stamp;         // in-cluster timestamp marks
    int curMark = 0;
    std::vector<int> members;       // candidate under construction
    std::vector<int> eligible;      // candidates still able to join (index order)
};

// Generate a candidate cluster starting from seed_point.
// Returns its cardinality, or -1 if pruned because it provably cannot beat
// best_card (members + eligible is an upper bound on its final size).
// On success `scratch.members` holds the cluster members in addition order,
// exactly as the sequential greedy construction produces them.
static int generateCandidateCluster(const int seed_point,
                                    const unsigned char* clustered,
                                    const double* xs, const double* ys,
                                    const double thr2,
                                    const Grid& grid,
                                    const int best_card,
                                    Scratch& scratch) {
    // Fresh in-cluster mark.
    if (++scratch.curMark == std::numeric_limits<int>::max()) {
        std::fill(scratch.stamp.begin(), scratch.stamp.end(), 0);
        scratch.curMark = 1;
    }
    const int mark = scratch.curMark;
    double* maxd2 = scratch.maxd2.data();
    int* stamp = scratch.stamp.data();

    scratch.members.clear();
    scratch.members.push_back(seed_point);
    stamp[seed_point] = mark;

    // Initially eligible: unclustered points within threshold of the seed,
    // gathered from the neighbouring grid cells.
    scratch.eligible.clear();
    const double sx = xs[seed_point], sy = ys[seed_point];
    const int cx = grid.cellX(sx), cy = grid.cellY(sy);
    const int gx0 = std::max(0, cx - grid.range), gx1 = std::min(grid.nx - 1, cx + grid.range);
    const int gy0 = std::max(0, cy - grid.range), gy1 = std::min(grid.ny - 1, cy + grid.range);
    for (int gy = gy0; gy <= gy1; ++gy) {
        for (int gx = gx0; gx <= gx1; ++gx) {
            for (const int c : grid.buckets[static_cast<size_t>(gy) * grid.nx + gx]) {
                if (c == seed_point || clustered[c] || stamp[c] == mark) continue;
                const double dx = xs[c] - sx;
                const double dy = ys[c] - sy;
                const double d2 = dx * dx + dy * dy;
                if (d2 < thr2) {
                    maxd2[c] = d2;
                    scratch.eligible.push_back(c);
                }
            }
        }
    }

    std::vector<int>& members = scratch.members;
    std::vector<int>& eligible = scratch.eligible;

    while (!eligible.empty()) {
        // Upper-bound pruning against the rank-local best so far.
        if (static_cast<int>(members.size() + eligible.size()) <= best_card) {
            return -1;
        }

        // Closest eligible point: minimize max squared distance to the
        // cluster; ties go to the smallest point index (sequential rule).
        int best_pos = 0;
        double best_d2 = maxd2[eligible[0]];
        int best_idx = eligible[0];
        for (size_t i = 1; i < eligible.size(); ++i) {
            const int c = eligible[i];
            const double d2 = maxd2[c];
            if (d2 < best_d2 || (d2 == best_d2 && c < best_idx)) {
                best_d2 = d2;
                best_idx = c;
                best_pos = static_cast<int>(i);
            }
        }
        (void)best_pos;
        const int chosen = best_idx;
        stamp[chosen] = mark;
        members.push_back(chosen);

        // Update max distances with the new member and compact the
        // eligible list (preserving order), dropping the chosen point and
        // any point that would now break the diameter threshold.
        const double chx = xs[chosen], chy = ys[chosen];
        size_t w = 0;
        for (size_t i = 0; i < eligible.size(); ++i) {
            const int c = eligible[i];
            if (c == chosen) continue;
            const double dx = xs[c] - chx;
            const double dy = ys[c] - chy;
            const double d2 = dx * dx + dy * dy;
            if (d2 > maxd2[c]) maxd2[c] = d2;
            if (maxd2[c] < thr2) eligible[w++] = c;
        }
        eligible.resize(w);
    }

    return static_cast<int>(members.size());
}

// ---------------------------------------------------------------------------
// MPI reduction payload: pick larger cardinality, tie-break smaller seed.
// ---------------------------------------------------------------------------
struct BestInfo {
    int card;
    int seed;
    int owner;
};

static void bestInfoCombine(void* invec, void* inoutvec, int* len, MPI_Datatype*) {
    const BestInfo* in = static_cast<const BestInfo*>(invec);
    BestInfo* out = static_cast<BestInfo*>(inoutvec);
    for (int i = 0; i < *len; ++i) {
        const BestInfo a = in[i];
        const BestInfo b = out[i];
        if (a.card > b.card || (a.card == b.card && a.seed < b.seed)) {
            out[i] = a;
        }
    }
}

// Main QT clustering algorithm, distributed over MPI ranks.
// Only rank 0 accumulates the resulting clusters (for output/validation);
// every rank maintains the clustered/unclustered state identically.
static std::vector<Cluster> qtClusteringMPI(const std::vector<Point>& points,
                                            const double threshold,
                                            const int rank, const int size,
                                            MPI_Datatype bestInfoType, MPI_Op bestInfoOp) {
    const int N = static_cast<int>(points.size());
    const double thr2 = threshold * threshold;

    // Replicated point coordinates in struct-of-arrays form.
    std::vector<double> xs(N), ys(N);
    for (int i = 0; i < N; ++i) {
        xs[i] = points[i].x;
        ys[i] = points[i].y;
    }
    const Grid grid = buildGrid(xs, ys, threshold);

    std::vector<unsigned char> clustered(N, 0);
    std::vector<int> unclustered_indices;
    unclustered_indices.reserve(N);
    for (int i = 0; i < N; ++i) unclustered_indices.push_back(i);

    Scratch scratch;
    scratch.maxd2.assign(N, 0.0);
    scratch.stamp.assign(N, 0);
    std::vector<int> local_best_members;
    std::vector<int> best_members;

    std::vector<Cluster> clusters;  // populated on rank 0 only

    const unsigned char* clustered_ptr = clustered.data();
    const double* xs_ptr = xs.data();
    const double* ys_ptr = ys.data();

    while (!unclustered_indices.empty()) {
        // ---- Local phase: try this rank's cyclic share of the seeds. ----
        BestInfo local{ -1, std::numeric_limits<int>::max(), rank };
        local_best_members.clear();

        for (size_t pos = static_cast<size_t>(rank); pos < unclustered_indices.size();
             pos += static_cast<size_t>(size)) {
            const int seed = unclustered_indices[pos];
            if (clustered_ptr[seed]) continue;

            const int card = generateCandidateCluster(seed, clustered_ptr, xs_ptr, ys_ptr,
                                                      thr2, grid, local.card, scratch);
            if (card < 0) continue;  // pruned: cannot beat the local best
            if (card > local.card ||
                (card == local.card && seed < local.seed)) {
                local.card = card;
                local.seed = seed;
                local.owner = rank;
                local_best_members = scratch.members;
            }
        }

        // ---- Global phase: elect the winning candidate everywhere. ----
        BestInfo global{ -1, std::numeric_limits<int>::max(), 0 };
        MPI_Allreduce(&local, &global, 1, bestInfoType, bestInfoOp, MPI_COMM_WORLD);
        if (global.card <= 0) break;  // no cluster can be formed (all ranks agree)

        int count = global.card;
        MPI_Bcast(&count, 1, MPI_INT, global.owner, MPI_COMM_WORLD);
        best_members.assign(static_cast<size_t>(count), 0);
        if (rank == global.owner) {
            best_members = local_best_members;
        }
        MPI_Bcast(best_members.data(), count, MPI_INT, global.owner, MPI_COMM_WORLD);

        if (rank == 0) {
            Cluster cluster;
            cluster.seed_point = global.seed;
            cluster.members = best_members;
            clusters.push_back(std::move(cluster));
        }

        // Identical state update on every rank.
        for (int m : best_members) clustered[m] = 1;
        size_t w = 0;
        for (size_t i = 0; i < unclustered_indices.size(); ++i) {
            const int idx = unclustered_indices[i];
            if (!clustered[idx]) unclustered_indices[w++] = idx;
        }
        unclustered_indices.resize(w);
    }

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

    int num_points = 1000;
    double threshold = 2.0;
    bool validate = false;
    bool printResults = false;
    int exit_code = 0;
    bool done = false;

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
            if (rank == 0) printUsage(argv[0]);
            done = true;
        } else {
            if (rank == 0) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            exit_code = 1;
            done = true;
        }
    }

    if (!done && (num_points <= 0 || threshold <= 0.0)) {
        if (rank == 0) {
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

    if (rank == 0) {
        printf("QT Clustering Benchmark (MPI, %d ranks)\n", size);
        printf("Number of points: %d\n", num_points);
        printf("Distance threshold: %.2f\n", threshold);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        fflush(stdout);
    }

    // Deterministic generation: identical replicated data on every rank.
    std::vector<Point> points(static_cast<size_t>(num_points));
    generateSyntheticData(points, num_points);

    // Custom reduction for (cardinality desc, seed asc) election.
    MPI_Datatype bestInfoType;
    {
        int blocklens[3] = {1, 1, 1};
        MPI_Datatype types[3] = {MPI_INT, MPI_INT, MPI_INT};
        MPI_Aint disps[3] = {0,
                             static_cast<MPI_Aint>(offsetof(BestInfo, seed)),
                             static_cast<MPI_Aint>(offsetof(BestInfo, owner))};
        MPI_Type_create_struct(3, blocklens, disps, types, &bestInfoType);
        MPI_Type_commit(&bestInfoType);
    }
    MPI_Op bestInfoOp;
    MPI_Op_create(bestInfoCombine, 1, &bestInfoOp);

    MPI_Barrier(MPI_COMM_WORLD);
    const double cluster_start = MPI_Wtime();

    const std::vector<Cluster> clusters =
        qtClusteringMPI(points, threshold, rank, size, bestInfoType, bestInfoOp);

    const double cluster_end = MPI_Wtime();
    const double local_time_sec = cluster_end - cluster_start;
    double max_time_sec = 0.0;
    MPI_Reduce(&local_time_sec, &max_time_sec, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    MPI_Op_free(&bestInfoOp);
    MPI_Type_free(&bestInfoType);

    if (rank == 0) {
        const double time_sec = std::max(1e-9, max_time_sec);
        const long cluster_ms = std::lround(time_sec * 1000.0);

        printf("Clustering time: %ld ms\n", cluster_ms);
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

        const double clusters_per_sec = clusters.size() / time_sec;
        const double points_per_sec = num_points / time_sec;
        printf("Performance: %.1f clusters/s, %.1f points/s\n",
               clusters_per_sec, points_per_sec);
        fflush(stdout);
    }

    if (rank == 0 && printResults) {
        std::vector<double> membershipData;
        membershipData.reserve(static_cast<size_t>(num_points));
        std::vector<int> membership(static_cast<size_t>(num_points), -1);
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

    int valid_int = 1;
    if (validate) {
        int my_valid = 1;
        if (rank == 0) {
            my_valid = validateClusters(clusters, points, threshold) ? 1 : 0;
            printf("Validation: %s\n", my_valid ? "PASSED" : "FAILED");
            fflush(stdout);
        }
        MPI_Bcast(&my_valid, 1, MPI_INT, 0, MPI_COMM_WORLD);
        valid_int = my_valid;
    }

    MPI_Finalize();
    return valid_int ? 0 : 1;
}
