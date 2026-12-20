// QT Clustering Benchmark - Distributed MPI Version
// 
// QT (Quality Threshold) clustering is an algorithm that builds clusters
// by starting with a seed point and iteratively adding the closest point
// that maintains the cluster's diameter below a threshold.

#include <algorithm>
#include <mpi.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
        
        // For small inputs the original group size rounds to zero indefinitely.
        if (N <= 30) group_cnt = 1;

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

// A cell is at least as wide as the threshold (or covers the whole
// domain). Cap the number of cells to keep storage linear for tiny radii.
class PointGrid {
    int side;
    double width;
    std::vector<std::vector<int>> cells;

    int cell(double coordinate) const {
        return std::min(side - 1, static_cast<int>(coordinate / width));
    }

public:
    PointGrid(const std::vector<Point>& points, double threshold) {
        const double extent = std::max(MAX_WIDTH, MAX_HEIGHT);
        side = static_cast<int>(std::min(std::sqrt(points.size()),
                                         std::max(1.0, extent / threshold)));
        width = extent / side;
        cells.resize(side * side);
        for (size_t i = 0; i < points.size(); ++i)
            cells[cell(points[i].y) * side + cell(points[i].x)].push_back(i);
    }

    template<class Visit>
    void visitNeighbors(const Point& point, Visit visit) const {
        const int x = cell(point.x), y = cell(point.y);
        for (int j = std::max(0, y - 1); j <= std::min(side - 1, y + 1); ++j)
            for (int i = std::max(0, x - 1); i <= std::min(side - 1, x + 1); ++i)
                for (int id : cells[j * side + i]) visit(id);
    }
};

struct Neighbor {
    double farthest;
    int id;
};

// Each new member can only increase a point's maximum distance. Update it
// once per addition and permanently discard points that reach the threshold.
static void generateCandidateCluster(int seed, const std::vector<Point>& points,
                                     const PointGrid& grid, double threshold,
                                     const std::vector<unsigned char>& clustered,
                                     std::vector<Neighbor>& neighbors,
                                     std::vector<int>& members) {
    members.clear();
    members.push_back(seed);
    neighbors.clear();
    grid.visitNeighbors(points[seed], [&](int id) {
        if (id != seed && !clustered[id]) neighbors.push_back({0.0, id});
    });

    while (!neighbors.empty()) {
        const Point newest = points[members.back()];
        size_t count = 0, best = 0;
        for (const Neighbor candidate : neighbors) {
            const double d = std::max(candidate.farthest, distance(points[candidate.id], newest));
            if (d < threshold) {
                neighbors[count] = {d, candidate.id};
                // Grid traversal and swap removal need an explicit index tie-break.
                if (d < neighbors[best].farthest ||
                    (d == neighbors[best].farthest && candidate.id < neighbors[best].id))
                    best = count;
                ++count;
            }
        }
        if (!count) break;
        members.push_back(neighbors[best].id);
        neighbors[best] = neighbors[count - 1];
        neighbors.resize(count - 1);
    }
}

static std::vector<Cluster> qtClustering(const std::vector<Point>& points,
                                         double threshold, int rank, int ranks) {
    const int n = static_cast<int>(points.size());
    const PointGrid grid(points, threshold);
    std::vector<unsigned char> clustered(n);
    std::vector<Neighbor> neighbors;
    std::vector<Cluster> clusters;

    // Cyclic ownership spreads nearby seeds from each synthetic group over
    // the ranks. Only the owner stores a seed's candidate.
    std::vector<std::vector<int>> cache(n / ranks + (rank < n % ranks));
    int remaining = n;
    while (remaining > 0) {
        int local[2] = {0, n};
        for (int seed = rank; seed < n; seed += ranks) {
            if (clustered[seed]) continue;
            auto& members = cache[seed / ranks];
            // Removing unchosen points cannot change any greedy choice.
            if (members.empty() || std::any_of(members.begin(), members.end(),
                                                [&](int id) { return clustered[id]; })) {
                generateCandidateCluster(seed, points, grid, threshold, clustered,
                                         neighbors, members);
            }
            const int size = static_cast<int>(members.size());
            if (size > local[0]) {
                local[0] = size;
                local[1] = seed;
                if (size == remaining) break;
            }
        }

        // MAXLOC chooses the smallest seed on equal cardinalities.
        int winner[2];
        MPI_Allreduce(local, winner, 1, MPI_2INT, MPI_MAXLOC, MPI_COMM_WORLD);
        const int size = winner[0], seed = winner[1];
        if (size == 1) {
            // No remaining pair is close enough. Emit the tail in seed order.
            if (rank == 0)
                for (int i = 0; i < n; ++i)
                    if (!clustered[i]) clusters.push_back({{i}, i});
            break;
        }

        const int owner = seed % ranks;
        std::vector<int> members;
        if (rank == owner) members = std::move(cache[seed / ranks]);
        else members.resize(size);
        MPI_Bcast(members.data(), size, MPI_INT, owner, MPI_COMM_WORLD);
        for (int id : members) clustered[id] = 1;
        remaining -= size;
        if (rank == 0) clusters.push_back({std::move(members), seed});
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

static int run(int argc, char** argv, int rank, int ranks) {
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
            if (rank == 0) printUsage(argv[0]);
            return 0;
        } else {
            if (rank == 0) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            return 1;
        }
    }
    
    if (num_points <= 0 || threshold <= 0.0) {
        if (rank == 0)
            printf("Error: Invalid parameters (num_points=%d, threshold=%.2f)\n",
                   num_points, threshold);
        return 1;
    }
    
    if (rank == 0) {
        printf("QT Clustering Benchmark\n");
        printf("Number of points: %d\n", num_points);
        printf("Distance threshold: %.2f\n", threshold);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    std::vector<Point> points(num_points);
    if (rank == 0) generateSyntheticData(points, num_points);
    static_assert(sizeof(Point) == 2 * sizeof(double));
    MPI_Bcast(points.data(), 2 * num_points, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    const double start = MPI_Wtime();
    const auto clusters = qtClustering(points, threshold, rank, ranks);
    const double local_time_sec = MPI_Wtime() - start;
    double time_sec = 0.0;
    MPI_Reduce(&local_time_sec, &time_sec, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank != 0) return 0;

    printf("Clustering time: %.0f ms\n", time_sec * 1000.0);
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

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, ranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    const int status = run(argc, argv, rank, ranks);
    MPI_Finalize();
    return status;
}
