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
        
        // For small inputs the original group size rounds down to zero.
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

struct Neighbor {
    int index;
    double max_distance;
};

struct Seed {
    int index;
    std::vector<int> neighbors;
    std::vector<int> members;
};

// Each remaining neighbor stores its maximum distance to the members so far.
// Keep point-index order when compacting so a strict minimum resolves ties.
static void growCluster(Seed& seed, const std::vector<Point>& points,
                        double threshold, std::vector<Neighbor>& work) {
    seed.members.clear();
    seed.members.push_back(seed.index);
    work.clear();
    int closest = -1;
    double minimum = threshold;
    for (int i : seed.neighbors) {
        const double d = distance(points[i], points[seed.index]);
        work.push_back({i, d});
        if (d < minimum) {
            minimum = d;
            closest = i;
        }
    }

    while (closest >= 0) {
        const int member = closest;
        seed.members.push_back(member);
        closest = -1;
        minimum = threshold;
        size_t count = 0;
        for (auto candidate : work) {
            if (candidate.index == member) continue;
            const double d = distance(points[candidate.index], points[member]);
            if (d >= threshold) continue;
            candidate.max_distance = std::max(candidate.max_distance, d);
            work[count++] = candidate;
            if (candidate.max_distance < minimum) {
                minimum = candidate.max_distance;
                closest = candidate.index;
            }
        }
        work.resize(count);
    }
}

static std::vector<Cluster> qtClustering(const std::vector<Point>& points,
                                         double threshold, int rank, int ranks) {
    const int n = static_cast<int>(points.size());
    std::vector<unsigned char> removed(n, 0);
    std::vector<Cluster> clusters;
    std::vector<Neighbor> work;
    std::vector<Seed> seeds;

    // Cyclic ownership spreads nearby points from each synthetic group across ranks.
    // Only the owner stores a seed's neighborhood and cached greedy result.
    for (int i = rank; i < n; i += ranks) {
        Seed seed{i, {}, {}};
        for (int j = 0; j < n; ++j) {
            const double d = distance(points[j], points[i]);
            if (j != i && d < threshold) seed.neighbors.push_back(j);
        }
        seeds.push_back(std::move(seed));
    }

    // Large neighborhoods first give a strong lower bound for pruning other seeds.
    std::sort(seeds.begin(), seeds.end(), [](const Seed& a, const Seed& b) {
        if (a.neighbors.size() != b.neighbors.size())
            return a.neighbors.size() > b.neighbors.size();
        return a.index < b.index;
    });

    int remaining = n;
    while (remaining > 0) {
        int best[2] = {0, n};
        Seed* winner = nullptr;
        for (auto& seed : seeds) {
            if (removed[seed.index]) continue;
            // Every member must be within threshold of the seed.
            const int bound = 1 + static_cast<int>(seed.neighbors.size());
            if (bound < best[0] || (bound == best[0] && seed.index >= best[1])) continue;

            // Removing points outside the greedy sequence leaves every choice
            // unchanged. If a member was lost, even the size can increase.
            auto unavailable = [&](int i) { return removed[i] != 0; };
            if (seed.members.empty() ||
                std::any_of(seed.members.begin(), seed.members.end(), unavailable)) {
                std::erase_if(seed.neighbors, unavailable);
                growCluster(seed, points, threshold, work);
            }
            const int size = static_cast<int>(seed.members.size());
            if (size > best[0] || (size == best[0] && seed.index < best[1])) {
                best[0] = size;
                best[1] = seed.index;
                winner = &seed;
            }
        }

        // MAXLOC chooses the smallest seed on equal cardinality, including
        // when some ranks have no seeds left.
        int global[2];
        MPI_Allreduce(best, global, 1, MPI_2INT, MPI_MAXLOC, MPI_COMM_WORLD);
        const int size = global[0];
        const int seed = global[1];
        if (size == 1) {
            // No remaining pair is eligible, so all subsequent winners are known.
            if (rank == 0) {
                for (int i = 0; i < n; ++i)
                    if (!removed[i]) clusters.push_back({{i}, i});
            }
            break;
        }

        const int owner = seed % ranks;
        std::vector<int> members;
        if (rank == owner) members = std::move(winner->members);
        else members.resize(size);
        MPI_Bcast(members.data(), size, MPI_INT, owner, MPI_COMM_WORLD);
        for (int i : members) removed[i] = 1;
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

static int runBenchmark(int argc, char** argv, int rank, int ranks) {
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
        if (rank == 0) {
            printf("Error: Invalid parameters (num_points=%d, threshold=%.2f)\n",
                   num_points, threshold);
        }
        return 1;
    }
    
    std::vector<Point> points(num_points);
    if (rank == 0) {
        printf("QT Clustering Benchmark\n");
        printf("Number of points: %d\n", num_points);
        printf("Distance threshold: %.2f\n", threshold);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        generateSyntheticData(points, num_points);
    }
    static_assert(sizeof(Point) == 2 * sizeof(double));
    MPI_Bcast(points.data(), 2 * num_points, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    const double start = MPI_Wtime();
    const auto clusters = qtClustering(points, threshold, rank, ranks);
    const double elapsed = MPI_Wtime() - start;
    double time_sec;
    MPI_Reduce(&elapsed, &time_sec, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank != 0) return 0;

    printf("Clustering time: %ld ms\n", static_cast<long>(time_sec * 1000));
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
    const int status = runBenchmark(argc, argv, rank, ranks);
    MPI_Finalize();
    return status;
}
