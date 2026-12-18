// QT Clustering Benchmark - MPI Distributed Memory Version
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

// Distance access wrapper. When a precomputed distance matrix is available,
// lookups avoid repeated square roots while producing bit-identical values.
struct DistanceTable {
    const std::vector<Point>& points;
    const double* matrix;
    int n;

    inline double operator()(int a, int b) const {
        if (matrix) {
            return matrix[static_cast<size_t>(a) * static_cast<size_t>(n) +
                          static_cast<size_t>(b)];
        }
        return distance(points[a], points[b]);
    }
};

// Generate a candidate cluster starting from a seed point.
// Returns the cardinality (size) of the cluster.
// max_dist holds, for every active candidate point, the maximum distance to
// the current members of the cluster; -1 marks non-candidates.
int generateCandidateCluster(const int seed_point,
                              const std::vector<int>& unclustered_indices,
                              const DistanceTable& dist,
                              const double threshold,
                              const int point_count,
                              std::vector<double>& max_dist,
                              std::vector<int>& members) {
    members.clear();
    members.push_back(seed_point);

    // Initialize candidate distances to the seed point.
    for (size_t i = 0; i < unclustered_indices.size(); ++i) {
        const int p = unclustered_indices[i];
        if (p == seed_point) {
            max_dist[p] = -1.0;
        } else {
            max_dist[p] = dist(seed_point, p);
        }
    }

    // Iteratively add closest points.
    while (static_cast<int>(members.size()) < point_count) {
        int closest = -1;
        double min_diameter = std::numeric_limits<double>::max();

        for (size_t i = 0; i < unclustered_indices.size(); ++i) {
            const int candidate = unclustered_indices[i];
            const double md = max_dist[candidate];
            if (md >= 0.0 && md < threshold && md < min_diameter) {
                min_diameter = md;
                closest = candidate;
            }
        }

        if (closest < 0) break;

        max_dist[closest] = -1.0;
        members.push_back(closest);

        // Update maximum distances against the newly added member.
        for (size_t i = 0; i < unclustered_indices.size(); ++i) {
            const int candidate = unclustered_indices[i];
            if (max_dist[candidate] >= 0.0) {
                const double d = dist(closest, candidate);
                if (d > max_dist[candidate]) {
                    max_dist[candidate] = d;
                }
            }
        }
    }

    return static_cast<int>(members.size());
}

// Main QT clustering algorithm distributed across MPI ranks.
// Seeds are distributed cyclically among ranks; the winning cluster is
// broadcast each iteration so every rank maintains identical state.
std::vector<Cluster> qtClustering(const std::vector<Point>& points,
                                  const double threshold,
                                  const int rank,
                                  const int nprocs) {
    const int N = static_cast<int>(points.size());
    std::vector<char> clustered(N, 0);
    std::vector<int> unclustered_indices;
    std::vector<Cluster> clusters;
    
    // Initialize unclustered indices
    unclustered_indices.reserve(N);
    for (int i = 0; i < N; ++i) {
        unclustered_indices.push_back(i);
    }

    // Precompute the pairwise distance matrix when it fits in a reasonable
    // memory budget (~128 MB). Values match distance() exactly.
    const long long max_cells = 16000000LL;
    std::vector<double> dist_matrix;
    if (static_cast<long long>(N) * static_cast<long long>(N) <= max_cells) {
        dist_matrix.resize(static_cast<size_t>(N) * static_cast<size_t>(N));
        for (int i = 0; i < N; ++i) {
            dist_matrix[static_cast<size_t>(i) * static_cast<size_t>(N) +
                        static_cast<size_t>(i)] = 0.0;
            for (int j = i + 1; j < N; ++j) {
                const double d = distance(points[i], points[j]);
                dist_matrix[static_cast<size_t>(i) * static_cast<size_t>(N) +
                            static_cast<size_t>(j)] = d;
                dist_matrix[static_cast<size_t>(j) * static_cast<size_t>(N) +
                            static_cast<size_t>(i)] = d;
            }
        }
    }
    const DistanceTable dist{points, dist_matrix.empty() ? nullptr : dist_matrix.data(), N};

    std::vector<double> max_dist(N, -1.0);
    std::vector<int> candidate_members;
    std::vector<int> local_best_members;

    // Main clustering loop
    while (!unclustered_indices.empty()) {
        int local_best_cardinality = -1;
        int local_best_seed = std::numeric_limits<int>::max();
        const int active_count = static_cast<int>(unclustered_indices.size());

        // Each rank evaluates a cyclic subset of unclustered seeds.
        for (int pos = rank; pos < active_count; pos += nprocs) {
            const int seed = unclustered_indices[pos];
            const int cardinality = generateCandidateCluster(
                seed, unclustered_indices, dist, threshold, N,
                max_dist, candidate_members);

            if (cardinality > local_best_cardinality) {
                local_best_cardinality = cardinality;
                local_best_seed = seed;
                local_best_members = candidate_members;
            }
        }

        int max_cardinality = -1;
        MPI_Allreduce(&local_best_cardinality, &max_cardinality, 1, MPI_INT,
                      MPI_MAX, MPI_COMM_WORLD);

        const int local_seed_candidate =
            (local_best_cardinality == max_cardinality) ? local_best_seed
                                                        : std::numeric_limits<int>::max();
        int best_seed = -1;
        MPI_Allreduce(&local_seed_candidate, &best_seed, 1, MPI_INT,
                      MPI_MIN, MPI_COMM_WORLD);

        if (best_seed < 0 || max_cardinality <= 0) {
            break;
        }

        // Locate the rank that evaluated the winning seed and broadcast its
        // member list to all ranks.
        const auto it = std::lower_bound(unclustered_indices.begin(),
                                         unclustered_indices.end(), best_seed);
        const int best_pos = static_cast<int>(it - unclustered_indices.begin());
        const int root = best_pos % nprocs;

        if (rank != root) {
            local_best_members.resize(static_cast<size_t>(max_cardinality));
        }
        MPI_Bcast(local_best_members.data(), max_cardinality, MPI_INT,
                  root, MPI_COMM_WORLD);

        if (rank == 0) {
            Cluster cluster;
            cluster.seed_point = best_seed;
            cluster.members = local_best_members;
            clusters.push_back(std::move(cluster));
        }

        // Mark all members as clustered
        for (size_t i = 0; i < local_best_members.size(); ++i) {
            clustered[local_best_members[i]] = 1;
        }

        // Remove clustered points from unclustered list (preserving order)
        int write = 0;
        for (size_t i = 0; i < unclustered_indices.size(); ++i) {
            const int idx = unclustered_indices[i];
            if (!clustered[idx]) {
                unclustered_indices[write++] = idx;
            }
        }
        unclustered_indices.resize(static_cast<size_t>(write));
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
    int rank = 0;
    int nprocs = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    int num_points = 1000;
    double threshold = 2.0;
    bool validate = false;
    bool printResults = false;
    int exit_code = 0;
    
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
            MPI_Finalize();
            return 0;
        } else {
            if (rank == 0) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 1;
        }
    }
    
    if (num_points <= 0 || threshold <= 0.0) {
        if (rank == 0) {
            printf("Error: Invalid parameters (num_points=%d, threshold=%.2f)\n", 
                   num_points, threshold);
        }
        MPI_Finalize();
        return 1;
    }
    
    if (rank == 0) {
        printf("QT Clustering Benchmark\n");
        printf("Number of points: %d\n", num_points);
        printf("Distance threshold: %.2f\n", threshold);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }
    
    // Generate synthetic data (identical on every rank)
    std::vector<Point> points(num_points);
    generateSyntheticData(points, num_points);
    
    // Perform QT clustering
    auto cluster_start = std::chrono::high_resolution_clock::now();
    
    const std::vector<Cluster> clusters = qtClustering(points, threshold, rank, nprocs);
    
    auto cluster_end = std::chrono::high_resolution_clock::now();
    auto cluster_time = std::chrono::duration_cast<std::chrono::milliseconds>(
        cluster_end - cluster_start);
    const long local_cluster_time = cluster_time.count();
    long max_cluster_time = 0;
    MPI_Reduce(&local_cluster_time, &max_cluster_time, 1, MPI_LONG,
               MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) cluster_time = std::chrono::milliseconds(max_cluster_time);
    
    if (rank == 0) {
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
            } else {
                printf("Validation: FAILED\n");
                exit_code = 1;
            }
        }
    }

    if (validate) {
        MPI_Bcast(&exit_code, 1, MPI_INT, 0, MPI_COMM_WORLD);
    }

    MPI_Finalize();
    return exit_code;
}
