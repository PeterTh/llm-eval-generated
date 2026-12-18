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
#include <cstdint>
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

// Reusable scratch storage for candidate cluster generation
struct CandidateWorkspace {
    std::vector<double> max_dist;
    std::vector<int> active;
    std::vector<int> members;

    explicit CandidateWorkspace(int n) : max_dist(n) {
        active.reserve(n);
        members.reserve(64);
    }
};

// Generate a candidate cluster starting from a seed point.
// Maintains, for every viable candidate, its maximum distance to the current
// cluster members incrementally. Returns the cardinality (size) of the cluster.
int generateCandidateCluster(const int seed_point,
                              const std::vector<int>& unclustered_indices,
                              const std::vector<Point>& points,
                              const double threshold,
                              const int point_count,
                              CandidateWorkspace& ws,
                              std::vector<int>* cluster_members = nullptr) {
    std::vector<int>& members = ws.members;
    std::vector<int>& active = ws.active;
    members.clear();
    active.clear();

    // Add seed point
    members.push_back(seed_point);

    // Initialize candidates and their distance to the seed
    const Point& seed = points[seed_point];
    for (size_t i = 0; i < unclustered_indices.size(); ++i) {
        const int candidate = unclustered_indices[i];
        if (candidate == seed_point) continue;
        const double dist = distance(points[candidate], seed);
        ws.max_dist[candidate] = dist;
        if (dist < threshold) {
            active.push_back(candidate);
        }
    }

    // Iteratively add the closest viable point that maintains diameter < threshold
    while (static_cast<int>(members.size()) < point_count && !active.empty()) {
        int closest = -1;
        double min_diameter = std::numeric_limits<double>::max();

        // active preserves ascending point-index order, so strict comparison
        // keeps the lowest-index candidate on ties (same as the sequential code)
        for (size_t i = 0; i < active.size(); ++i) {
            const int candidate = active[i];
            const double max_dist = ws.max_dist[candidate];
            if (max_dist < min_diameter) {
                min_diameter = max_dist;
                closest = candidate;
            }
        }

        if (closest < 0) break;

        members.push_back(closest);

        // Update maximum distances to include the newly added member and
        // drop candidates whose maximum distance reached the threshold.
        const Point& added = points[closest];
        size_t write = 0;
        for (size_t i = 0; i < active.size(); ++i) {
            const int candidate = active[i];
            if (candidate == closest) continue;
            double max_dist = ws.max_dist[candidate];
            const double dist = distance(points[candidate], added);
            if (dist > max_dist) max_dist = dist;
            ws.max_dist[candidate] = max_dist;
            if (max_dist < threshold) {
                active[write++] = candidate;
            }
        }
        active.resize(write);
    }

    // Copy members if requested
    if (cluster_members) {
        *cluster_members = members;
    }

    return static_cast<int>(members.size());
}

// Main QT clustering algorithm (MPI parallelized over candidate seeds)
std::vector<Cluster> qtClustering(const std::vector<Point>& points,
                                  const double threshold) {
    int rank = 0;
    int nranks = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);

    const int N = static_cast<int>(points.size());
    std::vector<char> clustered(N, false);
    std::vector<int> unclustered_indices;
    std::vector<Cluster> clusters;

    // Initialize unclustered indices
    unclustered_indices.reserve(N);
    for (int i = 0; i < N; ++i) {
        unclustered_indices.push_back(i);
    }

    CandidateWorkspace ws(N);

    // Main clustering loop
    while (!unclustered_indices.empty()) {
        int local_max_cardinality = -1;
        int local_best_seed = -1;
        std::vector<int> local_best_members;

        // Each rank evaluates a cyclic shard of the unclustered seeds
        for (size_t pos = static_cast<size_t>(rank); pos < unclustered_indices.size();
             pos += static_cast<size_t>(nranks)) {
            const int seed = unclustered_indices[pos];

            const int cardinality = generateCandidateCluster(
                seed, unclustered_indices, points, threshold, N, ws);

            if (cardinality > local_max_cardinality) {
                local_max_cardinality = cardinality;
                local_best_seed = seed;
                local_best_members = ws.members;
            }
        }

        // Reduce to the global best: maximum cardinality, lowest seed index on ties
        uint64_t local_key = 0;
        if (local_best_seed >= 0) {
            local_key = (static_cast<uint64_t>(local_max_cardinality) << 32) |
                        static_cast<uint32_t>(0xFFFFFFFFu -
                                              static_cast<uint32_t>(local_best_seed));
        }
        uint64_t global_key = 0;
        MPI_Allreduce(&local_key, &global_key, 1, MPI_UINT64_T, MPI_MAX,
                      MPI_COMM_WORLD);

        if (global_key == 0) {
            // No more clusters can be formed
            break;
        }

        const int max_cardinality = static_cast<int>(global_key >> 32);
        const int best_seed = static_cast<int>(
            0xFFFFFFFFu - static_cast<uint32_t>(global_key & 0xFFFFFFFFu));

        // Determine which rank owns the winning seed (cyclic by position)
        const size_t best_pos = static_cast<size_t>(
            std::lower_bound(unclustered_indices.begin(), unclustered_indices.end(),
                             best_seed) - unclustered_indices.begin());
        const int owner = static_cast<int>(best_pos % static_cast<size_t>(nranks));

        int member_count = (rank == owner)
                               ? static_cast<int>(local_best_members.size())
                               : 0;
        MPI_Bcast(&member_count, 1, MPI_INT, owner, MPI_COMM_WORLD);

        std::vector<int> winning_buffer;
        const std::vector<int>* winning_members = nullptr;
        if (rank == owner) {
            MPI_Bcast(local_best_members.data(), member_count, MPI_INT, owner,
                      MPI_COMM_WORLD);
            winning_members = &local_best_members;
        } else {
            winning_buffer.resize(static_cast<size_t>(member_count));
            MPI_Bcast(winning_buffer.data(), member_count, MPI_INT, owner,
                      MPI_COMM_WORLD);
            winning_members = &winning_buffer;
        }

        // If we found a cluster, add it (rank 0 keeps the result)
        if (max_cardinality > 0 && best_seed >= 0) {
            if (rank == 0) {
                Cluster cluster;
                cluster.seed_point = best_seed;
                cluster.members = *winning_members;
                clusters.push_back(std::move(cluster));
            }

            // Mark all members as clustered
            for (size_t i = 0; i < winning_members->size(); ++i) {
                clustered[(*winning_members)[i]] = true;
            }

            // Remove clustered points from unclustered list
            unclustered_indices.erase(
                std::remove_if(unclustered_indices.begin(), unclustered_indices.end(),
                               [&clustered](int idx) { return clustered[idx]; }),
                unclustered_indices.end()
            );
        } else {
            break;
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
    MPI_Init(&argc, &argv);
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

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
    
    // Generate synthetic data (deterministic, identical on every rank)
    std::vector<Point> points(num_points);
    generateSyntheticData(points, num_points);
    
    // Perform QT clustering
    auto cluster_start = std::chrono::high_resolution_clock::now();
    
    const std::vector<Cluster> clusters = qtClustering(points, threshold);
    
    auto cluster_end = std::chrono::high_resolution_clock::now();
    const long local_cluster_time = std::chrono::duration_cast<std::chrono::milliseconds>(
        cluster_end - cluster_start).count();
    long max_cluster_time = 0;
    MPI_Reduce(&local_cluster_time, &max_cluster_time, 1, MPI_LONG, MPI_MAX,
               0, MPI_COMM_WORLD);
    const std::chrono::milliseconds cluster_time(max_cluster_time);
    
    int exit_code = 0;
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
    
    MPI_Finalize();
    return exit_code;
}
