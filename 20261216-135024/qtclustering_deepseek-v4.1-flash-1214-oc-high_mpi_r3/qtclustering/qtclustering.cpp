// QT Clustering Benchmark - MPI Parallel Version
// 
// QT (Quality Threshold) clustering is an algorithm that builds clusters
// by starting with a seed point and iteratively adding the closest point
// that maintains the cluster's diameter below a threshold.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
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

// Reusable scratch space for candidate cluster generation
struct CandidateWorkspace {
    std::vector<double> max_dist;
    std::vector<int> active;
    std::vector<int> next_active;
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

// Generate a candidate cluster starting from a seed point.
// Uses incremental max-distance tracking and an active candidate list to
// preserve exact sequential semantics while avoiding redundant work.
int generateCandidateCluster(const int seed_point,
                              const std::vector<uint8_t>& clustered,
                              const std::vector<Point>& points,
                              const double threshold,
                              const int point_count,
                              CandidateWorkspace& ws,
                              std::vector<int>& members) {
    members.clear();
    members.push_back(seed_point);

    std::vector<double>& max_dist = ws.max_dist;
    std::vector<int>& active = ws.active;
    std::vector<int>& next_active = ws.next_active;

    active.clear();

    // Initially every unclustered point other than the seed is a candidate
    // whose maximum distance to the cluster is its distance to the seed.
    const Point& seed_pos = points[seed_point];
    for (int c = 0; c < point_count; ++c) {
        if (clustered[c] || c == seed_point) continue;
        const double d = distance(points[c], seed_pos);
        max_dist[c] = d;
        if (d < threshold) {
            active.push_back(c);
        }
    }

    // Iteratively add the closest candidate that keeps diameter < threshold.
    // active is maintained in ascending index order, so strict comparison
    // retains the original smallest-index tie-breaking behavior.
    while (static_cast<int>(members.size()) < point_count && !active.empty()) {
        int closest = -1;
        double min_diameter = std::numeric_limits<double>::max();

        for (int c : active) {
            const double d = max_dist[c];
            if (d < min_diameter) {
                min_diameter = d;
                closest = c;
            }
        }

        if (closest < 0) break;

        members.push_back(closest);

        // Update maximum distances to the enlarged cluster and drop
        // candidates that can no longer satisfy the threshold.
        next_active.clear();
        const Point& added_pos = points[closest];
        for (int c : active) {
            if (c == closest) continue;
            double d = max_dist[c];
            const double new_d = distance(points[c], added_pos);
            if (new_d > d) {
                d = new_d;
                max_dist[c] = d;
            }
            if (d < threshold) {
                next_active.push_back(c);
            }
        }
        active.swap(next_active);
    }

    return static_cast<int>(members.size());
}

// Main QT clustering algorithm (distributed across MPI ranks)
std::vector<Cluster> qtClustering(const std::vector<Point>& points,
                                  const double threshold,
                                  const int rank,
                                  const int num_ranks,
                                  MPI_Comm comm) {
    const int N = static_cast<int>(points.size());
    std::vector<uint8_t> clustered(N, 0);
    std::vector<int> unclustered_indices;
    unclustered_indices.reserve(N);
    std::vector<Cluster> clusters;

    // Initialize unclustered indices
    for (int i = 0; i < N; ++i) {
        unclustered_indices.push_back(i);
    }

    CandidateWorkspace ws;
    ws.max_dist.resize(N);
    ws.active.reserve(N);
    ws.next_active.reserve(N);
    std::vector<int> candidate_members;
    candidate_members.reserve(N);
    std::vector<int> local_best_members;
    local_best_members.reserve(N);
    std::vector<int> broadcast_members;

    // Main clustering loop
    while (!unclustered_indices.empty()) {
        int local_best_cardinality = 0;
        int local_best_seed = -1;
        local_best_members.clear();

        // Each rank evaluates a disjoint subset of the unclustered seeds.
        // Seeds are assigned by seed index modulo rank, so the owner of the
        // winning seed is known to every rank without extra communication.
        for (size_t i = 0; i < unclustered_indices.size(); ++i) {
            const int seed = unclustered_indices[i];
            if (clustered[seed]) continue;
            if (seed % num_ranks != rank) continue;

            const int cardinality = generateCandidateCluster(
                seed, clustered, points, threshold, N, ws, candidate_members);

            if (cardinality > local_best_cardinality ||
                (cardinality == local_best_cardinality &&
                 (local_best_seed < 0 || seed < local_best_seed))) {
                local_best_cardinality = cardinality;
                local_best_seed = seed;
                local_best_members = candidate_members;
            }
        }

        // Encode (cardinality, seed) so MPI_MAX selects the largest cluster
        // and breaks ties in favor of the smallest seed index.
        uint64_t local_key = 0;
        if (local_best_seed >= 0) {
            local_key = (static_cast<uint64_t>(static_cast<uint32_t>(local_best_cardinality)) << 32) |
                        static_cast<uint64_t>(0xFFFFFFFFu - static_cast<uint32_t>(local_best_seed));
        }

        uint64_t global_key = 0;
        MPI_Allreduce(&local_key, &global_key, 1, MPI_UINT64_T, MPI_MAX, comm);

        if (global_key == 0) {
            break;
        }

        const int max_cardinality = static_cast<int>(global_key >> 32);
        const int best_seed = static_cast<int>(
            0xFFFFFFFFu - static_cast<uint32_t>(global_key & 0xFFFFFFFFu));

        // The rank that owns best_seed has its member list; broadcast it.
        const int root = best_seed % num_ranks;
        int member_count = 0;
        if (rank == root) {
            member_count = static_cast<int>(local_best_members.size());
        }
        MPI_Bcast(&member_count, 1, MPI_INT, root, comm);

        int* member_buf = nullptr;
        if (rank == root) {
            member_buf = local_best_members.data();
        } else {
            broadcast_members.resize(member_count);
            member_buf = broadcast_members.data();
        }
        if (member_count > 0) {
            MPI_Bcast(member_buf, member_count, MPI_INT, root, comm);
        }

        const std::vector<int>& best_cluster_members =
            (rank == root) ? local_best_members : broadcast_members;

        // If we found a cluster, add it (rank 0 collects the result)
        if (best_seed >= 0 && max_cardinality > 0) {
            if (rank == 0) {
                Cluster cluster;
                cluster.seed_point = best_seed;
                cluster.members = best_cluster_members;
                clusters.push_back(std::move(cluster));
            }

            // Mark all members as clustered
            for (size_t i = 0; i < best_cluster_members.size(); ++i) {
                clustered[best_cluster_members[i]] = 1;
            }

            // Remove clustered points from unclustered list
            unclustered_indices.erase(
                std::remove_if(unclustered_indices.begin(), unclustered_indices.end(),
                              [&clustered](int idx) { return clustered[idx] != 0; }),
                unclustered_indices.end()
            );
        } else {
            // No more clusters can be formed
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
    int num_ranks = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &num_ranks);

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
    
    // Generate synthetic data (deterministic on every rank)
    std::vector<Point> points(num_points);
    generateSyntheticData(points, num_points);
    
    // Perform QT clustering
    auto cluster_start = std::chrono::high_resolution_clock::now();
    
    const std::vector<Cluster> clusters = qtClustering(points, threshold,
                                                       rank, num_ranks,
                                                       MPI_COMM_WORLD);
    
    auto cluster_end = std::chrono::high_resolution_clock::now();
    const long local_cluster_time = std::chrono::duration_cast<std::chrono::milliseconds>(
        cluster_end - cluster_start).count();
    long max_cluster_time = 0;
    MPI_Reduce(&local_cluster_time, &max_cluster_time, 1, MPI_LONG, MPI_MAX,
               0, MPI_COMM_WORLD);
    const auto cluster_time = std::chrono::milliseconds(max_cluster_time);
    
    int return_code = 0;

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
                return_code = 0;
            } else {
                printf("Validation: FAILED\n");
                return_code = 1;
            }
        }
    }

    MPI_Finalize();
    return return_code;
}
