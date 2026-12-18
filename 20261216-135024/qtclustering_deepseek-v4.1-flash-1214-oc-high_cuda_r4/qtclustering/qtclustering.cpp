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

#include <cuda_runtime.h>
#include <cfloat>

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

// Device-side Euclidean distance matching the sequential computation
__device__ __forceinline__ double deviceDistance(double x1, double y1,
                                                 double x2, double y2) {
    const double dx = x1 - x2;
    const double dy = y1 - y2;
    return sqrt(dx * dx + dy * dy);
}

__global__ void fillDistanceMatrixKernel(const double* __restrict__ px,
                                         const double* __restrict__ py,
                                         double* __restrict__ dist_matrix,
                                         const int point_count) {
    const int i = static_cast<int>(blockIdx.x);
    if (i >= point_count) return;
    const double xi = px[i];
    const double yi = py[i];
    double* row = dist_matrix + static_cast<size_t>(i) * point_count;
    for (int j = threadIdx.x; j < point_count; j += blockDim.x) {
        row[j] = deviceDistance(xi, yi, px[j], py[j]);
    }
}

// True if (d1, c1) is a better candidate than (d2, c2).
// Smaller distance wins; ties go to the smaller candidate index.
__device__ __forceinline__ bool betterCandidate(double d1, int c1,
                                                double d2, int c2) {
    return (d1 < d2) || (d1 == d2 && c1 < c2);
}

__device__ __forceinline__ void warpReduceBest(double& dist, int& cand) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const double other_dist = __shfl_down_sync(0xffffffffu, dist, offset);
        const int other_cand = __shfl_down_sync(0xffffffffu, cand, offset);
        if (betterCandidate(other_dist, other_cand, dist, cand)) {
            dist = other_dist;
            cand = other_cand;
        }
    }
}

__device__ __forceinline__ int blockReduceBest(double& dist, int& cand,
                                               double* s_warp_dist,
                                               int* s_warp_cand,
                                               int* s_best_cand) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int num_warps = blockDim.x >> 5;

    warpReduceBest(dist, cand);

    if (lane == 0) {
        s_warp_dist[warp_id] = dist;
        s_warp_cand[warp_id] = cand;
    }
    __syncthreads();

    if (warp_id == 0) {
        dist = (lane < num_warps) ? s_warp_dist[lane] : DBL_MAX;
        cand = (lane < num_warps) ? s_warp_cand[lane] : -1;
        warpReduceBest(dist, cand);
        if (lane == 0) {
            *s_best_cand = cand;
        }
    }
    __syncthreads();

    return *s_best_cand;
}

// Generate a candidate cluster on the GPU for one seed per block.
// The per-candidate maximum distance to the current cluster is maintained
// incrementally, giving the exact same sequence of choices as recomputing
// all member distances on every step.
// When seed_override >= 0, only that seed is processed (single block mode).
__global__ void qtClusterKernel(const double* __restrict__ dist_matrix,
                                const unsigned char* __restrict__ clustered,
                                const int point_count,
                                const double threshold,
                                const int seed_override,
                                int* __restrict__ out_cardinality,
                                int* __restrict__ out_members,
                                int* __restrict__ out_count) {
    const int seed = (seed_override >= 0) ? seed_override
                                          : static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x;

    if (clustered[seed]) {
        if (tid == 0 && out_cardinality != nullptr) {
            out_cardinality[seed] = -1;
        }
        return;
    }

    extern __shared__ double s_maxdist[];
    __shared__ double s_warp_dist[32];
    __shared__ int s_warp_cand[32];
    __shared__ int s_best_cand;

    const double* seed_row = dist_matrix + static_cast<size_t>(seed) * point_count;
    for (int c = tid; c < point_count; c += blockDim.x) {
        if (c == seed || clustered[c]) {
            s_maxdist[c] = DBL_MAX;
        } else {
            s_maxdist[c] = seed_row[c];
        }
    }
    __syncthreads();

    if (tid == 0 && out_members != nullptr) {
        out_members[0] = seed;
    }

    int member_count = 1;
    while (member_count < point_count) {
        double local_best_dist = DBL_MAX;
        int local_best_cand = -1;

        for (int c = tid; c < point_count; c += blockDim.x) {
            const double md = s_maxdist[c];
            if (md < threshold &&
                betterCandidate(md, c, local_best_dist, local_best_cand)) {
                local_best_dist = md;
                local_best_cand = c;
            }
        }

        const int chosen = blockReduceBest(local_best_dist, local_best_cand,
                                           s_warp_dist, s_warp_cand, &s_best_cand);
        if (chosen < 0) break;

        if (tid == 0) {
            s_maxdist[chosen] = DBL_MAX;
            if (out_members != nullptr) {
                out_members[member_count] = chosen;
            }
        }

        const double* chosen_row = dist_matrix +
                                   static_cast<size_t>(chosen) * point_count;
        for (int c = tid; c < point_count; c += blockDim.x) {
            if (c == chosen) continue;
            const double md = s_maxdist[c];
            if (md < threshold) {
                const double nd = chosen_row[c];
                if (nd > md) s_maxdist[c] = nd;
            }
        }
        __syncthreads();
        ++member_count;
    }

    if (tid == 0) {
        if (out_cardinality != nullptr) {
            out_cardinality[seed] = member_count;
        }
        if (out_count != nullptr) {
            *out_count = member_count;
        }
    }
}

static inline void checkCuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(err));
        std::exit(1);
    }
}

// Main QT clustering algorithm (CUDA-parallelized)
std::vector<Cluster> qtClustering(const std::vector<Point>& points,
                                  const double threshold) {
    const int N = static_cast<int>(points.size());
    std::vector<Cluster> clusters;
    if (N <= 0) return clusters;

    constexpr int kBlockSize = 128;
    const size_t smem_bytes = static_cast<size_t>(N) * sizeof(double);
    const size_t matrix_entries = static_cast<size_t>(N) * static_cast<size_t>(N);

    int max_optin = 0;
    checkCuda(cudaDeviceGetAttribute(&max_optin,
                                     cudaDevAttrMaxSharedMemoryPerBlockOptin, 0),
              "cudaDeviceGetAttribute");
    cudaFuncAttributes func_attrs{};
    checkCuda(cudaFuncGetAttributes(&func_attrs, qtClusterKernel),
              "cudaFuncGetAttributes");
    const size_t max_dynamic_shared =
        (static_cast<size_t>(max_optin) > func_attrs.sharedSizeBytes)
            ? (static_cast<size_t>(max_optin) - func_attrs.sharedSizeBytes)
            : static_cast<size_t>(0);
    if (smem_bytes > max_dynamic_shared) {
        fprintf(stderr, "Error: problem size %d exceeds available shared memory (%zu > %zu)\n",
                N, smem_bytes, max_dynamic_shared);
        std::exit(1);
    }
    if (smem_bytes > 48u * 1024u) {
        checkCuda(cudaFuncSetAttribute(qtClusterKernel,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       static_cast<int>(smem_bytes)),
                  "cudaFuncSetAttribute");
    }

    double* d_px = nullptr;
    double* d_py = nullptr;
    double* d_dist = nullptr;
    unsigned char* d_clustered = nullptr;
    int* d_cardinality = nullptr;
    int* d_members = nullptr;
    int* d_count = nullptr;

    checkCuda(cudaMalloc(&d_px, static_cast<size_t>(N) * sizeof(double)), "cudaMalloc px");
    checkCuda(cudaMalloc(&d_py, static_cast<size_t>(N) * sizeof(double)), "cudaMalloc py");
    checkCuda(cudaMalloc(&d_dist, matrix_entries * sizeof(double)), "cudaMalloc dist");
    checkCuda(cudaMalloc(&d_clustered, static_cast<size_t>(N) * sizeof(unsigned char)), "cudaMalloc clustered");
    checkCuda(cudaMalloc(&d_cardinality, static_cast<size_t>(N) * sizeof(int)), "cudaMalloc cardinality");
    checkCuda(cudaMalloc(&d_members, static_cast<size_t>(N) * sizeof(int)), "cudaMalloc members");
    checkCuda(cudaMalloc(&d_count, sizeof(int)), "cudaMalloc count");

    std::vector<double> h_px(N), h_py(N);
    for (int i = 0; i < N; ++i) {
        h_px[i] = points[i].x;
        h_py[i] = points[i].y;
    }
    std::vector<unsigned char> h_clustered(N, 0);
    std::vector<int> h_cardinality(N, -1);

    checkCuda(cudaMemcpy(d_px, h_px.data(), static_cast<size_t>(N) * sizeof(double), cudaMemcpyHostToDevice), "copy px");
    checkCuda(cudaMemcpy(d_py, h_py.data(), static_cast<size_t>(N) * sizeof(double), cudaMemcpyHostToDevice), "copy py");
    checkCuda(cudaMemcpy(d_clustered, h_clustered.data(), static_cast<size_t>(N) * sizeof(unsigned char), cudaMemcpyHostToDevice), "copy clustered");

    fillDistanceMatrixKernel<<<N, kBlockSize>>>(d_px, d_py, d_dist, N);
    checkCuda(cudaGetLastError(), "distance matrix kernel launch");

    while (true) {
        qtClusterKernel<<<N, kBlockSize, smem_bytes>>>(
            d_dist, d_clustered, N, threshold, -1,
            d_cardinality, nullptr, nullptr);
        checkCuda(cudaGetLastError(), "count kernel launch");
        checkCuda(cudaMemcpy(h_cardinality.data(), d_cardinality,
                              static_cast<size_t>(N) * sizeof(int),
                              cudaMemcpyDeviceToHost), "copy cardinality");

        int max_cardinality = -1;
        int best_seed = -1;
        for (int i = 0; i < N; ++i) {
            if (h_clustered[i]) continue;
            const int cardinality = h_cardinality[i];
            if (cardinality > max_cardinality) {
                max_cardinality = cardinality;
                best_seed = i;
            }
        }

        if (best_seed < 0 || max_cardinality <= 0) {
            break;
        }

        int h_count = 0;
        qtClusterKernel<<<1, kBlockSize, smem_bytes>>>(
            d_dist, d_clustered, N, threshold, best_seed,
            nullptr, d_members, d_count);
        checkCuda(cudaGetLastError(), "winner kernel launch");
        checkCuda(cudaMemcpy(&h_count, d_count, sizeof(int),
                              cudaMemcpyDeviceToHost), "copy count");

        std::vector<int> members(h_count);
        checkCuda(cudaMemcpy(members.data(), d_members,
                              static_cast<size_t>(h_count) * sizeof(int),
                              cudaMemcpyDeviceToHost), "copy members");

        Cluster cluster;
        cluster.seed_point = best_seed;
        cluster.members = std::move(members);
        for (int m : cluster.members) {
            h_clustered[m] = 1;
        }
        clusters.push_back(std::move(cluster));

        checkCuda(cudaMemcpy(d_clustered, h_clustered.data(),
                              static_cast<size_t>(N) * sizeof(unsigned char),
                              cudaMemcpyHostToDevice), "copy clustered back");
    }

    checkCuda(cudaFree(d_px), "cudaFree px");
    checkCuda(cudaFree(d_py), "cudaFree py");
    checkCuda(cudaFree(d_dist), "cudaFree dist");
    checkCuda(cudaFree(d_clustered), "cudaFree clustered");
    checkCuda(cudaFree(d_cardinality), "cudaFree cardinality");
    checkCuda(cudaFree(d_members), "cudaFree members");
    checkCuda(cudaFree(d_count), "cudaFree count");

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
    
    // Initialize the CUDA runtime/context before timing the clustering phase.
    checkCuda(cudaFree(nullptr), "cudaFree init");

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
