// QT Clustering Benchmark - Simplified Sequential Version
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
#include <cuda_runtime.h>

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

__global__ void computeDistancesKernel(const Point* __restrict__ points,
                                       double* __restrict__ dist,
                                       const int N) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i < N && j < N) {
        const double dx = points[i].x - points[j].x;
        const double dy = points[i].y - points[j].y;
        const double d2 = __dadd_rn(__dmul_rn(dx, dx), __dmul_rn(dy, dy));
        dist[static_cast<size_t>(i) * N + j] = __dsqrt_rn(d2);
    }
}

__device__ __forceinline__ bool betterPair(double v1, int i1, double v2, int i2) {
    return (v1 < v2) || (v1 == v2 && i1 < i2);
}

__device__ int growCluster(const int seed,
                           const unsigned char* __restrict__ clustered,
                           const double* __restrict__ dist,
                           const int N,
                           const double threshold,
                           double* smax,
                           int* out_members) {
    __shared__ double warp_v[32];
    __shared__ int warp_i[32];
    __shared__ int selected;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    const double INF = __longlong_as_double(0x7ff0000000000000ULL);
    const int INVALID = 0x7fffffff;

    for (int c = tid; c < N; c += blockDim.x) {
        if (clustered[c] || c == seed) {
            smax[c] = INF;
        } else {
            const double d = dist[static_cast<size_t>(seed) * N + c];
            smax[c] = (d < threshold) ? d : INF;
        }
    }
    if (out_members != nullptr && tid == 0) {
        out_members[0] = seed;
    }
    __syncthreads();

    int member_count = 1;
    while (member_count < N) {
        double lv = threshold;
        int li = INVALID;
        for (int c = tid; c < N; c += blockDim.x) {
            const double v = smax[c];
            if (v < threshold && (v < lv || (v == lv && c < li))) {
                lv = v;
                li = c;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const double ov = __shfl_down_sync(0xffffffffu, lv, off);
            const int oi = __shfl_down_sync(0xffffffffu, li, off);
            if (betterPair(ov, oi, lv, li)) {
                lv = ov;
                li = oi;
            }
        }
        if (lane == 0) {
            warp_v[warp] = lv;
            warp_i[warp] = li;
        }
        __syncthreads();
        if (warp == 0) {
            lv = (lane < nwarps) ? warp_v[lane] : threshold;
            li = (lane < nwarps) ? warp_i[lane] : INVALID;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const double ov = __shfl_down_sync(0xffffffffu, lv, off);
                const int oi = __shfl_down_sync(0xffffffffu, li, off);
                if (betterPair(ov, oi, lv, li)) {
                    lv = ov;
                    li = oi;
                }
            }
            if (lane == 0) {
                selected = li;
            }
        }
        __syncthreads();

        const int closest = selected;
        if (closest == INVALID) {
            break;
        }
        if (out_members != nullptr && tid == 0) {
            out_members[member_count] = closest;
        }
        ++member_count;

        const double* const row = dist + static_cast<size_t>(closest) * N;
        for (int c = tid; c < N; c += blockDim.x) {
            if (c == closest) {
                smax[c] = INF;
            } else {
                const double old = smax[c];
                if (old < threshold) {
                    const double nd = row[c];
                    if (nd > old) {
                        smax[c] = (nd < threshold) ? nd : INF;
                    }
                }
            }
        }
        __syncthreads();
    }

    return member_count;
}

__global__ void findBestClustersKernel(const int* __restrict__ seeds,
                                       const unsigned char* __restrict__ clustered,
                                       const double* __restrict__ dist,
                                       const int N,
                                       const double threshold,
                                       int* __restrict__ all_members,
                                       unsigned long long* __restrict__ best_key) {
    extern __shared__ double smax[];
    const int block = static_cast<int>(blockIdx.x);
    const int seed = seeds[block];
    int* const members = all_members + static_cast<size_t>(block) * N;
    const int count = growCluster(seed, clustered, dist, N, threshold, smax, members);
    if (threadIdx.x == 0) {
        const unsigned long long key =
            (static_cast<unsigned long long>(count) << 32) |
            static_cast<unsigned long long>(0xffffffffu - static_cast<unsigned int>(block));
        atomicMax(best_key, key);
    }
}

__global__ void findBestClustersGlobalKernel(const int* __restrict__ seeds,
                                             const int num_seeds,
                                             const unsigned char* __restrict__ clustered,
                                             const double* __restrict__ dist,
                                             const int N,
                                             const double threshold,
                                             double* __restrict__ workspace,
                                             int* __restrict__ all_members,
                                             unsigned long long* __restrict__ best_key) {
    double* const smax = workspace + static_cast<size_t>(blockIdx.x) * N;
    for (int block = static_cast<int>(blockIdx.x); block < num_seeds;
         block += static_cast<int>(gridDim.x)) {
        const int seed = seeds[block];
        int* const members = all_members + static_cast<size_t>(block) * N;
        const int count = growCluster(seed, clustered, dist, N, threshold, smax, members);
        if (threadIdx.x == 0) {
            const unsigned long long key =
                (static_cast<unsigned long long>(count) << 32) |
                static_cast<unsigned long long>(0xffffffffu - static_cast<unsigned int>(block));
            atomicMax(best_key, key);
        }
        __syncthreads();
    }
}

// Main QT clustering algorithm
std::vector<Cluster> qtClustering(const std::vector<Point>& points,
                                  const double threshold) {
    const int N = static_cast<int>(points.size());
    std::vector<unsigned char> clustered(N, 0);
    std::vector<int> unclustered_indices(N);
    std::vector<Cluster> clusters;

    for (int i = 0; i < N; ++i) {
        unclustered_indices[i] = i;
    }

    Point* d_points = nullptr;
    double* d_dist = nullptr;
    unsigned char* d_clustered = nullptr;
    int* d_seeds = nullptr;
    int* d_all_members = nullptr;
    double* d_workspace = nullptr;
    unsigned long long* d_best_key = nullptr;

    const size_t n = static_cast<size_t>(N);
    cudaMalloc(&d_points, n * sizeof(Point));
    cudaMalloc(&d_dist, n * n * sizeof(double));
    cudaMalloc(&d_clustered, n * sizeof(unsigned char));
    cudaMalloc(&d_seeds, n * sizeof(int));
    cudaMalloc(&d_all_members, n * n * sizeof(int));
    cudaMalloc(&d_best_key, sizeof(unsigned long long));

    cudaMemcpy(d_points, points.data(), n * sizeof(Point), cudaMemcpyHostToDevice);

    const dim3 dist_block(32, 32);
    const dim3 dist_grid((N + 31) / 32, (N + 31) / 32);
    computeDistancesKernel<<<dist_grid, dist_block>>>(d_points, d_dist, N);
    cudaDeviceSynchronize();

    int max_shared_per_sm = 0;
    int max_threads_per_sm = 0;
    int max_blocks_per_sm = 0;
    int max_shared_per_block = 0;
    int sm_count = 0;
    cudaDeviceGetAttribute(&max_shared_per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, 0);
    cudaDeviceGetAttribute(&max_threads_per_sm, cudaDevAttrMaxThreadsPerMultiProcessor, 0);
    cudaDeviceGetAttribute(&max_blocks_per_sm, cudaDevAttrMaxBlocksPerMultiprocessor, 0);
    cudaDeviceGetAttribute(&max_shared_per_block,
                           cudaDevAttrMaxSharedMemoryPerBlockOptin, 0);
    cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0);

    const size_t shared_bytes = n * sizeof(double);
    bool use_shared = (shared_bytes + 512u <= static_cast<size_t>(max_shared_per_block));
    int block_size = 256;
    if (use_shared) {
        if (shared_bytes > 48u * 1024u) {
            if (cudaFuncSetAttribute(findBestClustersKernel,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(shared_bytes)) != cudaSuccess) {
                use_shared = false;
            }
        }
    }
    if (use_shared) {
        int best_score = -1;
        const int candidates[4] = {128, 256, 512, 1024};
        for (int bs : candidates) {
            const size_t smem_per_block = shared_bytes + 512u;
            int blocks = static_cast<int>(
                static_cast<size_t>(max_shared_per_sm) / smem_per_block);
            const int thread_blocks = max_threads_per_sm / bs;
            if (blocks > thread_blocks) blocks = thread_blocks;
            if (blocks > max_blocks_per_sm) blocks = max_blocks_per_sm;
            const int score = blocks * bs;
            if (score > best_score) {
                best_score = score;
                block_size = bs;
            }
        }
    }

    int fallback_blocks = 0;
    if (!use_shared) {
        block_size = 256;
        int blocks_per_sm = max_threads_per_sm / block_size;
        if (blocks_per_sm > max_blocks_per_sm) blocks_per_sm = max_blocks_per_sm;
        if (blocks_per_sm < 1) blocks_per_sm = 1;
        fallback_blocks = blocks_per_sm * sm_count;
        if (fallback_blocks < 1) fallback_blocks = 1;
        cudaMalloc(&d_workspace,
                   static_cast<size_t>(fallback_blocks) * n * sizeof(double));
    }

    while (!unclustered_indices.empty()) {
        const int unclustered_count = static_cast<int>(unclustered_indices.size());
        cudaMemcpy(d_seeds, unclustered_indices.data(),
                   static_cast<size_t>(unclustered_count) * sizeof(int),
                   cudaMemcpyHostToDevice);
        cudaMemcpy(d_clustered, clustered.data(), n * sizeof(unsigned char),
                   cudaMemcpyHostToDevice);
        cudaMemset(d_best_key, 0, sizeof(unsigned long long));

        if (use_shared) {
            findBestClustersKernel<<<unclustered_count, block_size, shared_bytes>>>(
                d_seeds, d_clustered, d_dist, N, threshold, d_all_members, d_best_key);
        } else {
            const int grid = std::min(unclustered_count, fallback_blocks);
            findBestClustersGlobalKernel<<<grid, block_size>>>(
                d_seeds, unclustered_count, d_clustered, d_dist, N, threshold,
                d_workspace, d_all_members, d_best_key);
        }

        unsigned long long key = 0;
        cudaMemcpy(&key, d_best_key, sizeof(key), cudaMemcpyDeviceToHost);
        const int best_count = static_cast<int>(key >> 32);
        const int best_block = static_cast<int>(0xffffffffu - static_cast<unsigned int>(key));
        const int best_seed = unclustered_indices[best_block];

        Cluster cluster;
        cluster.seed_point = best_seed;
        cluster.members.resize(best_count);
        cudaMemcpy(cluster.members.data(),
                   d_all_members + static_cast<size_t>(best_block) * N,
                   static_cast<size_t>(best_count) * sizeof(int),
                   cudaMemcpyDeviceToHost);

        for (int m : cluster.members) {
            clustered[m] = 1;
        }
        clusters.push_back(std::move(cluster));

        unclustered_indices.erase(
            std::remove_if(unclustered_indices.begin(), unclustered_indices.end(),
                          [&clustered](int idx) { return clustered[idx] != 0; }),
            unclustered_indices.end());
    }

    cudaFree(d_points);
    cudaFree(d_dist);
    cudaFree(d_clustered);
    cudaFree(d_seeds);
    cudaFree(d_all_members);
    cudaFree(d_workspace);
    cudaFree(d_best_key);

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
    
    cudaFree(0);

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
