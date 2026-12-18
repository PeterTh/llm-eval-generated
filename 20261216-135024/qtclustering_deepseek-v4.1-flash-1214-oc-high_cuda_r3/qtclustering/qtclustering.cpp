// QT Clustering Benchmark - CUDA Parallel Version
// 
// QT (Quality Threshold) clustering is an algorithm that builds clusters
// by starting with a seed point and iteratively adding the closest point
// that maintains the cluster's diameter below a threshold.
//
// The expensive seed/cluster construction work is parallelized on the GPU:
// candidate seeds are evaluated by independent thread blocks and the per-step
// closest-point search within each block is parallelized over candidate points.

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include <cuda_runtime.h>

#include "../common/results_output.hpp"

static const double MAX_WIDTH = 20.0;
static const double MAX_HEIGHT = 20.0;
static constexpr int BLOCK_SIZE = 256;

// Structure to represent a point in 2D space
struct Point {
    double x, y;
};

// Structure to represent a cluster
struct Cluster {
    std::vector<int> members;
    int seed_point;
};

static void cudaCheck(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(err));
        std::exit(1);
    }
}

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

// ---------------------------------------------------------------------------
// CUDA kernels
// ---------------------------------------------------------------------------

// Build the full pairwise distance matrix on the device. The matrix is laid
// out so that row m contains the distances from member m to every candidate
// point, giving coalesced accesses when threads scan candidate points.
__global__ void computeDistancesKernel(const Point* __restrict__ points,
                                       double* __restrict__ dist,
                                       const int N) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i < N && j < N) {
        const double dx = points[i].x - points[j].x;
        const double dy = points[i].y - points[j].y;
        dist[static_cast<size_t>(i) * N + j] = sqrt(dx * dx + dy * dy);
    }
}

__device__ __forceinline__ void warpReduceMin(double& d, int& idx) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const double od = __shfl_down_sync(0xffffffffu, d, offset);
        const int oi = __shfl_down_sync(0xffffffffu, idx, offset);
        if (od < d || (od == d && oi < idx)) {
            d = od;
            idx = oi;
        }
    }
}

__device__ __forceinline__ double positiveInfinity() {
    return __longlong_as_double(0x7ff0000000000000LL);
}

// Construct a candidate cluster for one seed. All threads in the block
// cooperate by scanning candidate points in parallel, then reducing to the
// closest valid point with the original tie-breaking semantics (smallest
// maximum distance to the cluster, then smallest point index).
//
// cand_max[c] holds the maximum distance from candidate c to all points in
// the cluster so far. It lets each greedy step be evaluated incrementally:
// after adding a member we only need to fold in that member's distance row.
// Returns the cluster cardinality and optionally copies the members to
// out_members.
__device__ __forceinline__ int generateCluster(
    const int seed,
    const double* __restrict__ dist,
    const unsigned char* __restrict__ clustered,
    const int N,
    const double threshold,
    double* cand_max,
    int* members,
    int* out_members,
    double* s_bd,
    int* s_bi) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int NUM_WARPS = BLOCK_SIZE / 32;
    const double inf = positiveInfinity();

    const double* seed_row = dist + static_cast<size_t>(seed) * N;
    for (int i = tid; i < N; i += BLOCK_SIZE) {
        cand_max[i] = (i == seed) ? inf : seed_row[i];
    }
    if (members != nullptr && tid == 0) {
        members[0] = seed;
    }
    __syncthreads();

    int count = 1;

    while (count < N) {
        double local_best = threshold;
        int local_idx = INT_MAX;

        for (int cand = tid; cand < N; cand += BLOCK_SIZE) {
            if (clustered[cand]) continue;
            const double md = cand_max[cand];
            if (md < local_best) {
                local_best = md;
                local_idx = cand;
            }
        }

        warpReduceMin(local_best, local_idx);
        if (lane == 0) {
            s_bd[warp] = local_best;
            s_bi[warp] = local_idx;
        }
        __syncthreads();

        if (warp == 0) {
            double d = (lane < NUM_WARPS) ? s_bd[lane] : threshold;
            int idx = (lane < NUM_WARPS) ? s_bi[lane] : INT_MAX;
            warpReduceMin(d, idx);
            if (lane == 0) {
                s_bd[0] = d;
                s_bi[0] = idx;
            }
        }
        __syncthreads();

        const int winner = s_bi[0];
        if (winner == INT_MAX) {
            break;
        }
        if (members != nullptr && tid == 0) {
            members[count] = winner;
        }
        ++count;

        const double* row = dist + static_cast<size_t>(winner) * N;
        for (int i = tid; i < N; i += BLOCK_SIZE) {
            if (i == winner) {
                cand_max[i] = inf;
                continue;
            }
            const double cm = cand_max[i];
            if (cm >= threshold || clustered[i]) continue;
            const double d = row[i];
            if (d > cm) cand_max[i] = d;
        }
        __syncthreads();
    }

    if (out_members != nullptr) {
        for (int i = tid; i < count; i += BLOCK_SIZE) {
            out_members[i] = members[i];
        }
    }
    return count;
}

__global__ void candidateKernel(const double* __restrict__ dist,
                                const unsigned char* __restrict__ clustered,
                                const int* __restrict__ seeds,
                                const int N,
                                const double threshold,
                                int* __restrict__ out_cardinality) {
    extern __shared__ double smem_aligned[];
    double* cand_max = smem_aligned;

    __shared__ double s_bd[BLOCK_SIZE];
    __shared__ int s_bi[BLOCK_SIZE];

    const int bid = blockIdx.x;
    const int seed = seeds[bid];
    const int count = generateCluster(seed, dist, clustered, N, threshold,
                                      cand_max, nullptr, nullptr, s_bd, s_bi);
    if (threadIdx.x == 0) {
        out_cardinality[bid] = count;
    }
}

__global__ void generateKernel(const double* __restrict__ dist,
                               const unsigned char* __restrict__ clustered,
                               const int seed,
                               const int N,
                               const double threshold,
                               int* __restrict__ out_members) {
    extern __shared__ double smem_aligned[];
    double* cand_max = smem_aligned;

    __shared__ double s_bd[BLOCK_SIZE];
    __shared__ int s_bi[BLOCK_SIZE];

    (void)generateCluster(seed, dist, clustered, N, threshold,
                          cand_max, out_members, nullptr, s_bd, s_bi);
}

// Fallback path for problem sizes whose per-block state does not fit in shared
// memory: each resident block uses a persistent workspace slot in global memory.
__global__ void candidateKernelGlobal(const double* __restrict__ dist,
                                      const unsigned char* __restrict__ clustered,
                                      const int* __restrict__ seeds,
                                      const int M,
                                      const int N,
                                      const double threshold,
                                      int* __restrict__ out_cardinality,
                                      double* __restrict__ ws_cand_max) {
    __shared__ double s_bd[BLOCK_SIZE];
    __shared__ int s_bi[BLOCK_SIZE];

    double* cand_max = ws_cand_max + static_cast<size_t>(blockIdx.x) * N;

    for (int bid = blockIdx.x; bid < M; bid += gridDim.x) {
        const int seed = seeds[bid];
        const int count = generateCluster(seed, dist, clustered, N, threshold,
                                          cand_max, nullptr, nullptr, s_bd, s_bi);
        if (threadIdx.x == 0) {
            out_cardinality[bid] = count;
        }
    }
}

__global__ void generateKernelGlobal(const double* __restrict__ dist,
                                     const unsigned char* __restrict__ clustered,
                                     const int seed,
                                     const int N,
                                     const double threshold,
                                     int* __restrict__ out_members,
                                     double* __restrict__ ws_cand_max) {
    __shared__ double s_bd[BLOCK_SIZE];
    __shared__ int s_bi[BLOCK_SIZE];

    (void)generateCluster(seed, dist, clustered, N, threshold,
                          ws_cand_max, out_members, nullptr, s_bd, s_bi);
}

__global__ void markClusteredKernel(unsigned char* __restrict__ clustered,
                                    const int* __restrict__ members,
                                    const int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        clustered[members[i]] = 1;
    }
}

// Main QT clustering algorithm
std::vector<Cluster> qtClustering(const std::vector<Point>& points,
                                  const double threshold) {
    const int N = static_cast<int>(points.size());
    std::vector<Cluster> clusters;
    if (N <= 0) {
        return clusters;
    }

    cudaDeviceProp prop{};
    cudaCheck(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");

    const size_t shared_bytes = static_cast<size_t>(N) * sizeof(double);
    bool use_shared = shared_bytes + 4096u <= static_cast<size_t>(prop.sharedMemPerBlockOptin) &&
                      shared_bytes <= static_cast<size_t>(INT_MAX);
    if (use_shared && shared_bytes > 48u * 1024u) {
        const cudaError_t e1 = cudaFuncSetAttribute(
            candidateKernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(shared_bytes));
        const cudaError_t e2 = cudaFuncSetAttribute(
            generateKernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(shared_bytes));
        if (e1 != cudaSuccess || e2 != cudaSuccess) {
            cudaGetLastError();
            use_shared = false;
        }
    }

    cudaStream_t stream = nullptr;
    cudaCheck(cudaStreamCreate(&stream), "cudaStreamCreate");

    Point* d_points = nullptr;
    double* d_dist = nullptr;
    unsigned char* d_clustered = nullptr;
    int* d_seeds = nullptr;
    int* d_cardinality = nullptr;
    int* d_best_members = nullptr;
    double* d_ws_cand_max = nullptr;
    int ws_cap = 0;

    cudaCheck(cudaMalloc(&d_points, static_cast<size_t>(N) * sizeof(Point)), "malloc points");
    cudaCheck(cudaMalloc(&d_dist, static_cast<size_t>(N) * static_cast<size_t>(N) * sizeof(double)), "malloc distances");
    cudaCheck(cudaMalloc(&d_clustered, static_cast<size_t>(N) * sizeof(unsigned char)), "malloc clustered");
    cudaCheck(cudaMalloc(&d_seeds, static_cast<size_t>(N) * sizeof(int)), "malloc seeds");
    cudaCheck(cudaMalloc(&d_cardinality, static_cast<size_t>(N) * sizeof(int)), "malloc cardinality");
    cudaCheck(cudaMalloc(&d_best_members, static_cast<size_t>(N) * sizeof(int)), "malloc best members");

    if (!use_shared) {
        ws_cap = std::min(N, 512);
        const size_t per_slot = static_cast<size_t>(N) * sizeof(double);
        const size_t max_slots = (512ull * 1024ull * 1024ull) / std::max<size_t>(per_slot, 1);
        if (static_cast<size_t>(ws_cap) > max_slots) {
            ws_cap = static_cast<int>(std::max<size_t>(max_slots, 1));
        }
        cudaCheck(cudaMalloc(&d_ws_cand_max, static_cast<size_t>(ws_cap) * N * sizeof(double)), "malloc ws cand max");
    }

    cudaCheck(cudaMemcpyAsync(d_points, points.data(),
                              static_cast<size_t>(N) * sizeof(Point),
                              cudaMemcpyHostToDevice, stream), "copy points");
    cudaCheck(cudaMemsetAsync(d_clustered, 0,
                              static_cast<size_t>(N) * sizeof(unsigned char),
                              stream), "clear clustered");

    const dim3 dist_block(16, 16);
    const dim3 dist_grid((N + 15) / 16, (N + 15) / 16);
    computeDistancesKernel<<<dist_grid, dist_block, 0, stream>>>(d_points, d_dist, N);
    cudaCheck(cudaGetLastError(), "computeDistancesKernel");

    std::vector<unsigned char> clustered_host(static_cast<size_t>(N), 0);
    std::vector<int> unclustered;
    unclustered.reserve(static_cast<size_t>(N));
    for (int i = 0; i < N; ++i) {
        unclustered.push_back(i);
    }

    std::vector<int> card_host(static_cast<size_t>(N));
    std::vector<int> best_members;
    best_members.reserve(static_cast<size_t>(N));
    const size_t shmem_arg = use_shared ? shared_bytes : 0u;

    while (!unclustered.empty()) {
        const int M = static_cast<int>(unclustered.size());

        cudaCheck(cudaMemcpyAsync(d_seeds, unclustered.data(),
                                  static_cast<size_t>(M) * sizeof(int),
                                  cudaMemcpyHostToDevice, stream), "copy seeds");
        if (use_shared) {
            candidateKernel<<<M, BLOCK_SIZE, shmem_arg, stream>>>(
                d_dist, d_clustered, d_seeds, N, threshold, d_cardinality);
        } else {
            const int grid_blocks = std::min(M, ws_cap);
            candidateKernelGlobal<<<grid_blocks, BLOCK_SIZE, 0, stream>>>(
                d_dist, d_clustered, d_seeds, M, N, threshold, d_cardinality,
                d_ws_cand_max);
        }
        cudaCheck(cudaGetLastError(), "candidate kernel");
        cudaCheck(cudaMemcpyAsync(card_host.data(), d_cardinality,
                                  static_cast<size_t>(M) * sizeof(int),
                                  cudaMemcpyDeviceToHost, stream), "copy cardinality");
        cudaCheck(cudaStreamSynchronize(stream), "sync cardinality");

        int best_index = -1;
        int best_cardinality = -1;
        for (int i = 0; i < M; ++i) {
            if (card_host[i] > best_cardinality) {
                best_cardinality = card_host[i];
                best_index = i;
            }
        }
        if (best_index < 0) {
            break;
        }

        const int best_seed = unclustered[best_index];
        if (use_shared) {
            generateKernel<<<1, BLOCK_SIZE, shmem_arg, stream>>>(
                d_dist, d_clustered, best_seed, N, threshold, d_best_members);
        } else {
            generateKernelGlobal<<<1, BLOCK_SIZE, 0, stream>>>(
                d_dist, d_clustered, best_seed, N, threshold, d_best_members,
                d_ws_cand_max);
        }
        cudaCheck(cudaGetLastError(), "generate kernel");

        const int mark_blocks = (best_cardinality + BLOCK_SIZE - 1) / BLOCK_SIZE;
        markClusteredKernel<<<mark_blocks, BLOCK_SIZE, 0, stream>>>(
            d_clustered, d_best_members, best_cardinality);
        cudaCheck(cudaGetLastError(), "mark kernel");

        best_members.resize(static_cast<size_t>(best_cardinality));
        cudaCheck(cudaMemcpyAsync(best_members.data(), d_best_members,
                                  static_cast<size_t>(best_cardinality) * sizeof(int),
                                  cudaMemcpyDeviceToHost, stream), "copy best members");
        cudaCheck(cudaStreamSynchronize(stream), "sync best members");

        clusters.push_back(Cluster{best_members, best_seed});

        for (int m : best_members) {
            clustered_host[m] = 1;
        }
        unclustered.erase(
            std::remove_if(unclustered.begin(), unclustered.end(),
                           [&clustered_host](int idx) { return clustered_host[idx] != 0; }),
            unclustered.end());
    }

    cudaCheck(cudaStreamSynchronize(stream), "final sync");
    cudaStreamDestroy(stream);
    cudaFree(d_points);
    cudaFree(d_dist);
    cudaFree(d_clustered);
    cudaFree(d_seeds);
    cudaFree(d_cardinality);
    cudaFree(d_best_members);
    if (d_ws_cand_max) cudaFree(d_ws_cand_max);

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

    // Initialize the CUDA context before timing the clustering work.
    cudaCheck(cudaFree(nullptr), "CUDA initialization");
    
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
