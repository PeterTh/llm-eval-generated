// QT Clustering Benchmark - CUDA Parallel Version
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

// ---------------------------------------------------------------------------
// CUDA implementation
// ---------------------------------------------------------------------------

static inline void checkCuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(err));
        std::exit(1);
    }
}

__device__ __forceinline__ double deviceDistance(const Point& p1, const Point& p2) {
    const double dx = p1.x - p2.x;
    const double dy = p1.y - p2.y;
    return sqrt(dx * dx + dy * dy);
}

template <bool USE_MATRIX>
__device__ __forceinline__ double pairDistance(const Point* __restrict__ pts,
                                               const double* __restrict__ dist_matrix,
                                               const int n,
                                               const int member,
                                               const int candidate) {
    if (USE_MATRIX) {
        return dist_matrix[static_cast<size_t>(member) * n + candidate];
    }
    return deviceDistance(pts[candidate], pts[member]);
}

__global__ void computeDistanceMatrixKernel(const Point* __restrict__ pts,
                                            double* __restrict__ dist_matrix,
                                            const int n) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i < n && j < n) {
        dist_matrix[static_cast<size_t>(i) * n + j] = deviceDistance(pts[i], pts[j]);
    }
}

// One thread block handles one candidate seed (or several via grid-stride when
// the scratch buffer lives in global memory).
//
// For a candidate cluster, sh_max[c] stores the maximum distance from point c
// to every member of the cluster.  Unavailable points (clustered or already in
// the cluster) are marked with +infinity, so the candidate selection is simply
// the minimum (distance, index) over all points with distance < threshold.
// This is mathematically identical to recomputing the max over members on
// every step, but reduces the work per addition from O(N * cluster_size) to
// O(N).  Ties are resolved by the smallest point index, matching the serial
// scan order.
template <bool USE_MATRIX>
__global__ void generateClustersKernel(const Point* __restrict__ pts,
                                       const double* __restrict__ dist_matrix,
                                       const int n,
                                       const unsigned char* __restrict__ clustered,
                                       const int* __restrict__ seeds,
                                       const int seed_count,
                                       const double threshold,
                                       double* __restrict__ global_maxd,
                                       int* __restrict__ out_cardinality,
                                       int* __restrict__ out_members) {
    extern __shared__ double shared_mem[];
    __shared__ double s_warp_d[32];
    __shared__ int s_warp_i[32];
    __shared__ int s_best_idx;

    double* __restrict__ maxd =
        (global_maxd == nullptr) ? shared_mem
                                 : (global_maxd + static_cast<size_t>(blockIdx.x) * n);

    const int tid = threadIdx.x;
    const int block_size = blockDim.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int num_warps = block_size >> 5;
    const double INF = HUGE_VAL;

    for (int s_idx = blockIdx.x; s_idx < seed_count; s_idx += gridDim.x) {
        const int seed = seeds[s_idx];

        for (int c = tid; c < n; c += block_size) {
            if (c == seed || clustered[c] != 0) {
                maxd[c] = INF;
            } else {
                maxd[c] = pairDistance<USE_MATRIX>(pts, dist_matrix, n, seed, c);
            }
        }
        if (out_members != nullptr && s_idx == 0 && tid == 0) {
            out_members[0] = seed;
        }
        __syncthreads();

        int count = 1;
        while (count < n) {
            double best_d = INF;
            int best_i = 0x7fffffff;

            for (int c = tid; c < n; c += block_size) {
                const double d = maxd[c];
                if (d < threshold && (d < best_d || (d == best_d && c < best_i))) {
                    best_d = d;
                    best_i = c;
                }
            }

            // Warp-level reduction.
            for (int offset = 16; offset > 0; offset >>= 1) {
                const double od = __shfl_down_sync(0xffffffffu, best_d, offset);
                const int oi = __shfl_down_sync(0xffffffffu, best_i, offset);
                if (od < best_d || (od == best_d && oi < best_i)) {
                    best_d = od;
                    best_i = oi;
                }
            }
            if (lane == 0) {
                s_warp_d[warp] = best_d;
                s_warp_i[warp] = best_i;
            }
            __syncthreads();

            if (warp == 0) {
                if (lane < num_warps) {
                    best_d = s_warp_d[lane];
                    best_i = s_warp_i[lane];
                } else {
                    best_d = INF;
                    best_i = 0x7fffffff;
                }
                for (int offset = 16; offset > 0; offset >>= 1) {
                    const double od = __shfl_down_sync(0xffffffffu, best_d, offset);
                    const int oi = __shfl_down_sync(0xffffffffu, best_i, offset);
                    if (od < best_d || (od == best_d && oi < best_i)) {
                        best_d = od;
                        best_i = oi;
                    }
                }
                if (lane == 0) {
                    s_best_idx = best_i;
                }
            }
            __syncthreads();

            const int chosen = s_best_idx;
            if (chosen == 0x7fffffff) {
                break;
            }
            if (out_members != nullptr && s_idx == 0 && tid == 0) {
                out_members[count] = chosen;
            }
            ++count;

            // Add the chosen member and update max distances for all points.
            for (int c = tid; c < n; c += block_size) {
                if (c == chosen) {
                    maxd[c] = INF;
                } else {
                    const double d = pairDistance<USE_MATRIX>(pts, dist_matrix, n, chosen, c);
                    if (d > maxd[c]) {
                        maxd[c] = d;
                    }
                }
            }
            __syncthreads();
        }

        if (out_cardinality != nullptr) {
            out_cardinality[s_idx] = count;
        }
        __syncthreads();
    }
}

// Main QT clustering algorithm (CUDA accelerated)
std::vector<Cluster> qtClustering(const std::vector<Point>& points,
                                  const double threshold) {
    const int N = static_cast<int>(points.size());
    std::vector<Cluster> clusters;
    if (N <= 0) {
        return clusters;
    }

    struct DeviceWork {
        int id = 0;
        bool can_matrix = false;
        bool use_shared = false;
        int threads = 256;
        int max_grid = 1;
        size_t dynamic_shared = 0;
        Point* points = nullptr;
        double* dist = nullptr;
        unsigned char* clustered = nullptr;
        int* seeds = nullptr;
        int* card = nullptr;
        int* members = nullptr;
        double* scratch = nullptr;
    };

    int num_devices = 1;
    cudaError_t count_err = cudaGetDeviceCount(&num_devices);
    if (count_err != cudaSuccess || num_devices < 1) {
        num_devices = 1;
        (void)cudaGetLastError();
    }
    if (N < 1500) {
        num_devices = 1;
    }

    std::vector<DeviceWork> devices(static_cast<size_t>(num_devices));
    const size_t elem_count = static_cast<size_t>(N) * static_cast<size_t>(N);
    const size_t needed_shared = static_cast<size_t>(N) * sizeof(double);

    for (int d = 0; d < num_devices; ++d) {
        DeviceWork& dw = devices[static_cast<size_t>(d)];
        dw.id = d;
        checkCuda(cudaSetDevice(d), "cudaSetDevice");

        cudaDeviceProp prop{};
        checkCuda(cudaGetDeviceProperties(&prop, d), "cudaGetDeviceProperties");
        size_t free_mem = 0, total_mem = 0;
        checkCuda(cudaMemGetInfo(&free_mem, &total_mem), "cudaMemGetInfo");

        dw.can_matrix =
            elem_count <= (static_cast<size_t>(-1) / sizeof(double)) &&
            (elem_count * sizeof(double)) <= free_mem / 2;

        const size_t shared_limit =
            (prop.sharedMemPerBlockOptin > 1024) ? (prop.sharedMemPerBlockOptin - 1024) : 0;
        dw.use_shared = needed_shared <= shared_limit;
        dw.dynamic_shared = dw.use_shared ? needed_shared : 0;

        dw.threads = 256;
        if (N > 2048) dw.threads = 512;
        if (N > 8192) dw.threads = 1024;

        if (dw.use_shared) {
            if (dw.can_matrix) {
                checkCuda(cudaFuncSetAttribute(generateClustersKernel<true>,
                                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               static_cast<int>(dw.dynamic_shared)),
                          "cudaFuncSetAttribute");
            } else {
                checkCuda(cudaFuncSetAttribute(generateClustersKernel<false>,
                                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               static_cast<int>(dw.dynamic_shared)),
                          "cudaFuncSetAttribute");
            }
        }

        checkCuda(cudaMalloc(&dw.points, static_cast<size_t>(N) * sizeof(Point)),
                  "malloc points");
        checkCuda(cudaMemcpy(dw.points, points.data(),
                             static_cast<size_t>(N) * sizeof(Point), cudaMemcpyHostToDevice),
                  "copy points");

        if (dw.can_matrix) {
            checkCuda(cudaMalloc(&dw.dist, elem_count * sizeof(double)), "malloc distances");
            const dim3 block(16, 16);
            const dim3 grid((N + block.x - 1) / block.x, (N + block.y - 1) / block.y);
            computeDistanceMatrixKernel<<<grid, block>>>(dw.points, dw.dist, N);
            checkCuda(cudaGetLastError(), "computeDistanceMatrixKernel");
        }

        checkCuda(cudaMalloc(&dw.clustered, static_cast<size_t>(N) * sizeof(unsigned char)),
                  "malloc clustered");
        checkCuda(cudaMalloc(&dw.seeds, static_cast<size_t>(N) * sizeof(int)),
                  "malloc seeds");
        checkCuda(cudaMalloc(&dw.card, static_cast<size_t>(N) * sizeof(int)),
                  "malloc cardinality");
        checkCuda(cudaMalloc(&dw.members, static_cast<size_t>(N) * sizeof(int)),
                  "malloc members");

        if (!dw.use_shared) {
            const size_t per_block = static_cast<size_t>(N) * sizeof(double);
            const size_t scratch_budget = free_mem / 8;
            size_t max_by_mem = (per_block > 0) ? (scratch_budget / per_block) : 1;
            if (max_by_mem < 1) max_by_mem = 1;
            const size_t occ_blocks = static_cast<size_t>(prop.multiProcessorCount) * 8;
            if (max_by_mem > occ_blocks) max_by_mem = occ_blocks;
            size_t cache_blocks = (per_block > 0) ? (prop.l2CacheSize / per_block) : 1;
            if (cache_blocks < 1) cache_blocks = 1;
            if (max_by_mem > cache_blocks) max_by_mem = cache_blocks;
            if (max_by_mem > static_cast<size_t>(N)) max_by_mem = static_cast<size_t>(N);
            dw.max_grid = static_cast<int>(max_by_mem);
            if (dw.max_grid < 1) dw.max_grid = 1;
            checkCuda(cudaMalloc(&dw.scratch,
                                 static_cast<size_t>(dw.max_grid) * per_block),
                      "malloc scratch");
        }
    }

    auto launch_cardinality = [&](DeviceWork& dw, int count) {
        const int grid = dw.use_shared ? count : std::min(count, dw.max_grid);
        if (dw.can_matrix) {
            generateClustersKernel<true><<<grid, dw.threads, dw.dynamic_shared>>>(
                dw.points, dw.dist, N, dw.clustered, dw.seeds, count, threshold,
                dw.scratch, dw.card, nullptr);
        } else {
            generateClustersKernel<false><<<grid, dw.threads, dw.dynamic_shared>>>(
                dw.points, nullptr, N, dw.clustered, dw.seeds, count, threshold,
                dw.scratch, dw.card, nullptr);
        }
        checkCuda(cudaGetLastError(), "generateClustersKernel");
    };

    auto launch_members = [&](DeviceWork& dw, int seed) {
        checkCuda(cudaMemcpy(dw.seeds, &seed, sizeof(int), cudaMemcpyHostToDevice),
                  "copy best seed");
        if (dw.can_matrix) {
            generateClustersKernel<true><<<1, dw.threads, dw.dynamic_shared>>>(
                dw.points, dw.dist, N, dw.clustered, dw.seeds, 1, threshold,
                dw.scratch, nullptr, dw.members);
        } else {
            generateClustersKernel<false><<<1, dw.threads, dw.dynamic_shared>>>(
                dw.points, nullptr, N, dw.clustered, dw.seeds, 1, threshold,
                dw.scratch, nullptr, dw.members);
        }
        checkCuda(cudaGetLastError(), "generateClustersKernel output");
    };

    std::vector<unsigned char> clustered(N, 0);
    std::vector<int> unclustered_indices;
    unclustered_indices.reserve(N);
    for (int i = 0; i < N; ++i) {
        unclustered_indices.push_back(i);
    }
    std::vector<int> card_buf(N, 0);
    std::vector<int> cluster_members;
    std::vector<int> chunk_start(static_cast<size_t>(num_devices), 0);
    std::vector<int> chunk_count(static_cast<size_t>(num_devices), 0);

    while (!unclustered_indices.empty()) {
        const int M = static_cast<int>(unclustered_indices.size());
        int active_devices = num_devices;
        const int min_seeds_per_device = 512;
        const int needed_devices = (M + min_seeds_per_device - 1) / min_seeds_per_device;
        if (needed_devices < active_devices) active_devices = needed_devices;
        if (active_devices < 1) active_devices = 1;

        for (int d = 0; d < active_devices; ++d) {
            DeviceWork& dw = devices[static_cast<size_t>(d)];
            checkCuda(cudaSetDevice(d), "cudaSetDevice");
            checkCuda(cudaMemcpy(dw.clustered, clustered.data(),
                                 static_cast<size_t>(N) * sizeof(unsigned char),
                                 cudaMemcpyHostToDevice),
                      "copy clustered");

            const int start = static_cast<int>(
                (static_cast<long long>(M) * d) / active_devices);
            const int end = static_cast<int>(
                (static_cast<long long>(M) * (d + 1)) / active_devices);
            chunk_start[static_cast<size_t>(d)] = start;
            chunk_count[static_cast<size_t>(d)] = end - start;
            if (end > start) {
                checkCuda(cudaMemcpy(dw.seeds, unclustered_indices.data() + start,
                                     static_cast<size_t>(end - start) * sizeof(int),
                                     cudaMemcpyHostToDevice),
                          "copy seeds");
            }
        }

        for (int d = 0; d < active_devices; ++d) {
            DeviceWork& dw = devices[static_cast<size_t>(d)];
            const int count = chunk_count[static_cast<size_t>(d)];
            if (count <= 0) continue;
            checkCuda(cudaSetDevice(d), "cudaSetDevice");
            launch_cardinality(dw, count);
        }

        int max_cardinality = -1;
        int best_idx = -1;
        for (int d = 0; d < active_devices; ++d) {
            DeviceWork& dw = devices[static_cast<size_t>(d)];
            const int count = chunk_count[static_cast<size_t>(d)];
            const int start = chunk_start[static_cast<size_t>(d)];
            if (count <= 0) continue;
            checkCuda(cudaSetDevice(d), "cudaSetDevice");
            checkCuda(cudaMemcpy(card_buf.data(), dw.card,
                                 static_cast<size_t>(count) * sizeof(int),
                                 cudaMemcpyDeviceToHost),
                      "copy cardinality");
            for (int i = 0; i < count; ++i) {
                if (card_buf[i] > max_cardinality) {
                    max_cardinality = card_buf[i];
                    best_idx = start + i;
                }
            }
        }

        if (best_idx >= 0 && max_cardinality > 0) {
            const int best_seed = unclustered_indices[best_idx];

            cluster_members.assign(max_cardinality, 0);
            DeviceWork& out_dev = devices[0];
            checkCuda(cudaSetDevice(out_dev.id), "cudaSetDevice");
            launch_members(out_dev, best_seed);
            checkCuda(cudaMemcpy(cluster_members.data(), out_dev.members,
                                 static_cast<size_t>(max_cardinality) * sizeof(int),
                                 cudaMemcpyDeviceToHost),
                      "copy members");

            Cluster cluster;
            cluster.seed_point = best_seed;
            cluster.members = cluster_members;
            clusters.push_back(cluster);

            for (int member : cluster_members) {
                clustered[member] = 1;
            }

            unclustered_indices.erase(
                std::remove_if(unclustered_indices.begin(), unclustered_indices.end(),
                               [&clustered](int idx) { return clustered[idx] != 0; }),
                unclustered_indices.end());
        } else {
            break;
        }
    }

    for (int d = 0; d < num_devices; ++d) {
        DeviceWork& dw = devices[static_cast<size_t>(d)];
        (void)cudaSetDevice(d);
        cudaFree(dw.scratch);
        cudaFree(dw.members);
        cudaFree(dw.card);
        cudaFree(dw.seeds);
        cudaFree(dw.clustered);
        cudaFree(dw.dist);
        cudaFree(dw.points);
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
    
    // Initialize the CUDA contexts before timing the clustering work.
    int init_devices = 1;
    if (cudaGetDeviceCount(&init_devices) != cudaSuccess || init_devices < 1) {
        init_devices = 1;
        (void)cudaGetLastError();
    }
    for (int d = 0; d < init_devices; ++d) {
        checkCuda(cudaSetDevice(d), "cudaSetDevice");
        checkCuda(cudaFree(0), "cudaFree(0)");
    }
    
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
