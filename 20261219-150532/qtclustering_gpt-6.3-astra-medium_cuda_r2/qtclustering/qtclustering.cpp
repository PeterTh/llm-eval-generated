// QT Clustering Benchmark - CUDA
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
#include <cuda_runtime.h>
#include <climits>
#include <math_constants.h>
#include <type_traits>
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
        // For tiny inputs the original multiplier cannot reliably produce a point.
        int group_cnt = static_cast<int>(frand() * (N <= 30 ? 2.0 : N / 30.0));
        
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
__host__ __device__ inline double distance(const Point& p1, const Point& p2) {
    double dx = p1.x - p2.x;
    double dy = p1.y - p2.y;
    return std::sqrt(std::fma(dx, dx, dy * dy));
}

static void checkCuda(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

template<class T>
struct DeviceArray {
    T* data;
    explicit DeviceArray(size_t n) : data(nullptr) {
        if (n) checkCuda(cudaMalloc(&data, n * sizeof(T)));
    }
    ~DeviceArray() { cudaFree(data); }
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
};

// One warp per seed. The first pass sizes the rows, the second writes them.
// Include the seed itself so each row also bounds the candidate's storage.
template<bool fill>
__global__ void neighborhoods(const Point* points, int n, int seeds, double threshold,
                              size_t* offsets, int* neighbors) {
    int seed = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (seed >= seeds) return;
    int lane = threadIdx.x % 32;
    Point center = points[seed];
    size_t pos = fill ? offsets[seed] : 0;
    for (int base = 0; base < n; base += 32) {
        int i = base + lane;
        bool inside = i < n && (i == seed || distance(center, points[i]) < threshold);
        unsigned mask = __ballot_sync(0xffffffff, inside);
        if (fill && inside)
            neighbors[pos + __popc(mask & ((1u << lane) - 1))] = i;
        pos += __popc(mask);
    }
    if (!fill && lane == 0) offsets[seed] = pos;
}

struct Choice {
    double radius;
    int index;
    __device__ void consider(double r, int i) {
        if (r < radius || (r == radius && i < index)) {
            radius = r;
            index = i;
        }
    }
};

__device__ Choice warpMin(Choice best) {
    for (int delta = 16; delta; delta /= 2) {
        double r = __shfl_down_sync(0xffffffff, best.radius, delta);
        int i = __shfl_down_sync(0xffffffff, best.index, delta);
        best.consider(r, i);
    }
    return best;
}

template<int threads>
__device__ int closest(Choice best) {
    best = warpMin(best);
    if constexpr (threads == 32) {
        return __shfl_sync(0xffffffff, best.index, 0);
    } else {
        __shared__ Choice partial[threads / 32];
        __shared__ int selected;
        if (threadIdx.x % 32 == 0) partial[threadIdx.x / 32] = best;
        __syncthreads();
        if (threadIdx.x < 32) {
            best = threadIdx.x < threads / 32 ? partial[threadIdx.x] : Choice{CUDART_INF, INT_MAX};
            best = warpMin(best);
            if (threadIdx.x == 0) selected = best.index;
        }
        __syncthreads();
        return selected;
    }
}

using Winner = unsigned long long;

// Each block owns a seed. A cached greedy sequence remains optimal until
// one of its members disappears, since removing other choices cannot change
// the minimum at any step of that sequence.
template<int threads>
__global__ void candidates(const Point* points, double threshold, const size_t* offsets,
                           const int* neighbors, const int* removed, int* sizes,
                           int* members, double* scratch, Winner* winner) {
    int seed = blockIdx.x;
    if (removed[seed]) return;
    size_t start = offsets[seed];
    int degree = offsets[seed + 1] - start;
    int count = sizes[seed];
    int* row = members + start;
    bool stale = count == 0;
    for (int j = threadIdx.x; j < count; j += threads)
        stale |= removed[row[j]] != 0;
    if constexpr (threads == 32) {
        stale = __any_sync(0xffffffff, stale);
        __syncwarp();  // Finish reading the old row before overwriting it.
    } else {
        stale = __syncthreads_or(stale);
    }

    if (stale) {
        extern __shared__ double localMax[];
        double* maxima = scratch ? scratch + start : localMax;
        int last = seed;
        count = 0;
        do {
            if (threadIdx.x == 0) row[count] = last;
            Point point = points[last];
            Choice best{threshold, INT_MAX};
            for (int j = threadIdx.x; j < degree; j += threads) {
                int i = neighbors[start + j];
                double r = count ? maxima[j] : 0.0;
                if (i == last || (!count && removed[i])) r = threshold;
                if (r < threshold) {
                    r = fmax(r, distance(point, points[i]));
                    if (r < threshold) best.consider(r, i);
                }
                maxima[j] = r;
            }
            ++count;
            last = closest<threads>(best);
        } while (last != INT_MAX);
        if (threadIdx.x == 0) sizes[seed] = count;
    }

    // Largest cardinality, then lowest original seed index.
    if (threadIdx.x == 0)
        atomicMax(winner, (Winner(count) << 32) | unsigned(INT_MAX - seed));
}

__global__ void commit(const int* members, int count, int* removed, int* output,
                       Winner* winner) {
    if (threadIdx.x == 0) *winner = 0;
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        int point = members[i];
        removed[point] = 1;
        output[i] = point;
    }
}

std::vector<Cluster> qtClustering(const std::vector<Point>& points, double threshold) {
    int n = points.size();
    DeviceArray<Point> coords(n);
    DeviceArray<size_t> offsets(n + 1);
    checkCuda(cudaMemcpy(coords.data, points.data(), n * sizeof(Point), cudaMemcpyHostToDevice));
    neighborhoods<false><<<(n + 7) / 8, 256>>>(coords.data, n, n, threshold, offsets.data, nullptr);
    std::vector<size_t> rows(n + 1);
    checkCuda(cudaMemcpy(rows.data(), offsets.data, n * sizeof(size_t), cudaMemcpyDeviceToHost));
    size_t entries = 0, largest = 0;
    for (int i = 0; i < n; ++i) {
        size_t degree = rows[i];
        largest = std::max(largest, degree);
        rows[i] = entries;
        entries += degree;
    }
    rows[n] = entries;
    checkCuda(cudaMemcpy(offsets.data, rows.data(), (n + 1) * sizeof(size_t), cudaMemcpyHostToDevice));
    // If every pair is compatible, seed zero must win. Grow just its row
    // to retain the exact greedy member order even for a complete graph.
    int seeds = entries == size_t(n) * n ? 1 : n;
    entries = rows[seeds];
    DeviceArray<int> neighbors(entries), members(entries), sizes(seeds), removed(n), output(n);
    DeviceArray<Winner> winner(1);
    neighborhoods<true><<<(seeds + 7) / 8, 256>>>(coords.data, n, seeds, threshold,
                                                    offsets.data, neighbors.data);
    checkCuda(cudaMemset(sizes.data, 0, seeds * sizeof(int)));
    checkCuda(cudaMemset(removed.data, 0, n * sizeof(int)));
    checkCuda(cudaMemset(winner.data, 0, sizeof(Winner)));

    // Very large neighborhoods exceed a block's shared memory capacity.
    size_t shared = largest <= 4096 ? largest * sizeof(double) : 0;
    DeviceArray<double> scratch(shared ? 0 : entries);
    std::vector<Cluster> clusters;
    int used = 0;
    while (used < n) {
        auto launch = [&](auto blockSize) {
            candidates<decltype(blockSize)::value><<<seeds, int(blockSize), shared>>>(
                coords.data, threshold, offsets.data, neighbors.data, removed.data,
                sizes.data, members.data, scratch.data, winner.data);
        };
        if (largest <= 256) launch(std::integral_constant<int, 32>{});
        else launch(std::integral_constant<int, 128>{});
        checkCuda(cudaGetLastError());
        Winner result;
        checkCuda(cudaMemcpy(&result, winner.data, sizeof(result), cudaMemcpyDeviceToHost));
        int count = result >> 32;
        int seed = INT_MAX - static_cast<int>(unsigned(result));
        // Once the maximum is one, all remaining seeds are singletons.
        if (count == 1) break;
        commit<<<1, 256>>>(members.data + rows[seed], count, removed.data, output.data + used, winner.data);
        checkCuda(cudaGetLastError());
        clusters.push_back({std::vector<int>(count), seed});
        used += count;
    }
    std::vector<int> order(n);
    checkCuda(cudaMemcpy(order.data(), output.data, used * sizeof(int), cudaMemcpyDeviceToHost));
    auto next = order.begin();
    for (auto& cluster : clusters) {
        std::copy_n(next, cluster.members.size(), cluster.members.begin());
        next += cluster.members.size();
    }
    if (used < n) {
        checkCuda(cudaMemcpy(order.data(), removed.data, n * sizeof(int), cudaMemcpyDeviceToHost));
        for (int i = 0; i < n; ++i)
            if (!order[i]) clusters.push_back({{i}, i});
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
