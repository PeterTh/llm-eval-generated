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
#include <vector>

#include "../common/results_output.hpp"

static const double MAX_WIDTH = 20.0;
static const double MAX_HEIGHT = 20.0;

// Structure to represent a point in 2D space
struct alignas(16) Point {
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
        
        // For N <= 30 the original generator can keep producing empty groups.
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

static void checkCuda(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

template<class T>
struct DeviceBuffer {
    T* data = nullptr;
    explicit DeviceBuffer(size_t count) {
        if (count) checkCuda(cudaMalloc(&data, count * sizeof(T)));
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { cudaFree(data); }
};

constexpr unsigned fullWarp = 0xffffffffu;
constexpr int warpsPerBlock = 4;
constexpr int sharedCapacity = 256;

__device__ double pointDistance(Point a, Point b) {
    const double dx = a.x - b.x, dy = a.y - b.y;
    return sqrt(fma(dx, dx, __dmul_rn(dy, dy)));
}

// Only points within the threshold of the seed can ever join its cluster.
// Count first, then fill compact rows in ascending point order.
template<bool fill>
__global__ void neighborhoods(const Point* points, int n, double threshold,
                              int* counts, const size_t* offsets, int* neighbors) {
    const int seed = blockIdx.x * warpsPerBlock + threadIdx.x / 32;
    if (seed >= n) return;
    const int lane = threadIdx.x % 32;
    const Point center = points[seed];
    int count = 0;
    for (int base = 0; base < n; base += 32) {
        const int i = base + lane;
        const bool include = i < n && i != seed && pointDistance(center, points[i]) < threshold;
        const unsigned mask = __ballot_sync(fullWarp, include);
        if (fill && include) {
            const int pos = count + __popc(mask & ((1u << lane) - 1));
            neighbors[offsets[seed] + pos] = i;
        }
        count += __popc(mask);
    }
    if (!fill && lane == 0) counts[seed] = count;
}

struct State {
    const Point* points;
    const size_t* offsets;
    int* neighbors;
    int* degrees;
    double* scratch;
    int* members;  // Each row omits its implicit first member, the seed.
    int* sizes;
    int* removed;
    int* order;
    int* lengths;
    int* written;
    int n;
    double threshold;
};

__device__ void consider(double d, int id, double& best, int& index) {
    if (d < best || (d == best && id < index)) {
        best = d;
        index = id;
    }
}

// One warp owns a seed. Deleting points outside a cached candidate cannot
// change any of its greedy choices, so only intersecting rows need rebuilding.
__global__ void growCandidates(State s) {
    __shared__ double localMax[warpsPerBlock][sharedCapacity];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int seed = blockIdx.x * warpsPerBlock + warp;
    if (seed >= s.n || *s.written == s.n || s.removed[seed]) return;
    const size_t start = s.offsets[seed];
    int count = s.degrees[seed];
    const int oldSize = s.sizes[seed];
    if (oldSize) {
        bool dirty = false;
        for (int j = lane; j < oldSize - 1; j += 32)
            dirty |= s.removed[s.members[start + j]] != 0;
        if (!__any_sync(fullWarp, dirty)) return;

        // Removed points never return. Compact the row in place before
        // repeated scans, keeping all reads ahead of the writes.
        int kept = 0;
        for (int base = 0; base < count; base += 32) {
            const int j = base + lane;
            const int id = j < count ? s.neighbors[start + j] : -1;
            const bool active = id >= 0 && !s.removed[id];
            const unsigned mask = __ballot_sync(fullWarp, active);
            __syncwarp();
            if (active) {
                const int pos = kept + __popc(mask & ((1u << lane) - 1));
                s.neighbors[start + pos] = id;
            }
            kept += __popc(mask);
        }
        __syncwarp();
        count = kept;
        if (!lane) s.degrees[seed] = kept;
    }

    double* maxima = count <= sharedCapacity ? localMax[warp] : s.scratch + start;
    int last = seed;
    int size = 1;
    while (size <= count) {
        const Point newest = s.points[last];
        double best = s.threshold;
        int index = -1;
        // A lane always owns the same entries. Extend each maximum by
        // just the newest member, permanently discarding ineligible points.
        for (int j = lane; j < count; j += 32) {
            const int id = s.neighbors[start + j];
            double d = size == 1 ? 0.0 : maxima[j];
            if (id == last || d >= s.threshold) {
                maxima[j] = s.threshold;
                continue;
            }
            d = fmax(d, pointDistance(newest, s.points[id]));
            maxima[j] = d;
            consider(d, id, best, index);
        }
        for (int step = 16; step; step /= 2) {
            const double d = __shfl_down_sync(fullWarp, best, step);
            const int id = __shfl_down_sync(fullWarp, index, step);
            consider(d, id, best, index);
        }
        last = __shfl_sync(fullWarp, index, 0);
        if (last < 0) break;
        if (lane == 0) s.members[start + size - 1] = last;
        ++size;
    }
    if (lane == 0) s.sizes[seed] = size;
}

using Score = unsigned long long;
__device__ Score warpMax(Score score) {
    for (int step = 16; step; step /= 2)
        score = max(score, __shfl_down_sync(fullWarp, score, step));
    return score;
}

constexpr int selectionThreads = 256;

// Commit one winner before launching the next round. The low bits make
// the smallest seed win ties, independent of the order of the reduction.
__global__ void selectCluster(State s) {
    __shared__ Score scores[selectionThreads / 32];
    __shared__ int position;
    const int tid = threadIdx.x, lane = tid % 32;
    if (tid == 0) position = *s.written;
    __syncthreads();
    if (position == s.n) return;

    Score score = 0;
    for (int i = tid; i < s.n; i += selectionThreads) {
        if (!s.removed[i])
            score = max(score, (Score(s.sizes[i]) << 32) | ~unsigned(i));
    }
    score = warpMax(score);
    if (!lane) scores[tid / 32] = score;
    __syncthreads();
    if (tid < 32) {
        score = warpMax(lane < selectionThreads / 32 ? scores[lane] : 0);
        if (!lane) scores[0] = score;
    }
    __syncthreads();
    const int size = scores[0] >> 32;
    const int seed = ~unsigned(scores[0]);
    if (size == 1) {
        // No remaining pair is eligible. Emit all singletons in seed order.
        if (tid >= 32) return;
        int out = position;
        for (int base = seed; base < s.n; base += 32) {
            const int i = base + lane;
            const bool active = i < s.n && !s.removed[i];
            const unsigned mask = __ballot_sync(fullWarp, active);
            if (active) {
                const int pos = out + __popc(mask & ((1u << lane) - 1));
                s.order[pos] = i;
                s.lengths[pos] = 1;
            }
            out += __popc(mask);
        }
        if (!tid) *s.written = out;
        return;
    }
    for (int j = tid; j < size; j += selectionThreads) {
        const int id = j ? s.members[s.offsets[seed] + j - 1] : seed;
        s.order[position + j] = id;
        s.removed[id] = 1;
    }
    if (!tid) {
        s.lengths[position] = size;
        *s.written = position + size;
    }
}

std::vector<Cluster> qtClustering(const std::vector<Point>& points, double threshold) {
    const int n = static_cast<int>(points.size());
    const int blocks = (n + warpsPerBlock - 1) / warpsPerBlock;
    DeviceBuffer<Point> coords(n);
    DeviceBuffer<int> degrees(n), sizes(n), removed(n), order(n), lengths(n), written(1);
    DeviceBuffer<size_t> offsets(n + 1);
    checkCuda(cudaMemcpy(coords.data, points.data(), n * sizeof(Point), cudaMemcpyHostToDevice));
    neighborhoods<false><<<blocks, warpsPerBlock * 32>>>(
        coords.data, n, threshold, degrees.data, nullptr, nullptr);
    checkCuda(cudaGetLastError());
    std::vector<int> counts(n);
    checkCuda(cudaMemcpy(counts.data(), degrees.data, n * sizeof(int), cudaMemcpyDeviceToHost));
    std::vector<size_t> rows(n + 1);
    for (int i = 0; i < n; ++i) rows[i + 1] = rows[i] + counts[i];
    checkCuda(cudaMemcpy(offsets.data, rows.data(), (n + 1) * sizeof(size_t), cudaMemcpyHostToDevice));
    DeviceBuffer<int> neighbors(rows.back()), members(rows.back());
    DeviceBuffer<double> scratch(*std::max_element(counts.begin(), counts.end()) > sharedCapacity
                                 ? rows.back() : 0);
    neighborhoods<true><<<blocks, warpsPerBlock * 32>>>(
        coords.data, n, threshold, nullptr, offsets.data, neighbors.data);
    checkCuda(cudaGetLastError());
    checkCuda(cudaMemset(sizes.data, 0, n * sizeof(int)));
    checkCuda(cudaMemset(removed.data, 0, n * sizeof(int)));
    checkCuda(cudaMemset(written.data, 0, sizeof(int)));
    State state{coords.data, offsets.data, neighbors.data, degrees.data, scratch.data, members.data,
                sizes.data, removed.data, order.data, lengths.data, written.data, n, threshold};

    // Stream ordering supplies the global barriers. Poll only between batches.
    int done = 0;
    while (done < n) {
        for (int round = 0; round < 16; ++round) {
            growCandidates<<<blocks, warpsPerBlock * 32>>>(state);
            selectCluster<<<1, selectionThreads>>>(state);
        }
        checkCuda(cudaGetLastError());
        checkCuda(cudaMemcpy(&done, written.data, sizeof(int), cudaMemcpyDeviceToHost));
    }
    std::vector<int> ids(n);
    checkCuda(cudaMemcpy(ids.data(), order.data, n * sizeof(int), cudaMemcpyDeviceToHost));
    checkCuda(cudaMemcpy(counts.data(), lengths.data, n * sizeof(int), cudaMemcpyDeviceToHost));
    std::vector<Cluster> clusters;
    for (int pos = 0; pos < n; pos += counts[pos]) {
        clusters.push_back({{ids.begin() + pos, ids.begin() + pos + counts[pos]}, ids[pos]});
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
    
    // Initialize the CUDA context once, outside the clustering timer.
    checkCuda(cudaSetDevice(0));
    checkCuda(cudaFree(nullptr));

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
    const double time_sec = std::chrono::duration<double>(cluster_end - cluster_start).count();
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
