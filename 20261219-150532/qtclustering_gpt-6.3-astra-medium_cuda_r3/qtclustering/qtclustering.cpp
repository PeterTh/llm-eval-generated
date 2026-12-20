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
        
        // For N <= 30 the original draw truncates to zero almost surely.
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
__host__ __device__ inline double distance(const Point& p1, const Point& p2) {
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
    T* data;
    explicit DeviceBuffer(size_t count) {
        checkCuda(cudaMalloc(&data, count * sizeof(T)));
    }
    ~DeviceBuffer() { cudaFree(data); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

constexpr unsigned fullWarp = 0xffffffffu;
constexpr int threads = 128;
constexpr int localCapacity = 256;

// Every possible member must be within threshold of the seed. Count first,
// then fill compact rows in point order, reserving a slot for the seed itself.
__global__ void neighborhoods(const Point* points, int n, double threshold,
                              size_t* offsets, int* neighbors, int seeds) {
    int seed = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (seed >= seeds) return;
    int lane = threadIdx.x % 32;
    int count = 0;
    Point center = points[seed];
    for (int base = 0; base < n; base += 32) {
        int i = base + lane;
        bool inside = i < n && (i == seed || distance(center, points[i]) < threshold);
        unsigned mask = __ballot_sync(fullWarp, inside);
        if (neighbors && inside) {
            int rank = __popc(mask & ((1u << lane) - 1));
            neighbors[offsets[seed] + count + rank] = i;
        }
        count += __popc(mask);
    }
    if (!neighbors && lane == 0) offsets[seed] = count;
}

struct Candidates {
    const size_t* offsets;
    const int* neighbors;
    const size_t* scratchOffsets;
    double* scratch;
    int* members;
    int* sizes;
    bool* taken;
};

// A warp owns a seed. Each lane maintains the maximum distance to all
// members so far for its subset of neighbors, updating only for the new member.
__global__ void grow(const Point* points, int n, double threshold, Candidates c) {
    int seed = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (seed >= n || c.taken[seed]) return;
    int lane = threadIdx.x % 32;
    size_t start = c.offsets[seed];
    int degree = c.offsets[seed + 1] - start;
    int* members = c.members + start;
    int oldSize = c.sizes[seed];
    if (oldSize) {
        // Removing points outside the old greedy sequence cannot change
        // any of its choices or make a previously rejected point eligible.
        bool invalid = false;
        for (int i = lane + 1; i < oldSize; i += 32)
            invalid |= c.taken[members[i]];
        if (!__any_sync(fullWarp, invalid)) return;
    }

    __shared__ double localMax[threads / 32][localCapacity];
    double* maxima = degree <= localCapacity ? localMax[threadIdx.x / 32]
                                             : c.scratch + c.scratchOffsets[seed];
    const int* neighbors = c.neighbors + start;
    int last = seed;
    int size = 1;
    if (lane == 0) members[0] = seed;
    while (size < degree) {
        Point added = points[last];
        double best = threshold;
        int next = INT_MAX;
        for (int j = lane; j < degree; j += 32) {
            int id = neighbors[j];
            double d = size == 1 ? (c.taken[id] ? threshold : 0.0) : maxima[j];
            if (id == last) d = threshold;
            if (d < threshold) d = fmax(d, distance(added, points[id]));
            maxima[j] = d;
            if (d < best) {
                best = d;
                next = id;
            }
        }
        // Match the sequential scan's preference for the lowest point index.
        for (int delta = 16; delta; delta /= 2) {
            double other = __shfl_xor_sync(fullWarp, best, delta);
            int id = __shfl_xor_sync(fullWarp, next, delta);
            if (other < best || (other == best && id < next)) {
                best = other;
                next = id;
            }
        }
        if (next == INT_MAX) break;
        if (lane == 0) members[size] = next;
        last = next;
        ++size;
    }
    if (lane == 0) c.sizes[seed] = size;
}

using Score = unsigned long long;

__device__ Score warpMax(Score score) {
    for (int delta = 16; delta; delta /= 2)
        score = max(score, __shfl_xor_sync(fullWarp, score, delta));
    return score;
}

// Commit one winner between growth rounds. The upper bits rank by size,
// and the lower bits break ties in favor of the smallest seed.
__global__ void selectWinner(Candidates c, int n, int2* output, int* written) {
    int pos = *written;
    if (pos == n) return;
    int tid = threadIdx.x;
    Score score = 0;
    for (int i = tid; i < n; i += blockDim.x) {
        if (!c.taken[i])
            score = max(score, (Score(c.sizes[i]) << 32) | unsigned(n - i));
    }
    __shared__ Score winners[32];
    score = warpMax(score);
    if (tid % 32 == 0) winners[tid / 32] = score;
    __syncthreads();
    score = warpMax(tid % 32 < blockDim.x / 32 ? winners[tid % 32] : 0);
    int size = score >> 32;
    int seed = n - int(unsigned(score));
    if (size == 1) {
        // All remaining points are isolated. Emit them in seed order.
        if (tid == 0) {
            for (int i = 0; i < n; ++i)
                if (!c.taken[i]) output[pos++] = make_int2(i, 1);
            *written = n;
        }
        return;
    }
    const int* members = c.members + c.offsets[seed];
    for (int j = tid; j < size; j += blockDim.x) {
        int id = members[j];
        c.taken[id] = true;
        output[pos + j] = make_int2(id, size);
    }
    if (tid == 0) *written = pos + size;
}

std::vector<Cluster> qtClustering(const std::vector<Point>& points, double threshold) {
    const int n = static_cast<int>(points.size());
    constexpr int warps = threads / 32;
    const int blocks = (n + warps - 1) / warps;
    DeviceBuffer<Point> coords(n);
    DeviceBuffer<size_t> offsets(n + 1);
    checkCuda(cudaMemcpy(coords.data, points.data(), n * sizeof(Point), cudaMemcpyHostToDevice));
    neighborhoods<<<blocks, threads>>>(coords.data, n, threshold, offsets.data, nullptr, n);
    std::vector<size_t> rows(n + 1);
    checkCuda(cudaMemcpy(rows.data() + 1, offsets.data, n * sizeof(size_t), cudaMemcpyDeviceToHost));
    // If every pair qualifies, seed zero must win. Grow just that row
    // to retain the exact greedy member order even for a complete graph.
    const bool complete = std::all_of(rows.begin() + 1, rows.end(),
                                      [n](size_t degree) { return degree == size_t(n); });
    const int seeds = complete ? 1 : n;
    const int seedBlocks = (seeds + warps - 1) / warps;
    std::vector<size_t> workspace(seeds);
    size_t scratchSize = 0;
    for (int i = 0; i < seeds; ++i) {
        workspace[i] = scratchSize;
        if (rows[i + 1] > localCapacity) scratchSize += rows[i + 1];
        rows[i + 1] += rows[i];
    }
    checkCuda(cudaMemcpy(offsets.data, rows.data(), (seeds + 1) * sizeof(size_t), cudaMemcpyHostToDevice));

    DeviceBuffer<int> neighbors(rows[seeds]), members(rows[seeds]), sizes(n), written(1);
    DeviceBuffer<size_t> scratchOffsets(seeds);
    checkCuda(cudaMemcpy(scratchOffsets.data, workspace.data(), seeds * sizeof(size_t),
                         cudaMemcpyHostToDevice));
    DeviceBuffer<double> scratch(std::max(size_t(1), scratchSize));
    DeviceBuffer<bool> taken(n);
    DeviceBuffer<int2> output(n);
    Candidates candidates{offsets.data, neighbors.data, scratchOffsets.data, scratch.data,
                          members.data, sizes.data, taken.data};
    neighborhoods<<<seedBlocks, threads>>>(coords.data, n, threshold, offsets.data,
                                           neighbors.data, seeds);
    checkCuda(cudaMemset(taken.data, 0, n * sizeof(bool)));
    checkCuda(cudaMemset(sizes.data, 0, n * sizeof(int)));
    checkCuda(cudaMemset(written.data, 0, sizeof(int)));

    // Stream ordering provides the grid-wide barrier between phases.
    // Poll in batches to avoid a host synchronization for every cluster.
    int count = 0;
    while (count < n) {
        for (int round = 0; round < (complete ? 1 : 16); ++round) {
            grow<<<seedBlocks, threads>>>(coords.data, seeds, threshold, candidates);
            selectWinner<<<1, 256>>>(candidates, n, output.data, written.data);
        }
        checkCuda(cudaGetLastError());
        checkCuda(cudaMemcpy(&count, written.data, sizeof(int), cudaMemcpyDeviceToHost));
    }
    std::vector<int2> ordered(n);
    checkCuda(cudaMemcpy(ordered.data(), output.data, n * sizeof(int2), cudaMemcpyDeviceToHost));
    std::vector<Cluster> clusters;
    for (int pos = 0; pos < n;) {
        int size = ordered[pos].y;
        clusters.push_back({std::vector<int>(size), ordered[pos].x});
        for (int& member : clusters.back().members) member = ordered[pos++].x;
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
