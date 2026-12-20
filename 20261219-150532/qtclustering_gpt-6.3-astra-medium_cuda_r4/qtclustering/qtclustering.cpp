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
        
        // For small inputs the expression above always rounds down to zero.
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

namespace {
void checkCuda(cudaError_t status) {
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
constexpr int warps = 4;
constexpr int localCapacity = 256;

__device__ double pointDistance(Point a, Point b) {
    const double x = a.x - b.x, y = a.y - b.y;
    return sqrt(fma(x, x, y * y));
}

// Each warp counts or emits one row of the threshold graph. The row also
// reserves a slot for its seed, so it bounds the size of any candidate.
template<bool emit>
__global__ void neighborhoods(const Point* points, int n, double threshold,
                             int* counts, const size_t* offsets, int* neighbors) {
    const int seed = blockIdx.x * warps + threadIdx.x / 32;
    if (seed >= n) return;
    const int lane = threadIdx.x % 32;
    const Point center = points[seed];
    int count = 1;
    for (int base = 0; base < n; base += 32) {
        const int i = base + lane;
        const bool keep = i < n && i != seed &&
                          pointDistance(center, points[i]) < threshold;
        const unsigned mask = __ballot_sync(fullWarp, keep);
        if (emit && keep)
            neighbors[offsets[seed] + count + __popc(mask & ((1u << lane) - 1))] = i;
        count += __popc(mask);
    }
    if (!emit && lane == 0) counts[seed] = count;
}

struct Candidates {
    const size_t* offsets;
    int* neighbors;
    int* members;
    int* sizes;
    bool* removed;
    int* written;
    int* output;
};

__global__ void grow(const Point* points, int n, double threshold, Candidates c,
                     double* overflow) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int seed = blockIdx.x * warps + warp;
    if (seed >= n || *c.written == n || c.removed[seed]) return;

    const size_t start = c.offsets[seed];
    int* members = c.members + start;
    const int oldSize = c.sizes[seed];
    // Deleting points outside the previous greedy sequence cannot alter
    // any of its choices. Only invalidated candidates need rebuilding.
    if (oldSize) {
        bool stale = false;
        for (int j = lane + 1; j < oldSize; j += 32)
            stale |= c.removed[members[j]];
        if (!__any_sync(fullWarp, stale)) return;
    }

    __shared__ double local[warps][localCapacity];
    const int degree = int(c.offsets[seed + 1] - start) - 1;
    double* maxima = degree <= localCapacity ? local[warp] : overflow + start;
    int* neighbors = c.neighbors + start + 1;
    int end = degree;
    int size = 1, last = seed;
    if (lane == 0) members[0] = seed;
    while (size <= degree) {
        const Point added = points[last];
        double best = threshold;
        int choice = INT_MAX;
        // A lane owns every 32nd entry. Compact surviving points within
        // that lane as the cluster grows. The discarded IDs stay in the
        // tail of the row so the next rebuild still sees all neighbors.
        int next = lane;
        for (int j = lane; j < end; j += 32) {
            const int id = neighbors[j];
            if (id == last || (size == 1 && c.removed[id])) continue;
            const double previous = size == 1 ? 0.0 : maxima[j];
            const double d = fmax(previous, pointDistance(added, points[id]));
            if (d >= threshold) continue;
            if (next != j) {
                neighbors[j] = neighbors[next];
                neighbors[next] = id;
            }
            maxima[next] = d;
            next += 32;
            if (d < best || (d == best && id < choice)) {
                best = d;
                choice = id;
            }
        }
        end = next;
        // Nonnegative doubles sort lexicographically by unsigned words.
        // Reduce both words before breaking exact ties by point index.
#if __CUDA_ARCH__ >= 800
        const unsigned hi = __double2hiint(best), lo = __double2loint(best);
        const unsigned minHi = __reduce_min_sync(fullWarp, hi);
        const unsigned minLo = __reduce_min_sync(fullWarp, hi == minHi ? lo : UINT_MAX);
        last = __reduce_min_sync(fullWarp, hi == minHi && lo == minLo ? choice : INT_MAX);
#else
        for (int delta = 16; delta; delta /= 2) {
            const double other = __shfl_down_sync(fullWarp, best, delta);
            const int id = __shfl_down_sync(fullWarp, choice, delta);
            if (other < best || (other == best && id < choice)) {
                best = other;
                choice = id;
            }
        }
        last = __shfl_sync(fullWarp, choice, 0);
#endif
        if (last == INT_MAX) break;
        if (lane == 0) members[size] = last;
        ++size;
    }
    if (lane == 0) c.sizes[seed] = size;
}

using Rank = unsigned long long;
__device__ Rank warpMax(Rank value) {
    for (int d = 16; d; d /= 2)
        value = max(value, __shfl_down_sync(fullWarp, value, d));
    return value;
}

// Commit one winner between parallel growth rounds. The upper bits rank
// by cardinality and the lower bits prefer the smallest seed on ties.
__global__ void commit(Candidates c, int n) {
    __shared__ Rank ranks[8];
    const int tid = threadIdx.x;
    const int pos = *c.written;
    if (pos == n) return;
    Rank best = 0;
    for (int i = tid; i < n; i += blockDim.x)
        if (!c.removed[i])
            best = max(best, (Rank(c.sizes[i]) << 32) | unsigned(INT_MAX - i));
    best = warpMax(best);
    if (tid % 32 == 0) ranks[tid / 32] = best;
    __syncthreads();
    if (tid < 32) {
        best = warpMax(tid < 8 ? ranks[tid] : 0);
        if (tid == 0) ranks[0] = best;
    }
    __syncthreads();
    const int size = ranks[0] >> 32;
    const int seed = INT_MAX - unsigned(ranks[0]);
    if (size == 1) {
        // All remaining points are isolated. Emit them in seed order.
        if (tid == 0) {
            int k = pos;
            for (int i = 0; i < n; ++i)
                if (!c.removed[i]) c.output[k++] = ~i;
            *c.written = n;
        }
        return;
    }
    const int* members = c.members + c.offsets[seed];
    for (int j = tid; j < size; j += blockDim.x) {
        const int id = members[j];
        c.removed[id] = true;
        c.output[pos + j] = j == 0 ? ~id : id;
    }
    if (tid == 0) *c.written = pos + size;
}
} // namespace

std::vector<Cluster> qtClustering(const std::vector<Point>& points, double threshold) {
    const int n = static_cast<int>(points.size());
    const int blocks = (n + warps - 1) / warps;
    DeviceBuffer<Point> coords(n);
    DeviceBuffer<int> sizes(n), output(n), written(1);
    DeviceBuffer<bool> removed(n);
    DeviceBuffer<size_t> offsets(n + 1);
    checkCuda(cudaMemcpy(coords.data, points.data(), n * sizeof(Point), cudaMemcpyHostToDevice));
    neighborhoods<false><<<blocks, warps * 32>>>(coords.data, n, threshold, sizes.data,
                                                nullptr, nullptr);
    std::vector<int> result(n);
    checkCuda(cudaMemcpy(result.data(), sizes.data, n * sizeof(int), cudaMemcpyDeviceToHost));
    std::vector<size_t> rows(n + 1);
    bool large = false;
    for (int i = 0; i < n; ++i) {
        rows[i + 1] = rows[i] + result[i];
        large |= result[i] > localCapacity + 1;
    }
    DeviceBuffer<int> neighbors(rows.back()), members(rows.back());
    DeviceBuffer<double> overflow(large ? rows.back() : 1);
    checkCuda(cudaMemcpy(offsets.data, rows.data(), rows.size() * sizeof(size_t),
                         cudaMemcpyHostToDevice));
    neighborhoods<true><<<blocks, warps * 32>>>(coords.data, n, threshold, nullptr,
                                               offsets.data, neighbors.data);
    checkCuda(cudaMemset(sizes.data, 0, n * sizeof(int)));
    checkCuda(cudaMemset(removed.data, 0, n * sizeof(bool)));
    checkCuda(cudaMemset(written.data, 0, sizeof(int)));
    Candidates c{offsets.data, neighbors.data, members.data, sizes.data,
                 removed.data, written.data, output.data};
    int done = 0;
    while (done < n) {
        // Keep the ordered rounds on the device and amortize host synchronization.
        for (int round = 0; round < 16; ++round) {
            grow<<<blocks, warps * 32>>>(coords.data, n, threshold, c, overflow.data);
            commit<<<1, 256>>>(c, n);
        }
        checkCuda(cudaGetLastError());
        checkCuda(cudaMemcpy(&done, written.data, sizeof(int), cudaMemcpyDeviceToHost));
    }
    checkCuda(cudaMemcpy(result.data(), output.data, n * sizeof(int), cudaMemcpyDeviceToHost));
    std::vector<Cluster> clusters;
    for (int id : result) {
        // Negative entries delimit clusters and encode their first member.
        if (id < 0) clusters.push_back({{}, ~id});
        clusters.back().members.push_back(id < 0 ? ~id : id);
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
