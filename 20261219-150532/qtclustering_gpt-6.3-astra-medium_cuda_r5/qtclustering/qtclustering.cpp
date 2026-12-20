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
#include <math_constants.h>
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
        // Avoid an endless series of empty groups for tiny inputs.
        int group_cnt = static_cast<int>(frand() * (N / 30.0));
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

template<typename T>
struct DeviceBuffer {
    T* data = nullptr;
    explicit DeviceBuffer(size_t count) {
        if (count) checkCuda(cudaMalloc(&data, count * sizeof(T)));
    }
    ~DeviceBuffer() { cudaFree(data); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

constexpr unsigned mask = 0xffffffffu;
constexpr int blockSize = 128;
constexpr int warpsPerBlock = blockSize / 32;

// Count, then compact the threshold graph into contiguous rows. Each row
// reserves its seed's slot as well, so it can also hold the full candidate.
template<bool fill>
__global__ void neighborhoods(const Point* points, int n, double threshold,
                               int* counts, const size_t* offsets, int* neighbors, int rows) {
    int seed = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (seed >= rows) return;
    int lane = threadIdx.x % 32;
    Point center = points[seed];
    int count = 1;
    for (int base = 0; base < n; base += 32) {
        int i = base + lane;
        bool inside = i < n && i != seed && distance(center, points[i]) < threshold;
        unsigned bits = __ballot_sync(mask, inside);
        if (fill && inside) {
            int rank = __popc(bits & ((1u << lane) - 1));
            neighbors[offsets[seed] + count + rank] = i;
        }
        count += __popc(bits);
    }
    if (!fill && lane == 0) counts[seed] = count;
}

struct Choice {
    double diameter;
    int index;

    __device__ void consider(double d, int i) {
        if (d < diameter || (d == diameter && i < index)) {
            diameter = d;
            index = i;
        }
    }
};

__device__ Choice warpMin(Choice best) {
    #pragma unroll
    for (int delta = 16; delta; delta /= 2) {
        double d = __shfl_xor_sync(mask, best.diameter, delta);
        int i = __shfl_xor_sync(mask, best.index, delta);
        best.consider(d, i);
    }
    return best;
}

struct Candidates {
    const Point* points;
    const size_t* offsets;
    const int* neighbors;
    int* members;
    int* sizes;
    int* taken;
    double threshold;
};

// A candidate remains exactly the same until one of its members is removed.
// Removing any other point cannot change a previous greedy choice.
__device__ bool needsUpdate(Candidates c, int seed, int lane) {
    int size = c.sizes[seed];
    if (!size) return true;
    const int* row = c.members + c.offsets[seed];
    for (int base = 0; base < size; base += 32) {
        int i = base + lane;
        if (__any_sync(mask, i < size && c.taken[row[i]])) return true;
    }
    return false;
}

// Keep the running maximum distance for each neighbor in registers. Only
// distances to the newest member need to be evaluated on each iteration.
template<int slots>
__device__ void growWarp(Candidates c, int seed, int lane, int count) {
    size_t start = c.offsets[seed];
    int ids[slots];
    double maxima[slots];
    Point p[slots];
    #pragma unroll
    for (int j = 0; j < slots; ++j) {
        int i = 1 + lane + 32 * j;
        int id = i < count ? c.neighbors[start + i] : seed;
        ids[j] = id;
        p[j] = c.points[id];
        maxima[j] = (i < count && !c.taken[id]) ? 0.0 : CUDART_INF;
    }

    int last = seed, size = 0;
    do {
        if (!lane) c.members[start + size] = last;
        ++size;
        Point latest = c.points[last];
        Choice best{CUDART_INF, INT_MAX};
        #pragma unroll
        for (int j = 0; j < slots; ++j) {
            double d = fmax(maxima[j], distance(p[j], latest));
            maxima[j] = d;
            if (ids[j] != last && d < c.threshold) best.consider(d, ids[j]);
            if (ids[j] == last) maxima[j] = CUDART_INF;
        }
        last = warpMin(best).index;
    } while (last != INT_MAX);
    if (!lane) c.sizes[seed] = size;
}

__global__ void smallCandidates(Candidates c, const int* seeds, int numSeeds) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (i >= numSeeds) return;
    int seed = seeds[i], lane = threadIdx.x % 32;
    if (c.taken[seed] || !needsUpdate(c, seed, lane)) return;
    int count = c.offsets[seed + 1] - c.offsets[seed];
    if (count <= 33) growWarp<1>(c, seed, lane, count);
    else if (count <= 65) growWarp<2>(c, seed, lane, count);
    else growWarp<4>(c, seed, lane, count);
}

// Larger neighborhoods use a full block per seed. Rows too large for shared
// memory use a disjoint slice of the global workspace instead.
constexpr int sharedCapacity = 1024;
__global__ void largeCandidates(Candidates c, const int* seeds, const size_t* scratchOffsets,
                                double* workspace) {
    int seed = seeds[blockIdx.x], t = threadIdx.x;
    if (c.taken[seed]) return;
    __shared__ int update;
    if (t < 32) {
        bool dirty = needsUpdate(c, seed, t);
        if (!t) update = dirty;
    }
    __syncthreads();
    if (!update) return;

    size_t start = c.offsets[seed];
    int count = c.offsets[seed + 1] - start - 1;
    __shared__ double localMax[sharedCapacity];
    __shared__ Choice partial[blockSize / 32];
    __shared__ int next;
    double* maxima = count <= sharedCapacity ? localMax : workspace + scratchOffsets[blockIdx.x];
    const int* ids = c.neighbors + start + 1;
    for (int i = t; i < count; i += blockSize)
        maxima[i] = c.taken[ids[i]] ? CUDART_INF : 0.0;

    int last = seed, size = 0;
    do {
        if (!t) c.members[start + size] = last;
        ++size;
        Point latest = c.points[last];
        Choice best{CUDART_INF, INT_MAX};
        for (int i = t; i < count; i += blockSize) {
            int id = ids[i];
            double d = maxima[i];
            if (d < c.threshold) {
                d = id == last ? CUDART_INF : fmax(d, distance(c.points[id], latest));
                maxima[i] = d;
                if (d < c.threshold) best.consider(d, id);
            }
        }
        best = warpMin(best);
        if (t % 32 == 0) partial[t / 32] = best;
        __syncthreads();
        if (!t) {
            for (int i = 1; i < blockSize / 32; ++i)
                best.consider(partial[i].diameter, partial[i].index);
            next = best.index;
        }
        __syncthreads();
        last = next;
    } while (last != INT_MAX);
    if (!t) c.sizes[seed] = size;
}

struct Progress {
    int used, clusters, done;
};

// Compare size first, then prefer the lowest seed. Append the winning row
// in greedy order and mark its members before the next round starts.
__global__ void selectWinner(Candidates c, int n, Progress* progress,
                             int* output, int* lengths) {
    if (progress->done) return;
    int t = threadIdx.x;
    using Key = unsigned long long;
    Key best = 0;
    for (int i = t; i < n; i += blockSize) {
        if (!c.taken[i]) {
            Key key = (Key(c.sizes[i]) << 32) | unsigned(INT_MAX - i);
            best = max(best, key);
        }
    }
    __shared__ Key keys[blockSize];
    keys[t] = best;
    __syncthreads();
    for (int step = blockSize / 2; step; step /= 2) {
        if (t < step) keys[t] = max(keys[t], keys[t + step]);
        __syncthreads();
    }
    int size = keys[0] >> 32;
    // Once only singletons remain, their order is just ascending point ID.
    if (size <= 1) {
        if (!t) progress->done = 1;
        return;
    }
    int seed = INT_MAX - int(keys[0]);
    size_t start = c.offsets[seed];
    int pos = progress->used;
    for (int i = t; i < size; i += blockSize) {
        int id = c.members[start + i];
        c.taken[id] = 1;
        output[pos + i] = id;
    }
    __syncthreads();
    if (!t) {
        lengths[progress->clusters++] = size;
        progress->used = pos + size;
        progress->done = pos + size == n;
    }
}

std::vector<Cluster> qtClustering(const std::vector<Point>& points, double threshold) {
    const int n = static_cast<int>(points.size());
    const int blocks = (n + warpsPerBlock - 1) / warpsPerBlock;
    DeviceBuffer<Point> devicePoints(n);
    DeviceBuffer<int> sizes(n), taken(n), seeds(n), output(n), lengths(n);
    DeviceBuffer<size_t> offsets(n + 1);
    DeviceBuffer<Progress> state(1);
    checkCuda(cudaMemcpy(devicePoints.data, points.data(), n * sizeof(Point), cudaMemcpyHostToDevice));
    neighborhoods<false><<<blocks, blockSize>>>(devicePoints.data, n, threshold,
                                                sizes.data, nullptr, nullptr, n);
    std::vector<int> counts(n), order(n);
    checkCuda(cudaMemcpy(counts.data(), sizes.data, n * sizeof(int), cudaMemcpyDeviceToHost));
    // If every pair qualifies, seed zero must win. Grow just that row
    // to retain the original greedy member order without quadratic storage.
    const bool complete = std::all_of(counts.begin(), counts.end(),
                                      [n](int count) { return count == n; });
    const int rows = complete ? 1 : n;
    std::vector<size_t> starts(rows + 1);
    int small = 0, end = rows;
    for (int i = 0; i < rows; ++i) {
        starts[i + 1] = starts[i] + counts[i];
        if (counts[i] <= 129) order[small++] = i;
        else order[--end] = i;
    }
    const int large = rows - small;
    std::vector<size_t> scratchStarts(large);
    size_t scratch = 0;
    for (int i = 0; i < large; ++i) {
        int degree = counts[order[small + i]] - 1;
        if (degree > sharedCapacity) {
            scratchStarts[i] = scratch;
            scratch += degree;
        }
    }
    DeviceBuffer<size_t> scratchOffsets(large);
    if (large) {
        checkCuda(cudaMemcpy(scratchOffsets.data, scratchStarts.data(),
                             large * sizeof(size_t), cudaMemcpyHostToDevice));
    }
    DeviceBuffer<int> neighbors(starts.back()), members(starts.back());
    DeviceBuffer<double> workspace(scratch);
    checkCuda(cudaMemcpy(offsets.data, starts.data(), (rows + 1) * sizeof(size_t), cudaMemcpyHostToDevice));
    checkCuda(cudaMemcpy(seeds.data, order.data(), rows * sizeof(int), cudaMemcpyHostToDevice));
    checkCuda(cudaMemset(taken.data, 0, n * sizeof(int)));
    checkCuda(cudaMemset(sizes.data, 0, n * sizeof(int)));
    checkCuda(cudaMemset(state.data, 0, sizeof(Progress)));
    neighborhoods<true><<<(rows + warpsPerBlock - 1) / warpsPerBlock, blockSize>>>(devicePoints.data, n, threshold,
                                               nullptr, offsets.data, neighbors.data, rows);
    Candidates c{devicePoints.data, offsets.data, neighbors.data, members.data,
                 sizes.data, taken.data, threshold};
    Progress progress{};
    do {
        // Batch dependent launches on the same stream to avoid a host
        // synchronization for every cluster.
        const int rounds = complete ? 1 : 16;
        for (int round = 0; round < rounds; ++round) {
            if (small) {
                int grid = (small + warpsPerBlock - 1) / warpsPerBlock;
                smallCandidates<<<grid, blockSize>>>(c, seeds.data, small);
            }
            if (large) {
                largeCandidates<<<large, blockSize>>>(c, seeds.data + small,
                                                      scratchOffsets.data, workspace.data);
            }
            selectWinner<<<1, blockSize>>>(c, n, state.data, output.data, lengths.data);
        }
        checkCuda(cudaGetLastError());
        checkCuda(cudaMemcpy(&progress, state.data, sizeof(progress), cudaMemcpyDeviceToHost));
    } while (!progress.done);

    checkCuda(cudaMemcpy(order.data(), output.data, progress.used * sizeof(int), cudaMemcpyDeviceToHost));
    checkCuda(cudaMemcpy(counts.data(), lengths.data, progress.clusters * sizeof(int), cudaMemcpyDeviceToHost));
    std::vector<Cluster> clusters;
    clusters.reserve(progress.clusters + n - progress.used);
    std::vector<bool> assigned(n);
    int pos = 0;
    for (int i = 0; i < progress.clusters; ++i) {
        auto first = order.begin() + pos;
        clusters.push_back({std::vector<int>(first, first + counts[i]), *first});
        for (int id : clusters.back().members) assigned[id] = true;
        pos += counts[i];
    }
    for (int i = 0; i < n; ++i)
        if (!assigned[i]) clusters.push_back({{i}, i});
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
