// QT Clustering Benchmark - MPI / OpenMP / CUDA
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
#include <climits>
#include <numeric>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <mpi.h>
#include <omp.h>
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
        
        // For N <= 30 the original distribution almost surely produces zero.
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
    return sqrt(fma(dx, dx, dy * dy));
}

static void checkCuda(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

template<class T>
struct DeviceArray {
    T* data;
    explicit DeviceArray(size_t n) {
        checkCuda(cudaMalloc(&data, std::max(n, size_t(1)) * sizeof(T)));
    }
    explicit DeviceArray(const std::vector<T>& v) : DeviceArray(v.size()) {
        if (!v.empty())
            checkCuda(cudaMemcpy(data, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
    ~DeviceArray() { cudaFree(data); }
};

// Every candidate must be a neighbor of its seed. A uniform grid bounds
// the search to nine cells. Rows belong to ranks cyclically, since points
// generated together tend to have similar (and highly variable) degrees.
struct Neighborhoods {
    std::vector<size_t> offsets;
    std::vector<int> ids;
    size_t scratch = 0;
    std::vector<size_t> scratchOffsets;
    // Limit each four-warp block to 32 KiB. Larger rows use global memory.
    static constexpr int maxShared = 1024;
    int sharedCapacity = 32;

    Neighborhoods(const std::vector<Point>& points, double threshold, int rank, int ranks) {
        const int n = points.size();
        const int rows = n / ranks + (rank < n % ranks);
        const int side = std::max(1, int(std::min(std::sqrt(double(n)),
                                                   MAX_WIDTH / (1.01 * threshold))));
        auto cell = [side](double x) { return std::min(side - 1, int(x * side / MAX_WIDTH)); };
        std::vector<int> start(side * side + 1), order(n);
        for (auto p : points) ++start[cell(p.y) * side + cell(p.x) + 1];
        std::partial_sum(start.begin(), start.end(), start.begin());
        auto next = start;
        for (int i = 0; i < n; ++i)
            order[next[cell(points[i].y) * side + cell(points[i].x)]++] = i;

        offsets.resize(rows + 1);
        scratchOffsets.resize(rows);
        // Count, then fill disjoint contiguous rows without locks.
        const int threads = std::min(omp_get_max_threads(), std::max(2, rows / 256));
        for (int pass = 0; pass < 2; ++pass) {
            #pragma omp parallel for schedule(dynamic, 32) num_threads(threads)
            for (int row = 0; row < rows; ++row) {
                const int seed = rank + ranks * row;
                const Point p = points[seed];
                int x = cell(p.x), y = cell(p.y);
                int count = 0;
                for (int j = std::max(0, y-1); j <= std::min(side-1, y+1); ++j) {
                    int end = start[j * side + std::min(side, x+2)];
                    for (int k = start[j * side + std::max(0, x-1)]; k < end; ++k) {
                        int id = order[k];
                        if (id == seed || distance(p, points[id]) < threshold) {
                            if (pass) ids[offsets[row] + count] = id;
                            ++count;
                        }
                    }
                }
                if (!pass) offsets[row+1] = count;
            }
            if (!pass) {
                for (int i = 0; i < rows; ++i) {
                    const int degree = offsets[i+1];
                    sharedCapacity = std::max(sharedCapacity, std::min(maxShared, ((degree+31)/32)*32));
                    if (degree > maxShared) {
                        scratchOffsets[i] = scratch;
                        scratch += offsets[i+1];
                    }
                    offsets[i+1] += offsets[i];
                }
                ids.resize(offsets.back());
            }
        }
    }
};

using Key = unsigned long long;
constexpr int warps = 4;
constexpr unsigned mask = 0xffffffffu;

__global__ void markRemoved(const int* members, int count, unsigned char* removed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) removed[members[i]] = 1;
}

// One warp owns a seed. Removing points outside its previous greedy sequence
// leaves every choice unchanged, so only intersecting rows need rebuilding.
__global__ void evaluate(const Point* points, double threshold, int rank, int ranks,
                         int rows, int capacity, const size_t* offsets, const int* ids,
                         const size_t* scratchOffsets, double* scratch,
                         const unsigned char* removed, int* members, int* sizes, Key* best) {
    extern __shared__ double local[];
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int row = blockIdx.x * warps + warp;
    if (row >= rows) return;
    int seed = rank + row * ranks;
    if (removed[seed]) return;
    size_t begin = offsets[row];
    int degree = offsets[row+1] - begin;
    int* result = members + begin;
    int size = sizes[row];
    bool dirty = size == 0;
    for (int i = lane; i < size; i += 32)
        dirty |= removed[result[i]] != 0;

    if (__any_sync(mask, dirty)) {
        __syncwarp();
        double* scores = degree <= capacity ? local + warp * capacity : scratch + scratchOffsets[row];
        for (int i = lane; i < degree; i += 32)
            scores[i] = removed[ids[begin+i]] ? CUDART_INF : 0.0;
        int last = seed;
        size = 1;
        if (!lane) result[0] = seed;
        while (size < degree) {
            Point p = points[last];
            double lowest = threshold;
            int choice = INT_MAX;
            // Each lane keeps ownership of its scores across all iterations.
            for (int i = lane; i < degree; i += 32) {
                double d = scores[i];
                if (!(d < threshold)) continue;
                int id = ids[begin+i];
                if (id == last) {
                    scores[i] = CUDART_INF;
                    continue;
                }
                d = fmax(d, distance(p, points[id]));
                scores[i] = d;
                if (d < lowest || (d == lowest && d < threshold && id < choice)) {
                    lowest = d;
                    choice = id;
                }
            }
            for (int shift = 16; shift; shift >>= 1) {
                double other = __shfl_down_sync(mask, lowest, shift);
                int id = __shfl_down_sync(mask, choice, shift);
                if (other < lowest || (other == lowest && id < choice)) {
                    lowest = other;
                    choice = id;
                }
            }
            last = __shfl_sync(mask, choice, 0);
            if (last == INT_MAX) break;
            if (!lane) result[size] = last;
            ++size;
        }
        if (!lane) sizes[row] = size;
    }
    // A single integer maximum implements largest size, then smallest seed.
    if (!lane) atomicMax(best, (Key(size) << 32) | unsigned(INT_MAX - seed));
}

std::vector<Cluster> qtClustering(const std::vector<Point>& points, double threshold,
                                  int rank, int ranks) {
    const int n = points.size();
    Neighborhoods graph(points, threshold, rank, ranks);
    int rows = graph.offsets.size() - 1;
    DeviceArray<Point> coords(points);
    DeviceArray<size_t> offsets(graph.offsets), scratchOffsets(graph.scratchOffsets);
    DeviceArray<int> ids(graph.ids), members(graph.ids.size()), sizes(rows), winner(n);
    std::vector<int>().swap(graph.ids);
    DeviceArray<double> scratch(graph.scratch);
    DeviceArray<unsigned char> removed(n);
    DeviceArray<Key> best(1);
    checkCuda(cudaMemset(removed.data, 0, n));
    checkCuda(cudaMemset(sizes.data, 0, rows * sizeof(int)));
    std::vector<Cluster> clusters;
    std::vector<unsigned char> used(rank ? 0 : n);
    int remaining = n;
    while (remaining) {
        checkCuda(cudaMemset(best.data, 0, sizeof(Key)));
        if (rows) {
            evaluate<<<(rows + warps-1) / warps, warps * 32,
                       warps * graph.sharedCapacity * sizeof(double)>>>(
                coords.data, threshold, rank, ranks, rows, graph.sharedCapacity, offsets.data, ids.data,
                scratchOffsets.data, scratch.data, removed.data, members.data, sizes.data, best.data);
            checkCuda(cudaGetLastError());
        }
        Key key;
        checkCuda(cudaMemcpy(&key, best.data, sizeof(Key), cudaMemcpyDeviceToHost));
        MPI_Allreduce(MPI_IN_PLACE, &key, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
        int size = key >> 32;
        int seed = INT_MAX - int(key & 0xffffffffu);
        if (size == 1) {
            // Deletions cannot create an edge between isolated points.
            if (!rank)
                for (int i = 0; i < n; ++i)
                    if (!used[i]) clusters.push_back({{i}, i});
            break;
        }
        int owner = seed % ranks;
        Cluster cluster{std::vector<int>(size), seed};
        if (rank == owner)
            checkCuda(cudaMemcpy(cluster.members.data(), members.data + graph.offsets[seed/ranks],
                                 size * sizeof(int), cudaMemcpyDeviceToHost));
        MPI_Bcast(cluster.members.data(), size, MPI_INT, owner, MPI_COMM_WORLD);
        remaining -= size;
        if (remaining) {
            checkCuda(cudaMemcpy(winner.data, cluster.members.data(), size * sizeof(int),
                                 cudaMemcpyHostToDevice));
            markRemoved<<<(size+127)/128, 128>>>(winner.data, size, removed.data);
            checkCuda(cudaGetLastError());
        }
        if (!rank) {
            for (int id : cluster.members) used[id] = 1;
            clusters.push_back(std::move(cluster));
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

int run(int argc, char** argv, int rank, int ranks) {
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
            if (!rank) printUsage(argv[0]);
            return 0;
        } else {
            if (!rank) printf("Unknown option: %s\n", argv[i]);
            if (!rank) printUsage(argv[0]);
            return 1;
        }
    }
    
    if (num_points <= 0 || threshold <= 0.0) {
        if (!rank) printf("Error: Invalid parameters (num_points=%d, threshold=%.2f)\n", 
               num_points, threshold);
        return 1;
    }
    
    MPI_Comm local;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local);
    int localRank, devices;
    MPI_Comm_rank(local, &localRank);
    MPI_Comm_free(&local);
    checkCuda(cudaGetDeviceCount(&devices));
    if (!devices) {
        fprintf(stderr, "A CUDA device is required.\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
    checkCuda(cudaSetDevice(localRank % devices));
    checkCuda(cudaFree(nullptr));

    if (!rank) {
        printf("QT Clustering Benchmark\n");
        printf("Number of points: %d\n", num_points);
        printf("Distance threshold: %.2f\n", threshold);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // Generate synthetic data
    std::vector<Point> points(num_points);
    if (!rank) generateSyntheticData(points, num_points);
    MPI_Bcast(points.data(), num_points * 2, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    
    // Perform QT clustering
    auto cluster_start = std::chrono::high_resolution_clock::now();
    
    const std::vector<Cluster> clusters = qtClustering(points, threshold, rank, ranks);
    
    auto cluster_end = std::chrono::high_resolution_clock::now();
    long local_cluster_time = std::chrono::duration_cast<std::chrono::milliseconds>(
        cluster_end - cluster_start).count();
    long cluster_time = 0;
    MPI_Reduce(&local_cluster_time, &cluster_time, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank) return 0;
    
    printf("Clustering time: %ld ms\n", cluster_time);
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
    const double time_sec = cluster_time / 1000.0;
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

int main(int argc, char** argv) {
    int provided, rank, ranks;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) MPI_Abort(MPI_COMM_WORLD, 1);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    int status = run(argc, argv, rank, ranks);
    MPI_Bcast(&status, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Finalize();
    return status;
}
