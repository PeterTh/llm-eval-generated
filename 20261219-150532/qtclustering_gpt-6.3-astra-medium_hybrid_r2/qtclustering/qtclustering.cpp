// QT Clustering Benchmark - MPI, OpenMP and CUDA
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
#include <type_traits>
#include <utility>
#include <mpi.h>
#include <omp.h>
#include <cuda_runtime.h>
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
        
        if (N <= 30) group_cnt = 1; // Otherwise every group rounds down to zero.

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

static void checkCuda(cudaError_t result, int line) {
    if (result != cudaSuccess) {
        fprintf(stderr, "CUDA error at line %d: %s\n", line, cudaGetErrorString(result));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}
#define CUDA_CHECK(call) checkCuda((call), __LINE__)

template<class T>
struct DeviceArray {
    T* data = nullptr;
    explicit DeviceArray(size_t n) {
        if (n) CUDA_CHECK(cudaMalloc(&data, n * sizeof(T)));
    }
    explicit DeviceArray(const std::vector<T>& src) : DeviceArray(src.size()) {
        if (!src.empty()) CUDA_CHECK(cudaMemcpy(data, src.data(), src.size() * sizeof(T),
                                                cudaMemcpyHostToDevice));
    }
    DeviceArray(const DeviceArray&) = delete;
    ~DeviceArray() { cudaFree(data); }
};

struct Row {
    size_t offset;
    int seed, length;
};

struct Choice {
    double diameter;
    int index;
};

__device__ Choice warpMin(Choice best) {
    for (int delta = 16; delta; delta /= 2) {
        Choice other{__shfl_down_sync(0xffffffff, best.diameter, delta),
                     __shfl_down_sync(0xffffffff, best.index, delta)};
        if (other.diameter < best.diameter ||
            (other.diameter == best.diameter && other.index < best.index))
            best = other;
    }
    return best;
}

using Key = unsigned long long;

// One block owns a seed. The packed maximum orders by decreasing size,
// then increasing original seed index, both on the GPU and across ranks.
template<int threads>
__global__ void grow(const Row* rows, const int* neighbors, const Point* points,
                     const unsigned char* removed, double threshold,
                     int* sizes, int* members, Key* winner, double* overflow) {
    const Row row = rows[blockIdx.x];
    if (removed[row.seed]) return;
    const int tid = threadIdx.x;
    int* list = members + row.offset;
    int count = sizes[blockIdx.x];

    // Deleting points outside a greedy sequence cannot change any choice.
    bool dirty = count == 0;
    for (int i = tid; i < count; i += threads)
        dirty |= removed[list[i]] != 0;
    if (__syncthreads_or(dirty)) {
        extern __shared__ double scratch[];
        double* farthest = overflow ? overflow + row.offset : scratch;
        const int* ids = neighbors + row.offset;
        for (int i = tid; i < row.length; i += threads)
            farthest[i] = removed[ids[i]] ? threshold : 0.0;

        __shared__ Choice minima[threads / 32];
        int current = row.seed;
        count = 0;
        while (current >= 0) {
            if (tid == 0) list[count] = current;
            ++count;
            Point p = points[current];
            Choice best{threshold, -1};
            // Each lane owns the same entries throughout the loop. Only the
            // newest member can increase their running maximum distance.
            for (int i = tid; i < row.length; i += threads) {
                double d = farthest[i];
                if (!(d < threshold)) continue;
                int id = ids[i];
                if (id == current) {
                    farthest[i] = threshold;
                    continue;
                }
                d = fmax(d, distance(points[id], p));
                farthest[i] = d;
                if (d < best.diameter || (d == best.diameter && id < best.index))
                    best = {d, id};
            }
            best = warpMin(best);
            if constexpr (threads == 32) {
                current = __shfl_sync(0xffffffff, best.index, 0);
            } else {
                if (tid % 32 == 0) minima[tid / 32] = best;
                __syncthreads();
                if (tid < 32) {
                    best = warpMin(tid < threads / 32 ? minima[tid] : Choice{threshold, -1});
                    if (tid == 0) minima[0] = best;
                }
                __syncthreads();
                current = minima[0].index;
                __syncthreads();
            }
        }
        if (tid == 0) sizes[blockIdx.x] = count;
    }
    if (tid == 0) atomicMax(winner, (Key(count) << 32) | unsigned(~row.seed));
}

std::vector<Cluster> qtClustering(const std::vector<Point>& points, double threshold,
                                  int rank, int ranks) {
    const int n = static_cast<int>(points.size());
    const int local = n / ranks + (rank < n % ranks);
    // Cyclic distribution splits the dense groups produced by the generator.
    // Cells are at least threshold wide unless the whole domain is one cell.
    const int side = int(std::min(std::sqrt(double(n)), std::max(1.0, MAX_WIDTH / threshold)));
    auto cell = [side](double x) { return std::min(side - 1, int(x * side / MAX_WIDTH)); };
    std::vector<std::vector<int>> grid(side * side);
    for (int i = 0; i < n; ++i)
        grid[cell(points[i].y) * side + cell(points[i].x)].push_back(i);

    std::vector<std::vector<int>> nearby(local);
    std::vector<Row> rows(local);
    const int workers = std::min(omp_get_max_threads(), std::max(1, (local + 63) / 64));
    #pragma omp parallel for num_threads(workers) schedule(dynamic, 32)
    for (int i = 0; i < local; ++i) {
        int seed = rank + i * ranks;
        Point p = points[seed];
        int x = cell(p.x), y = cell(p.y);
        for (int v = std::max(0, y - 1); v <= std::min(side - 1, y + 1); ++v)
            for (int u = std::max(0, x - 1); u <= std::min(side - 1, x + 1); ++u)
                for (int j : grid[v * side + u])
                    if (j != seed && distance(p, points[j]) < threshold)
                        nearby[i].push_back(j);
        rows[i] = {0, seed, int(nearby[i].size())};
    }

    // Pack by degree so small neighborhoods need just one warp and large
    // ones can use a full block without reserving excessive shared memory.
    std::sort(rows.begin(), rows.end(), [](Row a, Row b) { return a.length > b.length; });
    std::vector<size_t> offsets(local);
    size_t total = 0, overflowSize = 0;
    int large = 0, medium = 0;
    for (Row& row : rows) {
        offsets[row.seed / ranks] = row.offset = total;
        total += row.length + 1; // include space for the seed in the member list
        if (row.length > 4096) {
            ++large;
            overflowSize = total;
        } else if (row.length > 128) ++medium;
    }
    std::vector<int> neighbors(total);
    #pragma omp parallel for num_threads(workers)
    for (int i = 0; i < local; ++i)
        std::copy(nearby[i].begin(), nearby[i].end(), neighbors.begin() + offsets[i]);
    nearby.clear();

    DeviceArray<Point> coords(points);
    DeviceArray<Row> tasks(rows);
    DeviceArray<int> ids(neighbors), members(total), sizes(local);
    std::vector<int>().swap(neighbors);
    DeviceArray<double> overflow(overflowSize);
    DeviceArray<unsigned char> mask(n);
    DeviceArray<Key> winner(1);
    if (local) CUDA_CHECK(cudaMemset(sizes.data, 0, local * sizeof(int)));
    std::vector<unsigned char> removed(n);
    std::vector<Cluster> clusters;
    int remaining = n;
    while (remaining) {
        CUDA_CHECK(cudaMemcpy(mask.data, removed.data(), n, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(winner.data, 0, sizeof(Key)));
        auto launch = [&](auto width, int first, int count, double* global) {
            if (!count) return;
            size_t bytes = global ? 0 : rows[first].length * sizeof(double);
            grow<decltype(width)::value><<<count, width.value, bytes>>>(
                tasks.data + first, ids.data, coords.data, mask.data, threshold,
                sizes.data + first, members.data, winner.data, global);
            CUDA_CHECK(cudaGetLastError());
        };
        launch(std::integral_constant<int, 256>{}, 0, large, overflow.data);
        launch(std::integral_constant<int, 128>{}, large, medium, nullptr);
        launch(std::integral_constant<int, 32>{}, large + medium, local - large - medium, nullptr);

        Key best;
        CUDA_CHECK(cudaMemcpy(&best, winner.data, sizeof(best), cudaMemcpyDeviceToHost));
        MPI_Allreduce(MPI_IN_PLACE, &best, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
        const int count = int(best >> 32);
        const int seed = int(~unsigned(best));
        if (count == 1) {
            // No remaining pair is within threshold. The serial tie order
            // selects the remaining singleton seeds in ascending order.
            if (rank == 0)
                for (int i = 0; i < n; ++i)
                    if (!removed[i]) clusters.push_back({{i}, i});
            break;
        }
        const int owner = seed % ranks;
        std::vector<int> selected(count);
        if (rank == owner)
            CUDA_CHECK(cudaMemcpy(selected.data(), members.data + offsets[seed / ranks],
                                  count * sizeof(int), cudaMemcpyDeviceToHost));
        MPI_Bcast(selected.data(), count, MPI_INT, owner, MPI_COMM_WORLD);
        for (int id : selected) removed[id] = 1;
        remaining -= count;
        if (rank == 0) clusters.push_back({std::move(selected), seed});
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
            if (rank == 0) printUsage(argv[0]);
            return 0;
        } else {
            if (rank == 0) printf("Unknown option: %s\n", argv[i]);
            if (rank == 0) printUsage(argv[0]);
            return 1;
        }
    }
    
    if (num_points <= 0 || threshold <= 0.0) {
        if (rank == 0) printf("Error: Invalid parameters (num_points=%d, threshold=%.2f)\n", 
               num_points, threshold);
        return 1;
    }
    
    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
    int localRank, devices;
    MPI_Comm_rank(node, &localRank);
    MPI_Comm_free(&node);
    CUDA_CHECK(cudaGetDeviceCount(&devices));
    if (!devices) {
        fprintf(stderr, "Rank %d has no CUDA device\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    CUDA_CHECK(cudaSetDevice(localRank % devices));
    CUDA_CHECK(cudaFree(nullptr));

    if (rank == 0) {
        printf("QT Clustering Benchmark\n");
        printf("Number of points: %d\n", num_points);
        printf("Distance threshold: %.2f\n", threshold);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // Generate synthetic data
    std::vector<Point> points(num_points);
    if (rank == 0) generateSyntheticData(points, num_points);
    MPI_Bcast(points.data(), num_points * sizeof(Point), MPI_BYTE, 0, MPI_COMM_WORLD);
    MPI_Barrier(MPI_COMM_WORLD);
    
    // Perform QT clustering
    auto cluster_start = std::chrono::high_resolution_clock::now();
    
    const std::vector<Cluster> clusters = qtClustering(points, threshold, rank, ranks);
    auto cluster_end = std::chrono::high_resolution_clock::now();
    const double local_time_sec = std::chrono::duration<double>(cluster_end - cluster_start).count();
    double max_time_sec = 0.0;
    MPI_Reduce(&local_time_sec, &max_time_sec, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank != 0) return 0;
    auto cluster_time = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::duration<double>(max_time_sec));
    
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
    const double time_sec = max_time_sec;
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
    int result = run(argc, argv, rank, ranks);
    MPI_Bcast(&result, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Finalize();
    return result;
}
