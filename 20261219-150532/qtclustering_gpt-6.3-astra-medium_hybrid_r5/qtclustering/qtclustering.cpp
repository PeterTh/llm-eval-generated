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
#include <mpi.h>
#include <omp.h>
#include <cuda_runtime.h>
#include <math_constants.h>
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
        // For N <= 30 truncation would otherwise prevent any progress.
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
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

template<class T>
struct DeviceBuffer {
    T* data = nullptr;
    explicit DeviceBuffer(size_t count) {
        if (count) checkCuda(cudaMalloc(&data, count * sizeof(T)));
    }
    void upload(const T* src, size_t count) {
        if (count) checkCuda(cudaMemcpy(data, src, count * sizeof(T), cudaMemcpyHostToDevice));
    }
    ~DeviceBuffer() { cudaFree(data); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

using Score = unsigned long long;

// Higher cardinality wins. Complementing the point index makes the smallest
// seed win ties in both the device atomic and the MPI maximum reduction.
__device__ Score score(int count, int seed) {
    return (Score(count) << 32) | ~unsigned(seed);
}

struct Choice {
    double diameter;
    int index;
};

__device__ Choice warpMin(Choice best) {
    for (int delta = 16; delta; delta /= 2) {
        double d = __shfl_down_sync(0xffffffff, best.diameter, delta);
        int i = __shfl_down_sync(0xffffffff, best.index, delta);
        if (d < best.diameter || (d == best.diameter && i < best.index))
            best = {d, i};
    }
    return best;
}

template<int Threads>
__device__ int closest(Choice best) {
    best = warpMin(best);
    if constexpr (Threads == 32) {
        return __shfl_sync(0xffffffff, best.index, 0);
    } else {
        __shared__ Choice partial[Threads / 32];
        __shared__ int winner;
        int t = threadIdx.x;
        if (t % 32 == 0) partial[t / 32] = best;
        __syncthreads();
        if (t < 32) {
            best = warpMin(t < Threads / 32 ? partial[t] : Choice{CUDART_INF, INT_MAX});
            if (!t) winner = best.index;
        }
        __syncthreads();
        return winner;
    }
}

struct Rows {
    const Point* points;
    const size_t* offsets;
    const int* neighbors;
    const int* removed;
    int* members;
    int* sizes;
    Score* best;
};

// Each block owns a seed. Its previous greedy sequence stays optimal if
// every selected member survived: deleting losing choices cannot change
// any step, nor can it make a rejected point eligible at the end.
template<int Threads>
__global__ void evaluate(Rows rows, const int* jobs, int rank, int ranks,
                         double threshold, double* overflow, const size_t* spillOffsets) {
    const int row = jobs[blockIdx.x];
    const int seed = rank + row * ranks;
    if (rows.removed[seed]) return;
    const int t = threadIdx.x;
    const size_t start = rows.offsets[row];
    const int length = rows.offsets[row+1] - start;
    if (length == 1) {
        if (!t) atomicMax(rows.best, score(1, seed));
        return;
    }
    int* members = rows.members + start;
    const int previous = rows.sizes[row];
    if (previous) {
        int dirty = 0;
        for (int i = t; i < previous; i += Threads)
            dirty |= rows.removed[members[i]];
        if (!__syncthreads_or(dirty)) {
            if (!t) atomicMax(rows.best, score(previous, seed));
            return;
        }
    }

    extern __shared__ double scratch[];
    double* maxima = overflow ? overflow + spillOffsets[blockIdx.x] : scratch;
    const int* neighbors = rows.neighbors + start;
    int last = seed;
    int count = 1;
    if (!t) members[0] = seed;
    while (count < length) {
        const Point added = rows.points[last];
        Choice best{CUDART_INF, INT_MAX};
        // Slot zero is reserved for the seed. Each thread always owns
        // the same slots, so the distance updates need no atomics.
        for (int i = t + 1; i < length; i += Threads) {
            int id = neighbors[i];
            double d = count == 1 ? 0.0 : maxima[i];
            if (id == last || (count == 1 && rows.removed[id])) d = CUDART_INF;
            if (d < threshold) {
                d = fmax(d, distance(added, rows.points[id]));
                if (d < threshold && (d < best.diameter ||
                                      (d == best.diameter && id < best.index)))
                    best = {d, id};
            }
            maxima[i] = d;
        }
        last = closest<Threads>(best);
        if (last == INT_MAX) break;
        if (!t) members[count] = last;
        ++count;
    }
    if (!t) {
        rows.sizes[row] = count;
        atomicMax(rows.best, score(count, seed));
    }
}

__global__ void removeMembers(int* removed, const int* members, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) removed[members[i]] = 1;
}

std::vector<Cluster> qtClustering(const std::vector<Point>& points,
                                  double threshold, int rank, int ranks) {
    const int n = points.size();
    // Cyclic assignment spreads spatially correlated groups across ranks.
    const int local = n / ranks + (rank < n % ranks);
    // Bound team startup and CPU contention when many ranks share a node.
    const int threads = std::min({omp_get_max_threads(), 16, std::max(1, (local + 127) / 128)});
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return points[a].x < points[b].x;
    });

    // A candidate must fit the seed even before any other points are added.
    // Restrict the search to an x strip, then pack exact neighborhoods.
    std::vector<std::vector<int>> lists(local);
    #pragma omp parallel for schedule(dynamic, 32) num_threads(threads)
    for (int r = 0; r < local; ++r) {
        int seed = rank + r * ranks;
        Point p = points[seed];
        auto first = std::lower_bound(order.begin(), order.end(), p.x - threshold,
            [&](int i, double x) { return points[i].x < x; });
        lists[r].push_back(seed);
        for (auto it = first; it != order.end() && points[*it].x <= p.x + threshold; ++it) {
            if (*it != seed && distance(p, points[*it]) < threshold)
                lists[r].push_back(*it);
        }
    }

    // Group similar degrees so small neighborhoods use a single warp and
    // don't reserve the shared memory required by the largest blocks.
    constexpr int limits[] = {128, 512, 2048, 4096, INT_MAX};
    std::vector<int> jobs;
    std::vector<size_t> offsets(local + 1);
    int ends[5] = {};
    for (int r = 0; r < local; ++r) offsets[r+1] = offsets[r] + lists[r].size();
    for (int b = 0; b < 5; ++b) {
        for (int r = 0; r < local; ++r) {
            int degree = lists[r].size();
            if ((!b || degree > limits[b-1]) && degree <= limits[b]) jobs.push_back(r);
        }
        ends[b] = jobs.size();
    }
    std::vector<int> neighbors(offsets.back());
    #pragma omp parallel for num_threads(threads)
    for (int r = 0; r < local; ++r)
        std::copy(lists[r].begin(), lists[r].end(), neighbors.begin() + offsets[r]);
    lists.clear();

    DeviceBuffer<Point> coords(n);
    DeviceBuffer<size_t> starts(local+1);
    DeviceBuffer<int> indices(neighbors.size()), members(neighbors.size()), sizes(local);
    DeviceBuffer<int> tasks(local), removed(n), selected(n);
    DeviceBuffer<Score> best(1);
    // Only the largest rows need global scratch. Pack those independently
    // because they may be interleaved with many small rows in seed order.
    std::vector<size_t> spill;
    size_t spillSize = 0;
    for (int j = ends[3]; j < local; ++j) {
        spill.push_back(spillSize);
        const int row = jobs[j];
        spillSize += offsets[row+1] - offsets[row];
    }
    DeviceBuffer<size_t> spillOffsets(spill.size());
    spillOffsets.upload(spill.data(), spill.size());
    DeviceBuffer<double> overflow(spillSize);
    coords.upload(points.data(), n);
    starts.upload(offsets.data(), offsets.size());
    indices.upload(neighbors.data(), neighbors.size());
    std::vector<int>().swap(neighbors);
    tasks.upload(jobs.data(), local);
    if (local) checkCuda(cudaMemset(sizes.data, 0, local * sizeof(int)));
    checkCuda(cudaMemset(removed.data, 0, n * sizeof(int)));
    Rows rows{coords.data, starts.data, indices.data, removed.data,
              members.data, sizes.data, best.data};

    std::vector<Cluster> clusters;
    std::vector<char> taken(n);
    int remaining = n;
    while (remaining) {
        checkCuda(cudaMemset(best.data, 0, sizeof(Score)));
        int begin = 0;
        for (int b = 0; b < 5; ++b) {
            int blocks = ends[b] - begin;
            if (!blocks) continue;
            const size_t bytes = b == 4 ? 0 : limits[b] * sizeof(double);
            if (!b)
                evaluate<32><<<blocks, 32, bytes>>>(rows, tasks.data + begin, rank, ranks,
                                                    threshold, nullptr, nullptr);
            else
                evaluate<128><<<blocks, 128, bytes>>>(rows, tasks.data + begin, rank, ranks,
                    threshold, b == 4 ? overflow.data : nullptr, spillOffsets.data);
            checkCuda(cudaGetLastError());
            begin = ends[b];
        }
        Score winner;
        checkCuda(cudaMemcpy(&winner, best.data, sizeof(Score), cudaMemcpyDeviceToHost));
        MPI_Allreduce(MPI_IN_PLACE, &winner, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
        const int count = winner >> 32;
        const int seed = ~unsigned(winner);
        if (count == 1) {
            // No eligible pair remains. Singleton winners follow index order.
            if (!rank) {
                for (int i = 0; i < n; ++i)
                    if (!taken[i]) clusters.push_back({{i}, i});
            }
            break;
        }
        const int owner = seed % ranks;
        std::vector<int> result(count);
        if (rank == owner)
            checkCuda(cudaMemcpy(result.data(), members.data + offsets[seed / ranks],
                                 count * sizeof(int), cudaMemcpyDeviceToHost));
        MPI_Bcast(result.data(), count, MPI_INT, owner, MPI_COMM_WORLD);
        remaining -= count;
        if (remaining) {
            selected.upload(result.data(), count);
            removeMembers<<<(count+127)/128, 128>>>(removed.data, selected.data, count);
            checkCuda(cudaGetLastError());
        }
        if (!rank) {
            for (int id : result) taken[id] = 1;
            clusters.push_back({std::move(result), seed});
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

static int run(int argc, char** argv, int rank, int ranks) {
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
    
    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
    int localRank, devices;
    MPI_Comm_rank(node, &localRank);
    MPI_Comm_free(&node);
    checkCuda(cudaGetDeviceCount(&devices));
    if (!devices) {
        fprintf(stderr, "A CUDA device is required.\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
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
    static_assert(sizeof(Point) == 2 * sizeof(double));
    MPI_Bcast(points.data(), 2 * num_points, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    
    // Perform QT clustering
    auto cluster_start = std::chrono::high_resolution_clock::now();
    
    const std::vector<Cluster> clusters = qtClustering(points, threshold, rank, ranks);
    checkCuda(cudaDeviceSynchronize());
    auto cluster_end = std::chrono::high_resolution_clock::now();
    double local_time_sec = std::chrono::duration<double>(cluster_end - cluster_start).count();
    double global_time_sec = 0.0;
    MPI_Reduce(&local_time_sec, &global_time_sec, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank) return 0;
    auto cluster_time = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::duration<double>(global_time_sec));
    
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
    const double time_sec = global_time_sec;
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
