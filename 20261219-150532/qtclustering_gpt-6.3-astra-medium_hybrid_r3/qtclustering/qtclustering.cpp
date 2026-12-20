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
#include <climits>
#include <numeric>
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
        
        // For N <= 30 the original draw cannot reliably produce a group.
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
struct DeviceArray {
    T* data;
    explicit DeviceArray(size_t count) {
        checkCuda(cudaMalloc(&data, std::max<size_t>(1, count) * sizeof(T)));
    }
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
    ~DeviceArray() { cudaFree(data); }

    void upload(const T* src, size_t count) {
        if (count) checkCuda(cudaMemcpy(data, src, count * sizeof(T), cudaMemcpyHostToDevice));
    }
};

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
    for (int step = 16; step; step /= 2) {
        double d = __shfl_down_sync(0xffffffff, best.diameter, step);
        int i = __shfl_down_sync(0xffffffff, best.index, step);
        best.consider(d, i);
    }
    return best;
}

__global__ void removeMembers(const int* members, int count, bool* removed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) removed[members[i]] = true;
}

// One block owns a seed. Its row contains only points within the threshold
// of that seed, plus one slot for the seed itself in the output.
template<int threads, int capacity>
__global__ void evaluate(const Point* points, const int* rows, int rank, int ranks,
                         const size_t* offsets, const int* neighbors, double threshold,
                         const bool* removed, int* members, int* sizes,
                         double* scratch, const size_t* spillOffsets, unsigned long long* winner) {
    const int row = rows[blockIdx.x];
    const int seed = rank + row * ranks;
    if (removed[seed]) return;
    const size_t start = offsets[row];
    const int degree = offsets[row + 1] - start - 1;
    const int tid = threadIdx.x;
    int* result = members + start;
    if (!degree) {
        if (!tid) atomicMax(winner, (1ULL << 32) | (INT_MAX - seed));
        return;
    }
    const int cached = sizes[row];
    // Deleting points outside the chosen sequence leaves every greedy
    // decision unchanged. A lost member can change the whole suffix.
    if (cached) {
        bool dirty = false;
        for (int j = tid + 1; j < cached; j += threads)
            dirty |= removed[result[j]];
        if (!__syncthreads_or(dirty)) {
            if (!tid) atomicMax(winner, (static_cast<unsigned long long>(cached) << 32)
                                        | (INT_MAX - seed));
            return;
        }
    }

    __shared__ double localMax[capacity];
    __shared__ int localIds[capacity];
    __shared__ Choice partial[threads / 32];
    __shared__ int next;
    double* maxima = degree <= capacity ? localMax : scratch + spillOffsets[row];
    for (int j = tid; j < degree; j += threads) {
        int id = neighbors[start + j];
        if (degree <= capacity) localIds[j] = id;
        maxima[j] = removed[id] ? threshold : 0.0;
    }
    int last = seed;
    int size = 1;
    if (!tid) result[0] = seed;
    while (size <= degree) {
        Choice best{threshold, INT_MAX};
        const Point added = points[last];
        // Each thread keeps ownership of the same entries throughout.
        for (int j = tid; j < degree; j += threads) {
            double d = maxima[j];
            if (d >= threshold) continue;
            const int id = degree <= capacity ? localIds[j] : neighbors[start + j];
            if (id == last) {
                maxima[j] = threshold;
                continue;
            }
            d = fmax(d, distance(points[id], added));
            maxima[j] = d;
            if (d < threshold) best.consider(d, id);
        }
        best = warpMin(best);
        if constexpr (threads == 32) {
            last = __shfl_sync(0xffffffff, best.index, 0);
        } else {
            if (!(tid % 32)) partial[tid / 32] = best;
            __syncthreads();
            if (tid < 32) {
                best = tid < threads / 32 ? partial[tid] : Choice{threshold, INT_MAX};
                best = warpMin(best);
                if (!tid) next = best.index;
            }
            __syncthreads();
            last = next;
        }
        if (last == INT_MAX) break;
        if (!tid) result[size] = last;
        ++size;
    }
    if (!tid) {
        sizes[row] = size;
        // Larger cardinality wins, then smaller original seed index.
        atomicMax(winner, (static_cast<unsigned long long>(size) << 32) | (INT_MAX - seed));
    }
}

std::vector<Cluster> qtClustering(const std::vector<Point>& points, double threshold,
                                  int rank, int ranks) {
    const int n = points.size();
    const int count = n / ranks + (rank < n % ranks);
    // Cyclic distribution spreads spatially correlated runs of input points.
    // Sweep both directions in x to avoid testing distant pairs.
    std::vector<int> order(n), position(n);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return points[a].x < points[b].x;
    });
    for (int i = 0; i < n; ++i) position[order[i]] = i;

    std::vector<std::vector<int>> lists(count);
    const int workers = std::min(omp_get_max_threads(), 1 + count / 128);
    #pragma omp parallel for num_threads(workers) schedule(dynamic, 32)
    for (int row = 0; row < count; ++row) {
        int seed = rank + row * ranks;
        for (int step : {-1, 1}) {
            for (int j = position[seed] + step; j >= 0 && j < n; j += step) {
                int id = order[j];
                if (std::abs(points[seed].x - points[id].x) >= threshold) break;
                if (distance(points[seed], points[id]) < threshold) lists[row].push_back(id);
            }
        }
    }
    std::vector<size_t> offsets(count + 1);
    std::vector<int> rows;
    rows.reserve(count);
    // Only oversized rows spill their running maxima to global memory.
    std::vector<size_t> spillOffsets(count);
    size_t scratchSize = 0;
    for (int i = 0; i < count; ++i) {
        offsets[i + 1] = offsets[i] + lists[i].size() + 1;
        if (lists[i].size() <= 128) rows.push_back(i);
        if (lists[i].size() > 1024) {
            spillOffsets[i] = scratchSize;
            scratchSize += lists[i].size();
        }
    }
    const int small = rows.size();
    for (int i = 0; i < count; ++i)
        if (lists[i].size() > 128) rows.push_back(i);
    std::vector<int> neighbors(offsets.back());
    #pragma omp parallel for num_threads(workers)
    for (int i = 0; i < count; ++i)
        std::copy(lists[i].begin(), lists[i].end(), neighbors.begin() + offsets[i]);
    lists.clear();

    DeviceArray<Point> coords(n);
    DeviceArray<size_t> starts(count + 1), spill(count);
    DeviceArray<int> ids(neighbors.size()), members(neighbors.size()), sizes(count),
                     seeds(count), selected(n);
    DeviceArray<double> scratch(scratchSize);
    DeviceArray<bool> removed(n);
    DeviceArray<unsigned long long> winner(1);
    coords.upload(points.data(), n);
    starts.upload(offsets.data(), offsets.size());
    seeds.upload(rows.data(), count);
    spill.upload(spillOffsets.data(), count);
    ids.upload(neighbors.data(), neighbors.size());
    std::vector<int>().swap(neighbors);
    checkCuda(cudaMemset(removed.data, 0, n * sizeof(bool)));
    checkCuda(cudaMemset(sizes.data, 0, count * sizeof(int)));

    std::vector<Cluster> clusters;
    std::vector<bool> assigned(n);
    int remaining = n;
    while (remaining) {
        checkCuda(cudaMemset(winner.data, 0, sizeof(unsigned long long)));
        if (small)
            evaluate<32, 128><<<small, 32>>>(coords.data, seeds.data, rank, ranks,
                starts.data, ids.data, threshold, removed.data, members.data, sizes.data,
                scratch.data, spill.data, winner.data);
        if (count > small)
            evaluate<128, 1024><<<count - small, 128>>>(coords.data, seeds.data + small,
                rank, ranks, starts.data, ids.data, threshold, removed.data, members.data,
                sizes.data, scratch.data, spill.data, winner.data);
        checkCuda(cudaGetLastError());
        unsigned long long key;
        checkCuda(cudaMemcpy(&key, winner.data, sizeof(key), cudaMemcpyDeviceToHost));
        int best[2] = {int(key >> 32), INT_MAX - int(key & 0xffffffffu)};
        MPI_Allreduce(MPI_IN_PLACE, best, 1, MPI_2INT, MPI_MAXLOC, MPI_COMM_WORLD);
        const int size = best[0], seed = best[1];
        if (size == 1) {
            // No remaining pair is eligible, so all later winners are known.
            if (!rank)
                for (int i = 0; i < n; ++i)
                    if (!assigned[i]) clusters.push_back({{i}, i});
            break;
        }
        const int owner = seed % ranks;
        Cluster cluster{std::vector<int>(size), seed};
        if (rank == owner)
            checkCuda(cudaMemcpy(cluster.members.data(), members.data + offsets[seed / ranks],
                                 size * sizeof(int), cudaMemcpyDeviceToHost));
        MPI_Bcast(cluster.members.data(), size, MPI_INT, owner, MPI_COMM_WORLD);
        remaining -= size;
        if (remaining) {
            selected.upload(cluster.members.data(), size);
            removeMembers<<<(size + 255) / 256, 256>>>(selected.data, size, removed.data);
            checkCuda(cudaGetLastError());
        }
        if (!rank) {
            for (int id : cluster.members) assigned[id] = true;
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
    
    if (!rank) {
        printf("QT Clustering Benchmark\n");
        printf("Number of points: %d\n", num_points);
        printf("Distance threshold: %.2f\n", threshold);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    MPI_Comm local;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local);
    int localRank, devices;
    MPI_Comm_rank(local, &localRank);
    MPI_Comm_free(&local);
    checkCuda(cudaGetDeviceCount(&devices));
    if (!devices) checkCuda(cudaErrorNoDevice);
    checkCuda(cudaSetDevice(localRank % devices));
    checkCuda(cudaFree(nullptr));

    // Generate synthetic data
    std::vector<Point> points(num_points);
    if (!rank) generateSyntheticData(points, num_points);
    MPI_Bcast(points.data(), num_points * 2, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Barrier(MPI_COMM_WORLD);
    
    // Perform QT clustering
    auto cluster_start = std::chrono::high_resolution_clock::now();
    
    const std::vector<Cluster> clusters = qtClustering(points, threshold, rank, ranks);
    auto cluster_end = std::chrono::high_resolution_clock::now();
    const double local_cluster_time = std::chrono::duration<double, std::milli>(
        cluster_end - cluster_start).count();
    double cluster_time = 0.0;
    MPI_Reduce(&local_cluster_time, &cluster_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank) return 0;
    
    printf("Clustering time: %.3f ms\n", cluster_time);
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
