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
#include <numeric>
#include <type_traits>
#include <utility>
#include <climits>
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
        // For N <= 30 the original generator could loop forever.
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
inline double distance(const Point& p1, const Point& p2) {
    double dx = p1.x - p2.x;
    double dy = p1.y - p2.y;
    return std::sqrt(dx * dx + dy * dy);
}

static void checkCuda(cudaError_t result) {
    if (result != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(result));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

template<class T>
struct DeviceArray {
    T* data = nullptr;
    explicit DeviceArray(size_t count) {
        if (count) checkCuda(cudaMalloc(&data, count * sizeof(T)));
    }
    explicit DeviceArray(const std::vector<T>& src) : DeviceArray(src.size()) {
        if (data) checkCuda(cudaMemcpy(data, src.data(), src.size() * sizeof(T),
                                        cudaMemcpyHostToDevice));
    }
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
    ~DeviceArray() { if (data) cudaFree(data); }
};

// Every candidate must be within threshold of its seed. Search only the
// corresponding x interval and pack the local neighborhoods into CSR rows.
struct Neighborhoods {
    std::vector<size_t> offsets;
    std::vector<int> indices;
    int widest = 0;

    Neighborhoods(const std::vector<Point>& points, double threshold,
                  int rank, int ranks, int rows) : offsets(rows + 1) {
        std::vector<int> order(points.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return points[a].x < points[b].x;
        });
        const int threads = std::min(omp_get_max_threads(), 2 + rows / 256);
        #pragma omp parallel num_threads(threads)
        {
            // Count first, then fill disjoint rows without locks.
            for (int pass = 0; pass < 2; ++pass) {
                #pragma omp for schedule(dynamic, 32)
                for (int row = 0; row < rows; ++row) {
                    const int seed = rank + row * ranks;
                    const Point p = points[seed];
                    auto first = std::lower_bound(order.begin(), order.end(), p.x,
                        [&](int id, double x) { return x - points[id].x > threshold; });
                    size_t count = 0;
                    for (auto it = first; it != order.end(); ++it) {
                        const int id = *it;
                        if (points[id].x - p.x > threshold) break;
                        if (id == seed || distance(p, points[id]) < threshold) {
                            if (pass) indices[offsets[row] + count] = id;
                            ++count;
                        }
                    }
                    if (!pass) offsets[row + 1] = count;
                }
                #pragma omp single
                if (!pass) {
                    for (int i = 1; i <= rows; ++i) {
                        widest = std::max(widest, static_cast<int>(offsets[i]));
                        offsets[i] += offsets[i - 1];
                    }
                    indices.resize(offsets.back());
                }
            }
        }
    }
};

struct Choice {
    double diameter;
    int id;
    __device__ void consider(double d, int i) {
        if (d < diameter || (d == diameter && i < id)) {
            diameter = d;
            id = i;
        }
    }
    __device__ void reduceWarp() {
        for (int step = 16; step; step >>= 1) {
            double d = __shfl_xor_sync(0xffffffff, diameter, step);
            int i = __shfl_xor_sync(0xffffffff, id, step);
            consider(d, i);
        }
    }
};

using Score = unsigned long long;

// One block owns a seed. A cached greedy sequence stays optimal until a
// selected member disappears, since deleting losing choices cannot change it.
template<int Threads>
__global__ void evaluate(const Point* points, double threshold, int rank, int ranks,
                         const size_t* offsets, const int* neighbors,
                         const unsigned char* removed, int* members, int* sizes,
                         double* scratch, Score* best) {
    const int row = blockIdx.x;
    const int seed = rank + row * ranks;
    if (removed[seed]) return;
    const size_t start = offsets[row];
    const int width = offsets[row + 1] - start;
    const int tid = threadIdx.x;
    members += start;
    neighbors += start;
    int size = sizes[row];
    bool dirty = size == 0;
    for (int i = tid; i < size; i += Threads)
        dirty |= removed[members[i]] != 0;

    if (__syncthreads_or(dirty)) {
        extern __shared__ double sharedMax[];
        __shared__ Choice winners[Threads / 32];
        double* maxima = scratch ? scratch + start : sharedMax;
        int last = seed;
        size = 0;
        do {
            if (tid == 0) members[size] = last;
            const Point p = points[last];
            Choice next{threshold, INT_MAX};
            for (int i = tid; i < width; i += Threads) {
                const int id = neighbors[i];
                double d = size ? maxima[i] : (removed[id] ? threshold : 0.0);
                if (id == last) d = threshold;
                if (d < threshold) {
                    // Only the newest member can increase this maximum.
                    const double dx = points[id].x - p.x;
                    const double dy = points[id].y - p.y;
                    const double squared = dx * dx + dy * dy;
                    // Round the bound down so skipping a square root can
                    // never hide an increase in the rounded distance.
                    if (squared > __dmul_rd(d, d)) d = sqrt(squared);
                    if (d < threshold) next.consider(d, id);
                }
                maxima[i] = d;
            }
            next.reduceWarp();
            if constexpr (Threads > 32) {
                if (tid % 32 == 0) winners[tid / 32] = next;
                __syncthreads();
                next = winners[tid % (Threads / 32)];
                next.reduceWarp();
                __syncthreads();
            }
            ++size;
            last = next.id;
        } while (last != INT_MAX && size < width);
        if (tid == 0) sizes[row] = size;
    }
    // A larger cardinality wins, then the smaller original seed index.
    if (tid == 0) atomicMax(best, (Score(size) << 32) | unsigned(INT_MAX - seed));
}

__global__ void markRemoved(unsigned char* removed, const int* ids, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) removed[ids[i]] = 1;
}

std::vector<Cluster> qtClustering(const std::vector<Point>& points, double threshold,
                                  int rank, int ranks) {
    const int n = points.size();
    // Cyclic distribution spreads the generated groups across GPUs.
    const int rows = n / ranks + (rank < n % ranks);
    Neighborhoods graph(points, threshold, rank, ranks, rows);
    DeviceArray<Point> coords(points);
    DeviceArray<size_t> offsets(graph.offsets);
    DeviceArray<int> neighbors(graph.indices), members(graph.indices.size()), sizes(rows);
    DeviceArray<unsigned char> removed(n);
    DeviceArray<Score> best(1);
    DeviceArray<int> selected(n);
    // Keep per-seed maxima on chip except for very wide neighborhoods.
    const size_t shared = graph.widest <= 4096 ? graph.widest * sizeof(double) : 0;
    DeviceArray<double> scratch(shared ? 0 : graph.indices.size());
    std::vector<int>().swap(graph.indices);
    checkCuda(cudaMemset(removed.data, 0, n));
    if (rows) checkCuda(cudaMemset(sizes.data, 0, rows * sizeof(int)));

    std::vector<Cluster> clusters;
    std::vector<unsigned char> assigned(rank == 0 ? n : 0);
    int remaining = n;
    while (remaining) {
        Score score = 0;
        if (rows) {
            checkCuda(cudaMemset(best.data, 0, sizeof(Score)));
            auto launch = [&](auto blockSize) {
                constexpr int threads = decltype(blockSize)::value;
                evaluate<threads><<<rows, threads, shared>>>(
                    coords.data, threshold, rank, ranks, offsets.data, neighbors.data,
                    removed.data, members.data, sizes.data, scratch.data, best.data);
            };
            if (graph.widest <= 1024) launch(std::integral_constant<int, 32>{});
            else launch(std::integral_constant<int, 128>{});
            checkCuda(cudaGetLastError());
            checkCuda(cudaMemcpy(&score, best.data, sizeof(score), cudaMemcpyDeviceToHost));
        }
        MPI_Allreduce(MPI_IN_PLACE, &score, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
        const int size = score >> 32;
        const int seed = INT_MAX - static_cast<int>(score & 0xffffffffu);
        if (size == 1) {
            // No pair remains within threshold. All remaining seeds tie.
            if (rank == 0)
                for (int i = 0; i < n; ++i)
                    if (!assigned[i]) clusters.push_back({{i}, i});
            break;
        }
        const int owner = seed % ranks;
        std::vector<int> ids(size);
        if (rank == owner)
            checkCuda(cudaMemcpy(ids.data(), members.data + graph.offsets[seed / ranks],
                                 size * sizeof(int), cudaMemcpyDeviceToHost));
        MPI_Bcast(ids.data(), size, MPI_INT, owner, MPI_COMM_WORLD);
        remaining -= size;
        if (remaining && rows) {
            checkCuda(cudaMemcpy(selected.data, ids.data(), size * sizeof(int), cudaMemcpyHostToDevice));
            markRemoved<<<(size + 127) / 128, 128>>>(removed.data, selected.data, size);
            checkCuda(cudaGetLastError());
        }
        if (rank == 0) {
            for (int id : ids) assigned[id] = 1;
            clusters.push_back({std::move(ids), seed});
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
            if (rank == 0) printUsage(argv[0]);
            return 0;
        } else {
            if (rank == 0) printf("Unknown option: %s\n", argv[i]);
            if (rank == 0) printUsage(argv[0]);
            return 1;
        }
    }
    
    if (num_points <= 0 || threshold <= 0.0) {
        if (rank == 0)
            printf("Error: Invalid parameters (num_points=%d, threshold=%.2f)\n",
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
        fprintf(stderr, "No CUDA device available on rank %d\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    checkCuda(cudaSetDevice(localRank % devices));
    checkCuda(cudaFree(nullptr));

    if (rank == 0) {
        printf("QT Clustering Benchmark\n");
        printf("Number of points: %d\n", num_points);
        printf("Distance threshold: %.2f\n", threshold);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // Generate synthetic data
    std::vector<Point> points(num_points);
    if (rank == 0) generateSyntheticData(points, num_points);
    MPI_Datatype pointType;
    MPI_Type_contiguous(2, MPI_DOUBLE, &pointType);
    MPI_Type_commit(&pointType);
    MPI_Bcast(points.data(), num_points, pointType, 0, MPI_COMM_WORLD);
    MPI_Type_free(&pointType);
    
    // Perform QT clustering
    auto cluster_start = std::chrono::high_resolution_clock::now();
    
    const std::vector<Cluster> clusters = qtClustering(points, threshold, rank, ranks);
    auto cluster_end = std::chrono::high_resolution_clock::now();
    const double local_time_sec = std::chrono::duration<double>(cluster_end - cluster_start).count();
    double time_sec = 0.0;
    MPI_Reduce(&local_time_sec, &time_sec, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank != 0) return 0;
    
    auto cluster_time = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::duration<double>(time_sec));
    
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
