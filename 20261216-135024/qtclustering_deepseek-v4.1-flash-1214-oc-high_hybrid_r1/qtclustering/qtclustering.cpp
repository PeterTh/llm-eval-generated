// QT Clustering Benchmark - Hybrid MPI + OpenMP + CUDA Version
//
// QT (Quality Threshold) clustering is an algorithm that builds clusters
// by starting with a seed point and iteratively adding the closest point
// that maintains the cluster's diameter below a threshold.

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include <cuda_runtime.h>
#include <mpi.h>
#include <omp.h>

#include "../common/results_output.hpp"

static const double MAX_WIDTH = 20.0;
static const double MAX_HEIGHT = 20.0;
static const int BLOCK_THREADS = 256;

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

// Find the closest unclustered point to the current cluster that maintains diameter < threshold
// Returns -1 if no such point exists
int findClosestPoint(const std::vector<int>& cluster_members,
                     const std::vector<unsigned char>& clustered,
                     const std::vector<unsigned char>& in_cluster,
                     const std::vector<Point>& points,
                     const double threshold,
                     const int point_count) {
    int closest_point = -1;
    double min_diameter = std::numeric_limits<double>::max();

    // Try each unclustered point as a candidate
    for (int candidate = 0; candidate < point_count; ++candidate) {
        // Skip if already clustered or already in this cluster
        if (clustered[candidate] || in_cluster[candidate]) continue;

        // Calculate the maximum distance from candidate to all cluster members
        double max_dist = 0.0;
        for (size_t i = 0; i < cluster_members.size(); ++i) {
            const int member = cluster_members[i];
            const double dist = distance(points[candidate], points[member]);
            max_dist = std::max(max_dist, dist);
        }

        // If adding this point keeps diameter below threshold and is better than current best
        if (max_dist < threshold && max_dist < min_diameter) {
            min_diameter = max_dist;
            closest_point = candidate;
        }
    }

    return closest_point;
}

// Generate a candidate cluster starting from a seed point
// Returns the cardinality (size) of the cluster
int generateCandidateCluster(const int seed_point,
                              const std::vector<unsigned char>& clustered,
                              const std::vector<Point>& points,
                              const double threshold,
                              const int point_count,
                              std::vector<int>* cluster_members = nullptr) {
    std::vector<unsigned char> in_cluster(point_count, 0);
    std::vector<int> members;

    // Add seed point
    in_cluster[seed_point] = 1;
    members.push_back(seed_point);

    // Iteratively add closest points
    while (static_cast<int>(members.size()) < point_count) {
        // Find closest point to current cluster that maintains diameter < threshold
        const int closest = findClosestPoint(members, clustered, in_cluster, points,
                                             threshold, point_count);

        if (closest < 0) break; // No more points can be added

        in_cluster[closest] = 1;
        members.push_back(closest);
    }

    // Copy members if requested
    if (cluster_members) {
        *cluster_members = members;
    }

    return static_cast<int>(members.size());
}

static void checkCuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(err));
        std::abort();
    }
}

template <bool USE_SHARED>
__global__ void qtEvaluateSeedsKernel(const double* __restrict__ px,
                                      const double* __restrict__ py,
                                      const unsigned char* __restrict__ clustered,
                                      const int* __restrict__ seeds,
                                      const int seed_start,
                                      const int seed_end,
                                      const double threshold,
                                      const int n,
                                      int* __restrict__ out_card,
                                      int* __restrict__ global_members,
                                      unsigned char* __restrict__ global_flags) {
    extern __shared__ unsigned char dyn_smem[];
    int* members;
    unsigned char* in_cluster;
    if constexpr (USE_SHARED) {
        members = reinterpret_cast<int*>(dyn_smem);
        const size_t off = ((static_cast<size_t>(n) * sizeof(int)) + 15u) & ~static_cast<size_t>(15u);
        in_cluster = dyn_smem + off;
    } else {
        const size_t bid = static_cast<size_t>(blockIdx.x);
        members = global_members + bid * static_cast<size_t>(n);
        in_cluster = global_flags + bid * static_cast<size_t>(n);
    }

    __shared__ double s_dist[BLOCK_THREADS];
    __shared__ int s_idx[BLOCK_THREADS];
    __shared__ int s_chosen;

    const int tid = threadIdx.x;
    const int bdim = blockDim.x;
    const double INF = 1.7976931348623157e308;

    for (int pos = seed_start + static_cast<int>(blockIdx.x); pos < seed_end; pos += static_cast<int>(gridDim.x)) {
        const int seed = seeds[pos];
        __syncthreads();

        for (int i = tid; i < n; i += bdim) {
            in_cluster[i] = (i == seed) ? 1 : 0;
        }
        if (tid == 0) {
            members[0] = seed;
        }
        int k = 1;
        __syncthreads();

        while (k < n) {
            double local_best = INF;
            int local_idx = INT_MAX;

            for (int cand = tid; cand < n; cand += bdim) {
                if (clustered[cand] || in_cluster[cand]) continue;

                const double cx = px[cand];
                const double cy = py[cand];
                double max_dist = 0.0;
                bool prune = false;
                for (int j = 0; j < k; ++j) {
                    const int m = members[j];
                    const double dx = cx - px[m];
                    const double dy = cy - py[m];
                    const double dist = sqrt(dx * dx + dy * dy);
                    if (dist > max_dist) max_dist = dist;
                    if (max_dist >= threshold || max_dist >= local_best) {
                        prune = true;
                        break;
                    }
                }
                if (prune) continue;
                if (max_dist < local_best || (max_dist == local_best && cand < local_idx)) {
                    local_best = max_dist;
                    local_idx = cand;
                }
            }

            s_dist[tid] = local_best;
            s_idx[tid] = local_idx;
            __syncthreads();

            for (int stride = bdim / 2; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    const double d2 = s_dist[tid + stride];
                    const int i2 = s_idx[tid + stride];
                    const double d1 = s_dist[tid];
                    const int i1 = s_idx[tid];
                    if (d2 < d1 || (d2 == d1 && i2 < i1)) {
                        s_dist[tid] = d2;
                        s_idx[tid] = i2;
                    }
                }
                __syncthreads();
            }

            if (tid == 0) {
                const int w = s_idx[0];
                s_chosen = (w != INT_MAX && s_dist[0] < threshold) ? w : -1;
            }
            __syncthreads();

            const int chosen = s_chosen;
            if (chosen < 0) break;
            if (tid == 0) {
                members[k] = chosen;
                in_cluster[chosen] = 1;
            }
            __syncthreads();
            ++k;
        }

        if (tid == 0) {
            out_card[seed] = k;
        }
        __syncthreads();
    }
}

struct DeviceWorkspace {
    int device = 0;
    int n = 0;
    double* px = nullptr;
    double* py = nullptr;
    unsigned char* clustered = nullptr;
    int* seeds = nullptr;
    int* card = nullptr;
    int* global_members = nullptr;
    unsigned char* global_flags = nullptr;
    int max_global_blocks = 0;
    bool use_shared = true;
    int dynamic_smem = 0;
    std::vector<cudaStream_t> streams;
};

static void initDeviceWorkspace(DeviceWorkspace& ws,
                                int device,
                                const std::vector<Point>& points,
                                const std::vector<unsigned char>& clustered,
                                int max_threads) {
    ws.device = device;
    ws.n = static_cast<int>(points.size());
    checkCuda(cudaSetDevice(device), "cudaSetDevice");

    std::vector<double> hx(ws.n), hy(ws.n);
    for (int i = 0; i < ws.n; ++i) {
        hx[i] = points[i].x;
        hy[i] = points[i].y;
    }

    checkCuda(cudaMalloc(&ws.px, static_cast<size_t>(ws.n) * sizeof(double)), "cudaMalloc px");
    checkCuda(cudaMalloc(&ws.py, static_cast<size_t>(ws.n) * sizeof(double)), "cudaMalloc py");
    checkCuda(cudaMalloc(&ws.clustered, static_cast<size_t>(ws.n) * sizeof(unsigned char)), "cudaMalloc clustered");
    checkCuda(cudaMalloc(&ws.seeds, static_cast<size_t>(ws.n) * sizeof(int)), "cudaMalloc seeds");
    checkCuda(cudaMalloc(&ws.card, static_cast<size_t>(ws.n) * sizeof(int)), "cudaMalloc card");

    checkCuda(cudaMemcpy(ws.px, hx.data(), static_cast<size_t>(ws.n) * sizeof(double), cudaMemcpyHostToDevice), "copy px");
    checkCuda(cudaMemcpy(ws.py, hy.data(), static_cast<size_t>(ws.n) * sizeof(double), cudaMemcpyHostToDevice), "copy py");
    checkCuda(cudaMemcpy(ws.clustered, clustered.data(), static_cast<size_t>(ws.n) * sizeof(unsigned char), cudaMemcpyHostToDevice), "copy clustered");

    cudaDeviceProp prop;
    checkCuda(cudaGetDeviceProperties(&prop, device), "cudaGetDeviceProperties");

    const size_t aligned = ((static_cast<size_t>(ws.n) * sizeof(int)) + 15u) & ~static_cast<size_t>(15u);
    const size_t needed = aligned + static_cast<size_t>(ws.n);
    const size_t optin = static_cast<size_t>(prop.sharedMemPerBlockOptin);
    const size_t static_smem = sizeof(double) * BLOCK_THREADS + sizeof(int) * BLOCK_THREADS + sizeof(int);

    if (needed + static_smem <= optin) {
        ws.use_shared = true;
        ws.dynamic_smem = static_cast<int>(needed);
        checkCuda(cudaFuncSetAttribute(qtEvaluateSeedsKernel<true>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       ws.dynamic_smem),
                  "cudaFuncSetAttribute");
    } else {
        ws.use_shared = false;
        ws.dynamic_smem = 0;
        const size_t per_block = static_cast<size_t>(ws.n) * (sizeof(int) + sizeof(unsigned char));
        int max_blocks = std::min(ws.n, 512);
        const size_t budget = 128ull * 1024ull * 1024ull;
        if (per_block > 0) {
            const int fit = static_cast<int>(budget / per_block);
            max_blocks = std::max(1, std::min(max_blocks, fit));
        }
        ws.max_global_blocks = max_blocks;
        checkCuda(cudaMalloc(&ws.global_members, static_cast<size_t>(max_blocks) * ws.n * sizeof(int)), "cudaMalloc gmembers");
        checkCuda(cudaMalloc(&ws.global_flags, static_cast<size_t>(max_blocks) * ws.n * sizeof(unsigned char)), "cudaMalloc gflags");
    }

    ws.streams.resize(static_cast<size_t>(max_threads));
    for (int t = 0; t < max_threads; ++t) {
        checkCuda(cudaStreamCreateWithFlags(&ws.streams[t], cudaStreamNonBlocking), "cudaStreamCreate");
    }
}

static void destroyDeviceWorkspace(DeviceWorkspace& ws) {
    checkCuda(cudaSetDevice(ws.device), "cudaSetDevice destroy");
    for (auto s : ws.streams) {
        if (s) cudaStreamDestroy(s);
    }
    if (ws.px) cudaFree(ws.px);
    if (ws.py) cudaFree(ws.py);
    if (ws.clustered) cudaFree(ws.clustered);
    if (ws.seeds) cudaFree(ws.seeds);
    if (ws.card) cudaFree(ws.card);
    if (ws.global_members) cudaFree(ws.global_members);
    if (ws.global_flags) cudaFree(ws.global_flags);
}

// Main QT clustering algorithm
std::vector<Cluster> qtClustering(const std::vector<Point>& points,
                                  const double threshold,
                                  DeviceWorkspace& ws,
                                  const int mpi_rank,
                                  const int mpi_size) {
    const int N = static_cast<int>(points.size());
    std::vector<unsigned char> clustered(N, 0);
    std::vector<int> unclustered_indices;
    std::vector<Cluster> clusters;

    // Initialize unclustered indices
    for (int i = 0; i < N; ++i) {
        unclustered_indices.push_back(i);
    }

    std::vector<int> local_seeds;
    local_seeds.reserve(N);
    std::vector<int> host_card(N, 0);

    // Main clustering loop
    while (!unclustered_indices.empty()) {
        local_seeds.clear();
        for (size_t i = 0; i < unclustered_indices.size(); ++i) {
            if (static_cast<int>(i % static_cast<size_t>(mpi_size)) == mpi_rank) {
                local_seeds.push_back(unclustered_indices[i]);
            }
        }

        int local_card = 0;
        int local_seed = INT_MAX;

        if (!local_seeds.empty()) {
            const int S = static_cast<int>(local_seeds.size());
            checkCuda(cudaSetDevice(ws.device), "cudaSetDevice iterate");
            checkCuda(cudaMemcpy(ws.clustered, clustered.data(),
                                 static_cast<size_t>(N) * sizeof(unsigned char),
                                 cudaMemcpyHostToDevice), "copy clustered iter");
            checkCuda(cudaMemcpy(ws.seeds, local_seeds.data(),
                                 static_cast<size_t>(S) * sizeof(int),
                                 cudaMemcpyHostToDevice), "copy seeds");

            const int max_threads = static_cast<int>(ws.streams.size());
            int nthreads = std::min(max_threads, S);
            if (nthreads < 1) nthreads = 1;

#pragma omp parallel num_threads(nthreads)
            {
                const int tid = omp_get_thread_num();
                const int nt = omp_get_num_threads();
                cudaSetDevice(ws.device);

                const int chunk = (S + nt - 1) / nt;
                const int begin = std::min(tid * chunk, S);
                const int end = std::min(begin + chunk, S);

                if (begin < end) {
                    const int cnt = end - begin;
                    cudaStream_t stream = ws.streams[tid];
                    if (ws.use_shared) {
                        qtEvaluateSeedsKernel<true><<<cnt, BLOCK_THREADS, ws.dynamic_smem, stream>>>(
                            ws.px, ws.py, ws.clustered, ws.seeds, begin, end,
                            threshold, N, ws.card, nullptr, nullptr);
                    } else {
                        const int grid = std::min(cnt, ws.max_global_blocks);
                        qtEvaluateSeedsKernel<false><<<grid, BLOCK_THREADS, 0, stream>>>(
                            ws.px, ws.py, ws.clustered, ws.seeds, begin, end,
                            threshold, N, ws.card, ws.global_members, ws.global_flags);
                    }
                    checkCuda(cudaGetLastError(), "kernel launch");
                    checkCuda(cudaStreamSynchronize(stream), "kernel sync");
                }
            }

            checkCuda(cudaSetDevice(ws.device), "cudaSetDevice after parallel");
            checkCuda(cudaMemcpy(host_card.data(), ws.card,
                                 static_cast<size_t>(N) * sizeof(int),
                                 cudaMemcpyDeviceToHost), "copy card");

            for (int seed : local_seeds) {
                const int c = host_card[seed];
                if (c > local_card || (c == local_card && seed < local_seed)) {
                    local_card = c;
                    local_seed = seed;
                }
            }
        }

        uint64_t local_key = 0;
        if (local_card > 0) {
            local_key = (static_cast<uint64_t>(static_cast<uint32_t>(local_card)) << 32) |
                        static_cast<uint64_t>(0xFFFFFFFFu - static_cast<uint32_t>(local_seed));
        }
        uint64_t global_key = 0;
        MPI_Allreduce(&local_key, &global_key, 1, MPI_UINT64_T, MPI_MAX, MPI_COMM_WORLD);

        const int global_card = static_cast<int>(global_key >> 32);
        const int best_seed = static_cast<int>(0xFFFFFFFFu - static_cast<uint32_t>(global_key & 0xFFFFFFFFu));

        std::vector<int> best_cluster_members;
        int member_count = 0;
        if (mpi_rank == 0) {
            if (global_card > 0 && best_seed >= 0 && best_seed < N) {
                generateCandidateCluster(best_seed, clustered, points, threshold, N, &best_cluster_members);
            }
            member_count = static_cast<int>(best_cluster_members.size());
        }
        MPI_Bcast(&member_count, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (mpi_rank != 0) {
            best_cluster_members.resize(static_cast<size_t>(member_count));
        }
        if (member_count > 0) {
            MPI_Bcast(best_cluster_members.data(), member_count, MPI_INT, 0, MPI_COMM_WORLD);
        }

        // If we found a cluster, add it
        if (best_seed >= 0 && member_count > 0) {
            Cluster cluster;
            cluster.seed_point = best_seed;
            cluster.members = best_cluster_members;
            clusters.push_back(cluster);

            // Mark all members as clustered
            for (int member : best_cluster_members) {
                clustered[member] = 1;
            }

            // Remove clustered points from unclustered list
            unclustered_indices.erase(
                std::remove_if(unclustered_indices.begin(), unclustered_indices.end(),
                              [&clustered](int idx) { return clustered[idx] != 0; }),
                unclustered_indices.end()
            );
        } else {
            // No more clusters can be formed
            break;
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

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int mpi_rank = 0;
    int mpi_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);

    int local_rank = mpi_rank;
    MPI_Comm local_comm = MPI_COMM_NULL;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &local_comm);
    MPI_Comm_rank(local_comm, &local_rank);

    int num_points = 1000;
    double threshold = 2.0;
    bool validate = false;
    bool printResults = false;
    int exit_code = 0;
    bool early_exit = false;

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
            if (mpi_rank == 0) printUsage(argv[0]);
            early_exit = true;
            break;
        } else {
            if (mpi_rank == 0) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            exit_code = 1;
            early_exit = true;
            break;
        }
    }

    if (!early_exit && (num_points <= 0 || threshold <= 0.0)) {
        if (mpi_rank == 0) {
            printf("Error: Invalid parameters (num_points=%d, threshold=%.2f)\n",
                   num_points, threshold);
        }
        exit_code = 1;
        early_exit = true;
    }

    if (early_exit) {
        if (local_comm != MPI_COMM_NULL) MPI_Comm_free(&local_comm);
        MPI_Finalize();
        return exit_code;
    }

    int device_count = 0;
    cudaError_t dev_err = cudaGetDeviceCount(&device_count);
    if (dev_err != cudaSuccess || device_count <= 0) {
        if (mpi_rank == 0) {
            fprintf(stderr, "CUDA error: no usable GPU available\n");
        }
        if (local_comm != MPI_COMM_NULL) MPI_Comm_free(&local_comm);
        MPI_Finalize();
        return 1;
    }
    const int device = local_rank % device_count;

    int max_threads = omp_get_max_threads();
    omp_set_dynamic(0);
    if (max_threads < 1) max_threads = 1;

    if (mpi_rank == 0) {
        printf("QT Clustering Benchmark\n");
        printf("Number of points: %d\n", num_points);
        printf("Distance threshold: %.2f\n", threshold);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // Generate synthetic data
    std::vector<Point> points(num_points);
    generateSyntheticData(points, num_points);

    std::vector<unsigned char> clustered_init(num_points, 0);
    DeviceWorkspace ws;
    initDeviceWorkspace(ws, device, points, clustered_init, max_threads);

    MPI_Barrier(MPI_COMM_WORLD);
    // Perform QT clustering
    auto cluster_start = std::chrono::high_resolution_clock::now();

    const std::vector<Cluster> clusters = qtClustering(points, threshold, ws, mpi_rank, mpi_size);

    MPI_Barrier(MPI_COMM_WORLD);
    auto cluster_end = std::chrono::high_resolution_clock::now();
    const long local_cluster_time = std::chrono::duration_cast<std::chrono::milliseconds>(
        cluster_end - cluster_start).count();
    long max_cluster_time = 0;
    MPI_Reduce(&local_cluster_time, &max_cluster_time, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    auto cluster_time = std::chrono::milliseconds(max_cluster_time);

    if (mpi_rank == 0) {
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
                exit_code = 0;
            } else {
                printf("Validation: FAILED\n");
                exit_code = 1;
            }
        }
    }

    int global_exit_code = exit_code;
    MPI_Bcast(&global_exit_code, 1, MPI_INT, 0, MPI_COMM_WORLD);

    destroyDeviceWorkspace(ws);
    if (local_comm != MPI_COMM_NULL) MPI_Comm_free(&local_comm);
    MPI_Finalize();
    return global_exit_code;
}
