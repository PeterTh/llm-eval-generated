// QT Clustering Benchmark - CUDA Parallelized Version
//
// QT (Quality Threshold) clustering is an algorithm that builds clusters
// by starting with a seed point and iteratively adding the closest point
// that maintains the cluster's diameter below a threshold.

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include <cuda_runtime.h>

#include "../common/results_output.hpp"

static const double MAX_WIDTH = 20.0;
static const double MAX_HEIGHT = 20.0;
static constexpr double DIST_INF = 1.7976931348623157e308;
static const int BLOCK_SIZE = 256;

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

__device__ __forceinline__ double deviceDistance(double x1, double y1, double x2, double y2) {
    const double dx = x1 - x2;
    const double dy = y1 - y2;
    return __dsqrt_rn(__fma_rn(dx, dx, dy * dy));
}

template <bool MATRIX>
__device__ int buildCandidateCluster(const double* __restrict__ px,
                                     const double* __restrict__ py,
                                     const double* __restrict__ distMat,
                                     const int N,
                                     const double threshold,
                                     const unsigned char* clustered,
                                     const int seed,
                                     double* max_dist,
                                     int* out_members,
                                     const int out_base) {
    const int tid = threadIdx.x;
    const int bdim = blockDim.x;

    if constexpr (MATRIX) {
        const double* row = distMat + static_cast<size_t>(seed) * N;
        for (int j = tid; j < N; j += bdim) {
            if (j == seed || clustered[j]) {
                max_dist[j] = DIST_INF;
            } else {
                max_dist[j] = row[j];
            }
        }
    } else {
        const double sx = px[seed];
        const double sy = py[seed];
        for (int j = tid; j < N; j += bdim) {
            if (j == seed || clustered[j]) {
                max_dist[j] = DIST_INF;
            } else {
                max_dist[j] = deviceDistance(px[j], py[j], sx, sy);
            }
        }
    }

    int count = 1;
    if (out_members != nullptr && tid == 0) {
        out_members[out_base] = seed;
    }
    __syncthreads();

    __shared__ double red_d[8];
    __shared__ int red_i[8];
    __shared__ int sel_idx;

    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int num_warps = bdim >> 5;
    const unsigned int full_mask = 0xffffffffu;

    for (;;) {
        double best_d = threshold;
        int best_j = -1;

        for (int j = tid; j < N; j += bdim) {
            const double d = max_dist[j];
            if (d < threshold) {
                if (d < best_d || (d == best_d && (best_j < 0 || j < best_j))) {
                    best_d = d;
                    best_j = j;
                }
            }
        }

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const double od = __shfl_down_sync(full_mask, best_d, offset);
            const int oj = __shfl_down_sync(full_mask, best_j, offset);
            if (od < best_d || (od == best_d && oj >= 0 && (best_j < 0 || oj < best_j))) {
                best_d = od;
                best_j = oj;
            }
        }

        if (lane == 0) {
            red_d[warp] = best_d;
            red_i[warp] = best_j;
        }
        __syncthreads();

        if (warp == 0) {
            double wd = (lane < num_warps) ? red_d[lane] : threshold;
            int wi = (lane < num_warps) ? red_i[lane] : -1;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                const double od = __shfl_down_sync(full_mask, wd, offset);
                const int oi = __shfl_down_sync(full_mask, wi, offset);
                if (od < wd || (od == wd && oi >= 0 && (wi < 0 || oi < wi))) {
                    wd = od;
                    wi = oi;
                }
            }
            if (lane == 0) {
                sel_idx = wi;
            }
        }
        __syncthreads();

        const int chosen = sel_idx;
        if (chosen < 0) {
            break;
        }

        if (out_members != nullptr && tid == 0) {
            out_members[out_base + count] = chosen;
        }
        ++count;

        if constexpr (MATRIX) {
            const double* row = distMat + static_cast<size_t>(chosen) * N;
            for (int j = tid; j < N; j += bdim) {
                if (j == chosen) {
                    max_dist[j] = DIST_INF;
                } else {
                    const double cur = max_dist[j];
                    if (cur < DIST_INF) {
                        const double d = row[j];
                        if (d > cur) {
                            max_dist[j] = d;
                        }
                    }
                }
            }
        } else {
            const double cx = px[chosen];
            const double cy = py[chosen];
            for (int j = tid; j < N; j += bdim) {
                if (j == chosen) {
                    max_dist[j] = DIST_INF;
                } else {
                    const double cur = max_dist[j];
                    if (cur < DIST_INF) {
                        const double d = deviceDistance(px[j], py[j], cx, cy);
                        if (d > cur) {
                            max_dist[j] = d;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    return count;
}

__global__ void distanceMatrixKernel(const double* __restrict__ px,
                                     const double* __restrict__ py,
                                     double* __restrict__ distMat,
                                     const int N) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = blockIdx.y;
    if (j < N) {
        distMat[static_cast<size_t>(i) * N + j] = deviceDistance(px[i], py[i], px[j], py[j]);
    }
}

template <bool SHARED, bool MATRIX>
__global__ void candidateCardinalitiesKernel(const double* __restrict__ px,
                                             const double* __restrict__ py,
                                             const double* __restrict__ distMat,
                                             const int N,
                                             const double threshold,
                                             const unsigned char* __restrict__ clustered,
                                             const int* __restrict__ active,
                                             int* __restrict__ cards,
                                             double* __restrict__ workspace,
                                             const int seed_base) {
    extern __shared__ double smem[];
    const int pos = seed_base + static_cast<int>(blockIdx.x);
    const int seed = active[pos];
    double* max_dist;
    if constexpr (SHARED) {
        max_dist = smem;
    } else {
        max_dist = workspace + static_cast<size_t>(blockIdx.x) * N;
    }
    const int count = buildCandidateCluster<MATRIX>(px, py, distMat, N, threshold,
                                                    clustered, seed, max_dist, nullptr, 0);
    if (threadIdx.x == 0) {
        cards[pos] = count;
    }
}

__global__ void findBestKernel(const int* __restrict__ cards,
                               const int active_count,
                               const int* __restrict__ active,
                               int* __restrict__ bestInfo) {
    __shared__ int red_c[8];
    __shared__ int red_p[8];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int num_warps = blockDim.x >> 5;
    const unsigned int full_mask = 0xffffffffu;

    int best_card = -1;
    int best_pos = INT_MAX;

    for (int p = tid; p < active_count; p += blockDim.x) {
        const int c = cards[p];
        if (c > best_card || (c == best_card && p < best_pos)) {
            best_card = c;
            best_pos = p;
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const int oc = __shfl_down_sync(full_mask, best_card, offset);
        const int op = __shfl_down_sync(full_mask, best_pos, offset);
        if (oc > best_card || (oc == best_card && op < best_pos)) {
            best_card = oc;
            best_pos = op;
        }
    }

    if (lane == 0) {
        red_c[warp] = best_card;
        red_p[warp] = best_pos;
    }
    __syncthreads();

    if (warp == 0) {
        int wc = (lane < num_warps) ? red_c[lane] : -1;
        int wp = (lane < num_warps) ? red_p[lane] : INT_MAX;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const int oc = __shfl_down_sync(full_mask, wc, offset);
            const int op = __shfl_down_sync(full_mask, wp, offset);
            if (oc > wc || (oc == wc && op < wp)) {
                wc = oc;
                wp = op;
            }
        }
        if (lane == 0) {
            bestInfo[0] = (wp < active_count) ? active[wp] : -1;
            bestInfo[1] = wc;
        }
    }
}

template <bool SHARED, bool MATRIX>
__global__ void recomputeBestKernel(const double* __restrict__ px,
                                    const double* __restrict__ py,
                                    const double* __restrict__ distMat,
                                    const int N,
                                    const double threshold,
                                    unsigned char* clustered,
                                    const int* __restrict__ bestInfo,
                                    const int out_base,
                                    const int cluster_idx,
                                    int* __restrict__ out_members,
                                    int* __restrict__ cluster_sizes,
                                    int* __restrict__ cluster_seeds,
                                    double* __restrict__ workspace) {
    extern __shared__ double smem[];
    double* max_dist;
    if constexpr (SHARED) {
        max_dist = smem;
    } else {
        max_dist = workspace;
    }
    const int seed = bestInfo[0];
    const int count = buildCandidateCluster<MATRIX>(px, py, distMat, N, threshold,
                                                    clustered, seed, max_dist,
                                                    out_members, out_base);
    if (threadIdx.x == 0) {
        cluster_sizes[cluster_idx] = count;
        cluster_seeds[cluster_idx] = seed;
        for (int k = 0; k < count; ++k) {
            clustered[out_members[out_base + k]] = 1;
        }
    }
}

__global__ void compactActiveKernel(const unsigned char* __restrict__ clustered,
                                    int* __restrict__ active,
                                    const int active_count) {
    __shared__ int s_warp[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int num_warps = blockDim.x >> 5;
    int out_base = 0;

    for (int base = 0; base < active_count; base += blockDim.x) {
        const int pos = base + tid;
        const int val = (pos < active_count) ? active[pos] : -1;
        const bool keep = (pos < active_count) && (clustered[val] == 0);

        const unsigned int mask = __ballot_sync(0xffffffffu, keep);
        const int rank_in_warp = __popc(mask & ((1u << lane) - 1u));
        const int warp_total = __popc(mask);
        if (lane == 0) {
            s_warp[warp] = warp_total;
        }
        __syncthreads();

        int warp_prefix = 0;
        int chunk_total = 0;
        for (int w = 0; w < num_warps; ++w) {
            if (w < warp) {
                warp_prefix += s_warp[w];
            }
            chunk_total += s_warp[w];
        }

        if (keep) {
            active[out_base + warp_prefix + rank_in_warp] = val;
        }
        __syncthreads();
        out_base += chunk_total;
    }
}

// Main QT clustering algorithm
std::vector<Cluster> qtClustering(const std::vector<Point>& points,
                                  const double threshold) {
    const int N = static_cast<int>(points.size());
    std::vector<Cluster> clusters;

    if (N == 0) {
        return clusters;
    }

    std::vector<double> hx(N), hy(N);
    std::vector<int> h_active(N);
    for (int i = 0; i < N; ++i) {
        hx[i] = points[i].x;
        hy[i] = points[i].y;
        h_active[i] = i;
    }

    double* d_x = nullptr;
    double* d_y = nullptr;
    unsigned char* d_clustered = nullptr;
    int* d_active = nullptr;
    int* d_cards = nullptr;
    int* d_best = nullptr;
    int* d_all_members = nullptr;
    int* d_cluster_sizes = nullptr;
    int* d_cluster_seeds = nullptr;
    double* d_dist = nullptr;
    double* d_workspace = nullptr;

    cudaMalloc(&d_x, static_cast<size_t>(N) * sizeof(double));
    cudaMalloc(&d_y, static_cast<size_t>(N) * sizeof(double));
    cudaMalloc(&d_clustered, static_cast<size_t>(N) * sizeof(unsigned char));
    cudaMalloc(&d_active, static_cast<size_t>(N) * sizeof(int));
    cudaMalloc(&d_cards, static_cast<size_t>(N) * sizeof(int));
    cudaMalloc(&d_best, 2 * sizeof(int));
    cudaMalloc(&d_all_members, static_cast<size_t>(N) * sizeof(int));
    cudaMalloc(&d_cluster_sizes, static_cast<size_t>(N) * sizeof(int));
    cudaMalloc(&d_cluster_seeds, static_cast<size_t>(N) * sizeof(int));

    cudaMemcpy(d_x, hx.data(), static_cast<size_t>(N) * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_y, hy.data(), static_cast<size_t>(N) * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_active, h_active.data(), static_cast<size_t>(N) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemset(d_clustered, 0, static_cast<size_t>(N) * sizeof(unsigned char));

    size_t free_mem = 0;
    size_t total_mem = 0;
    cudaMemGetInfo(&free_mem, &total_mem);

    bool use_matrix = false;
    const unsigned long long nn = static_cast<unsigned long long>(N) * static_cast<unsigned long long>(N);
    if (N <= 65535 && nn <= static_cast<unsigned long long>(SIZE_MAX / sizeof(double))) {
        const size_t matrix_bytes = static_cast<size_t>(nn) * sizeof(double);
        const size_t matrix_cap = std::min<size_t>(free_mem / 2, static_cast<size_t>(8) << 30);
        if (matrix_bytes <= matrix_cap) {
            if (cudaMalloc(&d_dist, matrix_bytes) == cudaSuccess) {
                use_matrix = true;
            } else {
                cudaGetLastError();
            }
        }
    }

    if (use_matrix) {
        const dim3 grid(static_cast<unsigned int>((N + BLOCK_SIZE - 1) / BLOCK_SIZE),
                        static_cast<unsigned int>(N));
        distanceMatrixKernel<<<grid, BLOCK_SIZE>>>(d_x, d_y, d_dist, N);
    }

    int max_shared_per_block = 0;
    cudaDeviceGetAttribute(&max_shared_per_block, cudaDevAttrMaxSharedMemoryPerBlock, 0);
    const size_t shared_bytes = static_cast<size_t>(N) * sizeof(double);
    const bool use_shared = (shared_bytes + 2048 <= static_cast<size_t>(max_shared_per_block));

    size_t batch_cap = static_cast<size_t>(N);
    if (!use_shared) {
        cudaMemGetInfo(&free_mem, &total_mem);
        const size_t bytes_per_block = static_cast<size_t>(N) * sizeof(double);
        size_t budget = std::min<size_t>(free_mem / 2, static_cast<size_t>(2) << 30);
        if (budget < bytes_per_block) {
            budget = bytes_per_block;
        }
        batch_cap = budget / bytes_per_block;
        if (batch_cap < 1) {
            batch_cap = 1;
        }
        if (batch_cap > static_cast<size_t>(N)) {
            batch_cap = static_cast<size_t>(N);
        }
        while (cudaMalloc(&d_workspace, batch_cap * bytes_per_block) != cudaSuccess) {
            cudaGetLastError();
            if (batch_cap == 1) {
                break;
            }
            batch_cap = std::max<size_t>(1, batch_cap / 2);
        }
    }

    int active_count = N;
    int cluster_count = 0;
    int total_clustered = 0;

    while (active_count > 0) {
        if (use_shared) {
            const unsigned int grid = static_cast<unsigned int>(active_count);
            if (use_matrix) {
                candidateCardinalitiesKernel<true, true><<<grid, BLOCK_SIZE, shared_bytes>>>(
                    d_x, d_y, d_dist, N, threshold, d_clustered, d_active, d_cards, nullptr, 0);
            } else {
                candidateCardinalitiesKernel<true, false><<<grid, BLOCK_SIZE, shared_bytes>>>(
                    d_x, d_y, nullptr, N, threshold, d_clustered, d_active, d_cards, nullptr, 0);
            }
        } else {
            for (int start = 0; start < active_count; start += static_cast<int>(batch_cap)) {
                const int cnt = std::min(static_cast<int>(batch_cap), active_count - start);
                if (use_matrix) {
                    candidateCardinalitiesKernel<false, true><<<static_cast<unsigned int>(cnt), BLOCK_SIZE>>>(
                        d_x, d_y, d_dist, N, threshold, d_clustered, d_active, d_cards, d_workspace, start);
                } else {
                    candidateCardinalitiesKernel<false, false><<<static_cast<unsigned int>(cnt), BLOCK_SIZE>>>(
                        d_x, d_y, nullptr, N, threshold, d_clustered, d_active, d_cards, d_workspace, start);
                }
            }
        }

        findBestKernel<<<1, BLOCK_SIZE>>>(d_cards, active_count, d_active, d_best);

        if (use_shared) {
            if (use_matrix) {
                recomputeBestKernel<true, true><<<1, BLOCK_SIZE, shared_bytes>>>(
                    d_x, d_y, d_dist, N, threshold, d_clustered, d_best,
                    total_clustered, cluster_count, d_all_members,
                    d_cluster_sizes, d_cluster_seeds, nullptr);
            } else {
                recomputeBestKernel<true, false><<<1, BLOCK_SIZE, shared_bytes>>>(
                    d_x, d_y, nullptr, N, threshold, d_clustered, d_best,
                    total_clustered, cluster_count, d_all_members,
                    d_cluster_sizes, d_cluster_seeds, nullptr);
            }
        } else {
            if (use_matrix) {
                recomputeBestKernel<false, true><<<1, BLOCK_SIZE>>>(
                    d_x, d_y, d_dist, N, threshold, d_clustered, d_best,
                    total_clustered, cluster_count, d_all_members,
                    d_cluster_sizes, d_cluster_seeds, d_workspace);
            } else {
                recomputeBestKernel<false, false><<<1, BLOCK_SIZE>>>(
                    d_x, d_y, nullptr, N, threshold, d_clustered, d_best,
                    total_clustered, cluster_count, d_all_members,
                    d_cluster_sizes, d_cluster_seeds, d_workspace);
            }
        }

        compactActiveKernel<<<1, BLOCK_SIZE>>>(d_clustered, d_active, active_count);

        int h_best[2] = {-1, -1};
        cudaMemcpy(h_best, d_best, 2 * sizeof(int), cudaMemcpyDeviceToHost);

        const int best_card = h_best[1];
        if (best_card <= 0) {
            break;
        }

        active_count -= best_card;
        total_clustered += best_card;
        ++cluster_count;
    }

    std::vector<int> h_sizes(cluster_count);
    std::vector<int> h_seeds(cluster_count);
    std::vector<int> h_members(total_clustered);

    if (cluster_count > 0) {
        cudaMemcpy(h_sizes.data(), d_cluster_sizes, static_cast<size_t>(cluster_count) * sizeof(int),
                   cudaMemcpyDeviceToHost);
        cudaMemcpy(h_seeds.data(), d_cluster_seeds, static_cast<size_t>(cluster_count) * sizeof(int),
                   cudaMemcpyDeviceToHost);
    }
    if (total_clustered > 0) {
        cudaMemcpy(h_members.data(), d_all_members, static_cast<size_t>(total_clustered) * sizeof(int),
                   cudaMemcpyDeviceToHost);
    }

    clusters.reserve(cluster_count);
    int offset = 0;
    for (int c = 0; c < cluster_count; ++c) {
        Cluster cluster;
        cluster.seed_point = h_seeds[c];
        const int size = h_sizes[c];
        cluster.members.assign(h_members.begin() + offset, h_members.begin() + offset + size);
        offset += size;
        clusters.push_back(std::move(cluster));
    }

    cudaFree(d_x);
    cudaFree(d_y);
    cudaFree(d_clustered);
    cudaFree(d_active);
    cudaFree(d_cards);
    cudaFree(d_best);
    cudaFree(d_all_members);
    cudaFree(d_cluster_sizes);
    cudaFree(d_cluster_seeds);
    if (d_dist != nullptr) {
        cudaFree(d_dist);
    }
    if (d_workspace != nullptr) {
        cudaFree(d_workspace);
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
    
    cudaFree(nullptr);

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
