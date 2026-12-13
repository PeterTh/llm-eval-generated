// QT Clustering Benchmark - CUDA Parallel Version
//
// QT (Quality Threshold) clustering builds clusters by starting with a
// seed point and iteratively adding the closest point that maintains the
// cluster's diameter below a threshold.
//
// Parallelisation strategy (unconditional CUDA):
//   * One thread block per candidate seed.  All seeds in a round are
//     independent because the `clustered` mask is read-only during a
//     round, so candidate clusters are generated concurrently on the GPU.
//   * Within a block, threads own a strided subset of candidate points.
//     For each candidate we maintain, incrementally, the maximum squared
//     distance to any current cluster member:
//         maxd2[c] = max(maxd2[c], dist2(c, newly_added))
//     This replaces the original O(N * |cluster|) rescan per greedy step
//     with an O(N) update per step, using the same tie-breaking rule
//     (smallest candidate id among minima).
//   * A block-wide reduction (warp shuffles + shared memory) selects the
//     next point to add.  Squared distances are compared against
//     threshold^2, which is order-equivalent to comparing distances
//     (sqrt is monotone) and avoids a square root per pair evaluation.
//   * Pruning: seeds are processed in chunks.  Once a chunk has produced
//     a best cardinality `beat`, a later seed whose optimistic upper
//     bound (current size + still-eligible candidates) cannot exceed
//     `beat` is abandoned early.  This preserves semantics because such
//     a seed could never be selected (selection requires strictly
//     greater cardinality, scanning seeds in ascending order).
//   * The single winning cluster per round is materialised on the CPU
//     with the identical greedy rule, so cluster membership/order match
//     the sequential algorithm exactly.

#include <algorithm>
#include <chrono>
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

// ---------------------------------------------------------------------------
// CUDA helpers / kernels
// ---------------------------------------------------------------------------

#define CUDA_CHECK(expr)                                                       \
    do {                                                                       \
        cudaError_t _err = (expr);                                             \
        if (_err != cudaSuccess) {                                             \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__,        \
                         __LINE__, cudaGetErrorString(_err));                  \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

__global__ void __launch_bounds__(256) qtCandidateKernel(
    const double* __restrict__ xs, const double* __restrict__ ys,
    const unsigned char* __restrict__ clustered,
    const int* __restrict__ seeds, double* __restrict__ scratch,
    int* __restrict__ cards, int N, double threshold2, int beat_card) {
    const int slot = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int seed = seeds[slot];
    double* my = scratch + static_cast<size_t>(slot) * N;
    const double INF = 1e300;

    __shared__ double warpVal[8];
    __shared__ int warpIdx[8];
    __shared__ int warpCnt[8];
    __shared__ int s_added;
    __shared__ int s_best_idx;
    __shared__ int s_card;
    __shared__ int s_abort;

    // Initialise per-candidate max squared distance to the (yet empty)
    // cluster: 0 for eligible points, INF for clustered points.  The
    // seed itself is excluded in the first update step (treated like any
    // other newly added member).
    for (int c = tid; c < N; c += 256) {
        my[c] = clustered[c] ? INF : 0.0;
    }
    if (tid == 0) {
        s_added = seed;
        s_card = 1;
        s_best_idx = -1;
        s_abort = 0;
    }
    __syncthreads();

    while (true) {
        const int added = s_added;
        const double ax = xs[added];
        const double ay = ys[added];

        // Incremental update of maxd2 for this thread's candidates, and
        // count of candidates still eligible (maxd2 < threshold^2).
        double bestVal = INF;
        int bestIdx = -1;
        int eligible = 0;
        for (int c = tid; c < N; c += 256) {
            double cur = my[c];
            if (cur == INF) continue;
            if (c == added) {
                my[c] = INF;  // now a cluster member: exclude forever
                continue;
            }
            const double dx = xs[c] - ax;
            const double dy = ys[c] - ay;
            const double d2 = dx * dx + dy * dy;
            if (d2 > cur) {
                cur = d2;
                my[c] = d2;
            }
            if (cur < threshold2) {
                ++eligible;
                if (cur < bestVal ||
                    (cur == bestVal && (bestIdx < 0 || c < bestIdx))) {
                    bestVal = cur;
                    bestIdx = c;
                }
            }
        }

        // Warp-level reduction: (min value, smallest index on ties) and
        // eligible-count sum.
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const double ov = __shfl_down_sync(0xffffffffu, bestVal, offset);
            const int oi = __shfl_down_sync(0xffffffffu, bestIdx, offset);
            const int oc = __shfl_down_sync(0xffffffffu, eligible, offset);
            if (oi >= 0 && (ov < bestVal ||
                            (ov == bestVal && (bestIdx < 0 || oi < bestIdx)))) {
                bestVal = ov;
                bestIdx = oi;
            }
            eligible += oc;
        }
        const int warp = tid >> 5;
        const int lane = tid & 31;
        if (lane == 0) {
            warpVal[warp] = bestVal;
            warpIdx[warp] = bestIdx;
            warpCnt[warp] = eligible;
        }
        __syncthreads();

        if (tid == 0) {
            double bv = INF;
            int bi = -1;
            int tot = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                tot += warpCnt[w];
                const int wi = warpIdx[w];
                if (wi >= 0 && (warpVal[w] < bv ||
                                (warpVal[w] == bv && (bi < 0 || wi < bi)))) {
                    bv = warpVal[w];
                    bi = wi;
                }
            }
            s_best_idx = bi;
            // Upper bound on the final size of this candidate cluster.
            // If it cannot beat the incumbent best from earlier chunks,
            // abandon this seed (its partial cardinality is < beat, so
            // the host will never select it over the incumbent).
            if (beat_card >= 0 && s_card + tot <= beat_card) {
                s_abort = 1;
            } else if (bi >= 0) {
                s_card += 1;
                s_added = bi;
            }
        }
        __syncthreads();

        if (s_abort || s_best_idx < 0) break;
    }

    if (tid == 0) cards[slot] = s_card;
}

__global__ void qtWarmupKernel(int* p) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *p = 1;
}

// ---------------------------------------------------------------------------
// Host-side data structures (unchanged semantics)
// ---------------------------------------------------------------------------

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
        const double cntr_x = frand() * MAX_WIDTH;
        const double cntr_y = frand() * MAX_HEIGHT;
        const double R = frand() * min_dim / 2.0;
        int group_cnt = static_cast<int>(frand() * (N / 30.0));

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

// Materialise one candidate cluster on the CPU using exactly the original
// greedy rule, but with incremental max-distance maintenance (identical
// results: maxd[c] = max distance to any current member, updated only
// with the newly added member; ties broken by smallest candidate id).
static std::vector<int> materialiseCandidateCluster(
    int seed_point, const std::vector<unsigned char>& clustered,
    const std::vector<Point>& points, double threshold, int N) {
    const double INF = std::numeric_limits<double>::max();
    std::vector<double> maxd(N, INF);
    for (int c = 0; c < N; ++c) {
        if (!clustered[c] && c != seed_point)
            maxd[c] = distance(points[c], points[seed_point]);
    }
    std::vector<int> members;
    members.reserve(64);
    members.push_back(seed_point);
    while (true) {
        int best = -1;
        double bestVal = INF;
        for (int c = 0; c < N; ++c) {
            if (maxd[c] < threshold && maxd[c] < bestVal) {
                bestVal = maxd[c];
                best = c;
            }
        }
        if (best < 0) break;
        members.push_back(best);
        maxd[best] = INF;
        for (int c = 0; c < N; ++c) {
            if (maxd[c] == INF) continue;
            const double d = distance(points[c], points[best]);
            if (d > maxd[c]) maxd[c] = d;
        }
    }
    return members;
}

// Main QT clustering algorithm (CUDA accelerated)
std::vector<Cluster> qtClustering(const std::vector<Point>& points,
                                  const double threshold) {
    const int N = static_cast<int>(points.size());
    std::vector<Cluster> clusters;
    if (N <= 0) return clusters;

    std::vector<unsigned char> clustered(N, 0);
    std::vector<int> unclustered_indices;
    unclustered_indices.reserve(N);
    for (int i = 0; i < N; ++i) unclustered_indices.push_back(i);

    // --- Device buffers -----------------------------------------------------
    std::vector<double> hx(N), hy(N);
    for (int i = 0; i < N; ++i) {
        hx[i] = points[i].x;
        hy[i] = points[i].y;
    }
    const double threshold2 = threshold * threshold;

    // Chunk of seeds per kernel launch.  256 blocks keep launch/sync
    // overhead low while giving the pruning heuristic (best-so-far from
    // earlier chunks) frequent updates; scratch is 256 * N doubles.
    const int CHUNK = 256;

    double* dxs = nullptr;
    double* dys = nullptr;
    unsigned char* dclustered = nullptr;
    int* dseeds = nullptr;
    int* dcards = nullptr;
    double* dscratch = nullptr;
    CUDA_CHECK(cudaMalloc(&dxs, sizeof(double) * N));
    CUDA_CHECK(cudaMalloc(&dys, sizeof(double) * N));
    CUDA_CHECK(cudaMalloc(&dclustered, sizeof(unsigned char) * N));
    CUDA_CHECK(cudaMalloc(&dseeds, sizeof(int) * CHUNK));
    CUDA_CHECK(cudaMalloc(&dcards, sizeof(int) * CHUNK));
    CUDA_CHECK(cudaMalloc(&dscratch, sizeof(double) * static_cast<size_t>(CHUNK) * N));
    CUDA_CHECK(cudaMemcpy(dxs, hx.data(), sizeof(double) * N, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dys, hy.data(), sizeof(double) * N, cudaMemcpyHostToDevice));

    std::vector<int> chunk_cards(CHUNK);

    // --- Main clustering loop ----------------------------------------------
    while (!unclustered_indices.empty()) {
        CUDA_CHECK(cudaMemcpy(dclustered, clustered.data(), N,
                              cudaMemcpyHostToDevice));

        int best_cardinality = -1;
        int best_seed = -1;

        for (size_t start = 0; start < unclustered_indices.size();
             start += CHUNK) {
            const int cnt = static_cast<int>(
                std::min<size_t>(CHUNK, unclustered_indices.size() - start));
            const int* chunk_ptr = unclustered_indices.data() + start;
            CUDA_CHECK(cudaMemcpy(dseeds, chunk_ptr, sizeof(int) * cnt,
                                  cudaMemcpyHostToDevice));
            qtCandidateKernel<<<cnt, 256>>>(
                dxs, dys, dclustered, dseeds, dscratch, dcards, N,
                threshold2, best_cardinality);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(chunk_cards.data(), dcards,
                                  sizeof(int) * cnt, cudaMemcpyDeviceToHost));
            for (int i = 0; i < cnt; ++i) {
                if (chunk_cards[i] > best_cardinality) {
                    best_cardinality = chunk_cards[i];
                    best_seed = chunk_ptr[i];
                }
            }
        }

        if (best_seed < 0 || best_cardinality <= 0) break;

        // Materialise the winning cluster (exact sequential semantics).
        std::vector<int> members = materialiseCandidateCluster(
            best_seed, clustered, points, threshold, N);

        Cluster cluster;
        cluster.seed_point = best_seed;
        cluster.members = members;
        clusters.push_back(cluster);

        for (int m : members) clustered[m] = 1;

        // Remove clustered points from the unclustered list.
        std::vector<int> remaining;
        remaining.reserve(unclustered_indices.size());
        for (int idx : unclustered_indices) {
            if (!clustered[idx]) remaining.push_back(idx);
        }
        unclustered_indices.swap(remaining);
    }

    CUDA_CHECK(cudaFree(dxs));
    CUDA_CHECK(cudaFree(dys));
    CUDA_CHECK(cudaFree(dclustered));
    CUDA_CHECK(cudaFree(dseeds));
    CUDA_CHECK(cudaFree(dcards));
    CUDA_CHECK(cudaFree(dscratch));
    return clusters;
}

// Validation: check that clusters satisfy the QT clustering properties
bool validateClusters(const std::vector<Cluster>& clusters,
                     const std::vector<Point>& points,
                     const double threshold) {
    bool valid = true;

    printf("Validating clusters:\n");

    for (size_t c = 0; c < clusters.size(); ++c) {
        const auto& cluster = clusters[c];
        double max_diameter = 0.0;

        for (size_t i = 0; i < cluster.members.size(); ++i) {
            for (size_t j = i + 1; j < cluster.members.size(); ++j) {
                const double dist = distance(points[cluster.members[i]],
                                             points[cluster.members[j]]);
                max_diameter = std::max(max_diameter, dist);
            }
        }

        if (c < 10) {
            printf("  Cluster %zu: size=%zu, seed=%d, diameter=%.4f\n",
                   c, cluster.members.size(), cluster.seed_point, max_diameter);
        }

        if (max_diameter > threshold * 1.001) {
            printf("ERROR: Cluster %zu has diameter %.4f > threshold %.4f\n",
                   c, max_diameter, threshold);
            valid = false;
        }
    }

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

    std::vector<Point> points(num_points);
    generateSyntheticData(points, num_points);

    // Warm up the CUDA runtime / load the module before timing so the
    // reported clustering time measures the algorithm, not first-launch
    // overhead.
    {
        int* dummy = nullptr;
        if (cudaMalloc(&dummy, sizeof(int)) == cudaSuccess) {
            qtWarmupKernel<<<1, 1>>>(dummy);
            cudaDeviceSynchronize();
            cudaFree(dummy);
        }
    }

    auto cluster_start = std::chrono::high_resolution_clock::now();

    const std::vector<Cluster> clusters = qtClustering(points, threshold);

    auto cluster_end = std::chrono::high_resolution_clock::now();
    auto cluster_time = std::chrono::duration_cast<std::chrono::milliseconds>(
        cluster_end - cluster_start);

    printf("Clustering time: %ld ms\n", cluster_time.count());
    printf("Clusters found: %zu\n", clusters.size());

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

    const double time_sec = cluster_time.count() / 1000.0;
    const double clusters_per_sec = clusters.size() / time_sec;
    const double points_per_sec = num_points / time_sec;
    printf("Performance: %.1f clusters/s, %.1f points/s\n",
           clusters_per_sec, points_per_sec);

    if (printResults) {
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
