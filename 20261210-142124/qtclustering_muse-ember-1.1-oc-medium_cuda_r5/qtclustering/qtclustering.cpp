// QT Clustering Benchmark - CUDA Parallel Version
//
// QT (Quality Threshold) clustering is an algorithm that builds clusters
// by starting with a seed point and iteratively adding the closest point
// that maintains the cluster's diameter below a threshold.
//
// Parallelization strategy (exact same greedy semantics / tie-breaking):
//  * All seed candidates of one round are independent, so they are
//    evaluated concurrently: one CUDA block per seed, processed in
//    batches in the original seed order.
//  * For a growing candidate cluster we maintain, for every candidate,
//    curMaxSq = max distance^2 to current members incrementally:
//    initially dist^2 to the seed, then max() with dist^2 to each newly
//    added member.  This replaces the O(|cluster|) recomputation of the
//    original findClosestPoint with O(1) work per addition.
//  * A point can only ever join a cluster seeded at s if it is within
//    the threshold of s, so candidates are restricted to the
//    threshold-neighbourhood (CSR graph) of the seed.  Neighbour lists
//    are built with a slightly widened threshold; eligibility itself is
//    always decided with the exact test sqrt(curMaxSq) < threshold,
//    and ties are broken by smallest point index, exactly as in the
//    sequential scan.
//  * Seeds are processed in batches in original order.  Once an earlier
//    batch has produced a best cluster of size B, later seeds are
//    abandoned as soon as currentSize + (#still eligible candidates)
//    <= B, since they can neither beat B nor win a tie against the
//    earlier seed.  This is a pure upper-bound prune and never changes
//    the chosen cluster.
//  * The best cluster of a round is the largest candidate, ties going
//    to the earliest seed in the unclustered list (strict '>').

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

// Calculate Euclidean distance between two points (host, used only by validation)
inline double distance(const Point& p1, const Point& p2) {
    double dx = p1.x - p2.x;
    double dy = p1.y - p2.y;
    return std::sqrt(dx * dx + dy * dy);
}

// ---------------------------------------------------------------------------
// CUDA helpers and kernels
// ---------------------------------------------------------------------------

#define CUDA_CHECK(expr)                                                       \
    do {                                                                       \
        cudaError_t err_ = (expr);                                             \
        if (err_ != cudaSuccess) {                                             \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n",                   \
                         cudaGetErrorString(err_), __FILE__, __LINE__);        \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

__device__ __forceinline__ double distSq2(double2 a, double2 b) {
    double dx = a.x - b.x;
    double dy = a.y - b.y;
    return dx * dx + dy * dy;
}

// Degree of every point in the (slightly widened) threshold graph.
__global__ void buildDegreesKernel(const double2* __restrict__ pts, int N,
                                   double thrSqExp, int* __restrict__ deg) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    double2 pi = pts[i];
    int cnt = 0;
    for (int j = 0; j < N; ++j) {
        if (j == i) continue;
        if (distSq2(pi, pts[j]) <= thrSqExp) ++cnt;
    }
    deg[i] = cnt;
}

// Fill CSR neighbour lists (each row in increasing point index order).
__global__ void fillNeighboursKernel(const double2* __restrict__ pts, int N,
                                     double thrSqExp,
                                     const long long* __restrict__ offsets,
                                     int* __restrict__ nbrs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    double2 pi = pts[i];
    long long cursor = offsets[i];
    for (int j = 0; j < N; ++j) {
        if (j == i) continue;
        if (distSq2(pi, pts[j]) <= thrSqExp) nbrs[cursor++] = j;
    }
}

// One block generates the candidate cluster for one seed.
// scratch layout: per block segment of length maxDegStride (curMaxSq per
// neighbour slot).  members layout: per block segment of length cap.
__global__ void generateCandidateKernel(const double2* __restrict__ pts,
                                        const int* __restrict__ clustered,
                                        const long long* __restrict__ offsets,
                                        const int* __restrict__ nbrs,
                                        const int* __restrict__ seeds,
                                        int* __restrict__ outCard,
                                        int* __restrict__ members,
                                        double* __restrict__ scratch,
                                        double threshold, double thrSqExp,
                                        int maxDegStride, int cap,
                                        int bestCardPrev) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int B = blockDim.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nWarps = B >> 5;
    const double INF = INFINITY;

    const int seed = seeds[b];
    const long long start = offsets[seed];
    const int deg = static_cast<int>(offsets[seed + 1] - start);
    double* my = scratch + static_cast<size_t>(b) * maxDegStride;
    int* myMembers = members + static_cast<size_t>(b) * cap;

    const double2 seedPt = pts[seed];

    // Initialise curMaxSq = dist^2 to the seed (INF if already clustered).
    for (int idx = tid; idx < deg; idx += B) {
        int c = nbrs[start + idx];
        double s = INF;
        if (!clustered[c]) {
            s = distSq2(pts[c], seedPt);
            if (s >= thrSqExp) s = INF;
        }
        my[idx] = s;
    }

    if (tid == 0) myMembers[0] = seed;

    __shared__ double shDist[32];
    __shared__ int shCand[32];
    __shared__ int shElig[32];
    __shared__ double bDist;
    __shared__ int bCand;
    __shared__ int bElig;

    int curSize = 1;
    bool pruned = false;

    while (true) {
        // Local argmin (by sqrt(curMaxSq), tie: smallest index) + eligible count.
        double localDist = INF;
        int localCand = INT_MAX;
        int localElig = 0;
        for (int idx = tid; idx < deg; idx += B) {
            double sq = my[idx];
            if (sq == INF) continue;
            double d = sqrt(sq);
            if (!(d < threshold)) continue;
            int c = nbrs[start + idx];
            ++localElig;
            if (d < localDist || (d == localDist && c < localCand)) {
                localDist = d;
                localCand = c;
            }
        }

        // Warp reduction.
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            double od = __shfl_down_sync(0xffffffffu, localDist, offset);
            int oc = __shfl_down_sync(0xffffffffu, localCand, offset);
            int oe = __shfl_down_sync(0xffffffffu, localElig, offset);
            if (od < localDist || (od == localDist && oc < localCand)) {
                localDist = od;
                localCand = oc;
            }
            localElig += oe;
        }
        if (lane == 0) {
            shDist[warp] = localDist;
            shCand[warp] = localCand;
            shElig[warp] = localElig;
        }
        __syncthreads();

        // Final reduction by the first warp.
        if (warp == 0) {
            if (lane < nWarps) {
                localDist = shDist[lane];
                localCand = shCand[lane];
                localElig = shElig[lane];
            } else {
                localDist = INF;
                localCand = INT_MAX;
                localElig = 0;
            }
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                double od = __shfl_down_sync(0xffffffffu, localDist, offset);
                int oc = __shfl_down_sync(0xffffffffu, localCand, offset);
                int oe = __shfl_down_sync(0xffffffffu, localElig, offset);
                if (od < localDist || (od == localDist && oc < localCand)) {
                    localDist = od;
                    localCand = oc;
                }
                localElig += oe;
            }
            if (lane == 0) {
                bDist = localDist;
                bCand = localCand;
                bElig = localElig;
            }
        }
        __syncthreads();

        const int bestC = bCand;
        const int elig = bElig;
        if (bestC == INT_MAX) break;  // no candidate can be added

        // Upper-bound prune against the best cluster of earlier batches.
        if (bestCardPrev >= 0 && curSize + elig <= bestCardPrev) {
            pruned = true;
            break;
        }

        if (tid == 0) myMembers[curSize] = bestC;
        ++curSize;

        // Incrementally update curMaxSq with distance to the new member.
        const double2 newPt = pts[bestC];
        for (int idx = tid; idx < deg; idx += B) {
            int c = nbrs[start + idx];
            if (c == bestC) {
                my[idx] = INF;
                continue;
            }
            double sq = my[idx];
            if (sq == INF) continue;
            double ns = distSq2(pts[c], newPt);
            if (ns > sq) sq = ns;
            if (sq >= thrSqExp) sq = INF;
            my[idx] = sq;
        }
        __syncthreads();
    }

    if (tid == 0) outCard[b] = pruned ? -1 : curSize;
}

__global__ void warmupKernel() {}

// Main QT clustering algorithm (CUDA)
std::vector<Cluster> qtClustering(const std::vector<Point>& points,
                                  const double threshold) {
    const int N = static_cast<int>(points.size());
    std::vector<Cluster> clusters;
    if (N <= 0) return clusters;

    const double thrSq = threshold * threshold;
    // Widened bound used only for neighbour-list inclusion / dead-candidate
    // elimination; final eligibility is always sqrt(curMaxSq) < threshold.
    const double thrSqExp = thrSq * (1.0 + 1e-9);

    // ---- device buffers ----------------------------------------------------
    double2* d_points = nullptr;
    int* d_deg = nullptr;
    long long* d_offsets = nullptr;
    int* d_nbrs = nullptr;
    int* d_clustered = nullptr;
    int* d_seeds = nullptr;
    int* d_outCard = nullptr;
    int* d_members = nullptr;
    double* d_scratch = nullptr;

    const int BATCH = 128;
    const int BLOCK = 256;

    CUDA_CHECK(cudaMalloc(&d_points, sizeof(double2) * N));
    {
        std::vector<double2> hostPts(N);
        for (int i = 0; i < N; ++i) hostPts[i] = {points[i].x, points[i].y};
        CUDA_CHECK(cudaMemcpy(d_points, hostPts.data(), sizeof(double2) * N,
                              cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMalloc(&d_deg, sizeof(int) * N));
    CUDA_CHECK(cudaMalloc(&d_offsets, sizeof(long long) * (N + 1)));

    const int threads = 256;
    const int blocks = (N + threads - 1) / threads;
    buildDegreesKernel<<<blocks, threads>>>(d_points, N, thrSqExp, d_deg);
    CUDA_CHECK(cudaGetLastError());

    std::vector<int> degHost(N);
    CUDA_CHECK(cudaMemcpy(degHost.data(), d_deg, sizeof(int) * N,
                          cudaMemcpyDeviceToHost));

    std::vector<long long> offsets(N + 1, 0);
    int maxDeg = 0;
    for (int i = 0; i < N; ++i) {
        offsets[i + 1] = offsets[i] + degHost[i];
        maxDeg = std::max(maxDeg, degHost[i]);
    }
    const long long E = offsets[N];
    CUDA_CHECK(cudaMemcpy(d_offsets, offsets.data(),
                          sizeof(long long) * (N + 1), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_nbrs, sizeof(int) * static_cast<size_t>(std::max<long long>(E, 1))));
    if (E > 0) {
        fillNeighboursKernel<<<blocks, threads>>>(d_points, N, thrSqExp, d_offsets, d_nbrs);
        CUDA_CHECK(cudaGetLastError());
    }

    const int cap = std::max(1, maxDeg + 1);
    const int scratchStride = std::max(1, maxDeg);

    CUDA_CHECK(cudaMalloc(&d_clustered, sizeof(int) * N));
    CUDA_CHECK(cudaMemset(d_clustered, 0, sizeof(int) * N));
    CUDA_CHECK(cudaMalloc(&d_seeds, sizeof(int) * BATCH));
    CUDA_CHECK(cudaMalloc(&d_outCard, sizeof(int) * BATCH));
    CUDA_CHECK(cudaMalloc(&d_members, sizeof(int) * static_cast<size_t>(BATCH) * cap));
    CUDA_CHECK(cudaMalloc(&d_scratch, sizeof(double) * static_cast<size_t>(BATCH) * scratchStride));

    std::vector<int> clusteredHost(N, 0);
    std::vector<int> unclustered;
    unclustered.reserve(N);
    for (int i = 0; i < N; ++i) unclustered.push_back(i);

    std::vector<int> cards(BATCH);
    std::vector<int> memberTmp(cap);

    // ---- main clustering loop ----------------------------------------------
    while (!unclustered.empty()) {
        // Publish the clustered flags for this round.
        CUDA_CHECK(cudaMemcpy(d_clustered, clusteredHost.data(), sizeof(int) * N,
                              cudaMemcpyHostToDevice));

        int bestCard = -1;
        int bestSeed = -1;
        std::vector<int> bestMembers;

        for (size_t batchStart = 0; batchStart < unclustered.size(); batchStart += BATCH) {
            const int batchCount = static_cast<int>(
                std::min(static_cast<size_t>(BATCH), unclustered.size() - batchStart));
            const int* seedsPtr = &unclustered[batchStart];

            CUDA_CHECK(cudaMemcpy(d_seeds, seedsPtr, sizeof(int) * batchCount,
                                  cudaMemcpyHostToDevice));
            generateCandidateKernel<<<batchCount, BLOCK>>>(
                d_points, d_clustered, d_offsets, d_nbrs, d_seeds, d_outCard,
                d_members, d_scratch, threshold, thrSqExp, scratchStride, cap,
                bestCard);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(cards.data(), d_outCard, sizeof(int) * batchCount,
                                  cudaMemcpyDeviceToHost));

            for (int s = 0; s < batchCount; ++s) {
                const int card = cards[s];
                if (card > bestCard) {
                    CUDA_CHECK(cudaMemcpy(
                        memberTmp.data(),
                        d_members + static_cast<size_t>(s) * cap,
                        sizeof(int) * card, cudaMemcpyDeviceToHost));
                    bestCard = card;
                    bestSeed = seedsPtr[s];
                    bestMembers.assign(memberTmp.begin(), memberTmp.begin() + card);
                }
            }
        }

        if (bestSeed < 0 || bestCard <= 0) break;  // no cluster can be formed

        Cluster cluster;
        cluster.seed_point = bestSeed;
        cluster.members = bestMembers;
        clusters.push_back(std::move(cluster));

        for (int m : bestMembers) clusteredHost[m] = 1;

        std::vector<int> next;
        next.reserve(unclustered.size());
        for (int idx : unclustered) {
            if (!clusteredHost[idx]) next.push_back(idx);
        }
        unclustered.swap(next);
    }

    cudaFree(d_points);
    cudaFree(d_deg);
    cudaFree(d_offsets);
    cudaFree(d_nbrs);
    cudaFree(d_clustered);
    cudaFree(d_seeds);
    cudaFree(d_outCard);
    cudaFree(d_members);
    cudaFree(d_scratch);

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

    // Warm up the CUDA context / module load before the timed region so
    // that the reported clustering time measures the algorithm itself.
    setenv("CUDA_VISIBLE_DEVICES", "0", 0);
    cudaSetDevice(0);
    warmupKernel<<<1, 1>>>();
    cudaDeviceSynchronize();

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
