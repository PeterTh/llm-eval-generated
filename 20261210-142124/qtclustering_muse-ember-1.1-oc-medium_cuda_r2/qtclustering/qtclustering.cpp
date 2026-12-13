// QT Clustering Benchmark - CUDA Version
//
// QT (Quality Threshold) clustering builds clusters by starting with a
// seed point and iteratively adding the closest point that maintains the
// cluster's diameter below a threshold.
//
// Parallelization strategy (exact same semantics as the sequential code):
//
//  * Greedy candidate-cluster generation is incremental instead of
//    recomputing the max distance to every member from scratch:
//    curMax[c] = max distance^2 from candidate c to any current member is
//    maintained and updated with a single distance to the newly added
//    member.  max-distances are compared through their squares; sqrt is
//    monotonic, ties go to the smallest point index, and a point can be
//    added iff curMax < threshold^2 -- identical decisions.
//  * Every member of a candidate cluster must lie within <threshold of
//    the seed, so a static CSR neighbor list (points with dist^2 <
//    threshold^2 to each point) is built once on the GPU.  Candidate
//    generation then only scans the seed's neighbor list (typically a
//    small fraction of all points) instead of all points per step.
//  * In each outer iteration, all seeds are evaluated in parallel on the
//    GPU: one warp per seed, lanes cooperating over the seed's neighbor
//    list with shuffle reductions for the argmin / eligible count.  The
//    dynamic upper bound ub[seed] = #unclustered neighbors is computed on
//    the GPU; seeds are processed in decreasing-ub order in batches, and
//    a seed is pruned (on host or inside the kernel via curMax counts)
//    only when it provably cannot beat the incumbent best cluster
//    (cardinality, then smallest seed index -- exactly the sequential
//    tie-breaking rule).  The winning seed's membership list is then
//    regenerated on the host with the identical incremental rule.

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

#define CUDA_CHECK(x)                                                     \
    do {                                                                  \
        cudaError_t err_ = (x);                                           \
        if (err_ != cudaSuccess) {                                        \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, \
                    __LINE__, cudaGetErrorString(err_));                  \
            exit(1);                                                      \
        }                                                                 \
    } while (0)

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

// ---------------------------------------------------------------------------
// CUDA kernels
// ---------------------------------------------------------------------------

// Count neighbors (dist^2 < thr2, including self) for every point.
__global__ void buildCountsKernel(const double2* __restrict__ pts, int n,
                                  double thr2, int* __restrict__ counts) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double2 pi = pts[i];
    int cnt = 0;
    for (int j = 0; j < n; ++j) {
        double dx = pts[j].x - pi.x;
        double dy = pts[j].y - pi.y;
        if (dx * dx + dy * dy < thr2) ++cnt;
    }
    counts[i] = cnt;
}

// Fill the CSR neighbor arrays using per-row offsets.
__global__ void buildFillKernel(const double2* __restrict__ pts, int n,
                                double thr2,
                                const long long* __restrict__ offsets,
                                int* __restrict__ neighbors) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double2 pi = pts[i];
    long long ptr = offsets[i];
    for (int j = 0; j < n; ++j) {
        double dx = pts[j].x - pi.x;
        double dy = pts[j].y - pi.y;
        if (dx * dx + dy * dy < thr2) neighbors[ptr++] = j;
    }
}

// ub[seed] = number of unclustered neighbors of seed (incl. seed itself).
__global__ void computeUbKernel(const int* __restrict__ unc, int ucount,
                                const long long* __restrict__ offsets,
                                const int* __restrict__ neighbors,
                                const unsigned char* __restrict__ clustered,
                                int* __restrict__ ub) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= ucount) return;
    int seed = unc[u];
    int cnt = 0;
    for (long long p = offsets[seed]; p < offsets[seed + 1]; ++p) {
        if (!clustered[neighbors[p]]) ++cnt;
    }
    ub[u] = cnt;
}

// Warp reduction: lexicographic (value, index) minimum; result in lane 0.
__device__ __forceinline__ void warpArgMin(double& val, int& idx) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        double ov = __shfl_down_sync(0xffffffffu, val, off);
        int oi = __shfl_down_sync(0xffffffffu, idx, off);
        if (ov < val || (ov == val && oi < idx)) {
            val = ov;
            idx = oi;
        }
    }
}

// One warp evaluates one seed: greedy incremental expansion over the
// seed's neighbor list.  Writes the candidate cardinality, or -1 if the
// seed was aborted because it provably cannot beat (preBestCard,
// preBestSeed).
__global__ void __launch_bounds__(256) candidateCardsKernel(
        const double2* __restrict__ pts,
        const unsigned char* __restrict__ clustered,
        const long long* __restrict__ offsets,
        const int* __restrict__ neighbors,
        const int* __restrict__ batchSeeds,
        int batchCount,
        int* __restrict__ batchCards,
        double* __restrict__ scratch,   // batchCount x stride curMax^2 rows
        int stride,
        double thr2,
        int preBestCard,
        int preBestSeed) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int w = blockIdx.x * (blockDim.x >> 5) + warp;
    if (w >= batchCount) return;

    const int seed = batchSeeds[w];
    const long long rowBegin = offsets[seed];
    const long long rowEnd = offsets[seed + 1];
    const int M = static_cast<int>(rowEnd - rowBegin);
    double* cur = scratch + static_cast<long long>(w) * stride;

    const double INF = 1.7976931348623157e308;
    const double2 sp = pts[seed];

    // Initialization pass: curMax = dist^2 to seed; fused local argmin and
    // eligible count for the first expansion step.
    double bestVal = INF;
    int bestIdx = INT_MAX;
    int eligible = 0;
    for (int pos = lane; pos < M; pos += 32) {
        int cand = neighbors[rowBegin + pos];
        double v;
        if (cand == seed || clustered[cand]) {
            v = INF;
        } else {
            double2 cp = pts[cand];
            double dx = cp.x - sp.x;
            double dy = cp.y - sp.y;
            v = dx * dx + dy * dy;
            if (v < thr2) ++eligible;
        }
        cur[pos] = v;
        if (v < bestVal || (v == bestVal && cand < bestIdx)) {
            bestVal = v;
            bestIdx = cand;
        }
    }
    warpArgMin(bestVal, bestIdx);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        eligible += __shfl_down_sync(0xffffffffu, eligible, off);
    bestVal = __shfl_sync(0xffffffffu, bestVal, 0);
    bestIdx = __shfl_sync(0xffffffffu, bestIdx, 0);
    eligible = __shfl_sync(0xffffffffu, eligible, 0);

    int card = 1;
    bool aborted = false;

    while (bestIdx != INT_MAX && bestVal < thr2) {
        // Upper bound on the final cardinality of this candidate.
        int potential = card + eligible;
        if (potential < preBestCard ||
            (potential == preBestCard && preBestSeed >= 0 && seed > preBestSeed)) {
            aborted = true;
            break;
        }
        const int chosen = bestIdx;
        const double2 mp = pts[chosen];
        ++card;

        // Update pass: curMax = max(curMax, dist^2 to chosen); fused
        // argmin / eligible count for the next step.  Candidates already
        // at/above the threshold stay ineligible forever -- skip them.
        double nBestVal = INF;
        int nBestIdx = INT_MAX;
        int nEligible = 0;
        for (int pos = lane; pos < M; pos += 32) {
            int cand = neighbors[rowBegin + pos];
            double old = cur[pos];
            double v;
            if (cand == chosen) {
                v = INF;
            } else if (old >= thr2) {
                v = old;
            } else {
                double2 cp = pts[cand];
                double dx = cp.x - mp.x;
                double dy = cp.y - mp.y;
                double d2 = dx * dx + dy * dy;
                v = d2 > old ? d2 : old;
            }
            cur[pos] = v;
            if (v < thr2) {
                ++nEligible;
                if (v < nBestVal || (v == nBestVal && cand < nBestIdx)) {
                    nBestVal = v;
                    nBestIdx = cand;
                }
            }
        }
        warpArgMin(nBestVal, nBestIdx);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            nEligible += __shfl_down_sync(0xffffffffu, nEligible, off);
        bestVal = __shfl_sync(0xffffffffu, nBestVal, 0);
        bestIdx = __shfl_sync(0xffffffffu, nBestIdx, 0);
        eligible = __shfl_sync(0xffffffffu, nEligible, 0);
    }

    if (lane == 0) batchCards[w] = aborted ? -1 : card;
}

// RAII wrapper for device allocations.
template <typename T>
struct DevBuf {
    T* p = nullptr;
    ~DevBuf() { if (p) cudaFree(p); }
    DevBuf() = default;
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    void alloc(size_t n) {
        if (p) { cudaFree(p); p = nullptr; }
        if (n == 0) n = 1;
        CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
    }
};

// Regenerate the winning cluster on the host with the identical
// incremental rule (same decisions as the GPU kernel for this seed).
static std::vector<int> regenerateCluster(const std::vector<Point>& points,
                                          const std::vector<unsigned char>& clustered,
                                          int seed, double thr2) {
    const int N = static_cast<int>(points.size());
    const double INF = std::numeric_limits<double>::max();
    std::vector<double> cur(N);
    for (int c = 0; c < N; ++c) {
        if (c == seed || clustered[c]) {
            cur[c] = INF;
        } else {
            double dx = points[c].x - points[seed].x;
            double dy = points[c].y - points[seed].y;
            cur[c] = dx * dx + dy * dy;
        }
    }
    std::vector<int> members;
    members.push_back(seed);
    while (true) {
        int best = -1;
        double bestVal = INF;
        for (int c = 0; c < N; ++c) {
            if (cur[c] < bestVal) { bestVal = cur[c]; best = c; }
        }
        if (best < 0 || !(bestVal < thr2)) break;
        members.push_back(best);
        cur[best] = INF;
        const Point& mp = points[best];
        for (int c = 0; c < N; ++c) {
            if (cur[c] >= thr2) continue;
            double dx = points[c].x - mp.x;
            double dy = points[c].y - mp.y;
            double d2 = dx * dx + dy * dy;
            if (d2 > cur[c]) cur[c] = d2;
        }
    }
    return members;
}

// Main QT clustering algorithm (GPU).
std::vector<Cluster> qtClustering(const std::vector<Point>& points,
                                  const double threshold) {
    const int N = static_cast<int>(points.size());
    const double thr2 = threshold * threshold;
    std::vector<Cluster> clusters;
    if (N <= 0) return clusters;

    // ---- upload points, build neighbor CSR on the GPU ----
    DevBuf<double2> dPts;
    dPts.alloc(N);
    {
        std::vector<double2> hp(N);
        for (int i = 0; i < N; ++i) hp[i] = {points[i].x, points[i].y};
        CUDA_CHECK(cudaMemcpy(dPts.p, hp.data(), N * sizeof(double2),
                               cudaMemcpyHostToDevice));
    }
    DevBuf<int> dCounts;
    dCounts.alloc(N);
    {
        int threads = 256;
        int blocks = (N + threads - 1) / threads;
        buildCountsKernel<<<blocks, threads>>>(dPts.p, N, thr2, dCounts.p);
        CUDA_CHECK(cudaGetLastError());
    }
    std::vector<int> counts(N);
    CUDA_CHECK(cudaMemcpy(counts.data(), dCounts.p, N * sizeof(int),
                          cudaMemcpyDeviceToHost));

    std::vector<long long> offsets(N + 1, 0);
    int maxM = 0;
    for (int i = 0; i < N; ++i) {
        offsets[i + 1] = offsets[i] + counts[i];
        maxM = std::max(maxM, counts[i]);
    }
    const long long totalNeighbors = offsets[N];

    DevBuf<long long> dOffsets;
    dOffsets.alloc(N + 1);
    CUDA_CHECK(cudaMemcpy(dOffsets.p, offsets.data(), (N + 1) * sizeof(long long),
                          cudaMemcpyHostToDevice));
    DevBuf<int> dNeighbors;
    dNeighbors.alloc(static_cast<size_t>(totalNeighbors));
    {
        int threads = 256;
        int blocks = (N + threads - 1) / threads;
        buildFillKernel<<<blocks, threads>>>(dPts.p, N, thr2, dOffsets.p, dNeighbors.p);
        CUDA_CHECK(cudaGetLastError());
    }

    DevBuf<unsigned char> dClustered;
    dClustered.alloc(N);
    DevBuf<int> dUnc;
    dUnc.alloc(N);
    DevBuf<int> dUb;
    dUb.alloc(N);

    const int MAX_BATCH = 1024;
    DevBuf<int> dBatchSeeds;
    dBatchSeeds.alloc(MAX_BATCH);
    DevBuf<int> dBatchCards;
    dBatchCards.alloc(MAX_BATCH);

    // Scratch rows for per-seed curMax arrays; batches are sized so that
    // batchCount * maxM_in_batch fits in this allocation.
    const size_t scratchCap = std::max<size_t>(size_t(4) * 1024 * 1024,
                                               static_cast<size_t>(maxM));
    DevBuf<double> dScratch;
    dScratch.alloc(scratchCap);

    std::vector<unsigned char> clustered(N, 0);
    std::vector<int> unclustered;
    unclustered.reserve(N);
    for (int i = 0; i < N; ++i) unclustered.push_back(i);

    std::vector<int> ubHost(N);
    std::vector<int> order;
    std::vector<int> sortedSeeds;
    std::vector<int> sortedUb;
    std::vector<int> batchSeedsHost;
    std::vector<int> batchCardsHost(MAX_BATCH);
    batchSeedsHost.reserve(MAX_BATCH);

    // ---- main clustering loop ----
    while (!unclustered.empty()) {
        const int U = static_cast<int>(unclustered.size());

        CUDA_CHECK(cudaMemcpy(dClustered.p, clustered.data(), N * sizeof(unsigned char),
                               cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dUnc.p, unclustered.data(), U * sizeof(int),
                               cudaMemcpyHostToDevice));
        {
            int threads = 256;
            int blocks = (U + threads - 1) / threads;
            computeUbKernel<<<blocks, threads>>>(dUnc.p, U, dOffsets.p, dNeighbors.p,
                                                 dClustered.p, dUb.p);
            CUDA_CHECK(cudaGetLastError());
        }
        CUDA_CHECK(cudaMemcpy(ubHost.data(), dUb.p, U * sizeof(int),
                               cudaMemcpyDeviceToHost));

        // Evaluate seeds in decreasing ub order (ties: smallest index).
        order.resize(U);
        for (int i = 0; i < U; ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            if (ubHost[a] != ubHost[b]) return ubHost[a] > ubHost[b];
            return unclustered[a] < unclustered[b];
        });
        sortedSeeds.resize(U);
        sortedUb.resize(U);
        for (int i = 0; i < U; ++i) {
            sortedSeeds[i] = unclustered[order[i]];
            sortedUb[i] = ubHost[order[i]];
        }

        int bestCard = -1;
        int bestSeed = -1;
        int pos = 0;
        while (pos < U) {
            if (sortedUb[pos] < bestCard) break;

            // Build one batch of seeds that can still win.
            batchSeedsHost.clear();
            int batchMaxM = 0;
            int scan = pos;
            bool hitPruneBoundary = false;
            while (scan < U && static_cast<int>(batchSeedsHost.size()) < MAX_BATCH) {
                if (sortedUb[scan] < bestCard) { hitPruneBoundary = true; break; }
                if (sortedUb[scan] == bestCard && bestSeed >= 0 &&
                    sortedSeeds[scan] > bestSeed) {
                    ++scan;  // cannot beat the incumbent; skip this seed
                    continue;
                }
                int seed = sortedSeeds[scan];
                int m = static_cast<int>(offsets[seed + 1] - offsets[seed]);
                int newMax = std::max(batchMaxM, m);
                if (!batchSeedsHost.empty() &&
                    static_cast<size_t>(batchSeedsHost.size() + 1) *
                            static_cast<size_t>(newMax) > scratchCap) {
                    break;
                }
                batchMaxM = newMax;
                batchSeedsHost.push_back(seed);
                ++scan;
            }
            if (batchSeedsHost.empty()) {
                if (hitPruneBoundary) break;
                // Single seed whose neighbor list exceeds scratchCap is
                // impossible (scratchCap >= maxM); guard anyway.
                ++pos;
                continue;
            }
            pos = scan;
            const int B = static_cast<int>(batchSeedsHost.size());

            CUDA_CHECK(cudaMemcpy(dBatchSeeds.p, batchSeedsHost.data(),
                                   B * sizeof(int), cudaMemcpyHostToDevice));
            {
                int threads = 256;  // 8 warps per block
                int blocks = (B + 7) / 8;
                candidateCardsKernel<<<blocks, threads>>>(
                    dPts.p, dClustered.p, dOffsets.p, dNeighbors.p, dBatchSeeds.p,
                    B, dBatchCards.p, dScratch.p, batchMaxM, thr2, bestCard, bestSeed);
                CUDA_CHECK(cudaGetLastError());
            }
            CUDA_CHECK(cudaMemcpy(batchCardsHost.data(), dBatchCards.p,
                                   B * sizeof(int), cudaMemcpyDeviceToHost));

            for (int i = 0; i < B; ++i) {
                int card = batchCardsHost[i];
                int seed = batchSeedsHost[i];
                if (card > bestCard ||
                    (card == bestCard && card >= 0 && seed < bestSeed)) {
                    bestCard = card;
                    bestSeed = seed;
                }
            }
            if (hitPruneBoundary) break;
        }

        if (bestSeed < 0 || bestCard <= 0) break;  // no cluster can be formed

        Cluster cluster;
        cluster.seed_point = bestSeed;
        cluster.members = regenerateCluster(points, clustered, bestSeed, thr2);
        clusters.push_back(std::move(cluster));

        for (int m : clusters.back().members) clustered[m] = 1;
        std::vector<int> nextUnc;
        nextUnc.reserve(unclustered.size());
        for (int idx : unclustered) {
            if (!clustered[idx]) nextUnc.push_back(idx);
        }
        unclustered.swap(nextUnc);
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

    // One-time CUDA device initialization (context creation), performed
    // before the clustering timer starts -- like data generation above,
    // it is setup, not clustering work.  Pinning to device 0 (only when
    // the caller has not selected a device) avoids enumerating every GPU.
    if (!getenv("CUDA_VISIBLE_DEVICES")) {
        setenv("CUDA_VISIBLE_DEVICES", "0", 0);
    }
    CUDA_CHECK(cudaSetDevice(0));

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
