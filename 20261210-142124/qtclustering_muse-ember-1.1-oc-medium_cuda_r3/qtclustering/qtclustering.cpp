// QT Clustering Benchmark - CUDA Version
//
// QT (Quality Threshold) clustering builds clusters by starting with a
// seed point and iteratively adding the closest point that maintains the
// cluster's diameter below a threshold.
//
// Parallelisation strategy:
//   * A point can only join a cluster seeded at s if its distance to s
//     (an existing member) is below the threshold.  Hence every candidate
//     cluster is confined to the seed's threshold-neighbourhood.  We
//     precompute those neighbourhoods once as a CSR graph on the GPU
//     (points are static, threshold is fixed): an O(N^2) parallel pass
//     replacing the O(N^2) work repeated for every seed in every round.
//   * Each clustering round tries every unclustered point as a seed.
//     Those trials are independent given the clustered set, so one warp
//     evaluates one seed.  Inside a warp, lanes cooperatively maintain,
//     for each neighbour candidate, the running diameter
//     maxDist[c] = max over current members of dist(c, member),
//     updating it in O(L) per added member (L = neighbourhood size)
//     instead of the original O(L * cluster_size).  The next member is
//     the argmin of maxDist over eligible candidates (ties resolved by
//     the smallest point index, exactly as the sequential scan does).
//     Distances, comparisons and tie-breaking are identical to the
//     original code, so the greedy cluster for each seed - and hence the
//     largest-cardinality cluster selected each round - is unchanged.
//   * Seeds are evaluated in chunks, in unclustered order.  Once a chunk
//     yields a best cardinality B, later seeds in the same round only
//     need to run while size + (#still-eligible candidates) > B; if that
//     upper bound drops to B or below the seed cannot win (ties go to the
//     earlier seed) and it is abandoned early.  This is a pure pruning
//     rule: it never changes which seed wins.
//   * After the GPU reports the winning seed's cardinality, that single
//     cluster is regenerated on the host with the same incremental
//     diameter rule to obtain its member list (cheap: one seed).
//
// The sequential rounds themselves are inherently dependent (each round
// consumes the previous round's cluster), so they remain on the host;
// everything inside a round is on the GPU.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <climits>
#include <cstdint>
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
// Device helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ double devDist(const double2& a, const double2& b) {
    const double dx = a.x - b.x;
    const double dy = a.y - b.y;
    return sqrt(dx * dx + dy * dy);
}

// Exact test dist(a,b) < thr.  Squared distances decide almost every pair;
// only pairs within a relative 1e-9 band of the threshold fall back to the
// sqrt comparison used by the original code, so the result is identical.
__device__ __forceinline__ bool devWithin(const double2& a, const double2& b,
                                          double thr, double thrLo, double thrHi) {
    const double dx = a.x - b.x;
    const double dy = a.y - b.y;
    const double d2 = dx * dx + dy * dy;
    if (d2 < thrLo) return true;
    if (d2 > thrHi) return false;
    return sqrt(d2) < thr;
}

// ---------------------------------------------------------------------------
// CSR neighbour-graph construction (block per row for counting,
// thread per row for filling; both produce neighbours in ascending order)
// ---------------------------------------------------------------------------

__global__ void countNeighboursKernel(const double2* __restrict__ pts, int N,
                                      double thr, double thrLo, double thrHi,
                                      int* __restrict__ counts) {
    const int row = blockIdx.x;
    const double2 p = pts[row];
    int cnt = 0;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        if (devWithin(p, pts[j], thr, thrLo, thrHi)) ++cnt;
    }
    // Block reduction.
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    for (int off = 16; off > 0; off >>= 1)
        cnt += __shfl_down_sync(0xffffffffu, cnt, off);
    __shared__ int warpSums[32];
    if (lane == 0) warpSums[wid] = cnt;
    __syncthreads();
    if (wid == 0) {
        int v = (lane < nwarps) ? warpSums[lane] : 0;
        for (int off = 16; off > 0; off >>= 1)
            v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) counts[row] = v;
    }
}

__global__ void fillNeighboursKernel(const double2* __restrict__ pts, int N,
                                     double thr, double thrLo, double thrHi,
                                     const int64_t* __restrict__ offsets,
                                     int* __restrict__ neighbours) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;
    const double2 p = pts[row];
    int64_t pos = offsets[row];
    for (int j = 0; j < N; ++j) {
        if (devWithin(p, pts[j], thr, thrLo, thrHi)) {
            neighbours[pos++] = j;
        }
    }
}

// ---------------------------------------------------------------------------
// Warp-per-seed candidate evaluation for one clustering round.
//
// Warp w evaluates seeds[roundOffset + w].  diam[] (one slot per neighbour
// of the seed, in the round's scratch buffer) holds the current diameter
// contribution of each candidate; INFINITY marks clustered, already-chosen
// and over-threshold candidates (the latter can never become eligible
// again since diameters only grow, so capping keeps semantics exact).
// ---------------------------------------------------------------------------

__global__ void evalSeedsKernel(const double2* __restrict__ pts,
                                const unsigned char* __restrict__ clustered,
                                const int64_t* __restrict__ csrOffsets,
                                const int* __restrict__ csrNeighbours,
                                const int* __restrict__ seeds,
                                const int64_t* __restrict__ segOffsets,
                                double* __restrict__ scratch,
                                int* __restrict__ cards,
                                int roundOffset, int chunkCount,
                                int bestKnown, double thr) {
    const int lane = threadIdx.x & 31;
    const int warpId = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    const int seedPos = roundOffset + warpId;
    if (warpId >= chunkCount) return;

    const int seed = seeds[seedPos];
    const int64_t segBegin = csrOffsets[seed];
    const int L = static_cast<int>(csrOffsets[seed + 1] - segBegin);
    const int* neigh = csrNeighbours + segBegin;
    double* diam = scratch + segOffsets[seedPos];

    const double INF = 1e300;
    const double2 seedPt = pts[seed];

    // Initialise diameters: distance to the seed, INF if already clustered.
    int validCount = 0;
    for (int p = lane; p < L; p += 32) {
        const int c = neigh[p];
        if (c == seed) {
            diam[p] = INF;  // seed is already a member
            ++validCount;
        } else if (clustered[c]) {
            diam[p] = INF;
        } else {
            diam[p] = devDist(seedPt, pts[c]);
            ++validCount;
        }
    }
    // Warp sum of validCount; broadcast so every lane branches uniformly
    // (divergent branches would deadlock the shuffle-based reductions).
    for (int off = 16; off > 0; off >>= 1)
        validCount += __shfl_down_sync(0xffffffffu, validCount, off);
    validCount = __shfl_sync(0xffffffffu, validCount, 0);

    int size = 1;  // the seed itself

    if (bestKnown >= 0 && validCount <= bestKnown) {
    } else {
        while (true) {
            // Local argmin (smallest segment position wins ties; the
            // segment is sorted by point id, matching the sequential scan).
            double bestD = INF;
            int bestP = INT_MAX;
            int eligible = 0;
            for (int p = lane; p < L; p += 32) {
                const double d = diam[p];
                if (d < thr) {
                    ++eligible;
                    if (d < bestD || (d == bestD && p < bestP)) {
                        bestD = d;
                        bestP = p;
                    }
                }
            }
            // Warp-reduce eligible count.
            for (int off = 16; off > 0; off >>= 1)
                eligible += __shfl_down_sync(0xffffffffu, eligible, off);
            // Warp-reduce argmin.
            for (int off = 16; off > 0; off >>= 1) {
                const double od = __shfl_down_sync(0xffffffffu, bestD, off);
                const int op = __shfl_down_sync(0xffffffffu, bestP, off);
                if (od < bestD || (od == bestD && op < bestP)) {
                    bestD = od;
                    bestP = op;
                }
            }
            bestD = __shfl_sync(0xffffffffu, bestD, 0);
            bestP = __shfl_sync(0xffffffffu, bestP, 0);
            eligible = __shfl_sync(0xffffffffu, eligible, 0);

            if (bestP == INT_MAX || !(bestD < thr)) break;  // no candidate left

            // Upper bound on the final cardinality; abandon seeds that
            // cannot strictly beat the incumbent from earlier chunks.
            if (bestKnown >= 0 && size + eligible <= bestKnown) {
                break;
            }

            const int chosen = neigh[bestP];
            const double2 chosenPt = pts[chosen];
            ++size;

            // Update diameters with the new member.
            for (int p = lane; p < L; p += 32) {
                if (p == bestP) {
                    diam[p] = INF;
                    continue;
                }
                const double d = diam[p];
                if (d >= INF * 0.5) continue;  // already ineligible/chosen
                const double nd = fmax(d, devDist(pts[neigh[p]], chosenPt));
                diam[p] = (nd >= thr) ? INF : nd;
            }
        }
    }
    if (lane == 0) cards[seedPos] = size;
}

// Regenerate one seed's greedy cluster on the host using exactly the same
// incremental-diameter rule (restricted to the seed's neighbour segment,
// which provably contains every point that could ever be added).
static std::vector<int> regenerateCluster(int seed,
                                          const std::vector<unsigned char>& clustered,
                                          const std::vector<Point>& points,
                                          const std::vector<long long>& csrOffsets,
                                          const std::vector<int>& csrNeighbours,
                                          double threshold) {
    const double INF = 1e300;
    const long long begin = csrOffsets[seed];
    const int L = static_cast<int>(csrOffsets[seed + 1] - begin);
    const int* neigh = csrNeighbours.data() + begin;

    std::vector<double> diam(L, INF);
    for (int p = 0; p < L; ++p) {
        const int c = neigh[p];
        if (!clustered[c]) diam[p] = distance(points[seed], points[c]);
    }

    std::vector<int> members;
    members.push_back(seed);
    for (int p = 0; p < L; ++p) {
        if (neigh[p] == seed) diam[p] = INF;
    }

    while (true) {
        int bestPos = -1;
        double bestD = INF;
        for (int p = 0; p < L; ++p) {
            const double d = diam[p];
            if (d < threshold && d < bestD) {
                bestD = d;
                bestPos = p;
            }
        }
        if (bestPos < 0) break;
        const int chosen = neigh[bestPos];
        members.push_back(chosen);
        diam[bestPos] = INF;
        for (int p = 0; p < L; ++p) {
            if (diam[p] >= INF * 0.5) continue;
            const double nd = std::max(diam[p], distance(points[neigh[p]], points[chosen]));
            diam[p] = (nd >= threshold) ? INF : nd;
        }
    }
    return members;
}

// Main QT clustering algorithm (GPU-accelerated)
std::vector<Cluster> qtClustering(const std::vector<Point>& points,
                                  const double threshold) {
    const int N = static_cast<int>(points.size());
    std::vector<Cluster> clusters;
    if (N <= 0) return clusters;

    const double thr2 = threshold * threshold;
    const double thrLo = thr2 * (1.0 - 1e-9);
    const double thrHi = thr2 * (1.0 + 1e-9);

    // Device / host copies of the points.
    std::vector<double2> hpts(N);
    for (int i = 0; i < N; ++i) hpts[i] = {points[i].x, points[i].y};

    double2* d_pts = nullptr;
    int* d_counts = nullptr;
    int64_t* d_offsets = nullptr;
    int* d_neighbours = nullptr;
    unsigned char* d_clustered = nullptr;
    int* d_seeds = nullptr;
    int64_t* d_seg = nullptr;
    double* d_scratch = nullptr;
    int* d_cards = nullptr;

    cudaMalloc(&d_pts, sizeof(double2) * N);
    cudaMemcpy(d_pts, hpts.data(), sizeof(double2) * N, cudaMemcpyHostToDevice);

    // --- Build CSR neighbour graph -------------------------------------
    cudaMalloc(&d_counts, sizeof(int) * N);
    countNeighboursKernel<<<N, 256>>>(d_pts, N, threshold, thrLo, thrHi, d_counts);

    std::vector<int> hcounts(N);
    cudaMemcpy(hcounts.data(), d_counts, sizeof(int) * N, cudaMemcpyDeviceToHost);
    cudaFree(d_counts);
    d_counts = nullptr;

    std::vector<long long> hOffsets(N + 1, 0);
    for (int i = 0; i < N; ++i) hOffsets[i + 1] = hOffsets[i] + hcounts[i];
    const long long E = hOffsets[N];

    cudaMalloc(&d_offsets, sizeof(int64_t) * (N + 1));
    {
        std::vector<int64_t> tmp(N + 1);
        for (int i = 0; i <= N; ++i) tmp[i] = hOffsets[i];
        cudaMemcpy(d_offsets, tmp.data(), sizeof(int64_t) * (N + 1), cudaMemcpyHostToDevice);
    }
    cudaMalloc(&d_neighbours, sizeof(int) * std::max<long long>(E, 1));
    {
        const int threads = 256;
        const int blocks = (N + threads - 1) / threads;
        fillNeighboursKernel<<<blocks, threads>>>(d_pts, N, threshold, thrLo, thrHi,
                                                  d_offsets, d_neighbours);
    }
    std::vector<int> hNeighbours(static_cast<size_t>(E));
    if (E > 0) {
        cudaMemcpy(hNeighbours.data(), d_neighbours, sizeof(int) * E, cudaMemcpyDeviceToHost);
    }
    cudaDeviceSynchronize();

    // --- Scratch buffers ------------------------------------------------
    cudaMalloc(&d_clustered, N);
    cudaMalloc(&d_seeds, sizeof(int) * N);
    cudaMalloc(&d_seg, sizeof(int64_t) * (N + 1));
    cudaMalloc(&d_scratch, sizeof(double) * std::max<long long>(E, 1));
    cudaMalloc(&d_cards, sizeof(int) * N);

    // Chunk size: enough warps to fill the device in one launch.
    int chunkSeeds = 256;
    {
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            // Moderate chunk: enough warps to fill the device, small
            // enough that the best-so-far pruning applies before too
            // many seeds have been simulated in a round.
            chunkSeeds = std::max(256, std::min(512, prop.multiProcessorCount * 8));
        }
        chunkSeeds = ((chunkSeeds + 7) / 8) * 8;
    }

    std::vector<unsigned char> clustered(N, 0);
    std::vector<int> unclustered;
    unclustered.reserve(N);
    for (int i = 0; i < N; ++i) unclustered.push_back(i);

    std::vector<int64_t> hSeg(N + 1);
    std::vector<int> hCards(chunkSeeds);

    while (!unclustered.empty()) {
        const int M = static_cast<int>(unclustered.size());

        // Segment offsets into the scratch buffer for this round's seeds.
        hSeg[0] = 0;
        for (int i = 0; i < M; ++i) {
            const int s = unclustered[i];
            hSeg[i + 1] = hSeg[i] + (hOffsets[s + 1] - hOffsets[s]);
        }

        cudaMemcpy(d_seeds, unclustered.data(), sizeof(int) * M, cudaMemcpyHostToDevice);
        cudaMemcpy(d_seg, hSeg.data(), sizeof(int64_t) * (M + 1), cudaMemcpyHostToDevice);
        cudaMemcpy(d_clustered, clustered.data(), N, cudaMemcpyHostToDevice);

        int bestCard = -1;
        int bestSeed = -1;

        for (int chunkStart = 0; chunkStart < M; chunkStart += chunkSeeds) {
            const int cnt = std::min(chunkSeeds, M - chunkStart);
            const int blocks = (cnt + 7) / 8;  // 8 warps (256 threads) per block
            evalSeedsKernel<<<blocks, 256>>>(d_pts, d_clustered, d_offsets, d_neighbours,
                                             d_seeds, d_seg, d_scratch, d_cards,
                                             chunkStart, cnt, bestCard, threshold);
            cudaMemcpy(hCards.data(), d_cards + chunkStart, sizeof(int) * cnt,
                       cudaMemcpyDeviceToHost);
            for (int i = 0; i < cnt; ++i) {
                if (hCards[i] > bestCard) {
                    bestCard = hCards[i];
                    bestSeed = unclustered[chunkStart + i];
                }
            }
        }

        if (bestSeed < 0 || bestCard <= 0) break;  // cannot happen: seed alone qualifies

        Cluster cluster;
        cluster.seed_point = bestSeed;
        cluster.members = regenerateCluster(bestSeed, clustered, points,
                                            hOffsets, hNeighbours, threshold);
        clusters.push_back(cluster);

        for (int m : cluster.members) clustered[m] = 1;

        std::vector<int> remaining;
        remaining.reserve(unclustered.size());
        for (int idx : unclustered) {
            if (!clustered[idx]) remaining.push_back(idx);
        }
        unclustered.swap(remaining);
    }

    cudaFree(d_pts);
    cudaFree(d_offsets);
    cudaFree(d_neighbours);
    cudaFree(d_clustered);
    cudaFree(d_seeds);
    cudaFree(d_seg);
    cudaFree(d_scratch);
    cudaFree(d_cards);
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

    // Initialise the CUDA context (device selection, driver and module
    // loading) before starting the timer below: context creation is
    // one-off program initialisation, like the data generation above,
    // not part of the clustering work being measured.
    {
        void* probe = nullptr;
        if (cudaMalloc(&probe, 1) == cudaSuccess) {
            cudaFree(probe);
        }
        cudaDeviceSynchronize();
    }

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
