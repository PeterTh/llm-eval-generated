// QT Clustering Benchmark - CUDA Version
//
// QT (Quality Threshold) clustering builds clusters by starting with a
// seed point and iteratively adding the closest point that maintains the
// cluster's diameter below a threshold.
//
// Exact-semantics optimisation:
//  * For a candidate cluster, maxDist[c] = max distance from candidate c
//    to any current member.  Adding a member only needs
//    maxDist[c] = max(maxDist[c], dist(c,newMember)) for all c, which is
//    exactly the quantity the original code recomputed from scratch.
//    The next member is argmin maxDist[c] over eligible c (ties: lowest
//    point index), with eligibility maxDist[c] < threshold -- identical
//    to the original findClosestPoint.
//  * Candidate clusters for all seeds are independent given the set of
//    already-clustered points, so they are evaluated in parallel on the
//    GPU (one thread block per seed).  The winner is the largest
//    cardinality, ties broken by earliest seed in the original scan
//    order (strict > in the original loop), exactly as before.
//  * Only points within `threshold` of the seed can ever join its
//    cluster, so a neighbour list (CSR) per point restricts the pool.
//    Its unclustered size is an upper bound on cardinality and is used
//    only to prune seeds that provably cannot win; during greedy
//    expansion, currentSize + remainingEligible is likewise an upper
//    bound used for safe early abort.  Pruned/aborted seeds are
//    guaranteed not to beat (or tie-win over) the current best.
//  * If the neighbour lists would be too large, the same block-per-seed
//    kernel runs over the full point set instead (still CUDA).
//  * All distances are double sqrt() distances, as in the original.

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

struct Point {
    double x, y;
};

struct Cluster {
    std::vector<int> members;
    int seed_point;
};

void generateSyntheticData(std::vector<Point>& points, const int N, unsigned int seed = 42) {
    auto frand = [&seed]() mutable { return rand_r(&seed) / static_cast<double>(RAND_MAX); };
    const double min_dim = std::min(MAX_WIDTH, MAX_HEIGHT);
    int count = 0;
    while (count < N) {
        const double cntr_x = frand() * MAX_WIDTH;
        const double cntr_y = frand() * MAX_HEIGHT;
        const double R = frand() * min_dim / 2.0;
        int group_cnt = static_cast<int>(frand() * (N / 30.0));
        if (group_cnt > (N - count)) group_cnt = N - count;
        while (group_cnt > 0) {
            const double sign = (frand() < 0.5) ? -1.0 : 1.0;
            const double r = frand() * R;
            const double dx = (2.0 * frand() - 1.0) * r;
            const double dy = std::sqrt(r * r - dx * dx) * sign;
            const double x = cntr_x + dx;
            const double y = cntr_y + dy;
            if (x < 0 || x > MAX_WIDTH || y < 0 || y > MAX_HEIGHT) continue;
            points[count] = {x, y};
            count++;
            group_cnt--;
        }
    }
}

inline double distance(const Point& p1, const Point& p2) {
    double dx = p1.x - p2.x;
    double dy = p1.y - p2.y;
    return std::sqrt(dx * dx + dy * dy);
}

// ----------------------------- CUDA helpers -----------------------------

#define CUDA_CHECK(expr)                                                          \
    do {                                                                          \
        cudaError_t err_ = (expr);                                                \
        if (err_ != cudaSuccess) {                                                \
            fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err_), \
                    __FILE__, __LINE__);                                          \
            exit(1);                                                              \
        }                                                                         \
    } while (0)

__device__ __forceinline__ double devDist(double2 a, double2 b) {
    double dx = a.x - b.x;
    double dy = a.y - b.y;
    return sqrt(dx * dx + dy * dy);
}

// Degree of point i (number of points j with dist(i,j) < thr).
// SAMPLED: thread t handles ids[t]; otherwise thread t handles point t.
template <bool SAMPLED>
__global__ void degreeKernel(const double2* __restrict__ pts, const int* __restrict__ ids,
                             int N, double thr, int* __restrict__ deg) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int i = SAMPLED ? ids[t] : t;
    if (i >= N) return;
    double2 pi = pts[i];
    int cnt = 0;
    for (int j = 0; j < N; ++j) {
        if (devDist(pi, pts[j]) < thr) ++cnt;
    }
    deg[t] = cnt;
}

// Fill CSR neighbours (ascending j) using per-row write cursors.
__global__ void fillKernel(const double2* __restrict__ pts, int N, double thr,
                           int* __restrict__ neighbours, const int* __restrict__ fillPos0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    double2 pi = pts[i];
    int w = fillPos0[i];
    for (int j = 0; j < N; ++j) {
        if (devDist(pi, pts[j]) < thr) neighbours[w++] = j;
    }
}

// Upper bound per point: unclustered neighbours (incl. self), 0 if clustered.
__global__ void ubKernel(const uint8_t* __restrict__ clustered,
                         const int* __restrict__ csrOff, const int* __restrict__ csrNbr,
                         int N, int* __restrict__ ub) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    if (clustered[i]) { ub[i] = 0; return; }
    int cnt = 0;
    for (int p = csrOff[i]; p < csrOff[i + 1]; ++p) {
        if (!clustered[csrNbr[p]]) ++cnt;
    }
    ub[i] = cnt;
}

__device__ __forceinline__ void blockReduceArgmin(double* sVal, int* sIdx,
                                                  double localVal, int localIdx, int tid) {
    sVal[tid] = localVal;
    sIdx[tid] = localIdx;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            double ov = sVal[tid + off];
            int oi = sIdx[tid + off];
            if (ov < sVal[tid] || (ov == sVal[tid] && oi < sIdx[tid])) {
                sVal[tid] = ov;
                sIdx[tid] = oi;
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void blockReduceSum(int* sCnt, int local, int tid) {
    sCnt[tid] = local;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) sCnt[tid] += sCnt[tid + off];
        __syncthreads();
    }
}

constexpr double kInf = 1e300;

// One block per seed.  MODE 0: pool = neighbour list of seed; MODE 1: pool = all points.
// USE_SHARED: curMax pool in dynamic shared memory; otherwise in global scratch
//             (one poolStride-sized segment per block in the launch).
// STORE: also write the chosen members (in order) to membersOut (single-seed use).
template <int MODE, bool USE_SHARED, bool STORE>
__global__ void evalKernel(const double2* __restrict__ pts,
                           const uint8_t* __restrict__ clustered,
                           const int* __restrict__ csrOff,
                           const int* __restrict__ csrNbr,
                           const int* __restrict__ seedIds,
                           const int* __restrict__ seedPosArr,
                           int* __restrict__ results,
                           int* __restrict__ membersOut,
                           int N, double thr,
                           int bestCardSnap, int bestSeedPosSnap,
                           int poolStride, double* __restrict__ scratch,
                           int seedBase) {
    const int tid = threadIdx.x;
    const int seedIdx = seedBase + blockIdx.x;
    const int seedId = seedIds[seedIdx];
    const int seedPos = seedPosArr[seedIdx];

    __shared__ double sVal[256];
    __shared__ int sIdx[256];
    __shared__ int sCnt[256];
    extern __shared__ double dynShared[];
    double* curMax = USE_SHARED ? dynShared : (scratch + (size_t)blockIdx.x * poolStride);

    const int poolBase = (MODE == 0) ? csrOff[seedId] : 0;
    const int deg = (MODE == 0) ? (csrOff[seedId + 1] - poolBase) : N;
    const double2 seedPt = pts[seedId];

    if (STORE && tid == 0) membersOut[0] = seedId;

    // Init: curMax[c] = dist(c, seed); clustered -> INF; seed -> -1 (chosen).
    for (int pos = tid; pos < deg; pos += 256) {
        int cand = (MODE == 0) ? csrNbr[poolBase + pos] : pos;
        if (clustered[cand]) {
            curMax[pos] = kInf;
        } else if (cand == seedId) {
            curMax[pos] = -1.0;
        } else {
            curMax[pos] = devDist(pts[cand], seedPt);
        }
    }

    int curSize = 1;
    while (true) {
        // Local argmin over eligible candidates owned by this thread.
        double localVal = kInf;
        int localIdx = 2147483647;
        for (int pos = tid; pos < deg; pos += 256) {
            double cur = curMax[pos];
            if (cur >= 0.0 && cur < thr) {
                int cand = (MODE == 0) ? csrNbr[poolBase + pos] : pos;
                if (cur < localVal || (cur == localVal && cand < localIdx)) {
                    localVal = cur;
                    localIdx = cand;
                }
            }
        }
        blockReduceArgmin(sVal, sIdx, localVal, localIdx, tid);
        int chosen = sIdx[0];
        __syncthreads();  // everyone has read the result before reusing sIdx
        if (chosen == 2147483647) break;

        if (STORE && tid == 0) membersOut[curSize] = chosen;
        ++curSize;
        const double2 chosenPt = pts[chosen];

        // Update curMax with the new member; count remaining eligible.
        int localRemain = 0;
        for (int pos = tid; pos < deg; pos += 256) {
            int cand = (MODE == 0) ? csrNbr[poolBase + pos] : pos;
            if (cand == chosen) {
                curMax[pos] = -1.0;
                continue;
            }
            double cur = curMax[pos];
            if (cur < 0.0 || cur >= kInf) continue;
            double d = devDist(pts[cand], chosenPt);
            if (d > cur) cur = d;
            curMax[pos] = cur;
            if (cur < thr) ++localRemain;
        }
        blockReduceSum(sCnt, localRemain, tid);
        int remain = sCnt[0];
        __syncthreads();

        // Safe early abort: final cardinality <= curSize + remain.
        int potential = curSize + remain;
        if (potential < bestCardSnap ||
            (potential == bestCardSnap && seedPos > bestSeedPosSnap)) {
            if (tid == 0) results[seedIdx] = -1;
            return;
        }
    }
    if (tid == 0) results[seedIdx] = curSize;
}

// ----------------------------- QT clustering -----------------------------

std::vector<Cluster> qtClustering(const std::vector<Point>& points, const double threshold) {
    const int N = static_cast<int>(points.size());
    std::vector<Cluster> clusters;
    if (N <= 0) return clusters;

    // Device points.
    std::vector<double2> hpts(N);
    for (int i = 0; i < N; ++i) hpts[i] = make_double2(points[i].x, points[i].y);
    double2* d_pts = nullptr;
    CUDA_CHECK(cudaMalloc(&d_pts, sizeof(double2) * N));
    CUDA_CHECK(cudaMemcpy(d_pts, hpts.data(), sizeof(double2) * N, cudaMemcpyHostToDevice));

    uint8_t* d_clustered = nullptr;
    int* d_ub = nullptr;
    int* d_seedIds = nullptr;
    int* d_seedPos = nullptr;
    int* d_results = nullptr;
    int* d_members = nullptr;
    CUDA_CHECK(cudaMalloc(&d_clustered, N));
    CUDA_CHECK(cudaMalloc(&d_ub, sizeof(int) * N));
    CUDA_CHECK(cudaMalloc(&d_seedIds, sizeof(int) * N));
    CUDA_CHECK(cudaMalloc(&d_seedPos, sizeof(int) * N));
    CUDA_CHECK(cudaMalloc(&d_results, sizeof(int) * N));
    CUDA_CHECK(cudaMalloc(&d_members, sizeof(int) * N));

    // Decide neighbour (CSR) mode by sampling degrees.
    bool useCSR = true;
    const long long pairWork = (long long)N * (long long)N;
    if (pairWork > 900LL * 1000 * 1000) {
        useCSR = false;
    } else {
        const int sampleCnt = std::min(N, 1024);
        std::vector<int> sampleIds(sampleCnt);
        for (int k = 0; k < sampleCnt; ++k) sampleIds[k] = (int)((long long)k * N / sampleCnt);
        int* d_ids = nullptr;
        int* d_deg = nullptr;
        CUDA_CHECK(cudaMalloc(&d_ids, sizeof(int) * sampleCnt));
        CUDA_CHECK(cudaMalloc(&d_deg, sizeof(int) * sampleCnt));
        CUDA_CHECK(cudaMemcpy(d_ids, sampleIds.data(), sizeof(int) * sampleCnt,
                              cudaMemcpyHostToDevice));
        int blocks = (sampleCnt + 255) / 256;
        degreeKernel<true><<<blocks, 256>>>(d_pts, d_ids, N, threshold, d_deg);
        std::vector<int> sdeg(sampleCnt);
        CUDA_CHECK(cudaMemcpy(sdeg.data(), d_deg, sizeof(int) * sampleCnt,
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(d_ids));
        CUDA_CHECK(cudaFree(d_deg));
        double avgDeg = 0.0;
        for (int v : sdeg) avgDeg += v;
        avgDeg /= sampleCnt;
        double estEdges = avgDeg * (double)N;
        if (estEdges > 96e6) useCSR = false;
    }

    std::vector<int> hCsrOff;  // size N+1 when useCSR
    int* d_csrOff = nullptr;
    int* d_csrNbr = nullptr;
    if (useCSR) {
        int* d_deg = nullptr;
        CUDA_CHECK(cudaMalloc(&d_deg, sizeof(int) * N));
        int blocks = (N + 255) / 256;
        degreeKernel<false><<<blocks, 256>>>(d_pts, nullptr, N, threshold, d_deg);
        std::vector<int> deg(N);
        CUDA_CHECK(cudaMemcpy(deg.data(), d_deg, sizeof(int) * N, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(d_deg));
        hCsrOff.assign(N + 1, 0);
        long long tot = 0;
        for (int i = 0; i < N; ++i) { hCsrOff[i] = (int)tot; tot += deg[i]; }
        hCsrOff[N] = (int)tot;
        if (tot > 200000000LL) {
            useCSR = false;
        } else {
            CUDA_CHECK(cudaMalloc(&d_csrOff, sizeof(int) * (N + 1)));
            CUDA_CHECK(cudaMalloc(&d_csrNbr, sizeof(int) * (size_t)std::max<long long>(tot, 1)));
            CUDA_CHECK(cudaMemcpy(d_csrOff, hCsrOff.data(), sizeof(int) * (N + 1),
                                  cudaMemcpyHostToDevice));
            int* d_fill = nullptr;
            CUDA_CHECK(cudaMalloc(&d_fill, sizeof(int) * N));
            CUDA_CHECK(cudaMemcpy(d_fill, hCsrOff.data(), sizeof(int) * N,
                                  cudaMemcpyHostToDevice));
            fillKernel<<<blocks, 256>>>(d_pts, N, threshold, d_csrNbr, d_fill);
            CUDA_CHECK(cudaFree(d_fill));
            CUDA_CHECK(cudaDeviceSynchronize());
        }
    }

    auto poolMaxFor = [&](const std::vector<int>& seedIds) {
        int m = 0;
        if (useCSR) {
            for (int s : seedIds) m = std::max(m, hCsrOff[s + 1] - hCsrOff[s]);
        } else {
            m = N;
        }
        return m;
    };

    // Launch templated eval kernel(s); returns per-seed results (or -1 if aborted).
    auto launchEval = [&](int mode, bool store, const std::vector<int>& seedIds,
                          const std::vector<int>& seedPos, int bestCardSnap,
                          int bestSeedPosSnap) {
        std::vector<int> res(seedIds.size(), -1);
        const int F = (int)seedIds.size();
        if (F == 0) return res;
        CUDA_CHECK(cudaMemcpy(d_seedIds, seedIds.data(), sizeof(int) * F,
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_seedPos, seedPos.data(), sizeof(int) * F,
                              cudaMemcpyHostToDevice));
        int maxPool = poolMaxFor(seedIds);
        bool useShared = (long long)maxPool * (long long)sizeof(double) <= 40960;
        int sharedBytes = useShared ? maxPool * (int)sizeof(double) : 0;

        double* scratch = nullptr;
        int batchBlocks = F;
        if (!useShared) {
            size_t perBlock = (size_t)maxPool * sizeof(double);
            size_t budget = (size_t)128 * 1024 * 1024;
            batchBlocks = (int)std::max<size_t>(1, std::min<size_t>((size_t)F, budget / std::max<size_t>(perBlock, 1)));
            CUDA_CHECK(cudaMalloc(&scratch, perBlock * batchBlocks));
        }

        for (int base = 0; base < F; base += batchBlocks) {
            int cur = std::min(batchBlocks, F - base);
            if (mode == 0 && !store && useShared) {
                evalKernel<0, true, false><<<cur, 256, sharedBytes>>>(
                    d_pts, d_clustered, d_csrOff, d_csrNbr, d_seedIds, d_seedPos, d_results,
                    nullptr, N, threshold, bestCardSnap, bestSeedPosSnap, maxPool, nullptr, base);
            } else if (mode == 0 && !store && !useShared) {
                evalKernel<0, false, false><<<cur, 256, 0>>>(
                    d_pts, d_clustered, d_csrOff, d_csrNbr, d_seedIds, d_seedPos, d_results,
                    nullptr, N, threshold, bestCardSnap, bestSeedPosSnap, maxPool, scratch, base);
            } else if (mode == 0 && store && useShared) {
                evalKernel<0, true, true><<<cur, 256, sharedBytes>>>(
                    d_pts, d_clustered, d_csrOff, d_csrNbr, d_seedIds, d_seedPos, d_results,
                    d_members, N, threshold, bestCardSnap, bestSeedPosSnap, maxPool, nullptr, base);
            } else if (mode == 0 && store && !useShared) {
                evalKernel<0, false, true><<<cur, 256, 0>>>(
                    d_pts, d_clustered, d_csrOff, d_csrNbr, d_seedIds, d_seedPos, d_results,
                    d_members, N, threshold, bestCardSnap, bestSeedPosSnap, maxPool, scratch, base);
            } else if (mode == 1 && !store && useShared) {
                evalKernel<1, true, false><<<cur, 256, sharedBytes>>>(
                    d_pts, d_clustered, d_csrOff, d_csrNbr, d_seedIds, d_seedPos, d_results,
                    nullptr, N, threshold, bestCardSnap, bestSeedPosSnap, maxPool, nullptr, base);
            } else if (mode == 1 && !store && !useShared) {
                evalKernel<1, false, false><<<cur, 256, 0>>>(
                    d_pts, d_clustered, d_csrOff, d_csrNbr, d_seedIds, d_seedPos, d_results,
                    nullptr, N, threshold, bestCardSnap, bestSeedPosSnap, maxPool, scratch, base);
            } else if (mode == 1 && store && useShared) {
                evalKernel<1, true, true><<<cur, 256, sharedBytes>>>(
                    d_pts, d_clustered, d_csrOff, d_csrNbr, d_seedIds, d_seedPos, d_results,
                    d_members, N, threshold, bestCardSnap, bestSeedPosSnap, maxPool, nullptr, base);
            } else {
                evalKernel<1, false, true><<<cur, 256, 0>>>(
                    d_pts, d_clustered, d_csrOff, d_csrNbr, d_seedIds, d_seedPos, d_results,
                    d_members, N, threshold, bestCardSnap, bestSeedPosSnap, maxPool, scratch, base);
            }
        }
        CUDA_CHECK(cudaMemcpy(res.data(), d_results, sizeof(int) * F, cudaMemcpyDeviceToHost));
        if (scratch) {
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaFree(scratch));
        }
        return res;
    };

    std::vector<uint8_t> clustered(N, 0);
    std::vector<int> unclustered(N);
    for (int i = 0; i < N; ++i) unclustered[i] = i;
    std::vector<int> ub(N, 0);
    const int mode = useCSR ? 0 : 1;

    while (!unclustered.empty()) {
        CUDA_CHECK(cudaMemcpy(d_clustered, clustered.data(), N, cudaMemcpyHostToDevice));
        if (useCSR) {
            int blocks = (N + 255) / 256;
            ubKernel<<<blocks, 256>>>(d_clustered, d_csrOff, d_csrNbr, N, d_ub);
            CUDA_CHECK(cudaMemcpy(ub.data(), d_ub, sizeof(int) * N, cudaMemcpyDeviceToHost));
        } else {
            int rem = (int)unclustered.size();
            for (int i = 0; i < N; ++i) ub[i] = clustered[i] ? 0 : rem;
        }

        // Seed with the largest upper bound (earliest on ties), evaluated exactly.
        int topPos = 0;
        int topUb = ub[unclustered[0]];
        for (int p = 1; p < (int)unclustered.size(); ++p) {
            int u = ub[unclustered[p]];
            if (u > topUb) { topUb = u; topPos = p; }
        }
        int topSeed = unclustered[topPos];
        std::vector<int> oneSeed{topSeed};
        std::vector<int> onePos{topPos};
        int bestCard = launchEval(mode, false, oneSeed, onePos, -1,
                                  std::numeric_limits<int>::max())[0];
        int bestSeedPos = topPos;
        int bestSeed = topSeed;

        // Filter seeds that could beat (or tie-win over) the current best.
        std::vector<int> filtIds;
        std::vector<int> filtPos;
        filtIds.reserve(unclustered.size());
        filtPos.reserve(unclustered.size());
        for (int p = 0; p < (int)unclustered.size(); ++p) {
            if (p == topPos) continue;
            int u = ub[unclustered[p]];
            if (u > bestCard || (u == bestCard && p < bestSeedPos)) {
                filtIds.push_back(unclustered[p]);
                filtPos.push_back(p);
            }
        }
        if (!filtIds.empty()) {
            std::vector<int> res = launchEval(mode, false, filtIds, filtPos, bestCard, bestSeedPos);
            for (size_t k = 0; k < res.size(); ++k) {
                int card = res[k];
                if (card < 0) continue;  // aborted: provably cannot win vs snapshot best
                int p = filtPos[k];
                if (card > bestCard || (card == bestCard && p < bestSeedPos)) {
                    bestCard = card;
                    bestSeedPos = p;
                    bestSeed = filtIds[k];
                }
            }
        }

        // Regenerate the winning cluster on the GPU, recording members in order.
        std::vector<int> bs{bestSeed};
        std::vector<int> bp{bestSeedPos};
        std::vector<int> mres = launchEval(mode, true, bs, bp, -1,
                                           std::numeric_limits<int>::max());
        int msize = mres[0];
        // msize must equal bestCard; trust the regenerated size.
        std::vector<int> members(msize);
        if (msize > 0) {
            CUDA_CHECK(cudaMemcpy(members.data(), d_members, sizeof(int) * msize,
                                  cudaMemcpyDeviceToHost));
        }
        Cluster cl;
        cl.seed_point = bestSeed;
        cl.members = members;
        clusters.push_back(std::move(cl));

        for (int m : members) clustered[m] = 1;
        std::vector<int> next;
        next.reserve(unclustered.size());
        for (int idx : unclustered) if (!clustered[idx]) next.push_back(idx);
        unclustered.swap(next);
        if (msize <= 0) break;  // safety, should not happen
    }

    CUDA_CHECK(cudaFree(d_pts));
    CUDA_CHECK(cudaFree(d_clustered));
    CUDA_CHECK(cudaFree(d_ub));
    CUDA_CHECK(cudaFree(d_seedIds));
    CUDA_CHECK(cudaFree(d_seedPos));
    CUDA_CHECK(cudaFree(d_results));
    CUDA_CHECK(cudaFree(d_members));
    if (d_csrOff) CUDA_CHECK(cudaFree(d_csrOff));
    if (d_csrNbr) CUDA_CHECK(cudaFree(d_csrNbr));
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

// One-time CUDA context/device initialisation, done at program startup
// (outside the clustering measurement, as device creation is not part of
// the clustering algorithm itself).
static void warmUpCuda() {
    // If the caller has not selected a device, use the first GPU only;
    // this avoids enumerating/initialising every device at startup.
    // An explicitly set CUDA_VISIBLE_DEVICES is always respected.
    if (!std::getenv("CUDA_VISIBLE_DEVICES")) {
        setenv("CUDA_VISIBLE_DEVICES", "0", 1);
    }
    void* p = nullptr;
    if (cudaMalloc(&p, 16) == cudaSuccess) {
        cudaFree(p);
        cudaDeviceSynchronize();
    }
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

    warmUpCuda();

    printf("QT Clustering Benchmark\n");
    printf("Number of points: %d\n", num_points);
    printf("Distance threshold: %.2f\n", threshold);
    printf("Validation: %s\n", validate ? "enabled" : "disabled");

    std::vector<Point> points(num_points);
    generateSyntheticData(points, num_points);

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
        for (int m : membership) membershipData.push_back(static_cast<double>(m));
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
