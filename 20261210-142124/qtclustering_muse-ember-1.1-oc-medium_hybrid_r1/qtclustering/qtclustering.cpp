// QT Clustering Benchmark - Hybrid MPI + OpenMP + CUDA Version
//
// QT (Quality Threshold) clustering builds clusters by starting with a
// seed point and iteratively adding the closest point that maintains the
// cluster's diameter below a threshold.  In each outer iteration the
// algorithm must evaluate a candidate cluster for *every* still
// unclustered seed and keep the largest one (ties: smallest seed).
//
// Hybrid parallelisation (the only execution mode):
//   * MPI   -- point i is owned by rank i % world (static partition,
//              matching the distributed CSR rows); per outer iteration
//              each rank finds its local best candidate and a single
//              deterministic reduction (larger cardinality, then smaller
//              seed) selects the global best seed on every rank.  The
//              seed's owner regenerates the winning cluster and its
//              member list is broadcast so all ranks stay in sync.
//   * CUDA  -- one thread block per seed evaluates that seed's candidate
//              cluster on the GPU.  Blocks cooperatively scan/update the
//              seed's neighbour list held in device memory.
//   * OpenMP-- the CSR neighbour graph (used by both device code and the
//              host-side regeneration) is built with parallel loops, and
//              cluster validation diameters are computed in parallel.
//              If no CUDA device is present the per-seed candidate
//              evaluation falls back to an OpenMP loop with identical
//              semantics (correctness safety net, not a mode switch).
//
// Semantics-preserving optimisations shared by all paths:
//   1. Neighbour restriction: a point can join a cluster seeded at s
//      only if dist(point, s) < threshold (its max distance to the
//      members, which include s, must be < threshold).  Hence candidate
//      generation only ever scans the seed's threshold-neighbour list
//      (CSR), sorted by point id.
//   2. Incremental max-distance: for a candidate x maintain
//      curMax[x] = max distance from x to the current members.  Adding
//      a member only requires curMax[x] = max(curMax[x], dist(x, added))
//      -- O(deg) per added point instead of O(N * cluster_size).
//      curMax is non-decreasing, so once it reaches the threshold the
//      point can never be added to this candidate cluster and is
//      retired (set to +INF).
//   Distances are computed with the exact original formula
//   sqrt(dx*dx + dy*dy) in double precision (no fast-math), the scan
//   order is increasing point id, and strict "<" comparisons reproduce
//   the original tie-breaking exactly: closest point ties go to the
//   lowest id, best-cluster ties go to the lowest seed.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include <mpi.h>
#include <omp.h>
#include <cuda_runtime.h>

#include "../common/results_output.hpp"

static const double MAX_WIDTH = 20.0;
static const double MAX_HEIGHT = 20.0;
static const double kInf = 1e100;

// Structure to represent a point in 2D space
struct Point {
    double x, y;
};
static_assert(sizeof(Point) == 2 * sizeof(double), "Point must be two doubles");

// Structure to represent a cluster
struct Cluster {
    std::vector<int> members;
    int seed_point;
};

// Generate synthetic 2D point data in clusters (identical to sequential)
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

// Calculate Euclidean distance between two points (original formula)
inline double distance(const Point& p1, const Point& p2) {
    double dx = p1.x - p2.x;
    double dy = p1.y - p2.y;
    return std::sqrt(dx * dx + dy * dy);
}

// ---------------------------------------------------------------------------
// CSR threshold-neighbour graph, distributed by owner: this rank stores
// rows only for points i with i % world == rank (slot = (i-rank)/world),
// each row listing all j != i (increasing) with distance(i,j) < threshold
// plus the corresponding distances.  Building only owned rows makes the
// O(N^2) preprocessing truly distributed instead of duplicated per rank.
// ---------------------------------------------------------------------------
struct NeighborGraph {
    std::vector<int> offsets;    // size owned+1, into neighbors/dists
    std::vector<int> neighbors;  // size E_local, global ids, sorted per row
    std::vector<double> dists;   // size E_local
    int owned = 0;
};

NeighborGraph buildNeighborGraph(const std::vector<Point>& points, double threshold,
                                 int rank, int world) {
    const int N = static_cast<int>(points.size());
    NeighborGraph g;
    const int owned = (N > rank) ? (1 + (N - 1 - rank) / world) : 0;
    g.owned = owned;
    g.offsets.assign(owned + 1, 0);
    auto pointOfSlot = [&](int slot) { return rank + slot * world; };

    // Count degrees of owned rows in parallel.
    std::vector<int> degrees(owned, 0);
#pragma omp parallel for schedule(static)
    for (int s = 0; s < owned; ++s) {
        const int i = pointOfSlot(s);
        const double xi = points[i].x, yi = points[i].y;
        int deg = 0;
        for (int j = 0; j < N; ++j) {
            if (j == i) continue;
            const double dx = xi - points[j].x;
            if (std::fabs(dx) >= threshold) continue;  // dist >= |dx| >= thr
            const double dy = yi - points[j].y;
            if (std::fabs(dy) >= threshold) continue;
            if (std::sqrt(dx * dx + dy * dy) < threshold) ++deg;
        }
        degrees[s] = deg;
    }

    size_t total = 0;
    for (int s = 0; s < owned; ++s) {
        g.offsets[s] = static_cast<int>(total);
        total += static_cast<size_t>(degrees[s]);
    }
    g.offsets[owned] = static_cast<int>(total);
    g.neighbors.assign(total, -1);
    g.dists.assign(total, 0.0);

    // Fill owned rows in parallel (each row written by one thread).
#pragma omp parallel for schedule(static)
    for (int s = 0; s < owned; ++s) {
        const int i = pointOfSlot(s);
        const double xi = points[i].x, yi = points[i].y;
        int pos = g.offsets[s];
        for (int j = 0; j < N; ++j) {
            if (j == i) continue;
            const double dx = xi - points[j].x;
            if (std::fabs(dx) >= threshold) continue;
            const double dy = yi - points[j].y;
            if (std::fabs(dy) >= threshold) continue;
            const double d = std::sqrt(dx * dx + dy * dy);
            if (d < threshold) {
                g.neighbors[pos] = j;
                g.dists[pos] = d;
                ++pos;
            }
        }
    }
    return g;
}

// ---------------------------------------------------------------------------
// Host-side sequential candidate generation for one seed (incremental
// curMax over the seed's neighbour list).  Used to regenerate the winning
// cluster identically on every rank.  Exact same result as the original
// generateCandidateCluster: scans candidates in increasing id order and
// keeps the first point attaining the smallest max-distance < threshold.
// ---------------------------------------------------------------------------
int generateCandidateClusterHost(int seed, int seedSlot,
                                 const std::vector<unsigned char>& clustered,
                                 const std::vector<Point>& points,
                                 const NeighborGraph& graph,
                                 double threshold,
                                 std::vector<int>* members_out) {
    const int off = graph.offsets[seedSlot];
    const int deg = graph.offsets[seedSlot + 1] - off;

    // curMax per neighbour position; kInf = retired / unavailable.
    std::vector<double> cur(deg);
    for (int j = 0; j < deg; ++j) {
        const int cand = graph.neighbors[off + j];
        cur[j] = clustered[cand] ? kInf : graph.dists[off + j];
    }

    std::vector<int> members;
    members.reserve(64);
    members.push_back(seed);

    while (true) {
        int best_pos = -1;
        double best_val = threshold;  // require strictly < threshold
        for (int j = 0; j < deg; ++j) {
            if (cur[j] < best_val) {  // strict: lowest id wins ties
                best_val = cur[j];
                best_pos = j;
            }
        }
        if (best_pos < 0) break;
        const int chosen = graph.neighbors[off + best_pos];
        members.push_back(chosen);
        cur[best_pos] = kInf;
        const double cx = points[chosen].x, cy = points[chosen].y;
        for (int j = 0; j < deg; ++j) {
            double v = cur[j];
            if (v >= kInf * 0.5) continue;
            const int cand = graph.neighbors[off + j];
            const double dx = points[cand].x - cx;
            const double dy = points[cand].y - cy;
            const double d = std::sqrt(dx * dx + dy * dy);
            v = v > d ? v : d;
            cur[j] = (v < threshold) ? v : kInf;
        }
    }

    if (members_out) *members_out = members;
    return static_cast<int>(members.size());
}

// ---------------------------------------------------------------------------
// CUDA: one block per seed.  Block threads cooperatively maintain curMax
// for the seed's neighbour segment (device scratch, disjoint per seed),
// reduce the argmin (value, then lowest neighbour position = lowest id),
// and update curMax after each chosen point using point coordinates.
// ---------------------------------------------------------------------------
#define QT_BLOCK 128

__global__ void qt_candidate_kernel(const int* __restrict__ offsets,
                                    const int* __restrict__ neighbors,
                                    const double* __restrict__ csrDist,
                                    const double* __restrict__ points,
                                    const unsigned char* __restrict__ clustered,
                                    const int* __restrict__ seeds,
                                    int* __restrict__ cardinalities,
                                    double* __restrict__ curMax,
                                    double threshold) {
    const int tid = threadIdx.x;
    const int slot = seeds[blockIdx.x];  // rank-local row index of the seed
    const int off = offsets[slot];
    const int deg = offsets[slot + 1] - off;

    __shared__ double redVal[QT_BLOCK];
    __shared__ int redPos[QT_BLOCK];
    __shared__ int shPos;
    __shared__ double shVal;
    __shared__ double shChosenX, shChosenY;
    __shared__ int shChosenId;

    for (int j = tid; j < deg; j += QT_BLOCK) {
        const int cand = neighbors[off + j];
        curMax[off + j] = clustered[cand] ? 1e100 : csrDist[off + j];
    }
    __syncthreads();

    int card = 1;  // the seed itself
    while (true) {
        double myVal = 1e100;
        int myPos = 2147483647;
        for (int j = tid; j < deg; j += QT_BLOCK) {
            const double v = curMax[off + j];
            if (v < myVal) {
                myVal = v;
                myPos = j;
            }
        }
        redVal[tid] = myVal;
        redPos[tid] = myPos;
        __syncthreads();
        for (int stride = QT_BLOCK / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                const double ov = redVal[tid + stride];
                const int op = redPos[tid + stride];
                if (ov < redVal[tid] ||
                    (ov == redVal[tid] && op < redPos[tid])) {
                    redVal[tid] = ov;
                    redPos[tid] = op;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            shVal = redVal[0];
            shPos = redPos[0];
            if (shPos != 2147483647) {
                shChosenId = neighbors[off + shPos];
                shChosenX = points[2 * shChosenId];
                shChosenY = points[2 * shChosenId + 1];
            }
        }
        __syncthreads();
        if (shVal >= threshold) break;  // includes "none left" (1e100)

        ++card;
        const double cx = shChosenX, cy = shChosenY;
        for (int j = tid; j < deg; j += QT_BLOCK) {
            if (j == shPos) {
                curMax[off + j] = 1e100;
                continue;
            }
            double v = curMax[off + j];
            if (v >= 1e99) continue;
            const int cand = neighbors[off + j];
            const double dx = points[2 * cand] - cx;
            const double dy = points[2 * cand + 1] - cy;
            const double d = sqrt(dx * dx + dy * dy);
            v = v > d ? v : d;
            curMax[off + j] = (v < threshold) ? v : 1e100;
        }
        __syncthreads();
    }
    if (tid == 0) cardinalities[blockIdx.x] = card;
}

// Device buffers (allocated once, reused every outer iteration).
struct GpuBuffers {
    bool enabled = false;
    int device = 0;
    double* points = nullptr;
    int* offsets = nullptr;
    int* neighbors = nullptr;
    double* csrDist = nullptr;
    double* curMax = nullptr;
    unsigned char* clustered = nullptr;
    int* seeds = nullptr;
    int* cardinalities = nullptr;
    // Pinned host staging for low-latency async transfers per iteration.
    unsigned char* h_clustered = nullptr;
    int* h_seeds = nullptr;
    int* h_cards = nullptr;
    size_t E = 0;
    int N = 0;
    int owned = 0;
};

static bool gpu_upload(GpuBuffers& g, const std::vector<Point>& points,
                       const NeighborGraph& graph) {
    const size_t N = points.size();
    const size_t E = graph.neighbors.size();
    const size_t eAlloc = E > 0 ? E : 1;
    const size_t nAlloc = N > 0 ? N : 1;
    const size_t oAlloc = graph.owned > 0 ? static_cast<size_t>(graph.owned) : 1;
    g.N = static_cast<int>(N);
    g.E = E;
    g.owned = graph.owned;
    cudaError_t e;
    e = cudaMalloc(&g.points, nAlloc * 2 * sizeof(double));
    if (e == cudaSuccess) e = cudaMalloc(&g.offsets, (oAlloc + 1) * sizeof(int));
    if (e == cudaSuccess) e = cudaMalloc(&g.neighbors, eAlloc * sizeof(int));
    if (e == cudaSuccess) e = cudaMalloc(&g.csrDist, eAlloc * sizeof(double));
    if (e == cudaSuccess) e = cudaMalloc(&g.curMax, eAlloc * sizeof(double));
    if (e == cudaSuccess) e = cudaMalloc(&g.clustered, nAlloc * sizeof(unsigned char));
    if (e == cudaSuccess) e = cudaMalloc(&g.seeds, oAlloc * sizeof(int));
    if (e == cudaSuccess) e = cudaMalloc(&g.cardinalities, oAlloc * sizeof(int));
    if (e == cudaSuccess) e = cudaHostAlloc(&g.h_clustered, nAlloc, cudaHostAllocDefault);
    if (e == cudaSuccess) e = cudaHostAlloc(&g.h_seeds, oAlloc * sizeof(int), cudaHostAllocDefault);
    if (e == cudaSuccess) e = cudaHostAlloc(&g.h_cards, oAlloc * sizeof(int), cudaHostAllocDefault);
    if (e != cudaSuccess) return false;

    e = cudaMemcpy(g.points, points.data(), N * 2 * sizeof(double), cudaMemcpyHostToDevice);
    if (e == cudaSuccess)
        e = cudaMemcpy(g.offsets, graph.offsets.data(),
                       (graph.owned + 1) * sizeof(int), cudaMemcpyHostToDevice);
    if (e == cudaSuccess && E > 0) {
        e = cudaMemcpy(g.neighbors, graph.neighbors.data(), E * sizeof(int), cudaMemcpyHostToDevice);
        if (e == cudaSuccess)
            e = cudaMemcpy(g.csrDist, graph.dists.data(), E * sizeof(double), cudaMemcpyHostToDevice);
    }
    if (e != cudaSuccess) return false;

    // Warm up (context/module load) outside the timed region.
    if (graph.owned > 0) {
        int zeroSeed = 0, zeroCard = 0;
        unsigned char zeroCl = 0;
        cudaMemcpy(g.seeds, &zeroSeed, sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(g.clustered, &zeroCl, sizeof(unsigned char), cudaMemcpyHostToDevice);
        qt_candidate_kernel<<<1, QT_BLOCK>>>(g.offsets, g.neighbors, g.csrDist,
                                             g.points, g.clustered, g.seeds,
                                             g.cardinalities, g.curMax, 0.0);
        cudaMemcpy(&zeroCard, g.cardinalities, sizeof(int), cudaMemcpyDeviceToHost);
    }
    return true;
}

static void gpu_free(GpuBuffers& g) {
    if (g.points) cudaFree(g.points);
    if (g.offsets) cudaFree(g.offsets);
    if (g.neighbors) cudaFree(g.neighbors);
    if (g.csrDist) cudaFree(g.csrDist);
    if (g.curMax) cudaFree(g.curMax);
    if (g.clustered) cudaFree(g.clustered);
    if (g.seeds) cudaFree(g.seeds);
    if (g.cardinalities) cudaFree(g.cardinalities);
    if (g.h_clustered) cudaFreeHost(g.h_clustered);
    if (g.h_seeds) cudaFreeHost(g.h_seeds);
    if (g.h_cards) cudaFreeHost(g.h_cards);
    g.points = nullptr; g.offsets = nullptr; g.neighbors = nullptr;
    g.csrDist = nullptr; g.curMax = nullptr; g.clustered = nullptr;
    g.seeds = nullptr; g.cardinalities = nullptr;
    g.h_clustered = nullptr; g.h_seeds = nullptr; g.h_cards = nullptr;
    g.enabled = false;
}

// Evaluate cardinalities for localSeeds.  CUDA path if enabled, else the
// identical algorithm in an OpenMP parallel loop (no-device fallback).
static void evalSeeds(GpuBuffers& gpu,
                      const std::vector<int>& localSeeds,
                      const std::vector<unsigned char>& clustered,
                      const std::vector<Point>& points,
                      const NeighborGraph& graph,
                      double threshold,
                      int rank, int world,
                      std::vector<int>& outCard) {
    const int S = static_cast<int>(localSeeds.size());
    outCard.assign(S, 0);
    if (S == 0) return;

    if (gpu.enabled) {
        std::memcpy(gpu.h_clustered, clustered.data(),
                    clustered.size() * sizeof(unsigned char));
        for (int i = 0; i < S; ++i) gpu.h_seeds[i] = (localSeeds[i] - rank) / world;
        cudaMemcpyAsync(gpu.clustered, gpu.h_clustered,
                        clustered.size() * sizeof(unsigned char),
                        cudaMemcpyHostToDevice, 0);
        cudaMemcpyAsync(gpu.seeds, gpu.h_seeds, S * sizeof(int),
                        cudaMemcpyHostToDevice, 0);
        qt_candidate_kernel<<<S, QT_BLOCK>>>(gpu.offsets, gpu.neighbors, gpu.csrDist,
                                             gpu.points, gpu.clustered, gpu.seeds,
                                             gpu.cardinalities, gpu.curMax, threshold);
        cudaMemcpyAsync(gpu.h_cards, gpu.cardinalities, S * sizeof(int),
                        cudaMemcpyDeviceToHost, 0);
        cudaStreamSynchronize(0);
        std::memcpy(outCard.data(), gpu.h_cards, S * sizeof(int));
        return;
    }

#pragma omp parallel
    {
        std::vector<double> cur;
#pragma omp for schedule(dynamic, 4)
        for (int si = 0; si < S; ++si) {
            const int slot = (localSeeds[si] - rank) / world;
            const int off = graph.offsets[slot];
            const int deg = graph.offsets[slot + 1] - off;
            cur.assign(deg, kInf);
            for (int j = 0; j < deg; ++j) {
                const int cand = graph.neighbors[off + j];
                cur[j] = clustered[cand] ? kInf : graph.dists[off + j];
            }
            int card = 1;
            while (true) {
                int best_pos = -1;
                double best_val = threshold;
                for (int j = 0; j < deg; ++j) {
                    if (cur[j] < best_val) {
                        best_val = cur[j];
                        best_pos = j;
                    }
                }
                if (best_pos < 0) break;
                const int chosen = graph.neighbors[off + best_pos];
                ++card;
                cur[best_pos] = kInf;
                const double cx = points[chosen].x, cy = points[chosen].y;
                for (int j = 0; j < deg; ++j) {
                    double v = cur[j];
                    if (v >= kInf * 0.5) continue;
                    const int cand = graph.neighbors[off + j];
                    const double dx = points[cand].x - cx;
                    const double dy = points[cand].y - cy;
                    const double d = std::sqrt(dx * dx + dy * dy);
                    v = v > d ? v : d;
                    cur[j] = (v < threshold) ? v : kInf;
                }
            }
            outCard[si] = card;
        }
    }
}

// Deterministic MPI reduction for (cardinality, seed): pick the larger
// cardinality, breaking ties towards the smaller seed.  This total order
// is associative and commutative, so one Allreduce per outer iteration
// yields the same global best seed on every rank.
struct BestPair {
    int card;
    int seed;
};
static void bestPairReduce(void* invec, void* inoutvec, int* len, MPI_Datatype* /*dt*/) {
    BestPair* in = static_cast<BestPair*>(invec);
    BestPair* inout = static_cast<BestPair*>(inoutvec);
    for (int i = 0; i < *len; ++i) {
        if (in[i].card > inout[i].card ||
            (in[i].card == inout[i].card && in[i].seed < inout[i].seed)) {
            inout[i] = in[i];
        }
    }
}

// Main hybrid QT clustering (identical results to the sequential algorithm)
std::vector<Cluster> qtClusteringHybrid(const std::vector<Point>& points,
                                        const double threshold,
                                        const NeighborGraph& graph,
                                        GpuBuffers& gpu,
                                        int rank, int world,
                                        MPI_Comm mpiComm) {
    const int N = static_cast<int>(points.size());
    std::vector<unsigned char> clustered(N, 0);
    std::vector<int> unclustered;
    unclustered.reserve(N);
    for (int i = 0; i < N; ++i) unclustered.push_back(i);
    std::vector<Cluster> clusters;

    std::vector<int> localSeeds;
    std::vector<int> localCards;
    localSeeds.reserve(N);
    localCards.reserve(N);

    MPI_Op bestOp = MPI_OP_NULL;
    MPI_Op_create(bestPairReduce, 1, &bestOp);

    std::vector<int> bcastMembers;
    bcastMembers.reserve(N);

    while (!unclustered.empty()) {
        // Static ownership partition: point i belongs to rank i % world
        // (interleaving balances spatially correlated consecutive ids and
        // matches the distributed CSR rows each rank built).
        localSeeds.clear();
        for (size_t i = 0; i < unclustered.size(); ++i) {
            if (unclustered[i] % world == rank) localSeeds.push_back(unclustered[i]);
        }

        evalSeeds(gpu, localSeeds, clustered, points, graph, threshold,
                  rank, world, localCards);

        int localBestCard = -1;
        int localBestSeed = -1;
        for (size_t i = 0; i < localSeeds.size(); ++i) {
            if (localCards[i] > localBestCard) {  // strict: lowest seed wins
                localBestCard = localCards[i];
                localBestSeed = localSeeds[i];
            }
        }

        // Global best in a single deterministic reduction.
        BestPair localBest{localBestCard,
                           localBestSeed >= 0 ? localBestSeed
                                              : std::numeric_limits<int>::max()};
        BestPair globalBest{-1, std::numeric_limits<int>::max()};
        MPI_Allreduce(&localBest, &globalBest, 1,
                      MPI_2INT, bestOp, mpiComm);
        const int globalBestCard = globalBest.card;
        const int globalBestSeed = globalBest.seed;

        if (globalBestSeed == std::numeric_limits<int>::max() || globalBestCard <= 0) {
            break;
        }

        // The seed's owner regenerates the winning cluster from its CSR
        // row; the member list is broadcast so every rank updates the
        // same clustered state.
        Cluster cluster;
        cluster.seed_point = globalBestSeed;
        const int owner = globalBestSeed % world;
        int memberCount = 0;
        if (rank == owner) {
            const int slot = (globalBestSeed - rank) / world;
            generateCandidateClusterHost(globalBestSeed, slot, clustered, points,
                                         graph, threshold, &bcastMembers);
            memberCount = static_cast<int>(bcastMembers.size());
        }
        MPI_Bcast(&memberCount, 1, MPI_INT, owner, mpiComm);
        if (rank != owner) bcastMembers.resize(memberCount);
        MPI_Bcast(bcastMembers.data(), memberCount, MPI_INT, owner, mpiComm);
        cluster.members = bcastMembers;
        clusters.push_back(cluster);

        for (int m : cluster.members) clustered[m] = 1;

        // Compact the unclustered list, preserving order.
        size_t w = 0;
        for (size_t i = 0; i < unclustered.size(); ++i) {
            if (!clustered[unclustered[i]]) unclustered[w++] = unclustered[i];
        }
        unclustered.resize(w);
    }

    MPI_Op_free(&bestOp);
    return clusters;
}

// Validation: diameters computed in parallel, reporting in original order.
bool validateClusters(const std::vector<Cluster>& clusters,
                      const std::vector<Point>& points,
                      const double threshold) {
    bool valid = true;
    printf("Validating clusters:\n");

    std::vector<double> diameters(clusters.size(), 0.0);
    int validInt = 1;
#pragma omp parallel for schedule(dynamic, 4) reduction(&&:validInt)
    for (size_t c = 0; c < clusters.size(); ++c) {
        const auto& members = clusters[c].members;
        double max_d = 0.0;
        for (size_t i = 0; i < members.size(); ++i) {
            for (size_t j = i + 1; j < members.size(); ++j) {
                const double dist = distance(points[members[i]], points[members[j]]);
                if (dist > max_d) max_d = dist;
            }
        }
        diameters[c] = max_d;
        if (max_d > threshold * 1.001) validInt = 0;
    }
    if (!validInt) valid = false;

    for (size_t c = 0; c < clusters.size(); ++c) {
        if (c < 10) {
            printf("  Cluster %zu: size=%zu, seed=%d, diameter=%.4f\n",
                   c, clusters[c].members.size(), clusters[c].seed_point, diameters[c]);
        }
        if (diameters[c] > threshold * 1.001) {
            printf("ERROR: Cluster %zu has diameter %.4f > threshold %.4f\n",
                   c, diameters[c], threshold);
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
    MPI_Init(&argc, &argv);
    int rank = 0, world = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world);
    const bool isRoot = (rank == 0);

    int exitCode = 0;
    int num_points = 1000;
    double threshold = 2.0;
    bool validate = false;
    bool printResults = false;
    bool badArgs = false;
    bool showHelp = false;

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
            showHelp = true;
        } else {
            if (isRoot) printf("Unknown option: %s\n", argv[i]);
            badArgs = true;
        }
    }

    if (showHelp && !badArgs) {
        if (isRoot) printUsage(argv[0]);
        MPI_Finalize();
        return 0;
    }
    if (badArgs || num_points <= 0 || threshold <= 0.0) {
        if (isRoot) {
            if (!badArgs)
                printf("Error: Invalid parameters (num_points=%d, threshold=%.2f)\n",
                       num_points, threshold);
            printUsage(argv[0]);
        }
        MPI_Finalize();
        return 1;
    }

    // Node-local rank (for GPU assignment and OpenMP team sizing).
    MPI_Comm nodeComm = MPI_COMM_WORLD;
    bool ownNodeComm = false;
    int ranksPerNode = world;
    {
        MPI_Comm split = MPI_COMM_WORLD;
        if (MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank,
                                MPI_INFO_NULL, &split) == MPI_SUCCESS) {
            nodeComm = split;
            ownNodeComm = true;
        }
        int nodeSize = 1, nodeRank = 0;
        MPI_Comm_size(nodeComm, &nodeSize);
        MPI_Comm_rank(nodeComm, &nodeRank);
        ranksPerNode = nodeSize;
        (void)nodeRank;
    }
    int nodeRank = 0;
    MPI_Comm_rank(nodeComm, &nodeRank);

    // Size the OpenMP team: do not oversubscribe a node, and do not spawn
    // hundreds of threads for tiny inputs.  Respect an explicit env setting.
    if (std::getenv("OMP_NUM_THREADS") == nullptr) {
        int procs = omp_get_num_procs();
        int perRank = std::max(1, procs / std::max(1, ranksPerNode));
        int byWork = std::max(1, num_points / 64);
        int threads = std::min(perRank, byWork);
        threads = std::max(1, std::min(threads, 128));
        omp_set_num_threads(threads);
    }

    if (isRoot) {
        printf("QT Clustering Benchmark\n");
        printf("Number of points: %d\n", num_points);
        printf("Distance threshold: %.2f\n", threshold);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
        fflush(stdout);
    }

    // Data: generated once (rank 0, original RNG sequence) and broadcast.
    std::vector<Point> points(num_points);
    if (isRoot) generateSyntheticData(points, num_points);
    MPI_Bcast(points.data(), 2 * num_points, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // One-time preprocessing: CSR neighbour graph (OpenMP) + device buffers.
    auto cluster_start = std::chrono::high_resolution_clock::now();
    NeighborGraph graph = buildNeighborGraph(points, threshold, rank, world);

    GpuBuffers gpu;
    {
        int numDev = 0;
        if (cudaGetDeviceCount(&numDev) == cudaSuccess && numDev > 0) {
            gpu.device = nodeRank % numDev;
            if (cudaSetDevice(gpu.device) == cudaSuccess) {
                gpu.enabled = gpu_upload(gpu, points, graph);
            }
        }
    }
    if (isRoot) {
        printf("MPI ranks: %d, OpenMP threads/rank: %d, CUDA: %s\n",
               world, omp_get_max_threads(),
               gpu.enabled ? "enabled" : "unavailable (OpenMP fallback)");
        fflush(stdout);
    }

    const std::vector<Cluster> clusters =
        qtClusteringHybrid(points, threshold, graph, gpu, rank, world, MPI_COMM_WORLD);
    auto cluster_end = std::chrono::high_resolution_clock::now();
    const long local_cluster_time = std::chrono::duration_cast<std::chrono::milliseconds>(
        cluster_end - cluster_start).count();
    long max_cluster_time = 0;
    MPI_Reduce(&local_cluster_time, &max_cluster_time, 1, MPI_LONG, MPI_MAX,
               0, MPI_COMM_WORLD);
    const std::chrono::milliseconds cluster_time(max_cluster_time);

    if (gpu.enabled) gpu_free(gpu);

    int total_clustered = 0;
    int max_cluster_size = 0;
    for (size_t i = 0; i < clusters.size(); ++i) {
        const int size = static_cast<int>(clusters[i].members.size());
        total_clustered += size;
        max_cluster_size = std::max(max_cluster_size, size);
    }
    const double avg_cluster_size = clusters.empty() ? 0.0 :
        static_cast<double>(total_clustered) / clusters.size();

    if (isRoot) {
        printf("Clustering time: %ld ms\n", static_cast<long>(cluster_time.count()));
        printf("Clusters found: %zu\n", clusters.size());
        printf("Points clustered: %d / %d (%.1f%%)\n",
               total_clustered, num_points, 100.0 * total_clustered / num_points);
        printf("Average cluster size: %.2f\n", avg_cluster_size);
        printf("Maximum cluster size: %d\n", max_cluster_size);

        const double time_sec = cluster_time.count() / 1000.0;
        const double denom = time_sec > 0.0 ? time_sec : 1e-9;
        printf("Performance: %.1f clusters/s, %.1f points/s\n",
               clusters.size() / denom, num_points / denom);
    }

    if (printResults && isRoot) {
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
        bool valid = true;
        if (isRoot) valid = validateClusters(clusters, points, threshold);
        MPI_Bcast(&valid, 1, MPI_C_BOOL, 0, MPI_COMM_WORLD);
        if (isRoot) printf("Validation: %s\n", valid ? "PASSED" : "FAILED");
        exitCode = valid ? 0 : 1;
    }

    if (ownNodeComm) MPI_Comm_free(&nodeComm);
    MPI_Finalize();
    return exitCode;
}
