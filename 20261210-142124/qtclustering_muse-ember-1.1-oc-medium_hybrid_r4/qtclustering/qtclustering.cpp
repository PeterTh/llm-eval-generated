// QT Clustering Benchmark - Hybrid MPI + OpenMP + CUDA Version
//
// QT (Quality Threshold) clustering builds clusters by starting with a
// seed point and iteratively adding the closest point that keeps the
// cluster diameter below a threshold.
//
// Hybrid parallelization (all three levels are used unconditionally):
//   * MPI:     seed points are partitioned across ranks for every outer
//              iteration.  Each rank finds its local best candidate
//              cluster, the global best (largest cardinality, smallest
//              seed on ties - exactly the sequential rule) is selected
//              with MPI_Gather/MPI_Bcast, and its members are broadcast
//              from the owning rank to all ranks.
//   * OpenMP:  within a rank, worker threads process seed chunks
//              concurrently (dynamic schedule).  Each thread owns a
//              CUDA stream and its own device buffers, so threads drive
//              the GPU concurrently without locking.
//   * CUDA:    candidate clusters for a whole chunk of seeds are built
//              simultaneously on the GPU.  For every seed we maintain,
//              per candidate point, maxDist = max distance to the
//              current cluster members (updated incrementally when a
//              point is added, instead of recomputing over all members
//              for every candidate).  An argmin kernel then picks the
//              next point exactly as the sequential code does:
//              smallest maxDist < threshold, lowest index on ties.
//              Candidates whose maxDist reaches the threshold are
//              marked "dead" (INF) and never reconsidered, which is
//              exact because maxDist only grows.
//
// Exactness notes: distances used for every decision (eligibility and
// ordering of viable candidates) are computed in double precision with
// the same sqrt(dx*dx+dy*dy) formula as the sequential code.  A float
// distance is used only as a screen: if it exceeds threshold+margin
// the exact distance certainly exceeds the threshold (points lie in
// [0,20]^2, so the float error is < ~1e-3, while margin >= 0.05), and
// such candidates are dead.  In all other cases the exact double
// distance is computed and used, so decisions are identical.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include <mpi.h>
#include <omp.h>
#include <cuda_runtime.h>

#include "../common/results_output.hpp"

static const double MAX_WIDTH = 20.0;
static const double MAX_HEIGHT = 20.0;
static const double kInf = 1e30;

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err_ = (call);                                              \
        if (err_ != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__,    \
                    __LINE__, cudaGetErrorString(err_));                        \
            std::exit(1);                                                       \
        }                                                                       \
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

// Generate synthetic 2D point data in clusters (identical to the
// sequential version; run on rank 0 and broadcast with MPI).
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

// Calculate Euclidean distance between two points (host, for validation)
inline double distance(const Point& p1, const Point& p2) {
    double dx = p1.x - p2.x;
    double dy = p1.y - p2.y;
    return std::sqrt(dx * dx + dy * dy);
}

// ---------------------------------------------------------------------------
// CUDA kernels
// ---------------------------------------------------------------------------

__device__ __forceinline__ double distExact(const double2& a, const double2& b) {
    const double dx = a.x - b.x;
    const double dy = a.y - b.y;
    return sqrt(dx * dx + dy * dy);
}

__device__ __forceinline__ float distFloat(const float2& a, const float2& b) {
    const float dx = a.x - b.x;
    const float dy = a.y - b.y;
    return sqrtf(dx * dx + dy * dy);
}

// Combine a (value,index) candidate with the current best: smaller value
// wins, ties go to the smaller index (matches the sequential scan).
__device__ __forceinline__ void updBest(double val, int idx, double& bestVal, int& bestIdx) {
    if (val < bestVal || (val == bestVal && idx < bestIdx)) {
        bestVal = val;
        bestIdx = idx;
    }
}

// maxDist[b,c] = distance(points[c], points[seed_b]), or INF if that
// distance is >= threshold, c is already clustered, or c == seed_b.
__global__ void initKernel(const double2* __restrict__ ptsD,
                           const float2* __restrict__ ptsF,
                           const int* __restrict__ seeds,
                           const unsigned char* __restrict__ clustered,
                           double* __restrict__ maxDist,
                           const int N, const double threshold,
                           const float thresholdMarginF) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (c >= N) return;
    double v = kInf;
    const int seed = seeds[b];
    if (c != seed && !clustered[c]) {
        const float fd = distFloat(ptsF[c], ptsF[seed]);
        if (fd < thresholdMarginF) {
            const double ed = distExact(ptsD[c], ptsD[seed]);
            if (ed < threshold) v = ed;
        }
    }
    maxDist[(size_t)b * N + c] = v;
}

// For each active seed b: maxDist[b,c] = max(maxDist[b,c],
// dist(points[c], points[newMember_b])); the new member itself becomes
// INF (in-cluster), as does any candidate reaching the threshold.
__global__ void updateKernel(const double2* __restrict__ ptsD,
                             const float2* __restrict__ ptsF,
                             const int* __restrict__ newMembers,
                             const unsigned char* __restrict__ active,
                             double* __restrict__ maxDist,
                             const int N, const double threshold,
                             const float thresholdMarginF) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (c >= N || !active[b]) return;
    size_t pos = (size_t)b * N + c;
    const int nm = newMembers[b];
    if (c == nm) {
        maxDist[pos] = kInf;
        return;
    }
    double cur = maxDist[pos];
    if (cur >= kInf * 0.5) return;  // already dead; maxDist only grows
    const float fd = distFloat(ptsF[c], ptsF[nm]);
    if (fd >= thresholdMarginF) {
        maxDist[pos] = kInf;
        return;
    }
    const double ed = distExact(ptsD[c], ptsD[nm]);
    const double nv = ed > cur ? ed : cur;
    maxDist[pos] = (nv < threshold) ? nv : kInf;
}

// One block per seed: argmin over c of maxDist (tie: smallest c).
// Writes -1 when the minimum is >= threshold (nothing can be added),
// exactly like the sequential findClosestPoint.
__global__ void argminKernel(const double* __restrict__ maxDist,
                             int* __restrict__ bestIdx,
                             double* __restrict__ bestValOut,
                             const int N, const double threshold) {
    const int b = blockIdx.x;
    const double* row = maxDist + (size_t)b * N;
    double bestVal = kInf;
    int bestIdxLocal = N;  // sentinel larger than any valid index
    for (int c = (int)threadIdx.x; c < N; c += (int)blockDim.x) {
        updBest(row[c], c, bestVal, bestIdxLocal);
    }
    __shared__ double sVal[256];
    __shared__ int sIdx[256];
    const int tid = (int)threadIdx.x;
    sVal[tid] = bestVal;
    sIdx[tid] = bestIdxLocal;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            double v = sVal[tid + stride];
            int i = sIdx[tid + stride];
            if (v < sVal[tid] || (v == sVal[tid] && i < sIdx[tid])) {
                sVal[tid] = v;
                sIdx[tid] = i;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        if (sIdx[0] >= N || !(sVal[0] < threshold)) {
            bestIdx[b] = -1;
            bestValOut[b] = sVal[0];
        } else {
            bestIdx[b] = sIdx[0];
            bestValOut[b] = sVal[0];
        }
    }
}

// ---------------------------------------------------------------------------
// Per-OpenMP-thread GPU worker (own stream + buffers, reused every chunk)
// ---------------------------------------------------------------------------

struct Worker {
    cudaStream_t stream = nullptr;
    int capB = 0;   // max seeds in one chunk
    int N = 0;

    double* d_maxDist = nullptr;        // capB * N
    int* d_bestIdx = nullptr;           // capB
    double* d_bestVal = nullptr;        // capB
    int* d_seeds = nullptr;             // capB
    unsigned char* d_active = nullptr;  // capB

    int* h_bestIdx = nullptr;           // pinned, capB
    double* h_bestVal = nullptr;        // pinned, capB
    unsigned char* h_active = nullptr;  // pinned, capB

    // Host scratch (reused across chunks).
    std::vector<int> membersFlat;              // capB * N (row per seed)
    std::vector<int> curSize;                  // capB
    std::vector<unsigned char> activeCur;      // capB
    std::vector<unsigned char> activeNext;     // capB

    void init(int capB_, int N_) {
        capB = capB_;
        N = N_;
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaMalloc(&d_maxDist, (size_t)capB * N * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_bestIdx, (size_t)capB * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_bestVal, (size_t)capB * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_seeds, (size_t)capB * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_active, (size_t)capB * sizeof(unsigned char)));
        CUDA_CHECK(cudaHostAlloc(&h_bestIdx, (size_t)capB * sizeof(int), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_bestVal, (size_t)capB * sizeof(double), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_active, (size_t)capB * sizeof(unsigned char), cudaHostAllocDefault));
        membersFlat.assign((size_t)capB * N, -1);
        curSize.assign(capB, 0);
        activeCur.assign(capB, 0);
        activeNext.assign(capB, 0);
    }

    void destroy() {
        if (stream) cudaStreamDestroy(stream);
        cudaFree(d_maxDist);
        cudaFree(d_bestIdx);
        cudaFree(d_bestVal);
        cudaFree(d_seeds);
        cudaFree(d_active);
        cudaFreeHost(h_bestIdx);
        cudaFreeHost(h_bestVal);
        cudaFreeHost(h_active);
    }
};

// Build candidate clusters for one chunk of seeds on the GPU.
// Returns (cardinality, seed, members) of the best candidate in the chunk
// (largest cardinality; smallest seed on ties, as in the sequential code).
struct ChunkBest {
    int cardinality = -1;
    int seed = std::numeric_limits<int>::max();
    std::vector<int> members;
};

static ChunkBest processChunk(Worker& w,
                              const int* seeds,
                              int B,
                              const double2* d_ptsD,
                              const float2* d_ptsF,
                              const unsigned char* d_clustered,
                              const double threshold,
                              const float thresholdMarginF,
                              const int N) {
    const int gridX = (N + 255) / 256;
    dim3 gridInit((unsigned)gridX, (unsigned)B);
    dim3 block(256);

    CUDA_CHECK(cudaMemcpyAsync(w.d_seeds, seeds, (size_t)B * sizeof(int),
                               cudaMemcpyHostToDevice, w.stream));
    initKernel<<<gridInit, block, 0, w.stream>>>(d_ptsD, d_ptsF, w.d_seeds,
                                                 d_clustered, w.d_maxDist, N,
                                                 threshold, thresholdMarginF);

    for (int b = 0; b < B; ++b) {
        w.membersFlat[(size_t)b * N + 0] = seeds[b];
        w.curSize[b] = 1;
        w.activeCur[b] = 1;
    }

    dim3 gridArgmin((unsigned)B);
    for (int step = 1; step <= N; ++step) {
        argminKernel<<<gridArgmin, block, 0, w.stream>>>(
            w.d_maxDist, w.d_bestIdx, w.d_bestVal, N, threshold);
        CUDA_CHECK(cudaMemcpyAsync(w.h_bestIdx, w.d_bestIdx,
                                   (size_t)B * sizeof(int),
                                   cudaMemcpyDeviceToHost, w.stream));
        CUDA_CHECK(cudaMemcpyAsync(w.h_bestVal, w.d_bestVal,
                                   (size_t)B * sizeof(double),
                                   cudaMemcpyDeviceToHost, w.stream));
        CUDA_CHECK(cudaStreamSynchronize(w.stream));

        bool anyActive = false;
        for (int b = 0; b < B; ++b) {
            w.activeNext[b] = 0;
            if (!w.activeCur[b]) continue;
            const int nxt = w.h_bestIdx[b];
            if (nxt >= 0) {
                w.membersFlat[(size_t)b * N + w.curSize[b]] = nxt;
                w.curSize[b]++;
                w.activeNext[b] = 1;
                anyActive = true;
            }
        }
        if (!anyActive) break;

        std::memcpy(w.h_active, w.activeNext.data(),
                    (size_t)B * sizeof(unsigned char));
        CUDA_CHECK(cudaMemcpyAsync(w.d_active, w.h_active,
                                   (size_t)B * sizeof(unsigned char),
                                   cudaMemcpyHostToDevice, w.stream));
        updateKernel<<<gridInit, block, 0, w.stream>>>(
            d_ptsD, d_ptsF, w.d_bestIdx, w.d_active, w.d_maxDist, N,
            threshold, thresholdMarginF);
        w.activeCur.swap(w.activeNext);
    }

    ChunkBest best;
    for (int b = 0; b < B; ++b) {
        const int card = w.curSize[b];
        if (card > best.cardinality) {  // strict: earliest (smallest) seed wins ties
            best.cardinality = card;
            best.seed = seeds[b];
            const int* row = &w.membersFlat[(size_t)b * N];
            best.members.assign(row, row + card);
        }
    }
    return best;
}

// ---------------------------------------------------------------------------
// Hybrid MPI + OpenMP + CUDA QT clustering
// ---------------------------------------------------------------------------

std::vector<Cluster> qtClustering(const std::vector<Point>& points,
                                  const double threshold,
                                  int rank, int size) {
    const int N = (int)points.size();
    std::vector<Cluster> clusters;
    if (N == 0) return clusters;

    // Upload points once (double for exact distances, float for screening).
    std::vector<double2> ptsD(N);
    std::vector<float2> ptsF(N);
    for (int i = 0; i < N; ++i) {
        ptsD[i] = {points[i].x, points[i].y};
        ptsF[i] = {(float)points[i].x, (float)points[i].y};
    }
    double2* d_ptsD = nullptr;
    float2* d_ptsF = nullptr;
    unsigned char* d_clustered = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ptsD, (size_t)N * sizeof(double2)));
    CUDA_CHECK(cudaMalloc(&d_ptsF, (size_t)N * sizeof(float2)));
    CUDA_CHECK(cudaMalloc(&d_clustered, (size_t)N * sizeof(unsigned char)));
    CUDA_CHECK(cudaMemcpy(d_ptsD, ptsD.data(), (size_t)N * sizeof(double2), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ptsF, ptsF.data(), (size_t)N * sizeof(float2), cudaMemcpyHostToDevice));

    // Float-screening margin: float-distance error for coordinates in
    // [0,20] is well below 1e-3, so 0.05 + 1e-3*threshold is a very
    // conservative guard band (see header comment).
    const float thresholdMarginF = (float)(threshold + 0.05 + 0.001 * threshold);

    // Chunk size: capB * N <= ~2M doubles (16 MB) per worker, capB <= 512.
    int capB = (int)(2097152LL / std::max(1, N));
    capB = std::max(1, std::min(512, capB));

    // OpenMP workers == CUDA streams per rank (capped to avoid thrashing
    // the GPU when the machine has very many cores).
    int numWorkers = std::min(std::max(1, omp_get_max_threads()), 8);
    std::vector<Worker> workers(numWorkers);
    for (auto& w : workers) w.init(capB, N);

    std::vector<unsigned char> clustered(N, 0);
    std::vector<int> unclustered;
    unclustered.reserve(N);
    for (int i = 0; i < N; ++i) unclustered.push_back(i);

    std::vector<int> gatheredInfo((size_t)2 * size);

    while (!unclustered.empty()) {
        // Contiguous balanced partition of the current seeds over ranks.
        const int totalSeeds = (int)unclustered.size();
        const int base = totalSeeds / size;
        const int rem = totalSeeds % size;
        const int begin = rank * base + std::min(rank, rem);
        const int count = base + (rank < rem ? 1 : 0);
        const int* localSeeds = unclustered.data() + begin;

        // Refresh the clustered flags on the device for this iteration.
        CUDA_CHECK(cudaMemcpy(d_clustered, clustered.data(),
                              (size_t)N * sizeof(unsigned char),
                              cudaMemcpyHostToDevice));

        // Chunk the local seeds; OpenMP threads take chunks dynamically.
        const int numChunks = (count + capB - 1) / std::max(1, capB);
        int localBestCard = -1;
        int localBestSeed = std::numeric_limits<int>::max();
        std::vector<int> localBestMembers;

#pragma omp parallel num_threads(numWorkers)
        {
#pragma omp for schedule(dynamic, 1)
            for (int chunk = 0; chunk < numChunks; ++chunk) {
                const int off = chunk * capB;
                const int B = std::min(capB, count - off);
                if (B <= 0) continue;
                Worker& w = workers[omp_get_thread_num()];
                ChunkBest cb = processChunk(w, localSeeds + off, B, d_ptsD,
                                            d_ptsF, d_clustered, threshold,
                                            thresholdMarginF, N);
#pragma omp critical
                {
                    if (cb.cardinality > localBestCard ||
                        (cb.cardinality == localBestCard && cb.seed < localBestSeed)) {
                        localBestCard = cb.cardinality;
                        localBestSeed = cb.seed;
                        localBestMembers = std::move(cb.members);
                    }
                }
            }
        }

        // Global best: largest cardinality, smallest seed on ties.
        int myInfo[2] = {localBestCard, localBestSeed};
        MPI_Gather(myInfo, 2, MPI_INT, gatheredInfo.data(), 2, MPI_INT, 0, MPI_COMM_WORLD);
        int globalInfo[2] = {-1, std::numeric_limits<int>::max()};
        int ownerRank = 0;
        if (rank == 0) {
            for (int r = 0; r < size; ++r) {
                const int card = gatheredInfo[2 * r];
                const int seed = gatheredInfo[2 * r + 1];
                if (card > globalInfo[0] ||
                    (card == globalInfo[0] && seed < globalInfo[1])) {
                    globalInfo[0] = card;
                    globalInfo[1] = seed;
                    ownerRank = r;
                }
            }
        }
        MPI_Bcast(globalInfo, 2, MPI_INT, 0, MPI_COMM_WORLD);
        MPI_Bcast(&ownerRank, 1, MPI_INT, 0, MPI_COMM_WORLD);

        const int globalCard = globalInfo[0];
        const int globalSeed = globalInfo[1];
        if (globalSeed < 0 || globalCard <= 0) break;  // no cluster can be formed

        std::vector<int> bestMembers((size_t)globalCard);
        if (rank == ownerRank) bestMembers = localBestMembers;
        MPI_Bcast(bestMembers.data(), globalCard, MPI_INT, ownerRank, MPI_COMM_WORLD);

        Cluster cluster;
        cluster.seed_point = globalSeed;
        cluster.members = bestMembers;
        clusters.push_back(std::move(cluster));

        for (int m : bestMembers) clustered[m] = 1;
        std::vector<int> remaining;
        remaining.reserve(unclustered.size());
        for (int idx : unclustered) {
            if (!clustered[idx]) remaining.push_back(idx);
        }
        unclustered.swap(remaining);
    }

    for (auto& w : workers) w.destroy();
    cudaFree(d_ptsD);
    cudaFree(d_ptsF);
    cudaFree(d_clustered);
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
    MPI_Init(&argc, &argv);
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    const bool isRoot = (rank == 0);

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
            if (isRoot) printUsage(argv[0]);
            MPI_Finalize();
            return 0;
        } else {
            if (isRoot) {
                printf("Unknown option: %s\n", argv[i]);
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 1;
        }
    }

    if (num_points <= 0 || threshold <= 0.0) {
        if (isRoot) {
            printf("Error: Invalid parameters (num_points=%d, threshold=%.2f)\n",
                   num_points, threshold);
        }
        MPI_Finalize();
        return 1;
    }

    // Pin this rank to a GPU (round-robin when ranks outnumber devices;
    // multiple ranks per GPU still work via separate contexts/streams).
    int devCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&devCount));
    if (devCount <= 0) {
        fprintf(stderr, "No CUDA device available\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    CUDA_CHECK(cudaSetDevice(rank % devCount));

    if (isRoot) {
        printf("QT Clustering Benchmark\n");
        printf("Number of points: %d\n", num_points);
        printf("Distance threshold: %.2f\n", threshold);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // Generate data on rank 0 (identical RNG sequence to the sequential
    // version) and broadcast it so every rank has the same points.
    std::vector<Point> points(num_points);
    if (isRoot) generateSyntheticData(points, num_points);
    MPI_Bcast(points.data(), 2 * num_points, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    auto cluster_start = std::chrono::high_resolution_clock::now();

    const std::vector<Cluster> clusters = qtClustering(points, threshold, rank, size);

    auto cluster_end = std::chrono::high_resolution_clock::now();
    double time_sec = std::chrono::duration<double>(cluster_end - cluster_start).count();
    MPI_Allreduce(MPI_IN_PLACE, &time_sec, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    auto cluster_time = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::duration<double>(time_sec));

    int exitCode = 0;
    if (isRoot) {
        printf("Clustering time: %ld ms\n", (long)cluster_time.count());
        printf("Clusters found: %zu\n", clusters.size());

        int total_clustered = 0;
        int max_cluster_size = 0;

        for (size_t i = 0; i < clusters.size(); ++i) {
            const int sz = static_cast<int>(clusters[i].members.size());
            total_clustered += sz;
            max_cluster_size = std::max(max_cluster_size, sz);
        }

        const double avg_cluster_size = clusters.empty() ? 0.0 :
            static_cast<double>(total_clustered) / clusters.size();

        printf("Points clustered: %d / %d (%.1f%%)\n",
               total_clustered, num_points,
               100.0 * total_clustered / num_points);
        printf("Average cluster size: %.2f\n", avg_cluster_size);
        printf("Maximum cluster size: %d\n", max_cluster_size);

        const double clusters_per_sec = time_sec > 0 ? clusters.size() / time_sec : 0.0;
        const double points_per_sec = time_sec > 0 ? num_points / time_sec : 0.0;
        printf("Performance: %.1f clusters/s, %.1f points/s\n",
               clusters_per_sec, points_per_sec);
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
        for (int m : membership) {
            membershipData.push_back(static_cast<double>(m));
        }
        print_results(membershipData, "ClusterMembership");
    }

    if (validate && isRoot) {
        const bool valid = validateClusters(clusters, points, threshold);

        if (valid) {
            printf("Validation: PASSED\n");
            exitCode = 0;
        } else {
            printf("Validation: FAILED\n");
            exitCode = 1;
        }
    }

    MPI_Finalize();
    return exitCode;
}
