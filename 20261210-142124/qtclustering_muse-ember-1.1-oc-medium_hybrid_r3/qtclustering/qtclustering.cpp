// QT Clustering Benchmark - Hybrid MPI + OpenMP + CUDA version
//
// QT (Quality Threshold) clustering builds clusters by starting with a
// seed point and iteratively adding the closest point that maintains the
// cluster diameter below a threshold.  The sequential outer loop repeatedly
// tries every unclustered point as a seed, commits the largest candidate
// cluster (ties: smallest seed), and repeats.
//
// Parallelisation (all three levels used unconditionally):
//   * MPI:  the unclustered seeds of each outer iteration are split
//     round-robin across ranks.  Each rank evaluates its seeds, an
//     MPI_Allgather finds the global best (largest cardinality, smallest
//     seed on ties -- exactly the sequential rule), and the winning
//     cluster is broadcast with MPI_Bcast so every rank advances the
//     replicated state identically.
//   * CUDA: one thread block per candidate seed on the rank's GPU
//     (rank r uses GPU r % deviceCount).  A block cooperatively maintains,
//     for every point, maxDist[c] = max distance from c to the current
//     members (updated incrementally when a member is added => O(N) per
//     addition instead of the original O(N * |members|)) and reduces the
//     eligible argmin with deterministic (distance, index) tie-breaking.
//     This is arithmetically identical to recomputing every diameter:
//     max over the same set of identically computed distances.
//   * OpenMP: on each rank a team of host threads claims seed chunks
//     (#pragma omp for schedule(dynamic)); each thread owns a CUDA stream
//     and its own device scratch buffers and launches chunk kernels
//     concurrently, so kernel launch / copy latency overlaps GPU work.
//
// The file is compiled as CUDA (see CMakeLists) so no extra source file
// is required; host code is compiled by the host compiler via nvcc.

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
#include <mpi.h>
#include <omp.h>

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

#define CUDA_CHECK(expr)                                                          \
    do {                                                                          \
        cudaError_t _err = (expr);                                                \
        if (_err != cudaSuccess) {                                                \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #expr, __FILE__, \
                         __LINE__, cudaGetErrorString(_err));                    \
            std::abort();                                                         \
        }                                                                         \
    } while (0)

// ---------------------------------------------------------------------------
// Data generation: unchanged from the sequential version (identical stream).
// ---------------------------------------------------------------------------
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

inline double distance(const Point& p1, const Point& p2) {
    double dx = p1.x - p2.x;
    double dy = p1.y - p2.y;
    return std::sqrt(dx * dx + dy * dy);
}

// ---------------------------------------------------------------------------
// CUDA kernel: evaluate one candidate cluster per block.
//
// blockIdx.x = seed slot within the launched chunk, seeds[] maps slot->seed.
// maxDistScratch / inScratch / membersScratch are per-slot arrays of length N.
// outCard[slot] receives the candidate cardinality.  Only cardinalities are
// returned; the single winning cluster is rebuilt exactly on the host.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) candidateKernel(
        const double* __restrict__ px,
        const double* __restrict__ py,
        const unsigned char* __restrict__ clustered,
        const int* __restrict__ seeds,
        int N, double threshold,
        double* __restrict__ maxDistScratch,
        unsigned char* __restrict__ inScratch,
        int* __restrict__ membersScratch,
        int* __restrict__ outCard) {
    const int slot = blockIdx.x;
    const int tid = threadIdx.x;
    const int B = blockDim.x;
    double* maxD = maxDistScratch + static_cast<size_t>(slot) * N;
    unsigned char* inC = inScratch + static_cast<size_t>(slot) * N;
    int* members = membersScratch + static_cast<size_t>(slot) * N;

    const int seed = seeds[slot];
    const double sx = px[seed];
    const double sy = py[seed];

    for (int i = tid; i < N; i += B) {
        const double dx = px[i] - sx;
        const double dy = py[i] - sy;
        maxD[i] = sqrt(dx * dx + dy * dy);
        inC[i] = 0;
    }
    __syncthreads();

    __shared__ int sCount;
    __shared__ int sBest;
    __shared__ double sVal[32];
    __shared__ int sIdx[32];
    if (tid == 0) {
        members[0] = seed;
        inC[seed] = 1;
        sCount = 1;
    }
    __syncthreads();

    while (true) {
        // Local argmin of maxD over eligible points; threshold is an
        // exclusive bound, ties keep the smaller index (scan is strided
        // in increasing index order and only strict improvement wins).
        double bestVal = threshold;
        int bestIdx = INT_MAX;
        for (int i = tid; i < N; i += B) {
            if (clustered[i] || inC[i]) continue;
            const double v = maxD[i];
            if (v < bestVal) {
                bestVal = v;
                bestIdx = i;
            }
        }
        // Warp-level reduction with (value, index) lexicographic order.
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const int oIdx = __shfl_down_sync(0xffffffffu, bestIdx, off);
            const double oVal = __shfl_down_sync(0xffffffffu, bestVal, off);
            if (oVal < bestVal || (oVal == bestVal && oIdx < bestIdx)) {
                bestVal = oVal;
                bestIdx = oIdx;
            }
        }
        const int lane = tid & 31;
        const int wid = tid >> 5;
        if (lane == 0) {
            sVal[wid] = bestVal;
            sIdx[wid] = bestIdx;
        }
        __syncthreads();
        if (tid == 0) {
            double bv = sVal[0];
            int bi = sIdx[0];
            const int nwarp = B >> 5;
            for (int w = 1; w < nwarp; ++w) {
                if (sVal[w] < bv || (sVal[w] == bv && sIdx[w] < bi)) {
                    bv = sVal[w];
                    bi = sIdx[w];
                }
            }
            sBest = bi;
        }
        __syncthreads();

        const int best = sBest;
        if (best == INT_MAX) break;  // no point keeps diameter < threshold

        if (tid == 0) {
            members[sCount++] = best;
            inC[best] = 1;
        }
        __syncthreads();

        // Incremental diameter update: maxD[c] = max(maxD[c], dist(c,best)).
        const double bx = px[best];
        const double by = py[best];
        for (int i = tid; i < N; i += B) {
            const double dx = px[i] - bx;
            const double dy = py[i] - by;
            const double d = sqrt(dx * dx + dy * dy);
            if (d > maxD[i]) maxD[i] = d;
        }
        __syncthreads();
    }

    if (tid == 0) outCard[slot] = sCount;
}

// Host-side exact rebuild of the winning candidate (owner rank only).
// Same incremental rule and tie-breaking as the kernel / sequential code.
static std::vector<int> reconstructCluster(int seed_point,
                                           const std::vector<unsigned char>& clustered,
                                           const std::vector<Point>& points,
                                           double threshold, int N) {
    std::vector<double> maxD(N);
    std::vector<unsigned char> inC(N, 0);
    std::vector<int> members;
    members.reserve(64);
    for (int i = 0; i < N; ++i) maxD[i] = distance(points[i], points[seed_point]);
    members.push_back(seed_point);
    inC[seed_point] = 1;

    while (true) {
        int best = -1;
        double bestVal = threshold;
        for (int i = 0; i < N; ++i) {
            if (clustered[i] || inC[i]) continue;
            if (maxD[i] < bestVal) {
                bestVal = maxD[i];
                best = i;
            }
        }
        if (best < 0) break;
        members.push_back(best);
        inC[best] = 1;
        for (int i = 0; i < N; ++i) {
            const double d = distance(points[i], points[best]);
            if (d > maxD[i]) maxD[i] = d;
        }
    }
    return members;
}

// Per-OpenMP-thread GPU workspace (own stream + scratch for one chunk).
// All arrays live in a single allocation (one cudaMalloc per thread).
struct ThreadWorkspace {
    cudaStream_t stream = nullptr;
    char* base = nullptr;
    double* maxDist = nullptr;
    unsigned char* inScratch = nullptr;
    int* members = nullptr;
    int* seedsDev = nullptr;
    int* cardsDev = nullptr;
    void freeAll() {
        if (stream) cudaStreamDestroy(stream);
        cudaFree(base);
        stream = nullptr; base = nullptr; maxDist = nullptr; inScratch = nullptr;
        members = nullptr; seedsDev = nullptr; cardsDev = nullptr;
    }
};

static size_t alignUp(size_t v, size_t a) { return (v + a - 1) / a * a; }

// ---------------------------------------------------------------------------
// Main QT clustering: MPI distributes seeds, CUDA evaluates them, OpenMP
// threads on each rank feed the GPU with seed chunks on separate streams.
// ---------------------------------------------------------------------------
std::vector<Cluster> qtClustering(const std::vector<Point>& points,
                                  const double threshold,
                                  int rank, int world) {
    const int N = static_cast<int>(points.size());
    std::vector<Cluster> clusters;
    if (N <= 0) return clusters;

    // --- GPU setup: one device per rank ------------------------------------
    int devCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&devCount));
    if (devCount <= 0) {
        std::fprintf(stderr, "No CUDA device available (required)\n");
        std::abort();
    }
    const int myDevice = rank % devCount;
    CUDA_CHECK(cudaSetDevice(myDevice));

    // One allocation for points + clustered flags.
    char* globalBase = nullptr;
    const size_t ptsBytes = alignUp(sizeof(double) * (size_t)N, 256);
    CUDA_CHECK(cudaMalloc(&globalBase, 2 * ptsBytes + N));
    double* pxDev = reinterpret_cast<double*>(globalBase);
    double* pyDev = reinterpret_cast<double*>(globalBase + ptsBytes);
    unsigned char* clusteredDev = reinterpret_cast<unsigned char*>(globalBase + 2 * ptsBytes);

    std::vector<double> hx(N), hy(N);
    for (int i = 0; i < N; ++i) { hx[i] = points[i].x; hy[i] = points[i].y; }
    CUDA_CHECK(cudaMemcpy(pxDev, hx.data(), sizeof(double) * N, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(pyDev, hy.data(), sizeof(double) * N, cudaMemcpyHostToDevice));

    // --- OpenMP feeding threads --------------------------------------------
    const int procs = omp_get_num_procs();
    const int perRank = std::max(1, procs / std::max(1, world));
    int nFeed = std::min({8, perRank, std::max(1, omp_get_max_threads())});
    nFeed = std::max(1, nFeed);

    // Seeds per kernel launch: bound per-thread scratch to ~2^18 points.
    const int chunkSeeds = std::max(1, std::min(128, (1 << 18) / std::max(1, N)));

    std::vector<ThreadWorkspace> ws(nFeed);
    {
        const size_t maxBytes = alignUp(sizeof(double) * (size_t)chunkSeeds * N, 256);
        const size_t inBytes = alignUp(sizeof(unsigned char) * (size_t)chunkSeeds * N, 256);
        const size_t memBytes = alignUp(sizeof(int) * (size_t)chunkSeeds * N, 256);
        const size_t ioBytes = alignUp(sizeof(int) * chunkSeeds, 256);
        const size_t total = maxBytes + inBytes + memBytes + 2 * ioBytes;
        for (auto& w : ws) {
            CUDA_CHECK(cudaStreamCreateWithFlags(&w.stream, cudaStreamNonBlocking));
            CUDA_CHECK(cudaMalloc(&w.base, total));
            char* p = w.base;
            w.maxDist = reinterpret_cast<double*>(p); p += maxBytes;
            w.inScratch = reinterpret_cast<unsigned char*>(p); p += inBytes;
            w.members = reinterpret_cast<int*>(p); p += memBytes;
            w.seedsDev = reinterpret_cast<int*>(p); p += ioBytes;
            w.cardsDev = reinterpret_cast<int*>(p);
        }
    }

    std::vector<unsigned char> clustered(N, 0);
    std::vector<int> unclustered;
    unclustered.reserve(N);
    for (int i = 0; i < N; ++i) unclustered.push_back(i);

    std::vector<int> localSeeds;
    std::vector<int> localCards;
    std::vector<int> gatherCards(world), gatherSeeds(world);

    while (!unclustered.empty()) {
        // Round-robin seed split across ranks (balances spatially
        // correlated consecutive seeds).
        localSeeds.clear();
        localSeeds.reserve((unclustered.size() + world - 1) / world);
        for (size_t i = rank; i < unclustered.size(); i += world)
            localSeeds.push_back(unclustered[i]);
        localCards.assign(localSeeds.size(), -1);

        CUDA_CHECK(cudaMemcpy(clusteredDev, clustered.data(),
                              sizeof(unsigned char) * N, cudaMemcpyHostToDevice));

        if (!localSeeds.empty()) {
            const int nChunks = (int)((localSeeds.size() + chunkSeeds - 1) / chunkSeeds);
            #pragma omp parallel num_threads(nFeed)
            {
                // CUDA device selection is per-thread state: OpenMP worker
                // threads would otherwise default to device 0.
                CUDA_CHECK(cudaSetDevice(myDevice));
                const int tid = omp_get_thread_num();
                ThreadWorkspace& w = ws[tid];
                #pragma omp for schedule(dynamic, 1)
                for (int chunk = 0; chunk < nChunks; ++chunk) {
                    const int s = chunk * chunkSeeds;
                    const int cnt = (int)std::min<size_t>(chunkSeeds, localSeeds.size() - s);
                    CUDA_CHECK(cudaMemcpyAsync(w.seedsDev, &localSeeds[s],
                                               sizeof(int) * cnt,
                                               cudaMemcpyHostToDevice, w.stream));
                    candidateKernel<<<cnt, 256, 0, w.stream>>>(
                        pxDev, pyDev, clusteredDev, w.seedsDev, N, threshold,
                        w.maxDist, w.inScratch, w.members, w.cardsDev);
                    CUDA_CHECK(cudaGetLastError());
                    CUDA_CHECK(cudaMemcpyAsync(&localCards[s], w.cardsDev,
                                               sizeof(int) * cnt,
                                               cudaMemcpyDeviceToHost, w.stream));
                    CUDA_CHECK(cudaStreamSynchronize(w.stream));
                }
            }
        }

        // Local best: largest cardinality, smallest seed on ties.
        int localBestCard = -1;
        int localBestSeed = INT_MAX;
        for (size_t i = 0; i < localSeeds.size(); ++i) {
            if (localCards[i] > localBestCard ||
                (localCards[i] == localBestCard && localSeeds[i] < localBestSeed)) {
                localBestCard = localCards[i];
                localBestSeed = localSeeds[i];
            }
        }

        // Global best via Allgather (deterministic on every rank).
        MPI_Allgather(&localBestCard, 1, MPI_INT, gatherCards.data(), 1,
                      MPI_INT, MPI_COMM_WORLD);
        MPI_Allgather(&localBestSeed, 1, MPI_INT, gatherSeeds.data(), 1,
                      MPI_INT, MPI_COMM_WORLD);

        int bestCard = -1, bestSeed = INT_MAX, owner = -1;
        for (int r = 0; r < world; ++r) {
            if (gatherCards[r] > bestCard ||
                (gatherCards[r] == bestCard && gatherSeeds[r] < bestSeed)) {
                bestCard = gatherCards[r];
                bestSeed = gatherSeeds[r];
                owner = r;
            }
        }
        if (owner < 0 || bestCard <= 0 || bestSeed == INT_MAX) break;

        // Owner rebuilds the winning cluster exactly; broadcast it.
        int memberCount = 0;
        std::vector<int> bestMembers;
        if (rank == owner) {
            bestMembers = reconstructCluster(bestSeed, clustered, points, threshold, N);
            memberCount = (int)bestMembers.size();
        }
        MPI_Bcast(&memberCount, 1, MPI_INT, owner, MPI_COMM_WORLD);
        if (rank != owner) bestMembers.resize(memberCount);
        if (memberCount > 0)
            MPI_Bcast(bestMembers.data(), memberCount, MPI_INT, owner, MPI_COMM_WORLD);
        if ((int)bestMembers.size() != bestCard) {
            // Internal consistency guard: host rebuild must match kernel.
            std::fprintf(stderr, "Rank %d: rebuilt size %zu != kernel card %d\n",
                         rank, bestMembers.size(), bestCard);
            std::abort();
        }

        Cluster cluster;
        cluster.seed_point = bestSeed;
        cluster.members = bestMembers;
        clusters.push_back(cluster);

        for (int m : bestMembers) clustered[m] = 1;
        unclustered.erase(
            std::remove_if(unclustered.begin(), unclustered.end(),
                           [&clustered](int idx) { return clustered[idx]; }),
            unclustered.end());
    }

    for (auto& w : ws) w.freeAll();
    cudaFree(globalBase);
    return clusters;
}

// Validation: check that clusters satisfy the QT clustering properties
// (unchanged semantics; run on rank 0 only).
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
    int rank = 0, world = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world);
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
        if (isRoot)
            printf("Error: Invalid parameters (num_points=%d, threshold=%.2f)\n",
                   num_points, threshold);
        MPI_Finalize();
        return 1;
    }

    if (isRoot) {
        printf("QT Clustering Benchmark\n");
        printf("Number of points: %d\n", num_points);
        printf("Distance threshold: %.2f\n", threshold);
        printf("Validation: %s\n", validate ? "enabled" : "disabled");
    }

    // Identical synthetic data on every rank (same seed sequence).
    std::vector<Point> points(num_points);
    generateSyntheticData(points, num_points);

    MPI_Barrier(MPI_COMM_WORLD);
    auto cluster_start = std::chrono::high_resolution_clock::now();

    const std::vector<Cluster> clusters = qtClustering(points, threshold, rank, world);

    auto cluster_end = std::chrono::high_resolution_clock::now();
    double local_time_sec = std::chrono::duration<double>(cluster_end - cluster_start).count();
    double time_sec = 0.0;
    MPI_Reduce(&local_time_sec, &time_sec, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    int rc = 0;
    if (isRoot) {
        auto cluster_time = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::duration<double>(time_sec));
        if (time_sec <= 0.0) time_sec = 1e-9;

        printf("Clustering time: %ld ms\n", (long)cluster_time.count());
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
            } else {
                printf("Validation: FAILED\n");
                rc = 1;
            }
        }
    }

    MPI_Finalize();
    return rc;
}
